"""Groq connection, shared by the CLI and the notebooks.

Groq serves an OpenAI-compatible API, so the regular `openai` client works once it is
pointed at Groq's base URL. We use the Chat Completions endpoint, where Groq's tool
calling is the most reliable. Settings come from the `.env` file (see `.env.example`).
"""

import json
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv
from openai import APIStatusError, BadRequestError, OpenAI
from openai.types.chat import ChatCompletion
from toyaikit.llm import OpenAIChatCompletionsClient

# Folder of this project (the one holding pyproject.toml).
ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env", override=True)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# gpt-oss-120b writes whole files in one tool call on Groq's free tier. qwen/qwen3.8-27b is
# capped there at ~1,000 output tokens per minute, which cuts files off mid-write.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# toyaikit has no prices for Groq models, so its cost report would only warn every turn.
warnings.filterwarnings("ignore", message="No pricing data for model")


def make_openai_client() -> OpenAI:
    """Return an `openai.OpenAI` client that talks to Groq."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("No Groq API key found. Add GROQ_API_KEY to the .env file.")
    return OpenAI(base_url=GROQ_BASE_URL, api_key=api_key, timeout=120, max_retries=5)


def compact_history(messages: list, keep_last: int = 6, max_chars: int = 400) -> list:
    """Return a smaller copy of the conversation to send to the model.

    Every request resends the whole conversation, including every file the agent has read
    (tool results) and written (`write_file` arguments). On Groq's free tier a request may
    be at most ~8,000 tokens, which a single small app goes over. Those files are on disk,
    so older ones can be replaced by a short note: the agent can read them again if needed.
    The last `keep_last` messages and all system/user messages are kept as they are.
    """
    compacted = []
    cutoff = len(messages) - keep_last
    for i, message in enumerate(messages):
        m = message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else dict(message)
        # keep only the fields the Chat Completions API expects back
        m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name")}

        if i < cutoff and m.get("role") == "tool":
            content = m.get("content") or ""
            if len(content) > max_chars:
                m["content"] = content[:max_chars] + f"\n... [{len(content) - max_chars} characters omitted to save tokens; call the tool again if you need them]"

        if i < cutoff and m.get("role") == "assistant" and m.get("tool_calls"):
            for call in m["tool_calls"]:
                try:
                    args = json.loads(call["function"]["arguments"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
                if not isinstance(args, dict):
                    continue
                for key, value in args.items():
                    if isinstance(value, str) and len(value) > max_chars:
                        args[key] = f"[{len(value)} characters omitted to save tokens; they are in the file on disk]"
                call["function"]["arguments"] = json.dumps(args)

        compacted.append(m)
    return compacted


def is_tool_call_rejection(error: BadRequestError) -> bool:
    """True when Groq refused the model's tool call because it didn't match the tool's schema."""
    body = error.body if isinstance(error.body, dict) else {}
    return body.get("code") == "tool_use_failed" or "tool call validation failed" in str(error)


class GroqChatCompletionsClient(OpenAIChatCompletionsClient):
    """toyaikit's Chat Completions client, made resilient to Groq's errors.

    Without this, any API error ends the whole chat with a traceback. Instead:

    - Malformed tool call (400 `tool_use_failed`): Groq checks every tool call against the
      tool's JSON schema on the server and rejects a bad one (a misspelled or missing
      argument) instead of returning it. Groq's advice is to retry: the model samples again
      and usually gets it right, so we retry up to MAX_ATTEMPTS times.
    - Request too large (413, or 429 "Request too large"): the conversation or the expected
      answer is over your Groq tier's per-minute token limit. Waiting doesn't help.
    - Rate limited (other 429s): the `openai` client already retried with backoff.

    When we give up, we return a short assistant message explaining what happened, so the
    chat stays open and you can decide what to do next.

    Before sending, old file contents are trimmed from the request (see `compact_history`)
    to stay under the free tier's per-request token limit.
    """

    MAX_ATTEMPTS = 3

    def send_request(self, chat_messages, tools=None, output_format=None):
        chat_messages = compact_history(chat_messages)
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                return super().send_request(chat_messages, tools, output_format)
            except BadRequestError as error:
                if not is_tool_call_rejection(error):
                    raise
                print(f"(Groq rejected a malformed tool call, attempt {attempt}/{self.MAX_ATTEMPTS})")
                last_error = error
            except APIStatusError as error:
                if error.status_code == 413 or (error.status_code == 429 and "Request too large" in str(error)):
                    return self._error_reply(
                        "This request is over the per-minute token limit of your Groq tier "
                        f"(Groq said: {error.message}). The conversation has probably grown too long: "
                        "type 'stop' and start the agent again on the same project (it's kept), "
                        "or set GROQ_MODEL to a model with higher limits."
                    )
                if error.status_code == 429:
                    return self._error_reply(
                        f"Groq is rate-limiting this key (Groq said: {error.message}). "
                        "Wait a minute, then repeat the request."
                    )
                raise
        return self._error_reply(
            f"Sorry, I couldn't make a valid tool call after {self.MAX_ATTEMPTS} attempts "
            f"(Groq said: {last_error.message}). Please repeat or rephrase the request."
        )

    def _error_reply(self, message: str) -> ChatCompletion:
        """An assistant message the runner can show and keep in the history like any other."""
        return ChatCompletion.model_validate({
            "id": "groq-error", "object": "chat.completion", "created": 0, "model": self.model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": message}}],
        })


def make_llm_client(model: str = GROQ_MODEL) -> GroqChatCompletionsClient:
    """Return the toyaikit LLM client used by the chat runner."""
    return GroqChatCompletionsClient(model=model, client=make_openai_client())
