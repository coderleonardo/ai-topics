"""Offline tests: the tools, the scaffolding, and one full agent loop with a scripted fake LLM.

No API key or network needed: `uv run pytest`.
"""

import json

import pytest
from openai.types.chat import ChatCompletion

from coding_agent import project
from coding_agent.agent import build_runner
from coding_agent.tools import AgentTools


@pytest.fixture
def tools(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "views.py").write_text("def home(request):\n    return 'hi'\n")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "views.py").write_text("def home(): pass\n")
    return AgentTools(tmp_path)


def test_write_then_read_creates_folders(tools):
    tools.write_file("app/templates/todo.html", "<h1>Todos</h1>")
    assert tools.read_file("app/templates/todo.html") == "<h1>Todos</h1>"


def test_file_tree_skips_venv(tools):
    assert tools.see_file_tree() == ["app", "app/views.py"]


def test_search_finds_matches_and_skips_venv(tools):
    assert tools.search_in_files("def home") == [("app/views.py", 1, "def home(request):")]


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "app/../../outside.txt"])
def test_paths_outside_project_are_refused(tools, path):
    with pytest.raises(PermissionError):
        tools.read_file(path)
    with pytest.raises(PermissionError):
        tools.write_file(path, "x")


def test_bash_runs_in_project_and_blocks_runserver(tools):
    out, err, code = tools.execute_bash_command("ls", cwd="app")
    assert (out.strip(), code) == ("views.py", 0)

    out, err, code = tools.execute_bash_command("uv run python manage.py runserver")
    assert code == 1 and "not allowed" in err


def test_bash_times_out(tools, monkeypatch):
    monkeypatch.setattr(AgentTools, "COMMAND_TIMEOUT", 1)
    _, err, code = tools.execute_bash_command("sleep 5")
    assert code == 124 and "timed out" in err


def test_start_copies_template_without_venv(tmp_path, monkeypatch):
    template = tmp_path / "django_template"
    (template / ".venv").mkdir(parents=True)
    (template / "manage.py").write_text("")
    monkeypatch.setattr(project, "TEMPLATE_DIR", template)
    monkeypatch.setattr(project, "PROJECTS_DIR", tmp_path / "projects")

    created = project.start("todo")
    assert created == tmp_path / "projects" / "todo"
    assert (created / "manage.py").exists() and not (created / ".venv").exists()

    assert project.start("todo") is None  # already exists
    assert project.start("") is None
    assert project.start("../escape") is None


# --- one full agent loop -------------------------------------------------------------

def completion(content=None, tool_calls=None):
    """Build a Chat Completions response like the one Groq returns."""
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(tool_calls)
        ]
    return ChatCompletion.model_validate({
        "id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


class ScriptedLLM:
    """Stands in for the Groq client: replays responses and records what it was sent."""

    model = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def send_request(self, chat_messages, tools=None, output_format=None):
        self.requests.append({"messages": list(chat_messages), "tools": tools.get_tools()})
        return self.responses.pop(0)


class ScriptedChat:
    """Stands in for the terminal: types the user's messages, then 'stop'."""

    def __init__(self, inputs):
        self.inputs = list(inputs) + ["stop"]
        self.shown = []

    def input(self):
        return self.inputs.pop(0)

    def display(self, message):
        self.shown.append(message)

    def display_function_call(self, function_name, arguments, result):
        self.shown.append(("call", function_name))

    def display_response(self, markdown_text):
        self.shown.append(("assistant", markdown_text))

    def display_reasoning(self, markdown_text):
        pass


def test_agent_loop_executes_tool_calls_and_feeds_results_back(tmp_path):
    llm = ScriptedLLM([
        completion(tool_calls=[("write_file", {"filepath": "myapp/models.py", "content": "# Todo model\n"})]),
        completion(tool_calls=[("read_file", {"filepath": "myapp/models.py"})]),
        completion(content="Done: added the Todo model."),
    ])
    chat = ScriptedChat(["todo list"])

    runner = build_runner(tmp_path, chat, llm_client=llm)
    result = runner.run()

    # the tool actually ran inside the project folder
    assert (tmp_path / "myapp" / "models.py").read_text() == "# Todo model\n"
    # every public AgentTools method was offered to the model, with a schema
    assert {t["name"] for t in llm.requests[0]["tools"]} == {
        "read_file", "write_file", "see_file_tree", "execute_bash_command", "search_in_files",
    }
    # the read_file result went back to the model as a tool message on the next request
    last_message = llm.requests[2]["messages"][-1]
    assert last_message["role"] == "tool" and "Todo model" in last_message["content"]
    assert result.last_message == "Done: added the Todo model."
    assert ("assistant", "Done: added the Todo model.") in chat.shown


# --- Groq rejecting a malformed tool call ---------------------------------------------

import httpx2 as httpx  # the HTTP library openai uses
from openai import BadRequestError

from coding_agent.config import GroqChatCompletionsClient


def groq_rejection():
    body = {"message": "tool call validation failed: parameters for tool read_file did not match schema",
            "type": "invalid_request_error", "code": "tool_use_failed"}
    response = httpx.Response(400, json={"error": body}, request=httpx.Request("POST", "https://api.groq.com"))
    return BadRequestError(body["message"], response=response, body=body)


class FlakyCompletions:
    """Fake `client.chat.completions`: fails with the given errors, then succeeds."""

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return completion(content="ok")


def groq_client(errors):
    completions = FlakyCompletions(errors)
    fake_openai = type("FakeOpenAI", (), {"chat": type("Chat", (), {"completions": completions})()})()
    return GroqChatCompletionsClient(model="fake", client=fake_openai), completions


def test_rejected_tool_call_is_retried():
    client, completions = groq_client([groq_rejection()])
    assert client.send_request([{"role": "user", "content": "hi"}]).choices[0].message.content == "ok"
    assert completions.calls == 2


def test_repeated_rejections_become_a_message_not_a_crash():
    client, completions = groq_client([groq_rejection()] * 3)
    reply = client.send_request([{"role": "user", "content": "hi"}])
    assert completions.calls == 3
    assert "couldn't make a valid tool call" in reply.choices[0].message.content


def test_other_bad_requests_still_raise():
    other = BadRequestError("bad model", response=httpx.Response(400, request=httpx.Request("POST", "https://x")), body={"code": "model_not_found"})
    client, _ = groq_client([other])
    with pytest.raises(BadRequestError):
        client.send_request([{"role": "user", "content": "hi"}])


def test_request_too_large_becomes_a_message_not_a_crash():
    body = {"message": "Request too large for model on tokens per minute (TPM): Limit 8000, Requested 9000", "code": "rate_limit_exceeded"}
    response = httpx.Response(413, json={"error": body}, request=httpx.Request("POST", "https://api.groq.com"))
    from openai import APIStatusError
    client, completions = groq_client([APIStatusError(body["message"], response=response, body=body)])
    reply = client.send_request([{"role": "user", "content": "hi"}])
    assert completions.calls == 1  # waiting won't help, so no retry
    assert "per-minute token limit" in reply.choices[0].message.content


def test_compact_history_trims_old_file_contents_only():
    from coding_agent.config import compact_history

    big = "x" * 5000
    old_call = completion(tool_calls=[("write_file", {"filepath": "a.py", "content": big})]).choices[0].message
    messages = [
        {"role": "system", "content": big},
        {"role": "user", "content": "build it"},
        old_call,
        {"role": "tool", "tool_call_id": "call_0", "content": big},
    ] + [{"role": "user", "content": f"recent {i}"} for i in range(5)] + [{"role": "tool", "tool_call_id": "c", "content": big}]

    out = compact_history(messages, keep_last=6)

    assert out[0]["content"] == big                       # system prompt untouched
    args = json.loads(out[2]["tool_calls"][0]["function"]["arguments"])
    assert args["filepath"] == "a.py" and "omitted" in args["content"]   # old write trimmed
    assert len(out[3]["content"]) < 600 and "omitted" in out[3]["content"]  # old tool result trimmed
    assert out[-1]["content"] == big                      # recent message untouched
    assert isinstance(messages[2], type(old_call))        # the runner's own history is not modified
