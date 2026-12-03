"""Groq connection, shared by the CLI and the notebooks.

Groq serves an OpenAI-compatible API, so the regular `openai` client works once it is
pointed at Groq's base URL. We use the Chat Completions endpoint, where Groq's tool
calling is the most reliable. Settings come from the `.env` file (see `.env.example`).
"""

import os
import warnings
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from toyaikit.llm import OpenAIChatCompletionsClient

# Folder of this project (the one holding pyproject.toml).
ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env", override=True)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

# toyaikit has no prices for Groq models, so its cost report would only warn every turn.
warnings.filterwarnings("ignore", message="No pricing data for model")


def make_openai_client() -> OpenAI:
    """Return an `openai.OpenAI` client that talks to Groq."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("No Groq API key found. Add GROQ_API_KEY to the .env file.")
    return OpenAI(base_url=GROQ_BASE_URL, api_key=api_key, timeout=120, max_retries=5)


def make_llm_client(model: str = GROQ_MODEL) -> OpenAIChatCompletionsClient:
    """Return the toyaikit LLM client used by the chat runner."""
    return OpenAIChatCompletionsClient(model=model, client=make_openai_client())
