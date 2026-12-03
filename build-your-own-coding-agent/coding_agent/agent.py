"""Wire the tools, the prompt and the Groq client into a toyaikit chat runner."""

from pathlib import Path

from toyaikit.chat.runners import OpenAIChatCompletionsRunner
from toyaikit.tools import Tools

from .config import GROQ_MODEL, make_llm_client
from .prompts import DEVELOPER_PROMPT
from .tools import AgentTools


def build_runner(project_dir: Path, chat_interface, model: str = GROQ_MODEL, llm_client=None) -> OpenAIChatCompletionsRunner:
    """Return a runner whose agent can only touch files inside `project_dir`."""
    tools_obj = Tools()
    tools_obj.add_tools(AgentTools(project_dir))  # one tool per public method, schema from the docstrings

    return OpenAIChatCompletionsRunner(
        tools=tools_obj,
        developer_prompt=DEVELOPER_PROMPT,
        chat_interface=chat_interface,
        llm_client=llm_client or make_llm_client(model),
    )
