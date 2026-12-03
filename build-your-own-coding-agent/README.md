# Build Your Own Coding Agent

A small Lovable/Bolt-style coding agent: give it one prompt like "todo list" and it builds a working Django app. It copies a Django template into a new folder, then an LLM edits that folder through five tools (read, write, list, search, run a shell command) until the app is done.

## Acknowledgment

This folder implements **[Alexey Grigorev](https://github.com/alexeygrigorev)'s** tutorial *Build Your Own Coding Agent*, from his course [AI Engineering Buildcamp: From RAG to Agents](https://maven.com/alexey-grigorev/from-rag-to-agents). The approach, the `AgentTools` class, the system prompt, the [Django template](https://github.com/alexeygrigorev/django_template) and the [toyaikit](https://pypi.org/project/toyaikit/) library are all his. His original code is in [alexeygrigorev/workshops/coding-agent](https://github.com/alexeygrigorev/workshops/tree/main/coding-agent). Thank you, Alexey, for sharing it openly.

## What's different from the tutorial

| | Tutorial | Here |
|---|---|---|
| LLM provider | OpenAI (`gpt-4o-mini`), Responses API | **Groq** through its OpenAI-compatible endpoint, Chat Completions API (where Groq's tool calling is most reliable). Default model `openai/gpt-oss-120b`, change it with `GROQ_MODEL`. |
| File paths | Joined to the project folder without checking | Resolved and refused if they leave the project folder (`../`, absolute paths) |
| Shell commands | Only `runserver` blocked | `runserver` blocked, 120 s timeout, no stdin, and no API keys or parent virtualenv in the environment |
| System prompt | Tutorial's final prompt | Same prompt, with the file tree and versions updated to the current template (it now has `static/`, a `Makefile`, and needs Python 3.13) |
| API errors | Not handled | Groq's errors (malformed tool calls, rate limits, requests over the tier limit) show up as a chat message instead of crashing; malformed tool calls are retried. Older file contents are trimmed from each request to fit the free tier. See [Groq free tier](#groq-free-tier). |
| Code layout | Notebook + `tools.py` | A small `coding_agent/` package used by both the notebooks and a terminal CLI, plus offline tests |

## Folder contents

| Path | Description |
|---|---|
| `Build-Your-Own-Coding-Agent.md` | **Start here.** The tutorial, in the same structure as Alexey Grigorev's original, following the steps used in this folder (Groq, the `coding_agent/` package, the fixes). |
| `notebooks/01-function-calling.ipynb` | Function calling from scratch on Groq: a joke tool, its JSON schema, running the call and sending the result back, then the same with toyaikit. |
| `notebooks/02-coding-agent.ipynb` | The coding agent step by step: scaffold, tools, prompt, run. |
| `coding_agent/config.py` | Groq connection (`GROQ_API_KEY`, `GROQ_MODEL` from `.env`), error handling and history trimming. |
| `coding_agent/tools.py` | `AgentTools`: the five tools, scoped to one project folder. |
| `coding_agent/prompts.py` | The system prompt. |
| `coding_agent/project.py` | `start()`: copies the template into `projects/<name>/`. |
| `coding_agent/agent.py` | `build_runner()`: tools + prompt + Groq client in a toyaikit runner. |
| `coding_agent/main.py` | Terminal chat. |
| `tests/test_agent.py` | Offline tests: tools, path checks, scaffolding, a full agent loop with a scripted fake LLM, Groq error handling and history trimming. |
| `Makefile` | `make install`, `make template`, `make agent NAME=...`, `make test`. |

Not committed (gitignored): `django_template/` (cloned by `make template`), `projects/` (the apps the agent builds) and `.env`.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and a [Groq API key](https://console.groq.com/keys). The generated Django apps use Python 3.13, which uv downloads if needed.

```bash
cd build-your-own-coding-agent
make install             # the agent's dependencies
make template            # clone the Django template into django_template/
cp .env.example .env     # then set GROQ_API_KEY
make test                # optional, offline
```

## Run

**Terminal:**

```bash
make agent NAME=todo
```

This copies the template to `projects/todo/` and opens a chat. Describe the app ("build a todo list web app"; a bare "todo list" can get you a TODO.md file instead), answer any follow-up question, and type `stop` when it's done. If `projects/todo/` already exists the agent works on it, so say "this is an existing project" in your prompt and it will read the code first.

**Notebooks:** open `notebooks/` with the project's `.venv` as the kernel and run them in order.

**See the app:**

```bash
cd projects/todo
make install && make migrate && make run   # http://localhost:8000
```

If it doesn't start, paste the error into a new chat with the agent and let it fix it.

## How it works

1. **Function calling.** The model never runs code. Each request sends the conversation plus a JSON schema per tool; the model answers either with text or with tool calls (a name and JSON arguments). We run the calls, append the results as `tool` messages, and send everything again, because the model keeps no state between requests. This repeats until the model answers in text. `notebooks/01-function-calling.ipynb` does this by hand before handing it to toyaikit.
2. **Tools from docstrings.** `Tools().add_tools(AgentTools(project_dir))` turns every public method into a tool, using its type hints for the parameters and its docstring for the description. The docstrings are the model's only documentation, so they're written for it.
3. **A template to start from.** Every app starts as a copy of a small working Django project, so the model edits known code instead of generating a project from nothing, and the system prompt can describe that code exactly.
4. **A precise prompt.** The prompt lists the stack, the file tree, what each file does and the rules (Tailwind, Font Awesome, logic in views not templates, migrate after model changes, never `runserver`).

## Groq free tier

Found while testing on Groq's free (`on_demand`) tier:

- **Requests are capped at about 8,000 tokens per minute** for the tool-capable models, counting everything sent and the expected answer. Each request resends the whole conversation, so before sending, the client keeps the last 6 messages whole and replaces older file contents (files read, and files written with `write_file`) with a short note. The files stay on disk, and the agent can read them again.
- **`qwen/qwen3.8-27b` is capped at about 1,000 output tokens per minute**, too few to write a whole file, so its files came out cut off. `openai/gpt-oss-120b` wrote a 162-line file in one call, which is why it's the default.
- **The model sometimes sends a malformed tool call** (a missing or misspelled argument). Groq rejects it with a 400 error; the client retries up to 3 times.

When a limit is hit, the agent says so in the chat and waits for you. If it says the request is too large, type `stop` and start the agent again on the same project: the files are kept and the conversation starts small. Building a whole app uses a good part of a free minute's budget per request, so expect some waiting, and keep an eye on your daily limit in the [Groq console](https://console.groq.com/).

The history trimming is covered by the offline tests but hasn't yet been checked on a complete live build.

## Safety

The agent runs shell commands that the model writes, as your user. The path checks stop the file tools from touching anything outside the project folder, but a shell command can still `cd` anywhere. Run it on a machine or in a container where that's acceptable, and read what it did before trusting the result.

## Ideas from the tutorial to try next

- A reasoning model, or a stronger coding model.
- Another provider: toyaikit also has an Anthropic client and runner.
- Another agent library: PydanticAI, the OpenAI Agents SDK, LangChain/LangGraph.
