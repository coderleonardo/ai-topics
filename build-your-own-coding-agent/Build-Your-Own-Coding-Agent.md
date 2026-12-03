# Build Your Own Coding Agent

*Based on the tutorial by [Alexey Grigorev](https://github.com/alexeygrigorev), part of his course [AI Engineering Buildcamp: From RAG to Agents](https://maven.com/alexey-grigorev/from-rag-to-agents). His original code is in [alexeygrigorev/workshops/coding-agent](https://github.com/alexeygrigorev/workshops/tree/main/coding-agent). This version keeps his structure and ideas, and follows the steps used in this folder: Groq instead of OpenAI, a small `coding_agent/` package, and a few fixes found while testing.*

In this tutorial we build our own coding agent, something similar to Lovable.dev or Bolt.new, that creates a simple Django application from a single prompt.

What we need:

- A Groq API key ([console.groq.com/keys](https://console.groq.com/keys)). The free tier is enough to try it, with limits described below.
- [uv](https://docs.astral.sh/uv/) (it installs Python, including the 3.13 the Django apps need)
- Jupyter, for the notebooks (installed by `make install`)
- Make

Setup, from the `build-your-own-coding-agent/` folder:

```bash
make install             # the agent's dependencies
make template            # clone Alexey's Django template into django_template/
cp .env.example .env     # then set GROQ_API_KEY
make test                # optional: offline tests, no API key needed
```

## Function Calling

The difference between a "usual" chatbot and a conversational agent is that the agent can use **tools**.

A text-only chatbot answers from what it learned in training and from the prompt. It can't act in the outside world. An agent can call tools you give it (APIs, local functions) to do things and bring the results back into the conversation. That ability to act is the key difference.

Typical tools:

- **Search**: call a search API to look up facts and return sources.
- **Calendar**: create or edit events through a calendar API.
- **File I/O**: read and write files. We use this here.
- **Code execution**: run commands and capture their output. We use this too.
- Anything else you implement: sending email, querying a database, and so on.

The LLM never runs code itself. It *proposes* calls; our system runs them. This is called **function calling**.

### Example conversation

An example conversation between the user and the assistant (the LLM). In the first column, → is a request we send to the LLM provider and ← is the response we get back. **Bold** is what the end user sees; system prompts, tool calls and raw tool output are not shown to the user.

| | Role | Content | Explanation |
|---|---|---|---|
| → | System prompt | You're a helpful assistant and you can perform these functions: `search(query)` searches the web; `joke(name)` tells a joke about the given name | We tell the LLM what to do and which tools it can use |
| → | User | **tell me a joke** | The user asks for a joke |
| ← | Assistant | **what's your name?** | To call `joke` the LLM needs `name`, which it doesn't have, so it asks |
| → | User | **Alexey** | The user replies |
| ← | Tool call `call_1` | run `joke("Alexey")` | Now the LLM has what it needs and asks us (the system) to run `joke` |
| → | Tool result `call_1` | "Why did Alexey bring a ladder to the bar? Because he thought the drinks were on the house." | We run the function and send the result back |
| ← | Assistant | **Here's a joke for you: Why did Alexey bring a ladder to the bar? …** | The LLM presents the result to the user |
| → | User | **lol** | The user is happy |

The user only sees the bold lines. The LLM sees everything: the tool descriptions, its own tool call, and the tool's output.

All the code in this section is in [`notebooks/01-function-calling.ipynb`](notebooks/01-function-calling.ipynb).

### Connecting to Groq

Groq serves an OpenAI-compatible API, so the regular `openai` client works once it points at Groq's base URL. We use the **Chat Completions** API, where Groq's tool calling is the most reliable (the original tutorial used OpenAI's Responses API; the ideas are the same, only the message shapes differ). The connection lives in [`coding_agent/config.py`](coding_agent/config.py):

```python
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

client = OpenAI(base_url=GROQ_BASE_URL, api_key=os.getenv("GROQ_API_KEY"), timeout=120, max_retries=5)
```

The key and an optional `GROQ_MODEL` come from `.env`.

### No function calling

Without tools we only exchange chat messages, and the model writes the joke itself:

```python
system_prompt = "You can make funny and original jokes."
user_prompt = "Tell me a joke about Alexey."

chat_messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
]

response = client.chat.completions.create(model=GROQ_MODEL, messages=chat_messages)
print(response.choices[0].message.content)
```

### Adding function calling

If we want a special function to make the jokes, the chatbot becomes an agent: it uses a tool for the task instead of doing it directly.

The joke function:

```python
import random

def make_joke(name):
    jokes = [
        f"Why did {name} bring a pencil to the party? Because he wanted to draw some attention!",
        f"Did you hear about {name}'s bakery? Business is on a roll!",
        f"When {name} does push-ups, the Earth moves down.",
        f"{name} told a chemistry joke... but there was no reaction.",
    ]
    return random.choice(jokes)
```

The LLM needs to know what the function does and how to call it, so we describe it with a JSON schema: its name, what it does, and its parameters. The schema is language-agnostic, and the API adds it to the model's context. In Chat Completions the schema is wrapped in a `"function"` key (the Responses API puts `name`, `description` and `parameters` at the top level):

```python
make_joke_description = {
    "type": "function",
    "function": {
        "name": "make_joke",
        "description": "Generates a random personalized joke using the provided name.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name to insert into the joke, personalizing the output.",
                }
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
}
```

We pass it in the list of tools:

```python
system_prompt = "You can make funny and original jokes. Find out the user's name to make the joke personalized."

chat_messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "Tell me a joke about Alexey."},
]

response = client.chat.completions.create(
    model=GROQ_MODEL,
    messages=chat_messages,
    tools=[make_joke_description],
)

message = response.choices[0].message
message.tool_calls
# [ChatCompletionMessageToolCall(id='call_…', function=Function(name='make_joke', arguments='{"name":"Alexey"}'), type='function')]
```

The model asks us to run `make_joke` with `name="Alexey"`. We run it, then send the conversation back with both the model's tool call **and** our result. LLMs are stateless: they don't remember earlier requests, so every follow-up request carries the whole conversation.

```python
import json

functions = {"make_joke": make_joke}

chat_messages.append(message)  # the assistant message with the tool call

for call in message.tool_calls:
    arguments = json.loads(call.function.arguments)
    result = functions[call.function.name](**arguments)
    chat_messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

response = client.chat.completions.create(
    model=GROQ_MODEL,
    messages=chat_messages,
    tools=[make_joke_description],
)
print(response.choices[0].message.content)
```

When a model can call tools it stops being just a chatbot: it delegates actions to functions (search, code execution, file I/O) and works their results into its answers.

## Toy AI Kit

Agents need a lot of boilerplate: describing tools, keeping the conversation history, running tool calls. Alexey put all of it into his [toyaikit](https://pypi.org/project/toyaikit/) library. It's meant for learning, not production (for production, look at the OpenAI Agents SDK, PydanticAI or similar), and it follows the raw API closely. `make install` already installed it.

```python
from toyaikit.chat import IPythonChatInterface
from toyaikit.chat.runners import OpenAIChatCompletionsRunner
from toyaikit.tools import Tools

from coding_agent.config import make_llm_client
```

With toyaikit we don't write schemas by hand: `Tools` builds them from the function's **docstring and type hints**, so both are required.

```python
def make_joke(name: str) -> str:
    """
    Generates a personalized joke using the provided name.

    Parameters:
        name (str): The name to insert into the joke.

    Returns:
        str: A joke with the name included.
    """
    jokes = [...]
    return random.choice(jokes)


tools_obj = Tools()
tools_obj.add_tool(make_joke)
tools_obj.get_tools()  # the generated schema
```

The runner does the send / run tools / resend loop until the model answers in text:

```python
runner = OpenAIChatCompletionsRunner(
    tools=tools_obj,
    developer_prompt="You can make funny and original jokes. Find out the user's name to make the joke personalized.",
    chat_interface=IPythonChatInterface(),
    llm_client=make_llm_client(),
)

runner.run()
```

Type `stop` to end the chat.

`make_llm_client()` returns toyaikit's Chat Completions client pointed at Groq, with error handling added (see [Groq errors and free-tier limits](#groq-errors-and-free-tier-limits)).

That's an agent: a conversational system that can call functions. A coding agent is the same thing, with tools that edit files and run commands. But first we need a project for it to start from.

## Django template project

Our coding agent makes simple Django applications. Every app starts from the same template: the smallest working Django project, which the agent then changes. For each new conversation we copy the template into a new folder and let the agent work there.

Alexey made the template. `make template` clones it into `django_template/` (gitignored, since it's his repository):

```bash
make template
# git clone --depth 1 https://github.com/alexeygrigorev/django_template.git django_template
```

To try the template on its own:

```bash
cd django_template
make install    # uv sync --dev
make migrate
make run        # http://localhost:8000
```

Copying the template is done by `start()` in [`coding_agent/project.py`](coding_agent/project.py). New projects go into `projects/<name>/` (also gitignored), and the template's `.venv`, caches and database are not copied:

```python
TEMPLATE_DIR = ROOT / "django_template"
PROJECTS_DIR = ROOT / "projects"

_IGNORE = shutil.ignore_patterns(".venv", "__pycache__", ".git", "db.sqlite3")


def start(project_name: str) -> Path | None:
    project_name = project_name.strip()
    if not project_name:
        print("Project name cannot be empty.")
        return None
    if Path(project_name).name != project_name or project_name in {".", ".."}:
        print("Project name must be a plain folder name, without slashes.")
        return None
    if not TEMPLATE_DIR.exists():
        print(f"Template not found at {TEMPLATE_DIR}. Run `make template` first.")
        return None

    project_dir = PROJECTS_DIR / project_name
    if project_dir.exists():
        print(f"Directory '{project_dir}' already exists. ...")
        return None

    shutil.copytree(TEMPLATE_DIR, project_dir, ignore=_IGNORE)
    return project_dir
```

```python
from coding_agent.project import start

project_name = input("Enter the new Django project name: ").strip()
project_dir = start(project_name)
```

Now we can define the agent's tools.

## Tools for editing the project

The project is copied; now we need functions to create and change its files.

This is how Alexey wrote them:

1. He asked ChatGPT which functions a coding assistant needs. It suggested `read_file(filename)`, `write_file(filename, content)`, `see_file_tree(folder)`, `execute_bash_command(command, cwd)` and `search_in_files(pattern, folder)`.
2. He asked it to group them in a class, `AgentTools`, working only on files inside the project folder, and to add docstrings so the tool descriptions come for free.
3. After using it for a while he made two changes: the file list skips `.venv`, `__pycache__` and similar folders (otherwise it was huge), and `runserver` is blocked, because the dev server never exits and the agent would hang.

Our version is in [`coding_agent/tools.py`](coding_agent/tools.py). It keeps his five methods and docstrings, and adds what we found missing:

- **Paths really stay inside the project.** The original joined paths without checking, so `../../.ssh/id_rsa` or an absolute path would escape. Every path now goes through `_resolve`, which refuses anything outside the project folder.
- **Commands time out after 120 seconds** and get no stdin, so nothing can hang the agent, not only `runserver`.
- **Commands don't see the agent's API keys or its virtualenv.** Leaking `VIRTUAL_ENV` made the project's `uv run` print warnings about the wrong environment.
- The file tree is sorted, and search skips the same folders as the tree.

```python
class AgentTools:
    SKIP_DIRS = {'.venv', '__pycache__', '.git', '.pytest_cache', '.mypy_cache', '.coverage', 'node_modules', '.DS_Store'}
    COMMAND_TIMEOUT = 120  # seconds
    HIDDEN_ENV_VARS = {'VIRTUAL_ENV', 'GROQ_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY'}

    def __init__(self, project_dir: Path):
        self.project_dir = Path(project_dir).resolve()

    def _resolve(self, relative_path: str) -> Path:
        """Turn a project-relative path into an absolute one, refusing paths outside the project."""
        path = (self.project_dir / relative_path).resolve()
        if not path.is_relative_to(self.project_dir):
            raise PermissionError(f"Path '{relative_path}' is outside the project directory.")
        return path

    def read_file(self, filepath: str) -> str:
        """
        Read and return the contents of a file at the given relative filepath.

        Parameters:
            filepath (str): Path to the file, relative to the project directory.
        Returns:
            str: Contents of the file.
        """
        with open(self._resolve(filepath), 'r', encoding='utf-8') as f:
            return f.read()

    def write_file(self, filepath: str, content: str) -> None:
        """Write the given content to a file at the given relative filepath, creating directories as needed. ..."""
        abs_path = self._resolve(filepath)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        with open(abs_path, 'w', encoding='utf-8') as f:
            f.write(content)

    def see_file_tree(self, root_dir: str = ".") -> list[str]:
        """Return a list of all files and directories under the given root directory, ..."""
        abs_root = self._resolve(root_dir)
        tree = []
        for dirpath, dirnames, filenames in os.walk(abs_root):
            dirnames[:] = [d for d in dirnames if d not in self.SKIP_DIRS]
            for name in dirnames + filenames:
                tree.append(os.path.relpath(os.path.join(dirpath, name), self.project_dir))
        return sorted(tree)

    def execute_bash_command(self, command: str, cwd: str = None) -> tuple[str, str, int]:
        """Execute a bash command in the shell and return its output, error, and exit code. ..."""
        if 'runserver' in command:
            return '', 'Error: Running the Django development server (runserver) is not allowed through this tool.', 1
        abs_cwd = self._resolve(cwd) if cwd else self.project_dir
        env = {k: v for k, v in os.environ.items() if k not in self.HIDDEN_ENV_VARS}
        try:
            result = subprocess.run(
                command, shell=True, capture_output=True, text=True,
                cwd=abs_cwd, env=env, timeout=self.COMMAND_TIMEOUT, stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return '', f'Error: command timed out after {self.COMMAND_TIMEOUT} seconds.', 124
        return result.stdout, result.stderr, result.returncode

    def search_in_files(self, pattern: str, root_dir: str = ".") -> list[tuple[str, int, str]]:
        """Search for a pattern in all files under the given root directory ..."""
        ...
```

The shell tool is still powerful: the model can run any command your user can, and a command can `cd` anywhere. Only run the agent on a machine or in a container where that's acceptable.

We register all public methods at once. `add_tools` turns each into a tool, with its docstring as the description:

```python
from toyaikit.tools import Tools
from coding_agent.tools import AgentTools

agent_tools = AgentTools(project_dir)
tools_obj = Tools()
tools_obj.add_tools(agent_tools)

[tool["name"] for tool in tools_obj.get_tools()]
# ['execute_bash_command', 'read_file', 'search_in_files', 'see_file_tree', 'write_file']
```

The tools are ready; now the agent itself.

## The Coding Agent

The last piece is the system prompt, where we tell the LLM exactly what we expect.

Alexey started simple:

```python
DEVELOPER_PROMPT = """
You are a coding agent. Your task is to modify the provided Django project template
according to user instructions. You don't tell the user what to do; you do it yourself using the
available tools. First, think about the sequence of steps you will do, and then
execute the sequence.
Always ensure changes are consistent with Django best practices and the project's structure.
"""
```

After a few iterations it grew into a detailed prompt: the stack, the file tree, what each file does, and extra rules. Ours is in [`coding_agent/prompts.py`](coding_agent/prompts.py). It is his final prompt, updated to match the current template (it now has a `Makefile` and `static/`, needs Python 3.13+, and loads Tailwind and Font Awesome 5 from a CDN). Its last section:

```text
## Additional instructions

- Don't execute "runserver" (it never exits), but you can execute other commands to check if the project
  is working, e.g. `uv run python manage.py makemigrations`, `uv run python manage.py migrate`,
  `uv run python manage.py check` and `uv run python manage.py test`.
- After changing models, create and apply the migrations.
- Make sure you use Tailwind styles for making the result look beautiful
- Use pictograms and emojis when possible. Font-awesome is available
- Avoid putting complex logic to templates - do it on the server side when possible
- When you finish, summarize what you changed and tell the user to start the app with `make run`.
```

Be precise in a system prompt. Being verbose is fine, and it helps the agent behave the way you want.

Putting it together. [`coding_agent/agent.py`](coding_agent/agent.py) wires the tools, the prompt and the Groq client into a runner:

```python
def build_runner(project_dir, chat_interface, model=GROQ_MODEL, llm_client=None):
    tools_obj = Tools()
    tools_obj.add_tools(AgentTools(project_dir))

    return OpenAIChatCompletionsRunner(
        tools=tools_obj,
        developer_prompt=DEVELOPER_PROMPT,
        chat_interface=chat_interface,
        llm_client=llm_client or make_llm_client(model),
    )
```

Run it from the terminal:

```bash
make agent NAME=todo
```

This copies the template to `projects/todo/` and opens a chat (if the folder already exists, the agent works on it). Or run it in Jupyter, step by step, with [`notebooks/02-coding-agent.ipynb`](notebooks/02-coding-agent.ipynb):

```python
from toyaikit.chat import IPythonChatInterface
from coding_agent.agent import build_runner

runner = build_runner(project_dir, IPythonChatInterface())
runner.run()
```

Give it one prompt that clearly asks for an app, for example **"build a todo list web app"**. (With a bare "todo list", `gpt-oss-120b` once wrote a `TODO.md` file instead.) It plans, then calls tools: it reads the template, writes the model, views, URLs and templates, and runs migrations and checks. It may ask a follow-up question; answer it. When it's done it summarizes what it changed.

Then start the app:

```bash
cd projects/todo
make install && make migrate && make run
```

and open http://localhost:8000.

If it doesn't run, paste the error into the chat and let the agent fix it. You can also ask it to change the behaviour or the look. Type `stop` when you're done. To keep editing later, start the agent again with the same name and say in your prompt that it's an existing project, so it reads the code before changing anything.

### Groq errors and free-tier limits

Testing on Groq's free (`on_demand`) tier showed three problems the original tutorial didn't have on OpenAI. Each one used to end the chat with a traceback. `make_llm_client()` returns a `GroqChatCompletionsClient` (in [`coding_agent/config.py`](coding_agent/config.py)) that handles them:

1. **Malformed tool calls.** Groq checks every tool call against its schema on the server. When the model sends a bad one (for example `read_file` without `filepath`), Groq returns a 400 `tool_use_failed` error instead of the call. Groq's advice is to retry, and the model usually gets it right on the next sample, so the client retries up to 3 times.
2. **Output cut off.** On the free tier, `qwen/qwen3.8-27b` is capped at about 1,000 output tokens per minute, which is less than one complete Django views file: files came out cut off mid-string. `openai/gpt-oss-120b` wrote a 162-line file in one call, so it's the default.
3. **Requests too large.** Requests are capped at about 8,000 tokens per minute, and every request resends the whole conversation, including every file read and written. A todo app reached 8,963. So before each request the client keeps the last 6 messages whole and replaces older file contents with a short note. The files are on disk, and the agent can read them again:

```python
def compact_history(messages, keep_last=6, max_chars=400):
    """Return a smaller copy of the conversation to send to the model."""
    # older tool results  -> first 400 characters + "[N characters omitted ...]"
    # older write_file content arguments -> "[N characters omitted; they are in the file on disk]"
    # system and user messages, and the last `keep_last` messages -> unchanged
```

When a limit is still hit, the client returns a short assistant message explaining what happened, and the chat stays open. If it says the request is too large, type `stop` and start the agent again on the same project: the files are kept and the conversation starts small. A full build uses a good part of the free per-minute budget on each request, so expect some waiting, and watch your daily limit in the [Groq console](https://console.groq.com/).

The history trimming is covered by the offline tests (`make test`) but hasn't yet been checked on a complete live build.

## Further steps

Ways to improve the project:

- Try a reasoning model, or a stronger coding model (`GROQ_MODEL` in `.env`).
- Try another provider: toyaikit also has an Anthropic client and runner, and Claude models are good at coding tasks.
- Try another agent library: PydanticAI, the OpenAI Agents SDK, LangChain/LangGraph.
- Smarter context management: summarize old turns instead of trimming them.

## Summary

We looked at agentic conversational systems and built one. What separates an agent from a "usual" chatbot is that it can use tools, that is, call functions.

We showed this with a coding agent: it copies a Django template, then an LLM changes the project through file, search and shell tools until it matches the user's prompt. Running it on Groq's free tier added error handling and context trimming that the original OpenAI version didn't need.

Alexey Grigorev's original code: [github.com/alexeygrigorev/workshops/tree/main/coding-agent](https://github.com/alexeygrigorev/workshops/tree/main/coding-agent). The code for this version is in this folder.

*If you liked this, his course is [AI Engineering Buildcamp: From RAG to Agents](https://maven.com/alexey-grigorev/from-rag-to-agents).*
