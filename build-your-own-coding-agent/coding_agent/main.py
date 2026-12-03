"""Terminal version of the coding agent.

    uv run python -m coding_agent.main [project-name]

Copies the Django template into projects/<project-name> (or reuses that folder if it
already exists), then starts a chat. Describe the app in one prompt (e.g. "todo list"),
answer any follow-up questions, and type "stop" to exit.
"""

import sys

from toyaikit.chat.interface import StdOutputInterface

from .agent import build_runner
from .config import GROQ_MODEL
from .project import PROJECTS_DIR, start


def main() -> None:
    project_name = sys.argv[1] if len(sys.argv) > 1 else input("Enter the new Django project name: ")
    project_name = project_name.strip()

    project_dir = PROJECTS_DIR / project_name
    if project_name and project_dir.is_dir():
        print(f"Using the existing project in '{project_dir}'. Mention that it's an existing project in your prompt.")
    else:
        project_dir = start(project_name)
        if project_dir is None:
            sys.exit(1)

    print(f"Model: {GROQ_MODEL} (Groq). Type 'stop' to exit.\n")
    runner = build_runner(project_dir, StdOutputInterface())
    runner.run()

    print(f"\nTo see the app: cd {project_dir} && make install && make migrate && make run")


if __name__ == "__main__":
    main()
