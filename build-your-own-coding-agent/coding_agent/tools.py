"""The tools the coding agent can call, all scoped to one project folder.

This is the `AgentTools` class from the tutorial, with two fixes:

- Every path is resolved and checked to stay inside the project folder. The original
  joined paths without checking, so `../../.ssh/id_rsa` or an absolute path would escape.
- Shell commands get a timeout, so a command that never returns (a dev server, a watcher,
  an interactive prompt) can't hang the agent. The tutorial only blocked `runserver`.
  They also run without the agent's API keys and virtualenv in their environment.

The shell tool is still powerful: the model can run any command your user can. Only use it
on a machine (or container) where that is acceptable.

The docstrings and type hints matter: toyaikit turns them into the JSON schema the model
sees, so they are the model's only documentation for each tool.
"""

import os
import subprocess
from pathlib import Path


class AgentTools:
    # Directories to skip when building the file tree or searching
    SKIP_DIRS = {'.venv', '__pycache__', '.git', '.pytest_cache', '.mypy_cache', '.coverage', 'node_modules', '.DS_Store'}
    COMMAND_TIMEOUT = 120  # seconds
    HIDDEN_ENV_VARS = {'VIRTUAL_ENV', 'GROQ_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY'}

    def __init__(self, project_dir: Path):
        """
        Initialize AgentTools with the given project directory.

        Parameters:
            project_dir (Path): The root directory of the project.
        """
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
        """
        Write the given content to a file at the given relative filepath, creating directories as needed.

        Parameters:
            filepath (str): Path to the file, relative to the project directory.
            content (str): Content to write to the file.
        Returns:
            None
        """
        abs_path = self._resolve(filepath)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        with open(abs_path, 'w', encoding='utf-8') as f:
            f.write(content)

    def see_file_tree(self, root_dir: str = ".") -> list[str]:
        """
        Return a list of all files and directories under the given root directory,
        relative to the project directory.

        Parameters:
            root_dir (str): Root directory to list from, relative to the project directory.
                           Defaults to ".".
        Returns:
            list[str]: List of relative paths for all files and directories.
        """
        abs_root = self._resolve(root_dir)
        tree = []

        for dirpath, dirnames, filenames in os.walk(abs_root):
            # Remove skipped directories from dirnames so os.walk doesn't enter them
            dirnames[:] = [d for d in dirnames if d not in self.SKIP_DIRS]

            for name in dirnames + filenames:
                full_path = os.path.join(dirpath, name)
                tree.append(os.path.relpath(full_path, self.project_dir))

        return sorted(tree)

    def execute_bash_command(self, command: str, cwd: str = None) -> tuple[str, str, int]:
        """
        Execute a bash command in the shell and return its output, error, and exit code.
        Blocks running the Django development server (runserver), and stops any command after 120 seconds.

        Parameters:
            command (str): The bash command to execute.
            cwd (str, optional): Working directory to run the command in, relative to the project directory. Defaults to None.
        Returns:
            tuple: (stdout (str), stderr (str), returncode (int))
        """
        # Block running the Django development server: it never exits
        if 'runserver' in command:
            return (
                '',
                'Error: Running the Django development server (runserver) is not allowed through this tool.',
                1
            )
        abs_cwd = self._resolve(cwd) if cwd else self.project_dir
        # Don't leak the agent's own virtualenv (the project's `uv run` should use the project's .venv)
        # or its API keys (the commands the model writes have no reason to see them)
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
        """
        Search for a pattern in all files under the given root directory and return a list of matches as (relative path, line number, line content).

        Parameters:
            pattern (str): Pattern to search for in files.
            root_dir (str): Root directory to search from, relative to the project directory. Defaults to ".".
        Returns:
            list[tuple]: List of (relative path, line number, line content) for each match.
        """
        abs_root = self._resolve(root_dir)
        matches = []
        for dirpath, dirnames, filenames in os.walk(abs_root):
            dirnames[:] = [d for d in dirnames if d not in self.SKIP_DIRS]
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        for i, line in enumerate(f, 1):
                            if pattern in line:
                                rel_path = os.path.relpath(filepath, self.project_dir)
                                matches.append((rel_path, i, line.strip()))
                except (UnicodeDecodeError, OSError):
                    continue  # binary or unreadable file
        return matches
