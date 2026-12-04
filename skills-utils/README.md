# Skills Utils

Reusable [Agent Skills](https://agentskills.io) (Claude Code, VS Code/Copilot, Cursor, Codex, Gemini and other skills-compatible agents), packaged so anyone can download and install them.

A skill is just a folder with a `SKILL.md` (plus optional `references/`, `scripts/`, `assets/`). The agent reads the short `SKILL.md` description to decide when to activate it, and loads the rest on demand.

## Skills in this folder

| Folder | Skill | What it does |
|---|---|---|
| [`agentic-project-lifecycle/`](./agentic-project-lifecycle) | `agentic-project-lifecycle` | A phase-by-phase framework for planning, building or refactoring a generative-AI / agentic-AI project: discovery questions, "is an agent even the right tool?", evals and a baseline up front, durability, human-in-the-loop, security, deploy and handover. Produces a plan you approve before any code. Distilled from Ed Donner's course *AI FDE: The Forward Deployed Engineer & Agentic AI Architect*. |
| [`skills-installer-and-checker/`](./skills-installer-and-checker) | `skill-manager` | Bulk-installs a configurable bundle of skills from a GitHub repo and runs a local, offline security audit on the skills already installed. |

Each skill has its own `LICENSE` and a longer description (usage, contents, testing). Skill folders don't contain a `README.md`, following Anthropic's skill guide, so that page lives outside the folder: [`docs/agentic-project-lifecycle.md`](./docs/agentic-project-lifecycle.md), and [`skills-installer-and-checker/README.md`](./skills-installer-and-checker/README.md) for `skill-manager`.

Writing your own skill? See [HOW_TO_WRITE_A_SKILL.md](./HOW_TO_WRITE_A_SKILL.md), a summary of Anthropic's guide with a checklist.

## Layout

The two folders have different shapes, so check where the `SKILL.md` lives before copying:

- **`agentic-project-lifecycle/`** is itself the skill folder (`SKILL.md` is at its root).
- **`skills-installer-and-checker/`** is a wrapper: the skill is the inner folder `skill-manager/`.

## Installing a skill (Claude Code)

Claude Code loads every folder in its personal skills directory that contains a `SKILL.md`:

| System | Skills directory |
|---|---|
| Linux, macOS | `~/.claude/skills/` |
| Windows | `%USERPROFILE%\.claude\skills\` (for example `C:\Users\you\.claude\skills\`) |

The steps below download only this `skills-utils` folder (not the rest of the `ai-topics` repo) and **link** a skill into that directory, so a `git pull` keeps it up to date. They use `agentic-project-lifecycle` as the example; for another skill, change the path to the folder that **contains** its `SKILL.md`, and keep the folder name (it must match the `name` in `SKILL.md`).

**You need:** Claude Code, and Git 2.25 or newer (`git --version`).
- Linux: install Git from your package manager, e.g. `sudo apt install git`.
- macOS: run `xcode-select --install`, or `brew install git`.
- Windows: install [Git for Windows](https://git-scm.com/download/win).

### Linux and macOS

Run in a terminal:

```bash
# 1. Download only skills-utils
git clone --filter=blob:none --sparse https://github.com/coderleonardo/ai-topics.git ~/claude-skills-src
cd ~/claude-skills-src
git sparse-checkout set skills-utils

# 2. Link the skill into Claude Code's skills directory
mkdir -p ~/.claude/skills
ln -s ~/claude-skills-src/skills-utils/agentic-project-lifecycle ~/.claude/skills/agentic-project-lifecycle

# 3. Check: this should print the start of SKILL.md
head -3 ~/.claude/skills/agentic-project-lifecycle/SKILL.md
```

**Update:** `cd ~/claude-skills-src && git pull`

**Uninstall:** `rm ~/.claude/skills/agentic-project-lifecycle` (no trailing `/`; this removes only the link, not the downloaded files)

### Windows

Run in **PowerShell** (not as administrator):

```powershell
# 1. Download only skills-utils
git clone --filter=blob:none --sparse https://github.com/coderleonardo/ai-topics.git "$HOME\claude-skills-src"
cd "$HOME\claude-skills-src"
git sparse-checkout set skills-utils

# 2. Link the skill into Claude Code's skills directory (a junction needs no admin rights)
New-Item -ItemType Directory -Force "$HOME\.claude\skills" | Out-Null
New-Item -ItemType Junction -Path "$HOME\.claude\skills\agentic-project-lifecycle" -Target "$HOME\claude-skills-src\skills-utils\agentic-project-lifecycle"

# 3. Check: this should print the start of SKILL.md
Get-Content "$HOME\.claude\skills\agentic-project-lifecycle\SKILL.md" -TotalCount 3
```

**Update:** `cd "$HOME\claude-skills-src"; git pull`

**Uninstall:** `cmd /c rmdir "%USERPROFILE%\.claude\skills\agentic-project-lifecycle"` (removes only the junction, not the downloaded files)

If you'd rather not use a junction, copy the folder instead. You'll need to copy it again after each `git pull`:

```powershell
Copy-Item -Recurse "$HOME\claude-skills-src\skills-utils\agentic-project-lifecycle" "$HOME\.claude\skills\"
```

> The Windows commands haven't been tested on a Windows machine yet. If one fails, please open an issue with the error message.

### Use it

Restart Claude Code. The skill activates when a prompt matches its description, for example *"help me plan an agentic RAG project"* or *"is an agent the right tool for this?"*. You can also name it explicitly. To check it's loaded, ask Claude *"what skills do you have?"*.

### Only for one project

To share a skill with everyone working in a repo, commit it under that repo's `.claude/skills/` folder (for example `.claude/skills/agentic-project-lifecycle/SKILL.md`). Anyone who opens Claude Code in that repo gets it automatically; no install needed.

### Other agents

VS Code (Copilot) and the open Agent Skills convention scan `.agents/skills/`. The same folders work there.

> Before installing skills from anywhere (including here), read them: skills can include scripts the agent may run. `skill-manager` can audit installed skills for you.
