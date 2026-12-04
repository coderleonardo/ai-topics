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

Claude Code loads every folder in `~/.claude/skills/` that contains a `SKILL.md`. The steps below download only this `skills-utils` folder (not the rest of the `ai-topics` repo) and link the skills into place, so a `git pull` keeps them up to date.

### 1. Download only `skills-utils`

```bash
git clone --filter=blob:none --sparse https://github.com/coderleonardo/ai-topics.git ~/claude-skills-src
cd ~/claude-skills-src
git sparse-checkout set skills-utils
```

### 2. Link the skills you want

Link the folder that **contains** `SKILL.md`, and keep its name (it must match the `name` in `SKILL.md`):

```bash
mkdir -p ~/.claude/skills
ln -s ~/claude-skills-src/skills-utils/agentic-project-lifecycle ~/.claude/skills/agentic-project-lifecycle
ln -s ~/claude-skills-src/skills-utils/skills-installer-and-checker/skill-manager ~/.claude/skills/skill-manager
```

### 3. Use it

Restart Claude Code. The skill activates when a prompt matches its description, for example *"help me plan an agentic RAG project"*. You can also name it explicitly. Check that it's loaded by asking Claude *"what skills do you have?"*.

### Updating

```bash
cd ~/claude-skills-src && git pull
```

Because the skills are symlinked, Claude Code picks up the changes on its next start.

### Windows, or if you prefer copies

Copy instead of linking. You'll need to copy again after each `git pull`:

```bash
cp -r ~/claude-skills-src/skills-utils/agentic-project-lifecycle ~/.claude/skills/
```

### Only for one project

To share a skill with everyone working in a repo, commit it under that repo's `.claude/skills/` folder (for example `.claude/skills/agentic-project-lifecycle/SKILL.md`). Anyone who opens Claude Code in that repo gets it automatically; no install needed.

### Other agents

VS Code (Copilot) and the open Agent Skills convention scan `.agents/skills/`. The same folders work there.

> Before installing skills from anywhere (including here), read them: skills can include scripts the agent may run. `skill-manager` can audit installed skills for you.
