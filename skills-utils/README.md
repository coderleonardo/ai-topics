# Skills Utils

Reusable [Agent Skills](https://agentskills.io) (Claude Code, VS Code/Copilot, Cursor, Codex, Gemini and other skills-compatible agents), packaged so anyone can download and install them.

A skill is just a folder with a `SKILL.md` (plus optional `references/`, `scripts/`, `assets/`). The agent reads the short `SKILL.md` description to decide when to activate it, and loads the rest on demand.

## Skills in this folder

| Folder | Skill | What it does |
|---|---|---|
| [`agentic-project-lifecycle/`](./agentic-project-lifecycle) | `agentic-project-lifecycle` | A phase-by-phase framework for planning, building or refactoring a generative-AI / agentic-AI project: discovery questions, "is an agent even the right tool?", evals and a baseline up front, durability, human-in-the-loop, security, deploy and handover. Produces a plan you approve before any code. Distilled from Ed Donner's course *AI FDE: The Forward Deployed Engineer & Agentic AI Architect*. |
| [`skills-installer-and-checker/`](./skills-installer-and-checker) | `skill-manager` | Bulk-installs a configurable bundle of skills from a GitHub repo and runs a local, offline security audit on the skills already installed. |

Each folder has its own `README.md` (installation, usage, contents) and `LICENSE`.

## Third-party skills I use (not checked in)

- **`research-paper-writing`**: [Master-cai/Research-Paper-Writing-Skills](https://github.com/Master-cai/Research-Paper-Writing-Skills). Improves ML/CV/NLP paper writing: section structure, paragraph flow, claim-evidence alignment and reviewer-style self-review. Adapted from Prof. Peng Sida's open study notes. Install it from that repo.

## Layout

The two folders have different shapes, so check where the `SKILL.md` lives before copying:

- **`agentic-project-lifecycle/`** is itself the skill folder (`SKILL.md` is at its root).
- **`skills-installer-and-checker/`** is a wrapper: the skill is the inner folder `skill-manager/`.

## Installing a skill

Copy the folder that contains `SKILL.md` into the skills directory your agent scans, keeping its name (it must match the `name` in `SKILL.md`):

```bash
# Claude Code, global
mkdir -p ~/.claude/skills
cp -r agentic-project-lifecycle ~/.claude/skills/
cp -r skills-installer-and-checker/skill-manager ~/.claude/skills/

# Claude Code, per project: .claude/skills/
# VS Code (Copilot) and the open Agent Skills convention: .agents/skills/
```

Then start a new session; the agent activates the skill when a prompt matches its description (or you can name it explicitly).

> Before installing skills from anywhere (including here), read them: skills can include scripts the agent may run. `skill-manager` can audit installed skills for you.
