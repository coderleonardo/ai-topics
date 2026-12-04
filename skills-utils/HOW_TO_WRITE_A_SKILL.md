# How to write a skill

A practical summary of Anthropic's [*The Complete Guide to Building Skills for Claude*](https://resources.anthropic.com/hubfs/The-Complete-Guide-to-Building-Skill-for-Claude.pdf) (January 2026), written as a working reference for the skills in this folder. When in doubt, the original guide wins.

## 1. What a skill is

A skill is a folder that teaches Claude how to do one kind of task or workflow. You write it once, and Claude applies it whenever a request matches, instead of you re-explaining the process each time. The same folder works in Claude.ai, Claude Code and the API, as long as the environment has whatever the skill depends on (a CLI, a Python package, network access).

```
my-skill-name/
├── SKILL.md          # required: frontmatter + instructions
├── scripts/          # optional: code Claude runs (Python, Bash, ...)
├── references/       # optional: detailed docs, read only when needed
└── assets/           # optional: templates, fonts, icons used in output
```

### Progressive disclosure: the core idea

Skills load in three levels, so they cost almost nothing until they're needed:

| Level | What | When it's loaded |
|---|---|---|
| 1 | YAML frontmatter (`name`, `description`) | Always, in the system prompt |
| 2 | The body of `SKILL.md` | When Claude decides the skill is relevant |
| 3 | Files in `references/`, `scripts/`, `assets/` | Only when the instructions point Claude to them |

The consequence: the **description** decides whether the skill is ever used, the **body** must be short and focused, and anything long goes in **references**.

Skills should also be **composable**. Claude may have several loaded at once, so don't write yours as if it were the only capability available.

## 2. Plan before writing

1. **Pick 2-3 concrete use cases.** For each, write down what the user would say, the steps involved, the tools needed (built-in or MCP), and what a good result looks like.
2. **Know which kind of skill it is.** Most skills fall into one of three groups:
   - *Document and asset creation*: consistent output such as reports, slides, designs or code. Uses style guides, templates and quality checklists.
   - *Workflow automation*: multi-step processes with a fixed method. Uses step-by-step workflows, validation gates and refinement loops.
   - *MCP enhancement*: teaches Claude how to use a connected service well. Coordinates tool calls in order and handles their errors.
3. **Define success up front.** Rough targets the guide suggests:
   - The skill triggers on about 90% of relevant requests (test with 10-20 queries).
   - The task takes fewer tool calls and tokens than without the skill.
   - Users don't have to tell Claude what to do next or correct it.
   - Running the same request 3-5 times gives consistent results.

**Tip:** first get Claude to succeed at one hard instance of the task in a normal conversation, then turn what worked into the skill. Broaden to more test cases after that.

## 3. Hard rules (uploads fail or the skill misbehaves otherwise)

**Folder and file names**
- The file must be named exactly `SKILL.md` (case-sensitive; not `skill.md` or `SKILL.MD`).
- The folder name is kebab-case: `notion-project-setup`. No spaces, underscores or capitals.
- **No `README.md` inside the skill folder.** Put documentation in `SKILL.md` or `references/`. A README for humans belongs at the repository level, outside the skill folder.

**Frontmatter**
- Must be wrapped in `---` lines, and must be valid YAML (watch for unclosed quotes).
- `name` (required): kebab-case, matches the folder name.
- `description` (required): under 1024 characters, says **what** the skill does **and when** to use it.
- No angle brackets (`<` `>`) anywhere in the frontmatter. It's injected into the system prompt, so they're blocked for security.
- Names containing `claude` or `anthropic` are reserved.

**Optional fields**

```yaml
---
name: my-skill-name
description: What it does. Use when the user asks to "phrase one", "phrase two", or uploads .xyz files.
license: MIT                       # if you share it openly
compatibility: Needs the gh CLI and network access.   # environment needs, 1-500 characters
allowed-tools: "Bash(python:*) WebFetch"              # restrict which tools the skill can use
metadata:                          # any custom key-value pairs
  author: your-name
  version: 1.0.0
---
```

## 4. Writing the description

This is the most important part of the skill: it's the only thing Claude sees before deciding to load it.

**Formula:** what it does + when to use it + key capabilities.

- Include **phrases users would actually say**, in quotes.
- Mention **file types** if relevant (`.csv`, `.fig`, PDFs).
- Add **negative triggers** when the skill could be confused with something else: *"Do NOT use for simple data exploration."*

```yaml
# Good: specific, with triggers
description: Analyzes Figma design files and generates developer handoff documentation. Use when the user uploads .fig files, asks for "design specs", "component documentation", or "design-to-code handoff".

# Bad: too vague
description: Helps with projects.

# Bad: no triggers
description: Creates sophisticated multi-page documentation systems.

# Bad: describes the implementation, not what the user wants
description: Implements the Project entity model with hierarchical relationships.
```

**Quick check:** ask Claude *"When would you use the my-skill-name skill?"* It will quote the description back to you, and you'll see what's missing.

## 5. Writing the instructions (the body of `SKILL.md`)

A structure that works:

```markdown
# Skill name

## Instructions
### Step 1: ...
Clear explanation of what happens, and the exact command if there is one.
Expected output: what success looks like.

## Examples
User says: "..."
Actions: 1. ... 2. ...
Result: ...

## Troubleshooting
Error: ...   Cause: ...   Solution: ...
```

Best practices:

- **Be specific and actionable.** Not *"validate the data"*, but *"Run `python scripts/validate.py --input {file}`. If it fails, check for missing required fields and dates not in YYYY-MM-DD."*
- **Put critical instructions first**, under a heading like `## Critical`. Repeat key points if needed.
- **Prefer bullets and numbered lists** to long prose.
- **Link references explicitly**, and say when to read each one: *"Before writing queries, read `references/api-patterns.md` for rate limits and pagination."*
- **Keep `SKILL.md` under 5,000 words.** Move detail to `references/`.
- **Include error handling**: the common failures and how to recover.
- **Use a script for checks that must be right.** Code is deterministic; Claude's reading of an instruction is not.

### Common patterns

| Pattern | Use when | Key techniques |
|---|---|---|
| Sequential workflow | Steps must happen in a fixed order | Explicit ordering, dependencies between steps, validation at each stage, rollback on failure |
| Multi-service coordination | The workflow spans several tools or MCP servers | Clear phases, data passed between phases, validate before moving on |
| Iterative refinement | Quality improves with drafts | Explicit quality criteria, a validation script, a loop with a stopping rule |
| Context-aware tool choice | Same goal, different tool depending on the input | A decision tree, fallbacks, explaining the choice to the user |
| Domain expertise | The value is knowledge, not tool access | Rules applied before acting, audit trail, clear governance |

## 6. Testing

Test at the level the skill deserves: a small team's skill needs less than one rolled out to thousands of people.

1. **Triggering tests.** Write a short list of prompts that should load the skill (obvious ones and paraphrases) and some that should not (unrelated topics, nearby skills). Check each.
2. **Functional tests.** Given a specific input, check the output is correct, tool calls succeed, errors are handled and edge cases are covered.
3. **Comparison with a baseline.** Run the same task with and without the skill. Compare messages exchanged, failed calls and tokens used.

The **skill-creator** skill can draft a skill, review an existing one (*"Review this skill and suggest improvements"*), flag vague descriptions, and suggest test cases. It does not run automated test suites.

### Reading the signals

| Signal | Likely problem | Fix |
|---|---|---|
| Skill doesn't load when it should; users invoke it by hand | Under-triggering | Add detail and keywords to the description, especially technical terms |
| Skill loads for unrelated requests; users disable it | Over-triggering | Add negative triggers; narrow the scope |
| Skill loads but steps are skipped or results vary | Instructions | Shorten, move critical steps to the top, replace vague wording with checks, use scripts for validation |
| Responses slow or degraded | Too much context | Move content to `references/`; reduce the number of skills enabled at once (watch out past 20-50) |

## 7. Sharing

- **Claude Code:** put the skill folder in `~/.claude/skills/` (all projects) or in a repo's `.claude/skills/` (that project only). See the [README](./README.md#installing-a-skill-claude-code) for install commands.
- **Claude.ai:** zip the skill folder and upload it in **Settings → Capabilities → Skills**. On Team and Enterprise plans, admins can deploy a skill to the whole organization.
- **API:** manage skills through the `/v1/skills` endpoint and attach them to requests with `container.skills` (needs the code execution tool).
- **On GitHub:** a repo-level README with what the skill achieves (outcomes, not implementation), install steps and example usage.

## 8. Checklist

**Before you start**
- [ ] 2-3 concrete use cases written down
- [ ] Tools identified (built-in or MCP)
- [ ] Folder structure planned

**While building**
- [ ] Folder name is kebab-case and matches `name`
- [ ] File is named exactly `SKILL.md`
- [ ] Frontmatter has `---` delimiters and parses as YAML
- [ ] `description` says what and when, includes trigger phrases, is under 1024 characters
- [ ] No `<` or `>` in the frontmatter
- [ ] No `README.md` inside the skill folder
- [ ] Instructions are specific and actionable
- [ ] Error handling included
- [ ] Examples included
- [ ] References linked from `SKILL.md`, with when to read each one
- [ ] `SKILL.md` under 5,000 words

**Before sharing**
- [ ] Triggers on obvious requests and on paraphrases
- [ ] Doesn't trigger on unrelated requests
- [ ] Functional tests pass
- [ ] Tool integrations work (if any)

**After sharing**
- [ ] Watch for under- and over-triggering
- [ ] Collect feedback and refine the description and instructions
- [ ] Bump `metadata.version` with each change

## Further reading

- [Agent Skills open standard](https://agentskills.io)
- [anthropics/skills](https://github.com/anthropics/skills): Anthropic's public example skills
- The original guide: [The Complete Guide to Building Skills for Claude](https://resources.anthropic.com/hubfs/The-Complete-Guide-to-Building-Skill-for-Claude.pdf)
