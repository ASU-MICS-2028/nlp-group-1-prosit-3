---
title: Drop the per-PR viva check
owner: Joseph Etse
issue: "#31"
pr: "#TBD"
ai-use: "Claude removed the two lines at Joseph's request"
---

# Drop the per-PR viva check

## What changed

`finish-task` no longer asks the viva question when a PR is opened, and `log-learning` no longer asks it for a learning. Viva prep happens once, after the code is minimized at the end.

## AI use in detail

- **What AI did:** removed the question from `.claude/skills/finish-task/SKILL.md` and `.claude/skills/log-learning/SKILL.md` (Claude Code).
- **What the owner did themselves:** decided to drop it.
- **How the owner checked the AI's part:** grep shows no viva check left in `.claude/skills/`.

## Produced

- none
