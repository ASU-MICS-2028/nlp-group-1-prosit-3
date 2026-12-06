---
title: Report (.tex) - add the RNN + word language model result, drop leftover drafting notes
owner: Joseph Etse
issue: "#10"
pr: "#38"
ai-use: Claude made the edits at Joseph's request and checked the file compiles (tectonic, 8 pages); Joseph reviews before submission
---

# Report: RNN + word language model result

## What changed

`report/drafts/ProSit3_Technical_Report.tex` (Michael's report):

- **Abstract, Table 1, A.2, B.2, Table 2, B.9, Conclusion:** the M1 checkpoint decoded with a word 4-gram language model reaches 34.2% WER (#36, `eval/results/m1-bilstm4-h512-lm4/`).
- **B.6:** a new paragraph, "A language model for the RNN", covering the method, the overlap check and examples.
- **Removed two drafting notes ChatGPT left in:**
  - B.1 said raw predictions were not supplied for rescoring, but they are in `eval/results/`.
  - The AI note said no reference verification was done, but there is a reference-check record.

## AI use in detail

- **What AI did:** Claude Code wrote the edits and compiled the file to check it builds.
- **What the owner did themselves:** Joseph asked for the result to be added to the report.
- **How the owner checked the AI's part:** pending, Joseph reviews the diff before submission. Every number comes from `eval/results/m1-bilstm4-h512-lm4/scores.json` and `run.log`.

## Produced

- Results: [eval/results/m1-bilstm4-h512-lm4/](../../eval/results/m1-bilstm4-h512-lm4/)
