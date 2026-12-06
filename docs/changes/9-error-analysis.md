---
title: Error analysis across all models, plus report figures and full author name
owner: Joseph Delali Kodzo Etse
issue: "#9"
pr: "#41"
ai-use: Claude Code wrote the analysis script, tables, figures and report text; Joseph proposed and checked the charts and reviewed the numbers
---

# Error analysis (medical terms, accents, numbers, clip length)

## What changed

- `eval/error_analysis.py` reads each model's `predictions.csv` and counts, for every reference word, whether the word alignment recovers it. It groups words by training frequency, drug names and numbers, and splits WER by accent and clip length. Run: `uv run python -m eval.error_analysis`.
- `eval/results/error-analysis/`: `summary.json`, `tables.md`, `examples.md`, training word counts and the run log.
- `report/drafts/ProSit3_Technical_Report.tex`:
  - B.7 gains accent and clip-length findings, a word-recovery paragraph and Table 3.
  - Figure 1 (WER per model; words recovered by frequency), drawn by `report/figures/make_figures.py` from the result files.
  - B.8 describes the demo.
  - The author line uses Joseph's full name.
- `report/ProSit-3-Technical-Report-Group-1.pdf`: the compiled report (8 pages).
- `tests/test_error_analysis.py`: 3 tests for word alignment and drug-name matching.

## AI use in detail

- **What AI did:** Claude Code wrote the script, tests, learnings notes, report paragraphs, tables and figure code, and compiled the report.
- **What the owner did themselves:** Joseph proposed the charts, decided the slide style and the live site style.
- **How the owner checked the AI's part:** Joseph checked the charts and reviewed the numbers. The tests pass, and every figure is drawn straight from `eval/results/`.

## Produced

- Learnings:
  - [rare words separate fine-tuned Whisper from the rest](../../learnings/rare-words-separate-fine-tuned-whisper-from-the-rest.md)
  - [a word LM cannot write words it never saw](../../learnings/a-word-lm-cannot-write-words-it-never-saw.md)
  - [wav2vec2 never writes numbers](../../learnings/wav2vec2-never-writes-numbers.md)
  - [accents and long clips](../../learnings/accents-and-long-clips.md)
- Results: [eval/results/error-analysis/](../../eval/results/error-analysis/)
