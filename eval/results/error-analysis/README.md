---
title: "Error analysis across models: rare words, drug names, numbers, clip length, accents"
owner: Joseph Etse
issue: "#9"
date: 2026-12-06
ai-use: Claude wrote eval/error_analysis.py and ran it on the saved predictions; no model was run
---

# Error analysis (issue #9)

- **Script:** `eval/error_analysis.py` (tests: `tests/test_error_analysis.py`). Run it with `uv run python -m eval.error_analysis`. It only reads saved `predictions.csv` files, so no GPU is needed.
- **Inputs:** `common/test_set.csv`, and the predictions of six runs (listed in `summary.json` → `runs`).
- **Training-word counts:** `train_word_counts.tsv.gz` holds 58,843 word types from the 57,819 normalized train transcripts, the same text the #36 language model was built on.
- **Outputs:**
  - `summary.json`: all numbers;
  - `tables.md`: the three tables below;
  - `examples.md`: six clips with a drug name or number, every model's output;
  - `stdout.log`.
- **Method:**
  - Text is cleaned with `common.score.normalize`.
  - A reference word is "recovered" when jiwer's word alignment marks it as a hit.
  - "Drug names" are matched by drug-name endings (-olol, -pril, -floxacin…) plus a list of common names; "april" is excluded. That gives 60 words.
  - "Numbers" are words containing a digit (720).

See `tables.md` for the full tables. The four findings are in `learnings/`:
- `rare-words-separate-fine-tuned-whisper-from-the-rest.md`
- `a-word-lm-cannot-write-words-it-never-saw.md`
- `wav2vec2-never-writes-numbers.md`
- `accents-and-long-clips.md`
