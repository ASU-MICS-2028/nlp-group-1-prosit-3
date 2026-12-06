---
title: Plain-code pass - dense one-liners rewritten as step-by-step code, behaviour unchanged
owner: Eric Sunu
issue: "none (second pass on the submission clean-up, #44)"
pr: "pending"
ai-use: Claude Code rewrote the lines and ran the checks; Eric asked for the pass and set its aim (basic code, no shortcuts)
---

# Plain-code pass

## What changed

Joseph said Eric could do a second pass on his clean-up (#44). This pass rewrites the densest one-liners as plain, step-by-step code, so every owner can read each line aloud in the viva. Nothing a run computes has changed.

| File (owner) | Before | After |
|---|---|---|
| `models/whisper_full/finetune.py` (M3) and `models/wav2vec2/finetune.py` (M2) | the learning-rate schedule as one `lambda` | a named `lr_factor` with its two lines named: `warm_up` and `decay`, then `min` of the two |
| the same two files, plus `models/wav2vec2/predict.py` and `models/whisper_full/zero_shot.py` | `"cuda" if ... else "mps" if ... else "cpu"` | `if` / `elif` / `else` |
| `models/whisper_full/finetune.py` (M3) | `wrap_model=lambda model: model` | a named `no_wrap` |
| `models/whisper_lora/finetune.py` (M4) | the LoRA wrapper as a `lambda` | a named `wrap`; docstring cites Hu et al. 2022, as the report does |
| `models/rnn_ctc/data.py` (M1) | a comprehension with `:=` (the walrus operator) | a loop that keeps every row `_parse_row` does not reject |
| `models/wav2vec2/overfit_check.py` (M2) | a nested comprehension picking 8 clips | a loop: draw 30 dev clips, keep those of 10 s or less, take the first 8 |
| `eval/error_analysis.py` (#9) | `next(...)`, dict comprehensions, `**` unpacking | plain loops in `band`, `load_counts`, the summary and the example picker |
| `demo/app.py` (M5) | `return lambda audio: ...` | a named `transcribe` function |

Short sort keys such as `key=lambda r: r["audio_id"]` and the Gradio button callbacks are left as they are: they are the usual Python way to write those.

**How we know behaviour is unchanged:**

- `eval/error_analysis.py` was re-run with the new code. It rewrote `summary.json`, `examples.md` and `tables.md`, and `git status` shows no difference: byte-identical.
- The old one-liners and the new code were run side by side on many inputs:
  - the schedule, on 46,692 (steps, warm-up, step) cases in each of the two files, all equal;
  - `band` on 600 values;
  - `load_counts` on a file with a repeated word and a zero count;
  - the overfit-check clip choice and the M1 row filter, on 200 random inputs each.
- One honest catch: a first version of the schedule used `if step < warm`. The side-by-side check showed it differs from the old `min(...)` when the warm-up is longer than the whole run, at the step after the last one. It was replaced by the `min` form, which equals the old line by construction.
- `band` now stops with a `ValueError` for a value in no band, where the old line stopped with `StopIteration`. No value in the data reaches that line.
- `uv run pytest -q` (62 passed), `scripts/check_secrets.py --all` and `scripts/build_indexes.py --check` all pass. Every changed file compiles and imports. `ruff` was not run (not installed on this laptop; CI does not run it either).

## AI use in detail

- **What AI did:** Claude Code found the dense lines, rewrote them, wrote the old-vs-new checks and ran every check above.
- **What the owner did themselves:** Eric asked for the pass after Joseph's clean-up, and set its aim: basic code, no shortcuts.
- **How the owner checked the AI's part:** [ERIC'S ANSWER: what you checked yourself, in your own words]

## Produced

- Results: none new (the error-analysis outputs were re-made and are identical).
