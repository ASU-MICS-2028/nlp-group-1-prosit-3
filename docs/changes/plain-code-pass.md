---
title: Plain-code pass - Python shortcuts rewritten as step-by-step code, behaviour unchanged
owner: Eric Sunu
issue: "none (second pass on the submission clean-up, #44)"
pr: "#46"
ai-use: Claude Code rewrote the lines and ran the checks; Eric asked for the pass and set its aim (basic code, no shortcuts)
---

# Plain-code pass

## What changed

Joseph said Eric could do a second pass on his clean-up (#44). This pass rewrites Python shortcuts as plain, step-by-step code (one action per line, a short English note where a line is not obvious), so every owner can read each line aloud in the viva. Nothing a run computes has changed.

The shortcuts removed: `lambda` (a nameless one-line function), comprehensions with a filter or two loops (`[x for a in b for x in a if ...]`), the walrus `:=`, chained `a if ... else b if ... else c`, `*` and `**` unpacking, `dict | dict` merges, `next(...)` over a generator, and adding up `True`/`False` as numbers.

| Owner | File | What became plain |
|---|---|---|
| M1 (Bernard) | `models/rnn_ctc/data.py` | vocabulary, `text_to_ids`, `ids_to_text`, the training-row filter |
| | `models/rnn_ctc/lm_decode_modal.py` | train text, overlap count, word list, dev and test lists, prediction CSVs, seen/unseen split |
| | `models/rnn_ctc/train.py` | the environment record |
| M2 (Alice) | `models/wav2vec2/finetune.py` | learning-rate schedule (`lr_factor`), device choice, row filter, trainable-weight list, environment record |
| | `models/wav2vec2/overfit_check.py`, `predict.py` | clip choice, trainable-weight list; device choice, environment record |
| M3 (Joseph) | `models/whisper_full/finetune.py` | `lr_factor`, device choice, `no_wrap`, row filter, environment record |
| | `models/whisper_full/zero_shot.py`, `failure_checks.py` | argument list, device choice, environment record; the two counts |
| M4 (Eric) | `models/whisper_lora/finetune.py` | the LoRA wrapper is a named `wrap`; docstring cites Hu et al. 2022, as the report does |
| Demo (Michael, Joseph) | `demo/app.py` | `transcribe`, `rnn_greedy`, the model-column lists |
| Error analysis (Joseph) | `eval/error_analysis.py` | `band`, `load_counts`, the summary, the example picker, the accent table |
| Shared (Joseph) | `common/data.py`, `scripts/build_indexes.py` | `split_files`, `read_split`, `fetch_test_audio`; the index tables |

`zip(*items)` in both collate functions keeps its form and gets a one-line explanation (a loop would behave differently on an empty batch).

**Left as they are, on purpose:**

- `common/score.py` and `common/build_test_set.py`: every reported number depends on them, and AGENTS.md asks for a decision record before they change. A separate PR after submission, if wanted.
- `scripts/check_secrets.py`: the safety check before every commit.
- The Gradio event wiring in `demo/app.py`, one-line sort keys such as `key=lambda r: r["audio_id"]`, and `defaultdict(lambda: [0, 0])`: the usual way to write these.
- Simple one-step comprehensions such as `[normalize(t) for t in texts]` and short `x if ready else y` expressions, which read almost like English.

**How we know behaviour is unchanged:**

- **Re-run outputs:** `eval/error_analysis.py` was re-run after every change to it, and `git status` showed no difference in its saved outputs: byte-identical. `models/whisper_full/failure_checks.py` gives output identical to main's version on all 19 saved `predictions.csv` files. `scripts/build_indexes.py` builds identical text to main's version for all 7 indexes.
- **Old against new, side by side:** the code on `main` and the new code were run on the same inputs:
  - the schedule, on 46,692 (steps, warm-up, step) cases in each of the two files;
  - M1's vocabulary, identical, and `text_to_ids` and `ids_to_text` on 20,000 random inputs each;
  - `common/data.py`, with the downloads faked, on 24 cases (`split_files` 18, `read_split` 3, `fetch_test_audio` 3, the last including the files written and the error message). One commit message says 21 cases; 24 is right;
  - the M2 and M3 row filters, trainable-weight lists and `zero_shot` arguments, on 2,000 random inputs;
  - the seven rewritten blocks of `lm_decode_modal.py`, on fake inputs;
  - the environment records in five files, on 500 cases, with the same keys in the same order;
  - `band`, `load_counts`, the overfit-check clip choice, the M1 row filter and the demo column lists.
- **Mistakes caught:** a first version of the schedule used `if step < warm`. The side-by-side check showed it differs from the old `min(...)` when the warm-up is longer than the whole run, at the step after the last one. It was replaced by the `min` form, which equals the old line by construction.
- **One deliberate difference:** `band` now stops with a `ValueError` for a value in no band, where the old line stopped with `StopIteration`. No value in the data reaches that line.
- **Not run:** the training and Modal scripts were not re-run (GPU), so their rewritten blocks rest on the side-by-side checks above. `ruff` was not run either (not installed on this laptop; CI does not run it).
- **Checks run:** `uv run pytest -q` (62 passed), `scripts/check_secrets.py --all` and `scripts/build_indexes.py --check` all pass. Every changed file compiles and imports.

## AI use in detail

- **What AI did:** Claude Code found the shortcuts, rewrote them, wrote the old-vs-new checks and ran every check above.
- **What the owner did themselves:** Eric asked for the pass after Joseph's clean-up, and set its aim: basic code, no shortcuts.
- **How the owner checked the AI's part:** Eric ran `uv run pytest -q` (62 passed), re-ran `eval/error_analysis.py` and saw `git status --short eval/results` show no change, and read the diff of his own file, `models/whisper_lora/finetune.py`.

## Produced

- Results: none new (the error-analysis outputs were re-made and are identical).
