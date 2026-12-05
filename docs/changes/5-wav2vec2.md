---
title: "M2: wav2vec2 fine-tuned with CTC on AfriSpeech-200, test WER 0.373 (zero-shot 0.759)"
owner: Alice Kare-Acquah
issue: "#5"
pr: "#30"
ai-use: Alice and Claude built M2 together. Claude wrote most of the code, ran the later Kaggle runs and drafted the notes and report; Alice ran the first runs, chose what to try, read the code and the paper, listened to clips and checked the numbers
---

# M2: wav2vec2 fine-tuned with CTC

## What changed

The team now has M2, a pre-trained transformer that writes letter by letter (CTC), scored on the shared 1,000-clip test set:

| Run | Test WER |
|---|---|
| Zero-shot wav2vec2-base-960h | 0.759 |
| Run 1, wav2vec2-base with a new letter layer | 1.000 (stuck on blanks) |
| Run 2, base-960h with a new letter layer | stopped at step 1,500, dev WER 1.000 |
| **Run 3, base-960h fine-tuned, its own letter layer kept** | **0.373** (0.421 before dropping the `<unk>` mark) |

- **Code** (`models/wav2vec2/`):
  - `predict.py`: greedy CTC on the test set; replaces `<unk>` with a space.
  - `finetune.py`: CTC fine-tuning, with `--keep-head`, a stuck-run guard, resume and logs as proof.
  - `overfit_check.py`: the one-batch check that found the cause.
  - `kaggle_m2.ipynb`: the Kaggle notebook.
- **Results:** `eval/results/m2-*/`, each with `run.md`, logs and, where scored, `predictions.csv` and `scores.json`. GPU runs are in `docs/gpu-log.md` (about 4.9 free Kaggle T4 hours, 0 USD).
- **Report:** `report/drafts/m2-wav2vec2.md`, the Section B subsection and the slide plan (draft, for Alice to rewrite in her own words).
- **Plan:** `docs/plans/5-wav2vec2.md`.

## AI use in detail

- **What AI did:** Claude Code (Claude Opus) did the following:
  - wrote the code and the notebook;
  - diagnosed the blank plateau and designed the one-batch check;
  - started the later Kaggle runs (the check and run 3) with the Kaggle command-line tool, and downloaded every run's outputs;
  - wrote the run records, the GPU-log rows, the three learnings and the Section B draft.
- **What the owner did themselves:**
  - Alice chose the approach with Claude and decided what to try after each failure.
  - She configured and started the zero-shot run and runs 1 and 2 on Kaggle, imported and checked the notebook for run 3, and saved run 1's notebook as proof.
  - She read the wav2vec 2.0 paper (#14) alongside the work.
- **How the owner checked the AI's part:**
  - read `finetune.py`, `predict.py` and `overfit_check.py`;
  - compared the numbers in the report draft and the learnings with the `scores.json` files;
  - listened to test clips (`data/listen/`, not committed) and compared them with the model's output;
  - checked the method against the paper.

## Produced

- Learnings:
  - `learnings/new-ctc-letter-layer-gets-stuck-on-blanks.md`
  - `learnings/smoke-test-must-check-the-output-not-only-the-loss.md`
  - `learnings/wav2vec2-zero-shot-is-weak-on-african-accents.md`
- Decisions: none. Keeping the model's own letter layer is recorded in the learning and in `run.md`; it affects only M2.
- Results:
  - `eval/results/m2-wav2vec2-base-960h-zeroshot/`
  - `eval/results/m2-wav2vec2-base-afrispeech/`
  - `eval/results/m2-wav2vec2-base-960h-afrispeech/`
  - `eval/results/m2-overfit-check/`
  - `eval/results/m2-wav2vec2-base-960h-keephead/`
  - `eval/results/m2-wav2vec2-base-960h-keephead-nounk/`
