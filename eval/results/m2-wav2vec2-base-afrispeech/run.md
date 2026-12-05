---
title: "Run 1: wav2vec2-base fine-tuned with a new letter layer (5,000 steps): stuck on blanks"
model: facebook/wav2vec2-base (pre-trained only), new 40-symbol letter layer, CTC
owner: Alice Kare-Acquah
issue: "#5"
wer: "1.000"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-03
ai-use: Claude wrote finetune.py and the notebook, downloaded the outputs with the Kaggle command-line tool and wrote this record; Alice started the run on Kaggle and reviews
---

# Run 1: wav2vec2-base with a new letter layer: stuck on blanks

- **Kaggle notebook:** private, `aliceiris/wav2vec` version 1. The session ran from about 03:07 to 05:24 UTC on 2026-12-03, about 2.3 GPU hours (`kaggle-notebook-log.json`, the notebook with its outputs in `kaggle-run1-with-outputs.ipynb`).
- **Code:** commit `a0fce1c` on `5-wav2vec2`. Command: `finetune --name wav2vec2-base-afrispeech --model facebook/wav2vec2-base --steps 5000 --batch 8 --accumulate 2 --max-hours 10`, then `predict` and `common.score`.
- **Training settings:**
  - Train clips of 20 s or less with a non-empty transcript; transcripts normalised as the scorer does.
  - New output layer with 40 symbols: blank, unknown, word separator, apostrophe, 0–9, a–z.
  - CNN frozen; effective batch 16; AdamW, learning rate 1e-4, 500 warm-up steps, then linear decay; fp16; gradient clipping at 1.0.
  - Dev WER on the same 200 dev clips every 500 steps.
- **Time:** 7,777 s of training for 5,000 steps (about 1.6 s per step); prediction of 1,000 clips 69 s.

## What happened (`train.log`, `train_log.csv`)

- The loss fell from about 20 to about 3 within the first 50 steps, then stayed between about 2.9 and 3.2 until step 5,000.
- Dev WER was 1.000 at every check (steps 500 to 5,000).
- On the test set the model writes strings like `eeeeee`: **WER 1.000, CER 0.961** (`scores.json`).

This is the CTC "blank plateau": the cheapest way to lower the loss early is to predict the blank symbol almost everywhere, and the model never left it.

The smoke test before the run passed because it only checked that the loss fell: the average of the first three logged losses was 12.46 and of the last three 3.31, in 100 steps (single values 20.81 at step 10 → 3.12 at step 100). The averages are what the notebook printed (`kaggle-run1-with-outputs.ipynb`, cell 5); the single values are in `m2-smoke/train_log.csv`.
