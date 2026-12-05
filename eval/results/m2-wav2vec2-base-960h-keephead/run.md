---
title: "Run 3: wav2vec2-base-960h fine-tuned on AfriSpeech, keeping its own letter layer (5,000 steps, Kaggle T4)"
model: facebook/wav2vec2-base-960h, its own 32-symbol letter layer kept, CTC, all Transformer weights fine-tuned
owner: Alice Kare-Acquah
issue: "#5"
wer: "0.421 as decoded; 0.373 with the <unk> marks replaced by spaces (m2-wav2vec2-base-960h-keephead-nounk)"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-04
ai-use: Claude wrote the --keep-head change and the notebook, started the run with the Kaggle command-line tool, downloaded the outputs and wrote this record; Alice reviews
---

# Run 3: wav2vec2-base-960h fine-tuned, keeping its own letter layer

- **Kaggle notebook:** private, `aliceiris/wav2vec` version 4. It was pushed from the command line at about 15:40, queued for about 2 hours, then ran from 17:37 to 19:33 UTC on 2026-12-04, about 1.9 GPU hours (`kaggle-notebook-log.json`).
- **Code:** commit `07cf6de` on `5-wav2vec2`.
  - Commands: `overfit_check facebook/wav2vec2-base-960h 200 D`, then `finetune --name wav2vec2-base-960h-keephead --model facebook/wav2vec2-base-960h --keep-head --steps 5000 --batch 8 --accumulate 2 --max-hours 10`, then `predict checkpoints/wav2vec2-base-960h-keephead/best` and `common.score`.
- **What changed from run 2:** the model keeps its own, already trained letter layer (capitals, apostrophe, word separator; no digits), and trains on upper-cased transcripts. Digits in transcripts become the `<unk>` symbol.
- **Training settings:** as runs 1 and 2. Train clips of 20 s or less; CNN frozen; effective batch 16; AdamW, learning rate 1e-4, 500 warm-up steps, then linear decay; fp16; gradient clipping at 1.0; best checkpoint by WER on the same 200 dev clips, every 500 steps.
- **Time:** 6,531 s of training (about 1.3 s per step); prediction of 1,000 clips 66 s.

## Check D first (`../m2-overfit-check/check-D.log`)

On the same 8 dev clips as set-ups A-C, the loss went 0.30 → 0.08 in 200 steps. The model wrote clip 1 exactly ("be prepared to call a code and institute cardiopulmonary resuscitation if necessary"): **batch WER 0.056**, against 1.000 for A-C.

## Training (`train.log`)

| Step | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 | 4,500 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Dev WER (200 clips) | 0.525 | 0.537 | 0.482 | 0.463 | 0.455 | 0.435 | 0.438 | 0.423 | **0.406** | 0.412 |

The best checkpoint is step 4,500. Dev WER was still falling slowly, so more steps would probably help a little.

## Results on the 1,000-clip test set

The model writes `<unk>` where it hears something it cannot spell, mostly digits (320 of the 1,000 predictions contain it). The scorer keeps the letters `unk` as a word, so each mark counts as an error. `<unk>` is not text, so the second row removes it: `sed 's/<unk>/ /g' predictions.csv` (a space, so that `A<unk>B` does not become one word), scored with the same `common.score` (folder `m2-wav2vec2-base-960h-keephead-nounk/`).

**Reproducing:** `predict.py` was changed after this run and now replaces `<unk>` with a space itself. Re-running it on this checkpoint therefore gives the `-nounk` predictions, not this folder's `predictions.csv`, which keeps the raw output with `<unk>`.

| | WER | CER | Clinical | General | Hausa | Igbo | Swahili | Yoruba | Zulu |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot base-960h (`m2-wav2vec2-base-960h-zeroshot`) | 0.759 | 0.412 | 0.857 | 0.688 | 0.733 | 0.822 | 0.599 | 0.760 | 0.603 |
| Run 3, as decoded (`scores.json`) | 0.421 | 0.185 | 0.484 | 0.375 | 0.399 | 0.461 | 0.362 | 0.418 | 0.424 |
| **Run 3, `<unk>` replaced by spaces** | **0.373** | **0.157** | **0.412** | **0.345** | 0.349 | 0.407 | 0.323 | 0.371 | 0.382 |

Limits:
- The `<unk>` fix was found by looking at the test predictions, not on dev. It changes no model weights or settings, only drops a symbol that is not a word.
- Greedy decoding, no language model.
- The model cannot write digits.
