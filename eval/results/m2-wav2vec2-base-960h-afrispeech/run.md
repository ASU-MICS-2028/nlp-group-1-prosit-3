---
title: "Run 2: wav2vec2-base-960h fine-tuned with a new letter layer: stopped at step 1,500, still blanks"
model: facebook/wav2vec2-base-960h, its letter layer replaced by a new 40-symbol one, CTC
owner: Alice Kare-Acquah
issue: "#5"
wer: "1.000 (dev, 200 clips); not scored on test"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-03
ai-use: Claude wrote the code change (stuck-run guard, new start model) and this record, and downloaded the outputs with the Kaggle command-line tool; Alice started the run on Kaggle and reviews
---

# Run 2: wav2vec2-base-960h with a new letter layer: stopped, still blanks

- **Kaggle notebook:** private, `aliceiris/wav2vec` version 2. The session started at 10:02 UTC on 2026-12-03 and lasted about 0.65 GPU hours (`kaggle-notebook-log.json`).
- **Code:** commit `7482c81` on `5-wav2vec2`. Command: `finetune --name wav2vec2-base-960h-afrispeech --model facebook/wav2vec2-base-960h --steps 5000 --batch 8 --accumulate 2 --max-hours 10`.
- **Why this run:** after run 1, the idea was that a model that already transcribes English (LibriSpeech) would leave the blank plateau faster. Its own 32-symbol layer was still **replaced** by our 40-symbol one, so that it could write digits.
- **Settings:** as run 1.

## What happened (`train.log`, `train_log.csv`)

- Dev WER was 1.000 at steps 500, 1,000 and 1,500; the loss was about 3.5 at step 1,500.
- The stuck-run guard (added after run 1: stop if dev WER is still at least 0.999 at step 1,500 or later) stopped the run at step 1,500. This saved about 1.5 GPU hours.
- There is no test-set prediction, because the best checkpoint still wrote nothing.
