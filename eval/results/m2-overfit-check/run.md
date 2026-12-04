---
title: "One-batch overfit check: a new letter layer cannot memorise 8 clips in 200 steps (set-ups A-C)"
model: facebook/wav2vec2-base-960h, new 40-symbol letter layer
owner: Alice Kare-Acquah
issue: "#5"
wer: "1.000 on the batch for A, B and C"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-03
ai-use: Claude wrote overfit_check.py, started the run with the Kaggle command-line tool, downloaded the log and wrote this record; Alice reviews
---

# One-batch overfit check (set-ups A-C)

- **Kaggle notebook:** private, `aliceiris/wav2vec` version 3. It was pushed from the command line, **queued for about 4 hours**, then ran from 18:05 UTC on 2026-12-03 for about 0.17 GPU hours.
- **Code:** commit `6c751f6` on `5-wav2vec2`. Command: `uv run python -m models.wav2vec2.overfit_check facebook/wav2vec2-base-960h` (log: `check.log`).
- **Method:** the same 8 dev clips (each 10 s or less) are trained on 200 times. A correct loop must memorise them, as in [[check-a-training-loop-by-overfitting-one-batch]]. Each set-up starts again from the downloaded model.

## Results (`check.log`)

| Set-up | Loss, step 25 → 200 | Writes for clip 1 | WER on the batch |
|---|---|---|---|
| A: fp16, lr 1e-4 (as run 2) | 10.5 → 3.29 | `''` | 1.000 |
| B: fp32, lr 1e-4 | 7.8 → 5.51 | `'n'` | 1.000 |
| C: fp32, lr 3e-5 | 18.5 → 4.33 | `'n n n n'` | 1.000 |

The expected text of clip 1 is "be prepared to call a code and institute cardiopulmonary resuscitation if necessary".

**Reading:** neither half precision (A against B) nor the learning rate (B against C) is the cause. The same loop, run on the laptop with a tiny random model, did leave the plateau after about 175 steps and memorised its batch (WER 0.0). So the loop works, and the new letter layer is what keeps the real model stuck.

**Set-up D** (run at the start of run 3, `aliceiris/wav2vec` version 4, commit `07cf6de`, `check-D.log`): fp16, lr 1e-4, keeping base-960h's own trained letter layer. The loss went 0.30 → 0.08, and the model wrote clip 1 exactly: **batch WER 0.056**. So the new layer was the problem.
