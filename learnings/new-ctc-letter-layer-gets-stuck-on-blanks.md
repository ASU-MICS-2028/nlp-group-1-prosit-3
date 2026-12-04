---
title: A new, random letter layer on wav2vec2 never learned to write; it stayed stuck outputting blanks
tags: [M2, wav2vec2, ctc, training, debugging]
source: "issue #5; eval/results/m2-wav2vec2-base-afrispeech/, eval/results/m2-wav2vec2-base-960h-afrispeech/, eval/results/m2-overfit-check/"
author: Alice Kare-Acquah
ai-use: Claude wrote the code, ran the checks and drafted this note from the logs; Alice reviews
---

# A new, random letter layer on wav2vec2 never learned to write; it stayed stuck outputting blanks

**Question:** why does fine-tuning wav2vec2 on AfriSpeech give a model that writes nothing (WER 1.000)?

**Options compared and how:** each set-up adds a **new, randomly started letter layer** (40 symbols: blank, a–z, 0–9, apostrophe, space) and trains with CTC. Dev WER is measured on the same 200 dev clips; the check uses one fixed batch of 8 clips.

| Set-up | Steps | Result |
|---|---|---|
| Run 1: wav2vec2-base (pre-trained only), fp16, lr 1e-4 | 5,000 (2.2 h) | dev WER 1.000 at every check; test WER 1.000, CER 0.961 (writes `eeeeee`) |
| Run 2: wav2vec2-base-960h (already transcribes English), fp16, lr 1e-4 | 1,500, then the guard stopped it | dev WER 1.000 |
| Check A: base-960h, one fixed batch, fp16, lr 1e-4 | 200 | batch WER 1.000 (writes nothing) |
| Check B: same, fp32, lr 1e-4 | 200 | batch WER 1.000 (writes `n`) |
| Check C: same, fp32, lr 3e-5 | 200 | batch WER 1.000 (writes `n n n n`) |
| Control: tiny random model on the laptop, fp32, lr 1e-3, 2 noise clips | 600 | left the plateau at about step 175; batch WER 0.0 |

In every real run, the loss fell fast to about 3 and then stayed flat. This is the CTC **blank plateau** ([[ctc]]): predicting the blank symbol everywhere is the quickest way to lower the loss early on, and the model never got past it.

**What it shows:** the loop itself can learn (the control). Half precision is not the cause (A against B), and neither is the learning rate (B against C). Even a model that already transcribes English got stuck once its trained letter layer was thrown away. So the new, random layer is the problem, at this batch size and number of steps. The paper fine-tunes for 12k to 320k updates, training only the new layer for the first 10k (`knowledge/sources/baevski-2020-wav2vec2.md`). We trained everything from step 1, for 5,000 steps at most.

**What we did instead:** keep base-960h's own, already trained letter layer (capitals, apostrophe, space) and train on upper-cased transcripts (`--keep-head`). The model then starts able to write (zero-shot WER 0.759). The cost is that it cannot write digits. The result is in run 3 (`eval/results/m2-wav2vec2-base-960h-keephead/`, pending).

**Limits:** we did not try the paper's recipe (train only the new layer first, for thousands of steps), a much larger batch, or a higher learning rate for the new layer alone. With more GPU time, one of those might make the 40-symbol layer work.

Related: [[check-a-training-loop-by-overfitting-one-batch]], [[smoke-test-must-check-the-output-not-only-the-loss]], [[ctc-leans-on-a-language-model-when-labels-are-few]]
