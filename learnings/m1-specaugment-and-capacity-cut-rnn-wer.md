---
title: SpecAugment and higher capacity cut the BiLSTM + CTC test WER from 0.612 to 0.496
tags: [M1, rnn, ctc, regularisation]
source: "issue #4; eval/results/m1-bilstm3-h256-sub/; eval/results/m1-bilstm4-h512-sub-specaug/"
author: Bernard Marfo
ai-use: Antigravity drafted this note from both runs' train_log.csv and scores.json; Bernard ran both Kaggle sessions and checked the numbers
---

# SpecAugment and higher capacity cut the BiLSTM + CTC test WER from 0.612 to 0.496

**Question:** Can scaling up a from-scratch BiLSTM + CTC model and adding SpecAugment fix overfitting and lower test WER on AfriSpeech-200?

**Options compared and how:** Both models used the exact same 80-band log-mel features, 2-layer stride-2 `Conv2d` + `BatchNorm2d` + `ReLU` 4x subsampling frontend, `LayerNorm` head, `AdamW` (`lr=1e-3`), batch size 32, full AfriSpeech-200 `train` split (clips <= 20 s), and greedy CTC decoding, scored on the shared 1,000-clip `common/test_set.csv` via `uv run python -m common.score`.

| Option | Params | SpecAugment | Epochs | GPU hours (T4) | Best dev WER | Test WER | Test CER | Clinical WER | General WER |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Run 1: 3-layer BiLSTM, hidden 256, dropout 0.2 | 5.0M | No | 20 | 7.3 | 0.639 | 0.612 | 0.252 | 0.567 | 0.645 |
| **Run 2: 4-layer BiLSTM, hidden 512, dropout 0.3** | **23.7M** | **Yes** | **25** | **9.3** | **0.518** | **0.496** | **0.198** | **0.445** | **0.533** |

**Winner and why:** Run 2 won by **11.6 percentage points of WER** (and improved every single accent with >= 30 clips: Hausa `0.575 -> 0.440`, Swahili `0.581 -> 0.490`, Igbo `0.625 -> 0.494`, Yoruba `0.636 -> 0.509`, Zulu `0.708 -> 0.594`). In Run 1, training loss dropped from `0.63` to `0.41` between epochs 12 and 20 while dev loss rose from `1.12` to `1.19` — clear memorisation of training speakers. Adding SpecAugment (random time and frequency masking) and raising dropout to `0.3` let the 4.7x larger model keep reducing dev loss monotonically all the way to epoch 25 (`0.848`) without overfitting.

**Limits:** Run 2 changed capacity (`3x256 -> 4x512`), regularisation (dropout + SpecAugment), and epochs (`20 -> 25`) together rather than ablating each one separately, and dev loss was still gently falling at epoch 25 (`0.882 -> 0.848`). Both runs used one seed (`42`) and greedy decoding without an external language model.

Related: [[m1-ctc-cer-vs-wer-phonetic-spelling]], [[m1-from-scratch-rnn-trails-pretrained-transformers]], [[ctc]], [[rnn]]
