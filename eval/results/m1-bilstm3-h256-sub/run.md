---
title: "BiLSTM + CTC baseline from scratch (3 layers, hidden 256, 4x subsampling, 20 epochs)"
model: BiLSTMCTC (3 layers, hidden 256, dropout 0.2, 4x Conv2d subsampling, 5.0M params, trained from scratch)
owner: Bernard Marfo
issue: "#4"
wer: "0.612"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-03
ai-use: Antigravity wrote the training pipeline and drafted this record from the saved logs; Bernard ran the Kaggle session, downloaded the proof files, and reviewed the numbers
---

# BiLSTM + CTC baseline from scratch (3 layers, hidden 256, 4x subsampling)

- **Kaggle notebook:** private, `bernardadjeimarfo/prosit3-m1-bilstm-ctc` (`scriptVersionId=377621345`), started `2026-12-03T12:02:55Z` (`machine-20261203T120255.log`). Total Kaggle session time: **26,358.7 s (~7.32 GPU hours)** at **0 USD**.
- **Code:** commit `853fe082a9a78d48ed1ecba1b3502b4faed2f750` on `4-rnn-ctc-baseline`, notebook `models/rnn_ctc/kaggle_train.ipynb`.
- **Architecture:** 80-band log-mel spectrogram (25 ms window, 10 ms hop) -> 2-layer stride-2 `Conv2d` + `BatchNorm2d` + `ReLU` (4x time/freq downsampling) -> 3-layer Bidirectional LSTM (`hidden_size=256`, `dropout=0.2`) -> `LayerNorm` -> `Linear(512, 39)` over `<blank>` + space + `a-z` + `0-9` + `'`. Total parameters: **5,023,751**.
- **Training setup:** Full AfriSpeech-200 `train` split (28 Parquet shards streamed, clips <= 20 s), batch size 32, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=2` on dev loss), gradient clipping at 5.0, CUDA mixed precision with float32 `CTCLoss(zero_infinity=True)`, no SpecAugment, 20 epochs (**25,858.9 s / 7.18 h** training; ~1,293 s per epoch).
- **Dev trajectory (`train_log.csv`, 3,036 dev clips <= 20 s):**
  - Epoch 1: `train_loss=2.0918`, `dev_loss=1.6802`, `dev_WER=0.9196`, `dev_CER=0.4636`
  - Epoch 12: `train_loss=0.6329`, `dev_loss=1.1197` *(lowest dev loss)*, `dev_WER=0.6773`, `dev_CER=0.2774`
  - Epoch 20: `train_loss=0.4077`, `dev_loss=1.1861`, best **`dev_WER=0.6393`**, `dev_CER=0.2593` (LR decayed to `2.5e-4`)
  - Clear overfitting signal after Epoch 12 (`train_loss` kept dropping while `dev_loss` rose from `1.12` to `1.19`), motivating Run 2 with SpecAugment and higher dropout.
- **Checkpoint:** `best.pt` (57.5 MB, SHA-256 `C9BD915CD70D1CF525009908183352F8907BE268670ED3AF75986892C050CFD9`), kept off-repo in the team's shared Google Drive (`prosit 3/models/m1-bilstm3-h256-sub/`).

## Results on the 1,000-clip test set (`scores.json`)

| Slice | WER | CER | Clips |
|---|---:|---:|---:|
| **Overall** | **0.612** | **0.252** | 1,000 |
| Clinical | 0.567 | 0.219 | 500 |
| General | 0.645 | 0.278 | 500 |
| Hausa | 0.575 | 0.209 | 35 |
| Igbo | 0.625 | 0.250 | 49 |
| Swahili | 0.581 | 0.234 | 90 |
| Yoruba | 0.636 | 0.268 | 100 |
| Zulu | 0.708 | 0.317 | 34 |

See [[m1-specaugment-and-capacity-cut-rnn-wer]] and [[m1-from-scratch-rnn-trails-pretrained-transformers]].
