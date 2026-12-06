---
title: "BiLSTM + CTC scaled and regularised (4 layers, hidden 512, SpecAugment, 25 epochs)"
model: BiLSTMCTC (4 layers, hidden 512, dropout 0.3, 4x Conv2d subsampling, SpecAugment, 23.7M params, trained from scratch)
owner: Bernard Marfo
issue: "#4"
wer: "0.496"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-05
ai-use: Antigravity wrote the training pipeline and drafted this record from the saved logs; Bernard ran the Kaggle session, downloaded the proof files, and reviewed the numbers
---

# BiLSTM + CTC scaled and regularised (4 layers, hidden 512, SpecAugment)

- **Kaggle notebook:** private, `bernardadjeimarfo/prosit3-m1-bilstm-ctc`, started `2026-12-05T17:49:16Z` (`machine-20261205T174916.log`). Training time across 25 epochs: **33,046.5 s (~9.18 h)**; total session including data download, prediction, and scoring: **~9.3 GPU hours** at **0 USD**.
- **Code:** commit `853fe082a9a78d48ed1ecba1b3502b4faed2f750` on `4-rnn-ctc-baseline`, notebook `models/rnn_ctc/kaggle_train.ipynb`.
- **Architecture:** Same 80-band log-mel + 2-layer stride-2 `Conv2d`/`BatchNorm2d`/`ReLU` frontend as Run 1, scaled to a **4-layer Bidirectional LSTM** (`hidden_size=512`, `dropout=0.3`) -> `LayerNorm` -> `Linear(1024, 39)`. Total parameters: **23,677,447** (4.7x Run 1).
- **Training setup:** Full AfriSpeech-200 `train` split (28 Parquet shards streamed, clips <= 20 s), **SpecAugment enabled** (2 frequency masks up to 12 mel bands, 2 time masks up to 35 frames), batch size 32, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=2`), gradient clipping 5.0, mixed precision with float32 `CTCLoss(zero_infinity=True)`, 25 epochs (~1,322 s per epoch).
- **Dev trajectory (`train_log.csv`, 3,036 dev clips <= 20 s):**
  - Epoch 1: `train_loss=3.1883`, `dev_loss=3.0850`, `dev_WER=1.0000`, `dev_CER=1.0000` (brief blank plateau under SpecAugment)
  - Epoch 2: `train_loss=2.7784`, `dev_loss=2.0571`, `dev_WER=0.9720`, `dev_CER=0.5669`
  - Epoch 10: `train_loss=0.9340`, `dev_loss=0.9807`, `dev_WER=0.6331`, `dev_CER=0.2567` (already beating Run 1's Epoch 20)
  - Epoch 20: `train_loss=0.6781`, `dev_loss=0.8835`, `dev_WER=0.5609`, `dev_CER=0.2183`
  - Epoch 25: `train_loss=0.5677`, `dev_loss=0.8478` *(lowest dev loss)*, best **`dev_WER=0.5177`**, `dev_CER=0.2002` (LR decayed to `5e-4` at Epoch 24)
  - Unlike Run 1, dev loss kept falling through Epoch 25 with no overfitting upturn.
- **Checkpoint:** `best.pt` (271.0 MB, SHA-256 `2012B529A64AE24FE224EC31ADFF5F1C832887EB12A53AEC6D6168D89D6E3DC8`), uploaded to the team's shared Google Drive (`prosit 3/models/m1-bilstm4-h512-sub-specaug/`).

## Results on the 1,000-clip test set (`scores.json`)

| Slice | Run 1 (`3L x 256`) | **Run 2 (`4L x 512 + SpecAug`)** | Improvement |
|---|---:|---:|---:|
| **Overall WER** | 0.612 | **0.496** | **-0.116** |
| **Overall CER** | 0.252 | **0.198** | **-0.054** |
| Clinical WER (`n=500`) | 0.567 | **0.445** | -0.122 |
| General WER (`n=500`) | 0.645 | **0.533** | -0.112 |
| Hausa (`n=35`) | 0.575 | **0.440** | -0.135 |
| Igbo (`n=49`) | 0.625 | **0.494** | -0.131 |
| Swahili (`n=90`) | 0.581 | **0.490** | -0.091 |
| Yoruba (`n=100`) | 0.636 | **0.509** | -0.127 |
| Zulu (`n=34`) | 0.708 | **0.594** | -0.114 |

See [[m1-specaugment-and-capacity-cut-rnn-wer]], [[m1-ctc-cer-vs-wer-phonetic-spelling]], and [[m1-from-scratch-rnn-trails-pretrained-transformers]].
