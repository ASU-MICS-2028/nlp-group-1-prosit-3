---
title: Stream AfriSpeech-200 Parquet shards during RNN training and overfit on one dev shard first
tags: [M1, data, engineering, kaggle]
source: "issue #4; models/rnn_ctc/data.py; models/rnn_ctc/train.py"
author: Bernard Marfo
ai-use: Antigravity implemented the streaming loader and drafted this note from the local overfit run and Kaggle logs; Bernard ran the checks and verified the logs
---

# Stream AfriSpeech-200 Parquet shards during RNN training and overfit on one dev shard first

**Question:** How do you test an RNN training pipeline on a laptop and train across all 55 GB of AfriSpeech-200 on a free Kaggle T4 without running out of disk or RAM?

**Options compared and how:**

| Option | Result |
|---|---|
| Eager in-memory `Dataset` loading `split_files("train")` without `limit` | Attempts to download all 28 shards (~55 GB) on a laptop and hold all 57,819 audio byte arrays in RAM, exceeding Kaggle/Colab memory limits |
| **Local sanity check on 1 `dev` shard (`--train-split dev --max-train-files 1 --max-train-clips 8 --eval-on-train`) + `IterableDataset` shard streaming for full GPU training** | Local CPU check used < 300 MB disk, broke out of the CTC blank plateau at epoch 64 (`train_loss 5.59 -> 0.87`, `CER 1.00 -> 0.26` by epoch 200 with `--resume`), and full 28-shard streaming completed 20-epoch and 25-epoch Kaggle runs smoothly under 2 GB RAM |

**Winner and why:** Separating a small in-memory `Dataset` (for `dev` evaluation and tiny local overfit checks) from a shard-streaming `IterableDataset` (for full 28-shard GPU training, with shard partitioning across `DataLoader` workers and atomic `last.pt` checkpointing) prevented both laptop disk bloat and cloud RAM OOM crashes, while catching CTC alignment and resume behaviour before spending 16.6 GPU hours on Kaggle.

**Limits:** Streaming decodes audio and computes 80-band log-mel spectrograms on CPU every epoch (~21–22 minutes per epoch on Kaggle T4 regardless of whether the BiLSTM had 5M or 24M parameters), so CPU audio decoding became the throughput bottleneck rather than GPU matrix multiplication.

Related: [[check-a-training-loop-by-overfitting-one-batch]], [[dont-fine-tune-on-the-laptop]], [[m1-specaugment-and-capacity-cut-rnn-wer]]
