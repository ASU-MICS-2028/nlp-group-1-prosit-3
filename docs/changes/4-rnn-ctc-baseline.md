---
title: "M1: BiLSTM + CTC baseline trained from scratch on AfriSpeech-200"
owner: Bernard Marfo
issue: "#4"
pr: "#34"
ai-use: "Antigravity helped write the PyTorch BiLSTM + CTC pipeline, streaming Parquet loader, Kaggle notebook, unit tests, run records, learnings, and Section B/slide draft; Bernard directed each step, ran local verification and both Kaggle T4 training sessions, checked every number against scores.json, and reviewed the drafts"
---

# M1: BiLSTM + CTC baseline trained from scratch on AfriSpeech-200

## What changed

- **M1 acoustic model & CTC decoder** (`models/rnn_ctc/model.py`): stacked Bidirectional LSTM with optional 2-layer stride-2 `Conv2d` + `BatchNorm2d` + `ReLU` (4x time/frequency subsampling), `pack_padded_sequence` padding handling, `LayerNorm`, linear head over 39 tokens (`<blank>`, space, `a-z`, `0-9`, `'`), and greedy CTC decoding.
- **Audio features & streaming data loader** (`models/rnn_ctc/data.py`): 16 kHz mono decoding, 80-band log-mel spectrograms (25 ms window, 10 ms hop, per-clip normalisation), SpecAugment, an in-memory `AfriSpeechCTCDataset` for `dev` and local checks, and a shard-streaming `AfriSpeechCTCStreamDataset` (`IterableDataset`) so 28-shard (~55 GB) GPU runs stay under 2 GB RAM with worker sharding.
- **Training & prediction scripts** (`models/rnn_ctc/train.py`, `models/rnn_ctc/predict.py`, `models/rnn_ctc/kaggle_train.ipynb`, `models/rnn_ctc/README.md`): AdamW, `ReduceLROnPlateau`, gradient clipping, mixed precision with float32 `CTCLoss(zero_infinity=True)`, atomic `last.pt` / `best.pt` checkpointing, `--resume`, `--max-hours`, and Decision 0012 proof logging via `common/runlog.py`.
- **Tests** (`tests/test_rnn_ctc.py`): 11 unit tests covering normalisation roundtrip, spectrogram guards, SpecAugment immutability, test-split guard, `max_files` forwarding, CSV runlog appending, Parquet streaming & worker partitioning, forward shapes, greedy CTC repeat/blank collapsing, and synthetic CPU overfitting.
- **Results** (both runs trained from scratch on free Kaggle Tesla T4 GPUs and scored identically on the 1,000-clip `common/test_set.csv`):

  | Run | Params | SpecAugment | Epochs | GPU hours | Test WER | Test CER | Clinical WER | General WER |
  |---|---:|---|---:|---:|---:|---:|---:|---:|
  | `m1-bilstm3-h256-sub` (Run 1, `3L x 256`) | 5.0M | No | 20 | 7.3 h | 0.612 | 0.252 | 0.567 | 0.645 |
  | **`m1-bilstm4-h512-sub-specaug` (Run 2, `4L x 512`)** | **23.7M** | **Yes** | **25** | **9.3 h** | **0.496** | **0.198** | **0.445** | **0.533** |

- **Checkpoints off-repo:** Both `best.pt` weights plus loading `README.md` files uploaded to the team's shared Google Drive (`prosit 3/models/m1-bilstm4-h512-sub-specaug/` and `prosit 3/models/m1-bilstm3-h256-sub/`).
- **Report & slides:** Section B subsection (`B.1`) and Slides 5–6 segment drafted in `report/drafts/m1-rnn-ctc.md`.

## AI use in detail

- **What AI did (Antigravity):**
  - wrote and refined `models/rnn_ctc/` (`data.py`, `model.py`, `train.py`, `predict.py`, `kaggle_train.ipynb`, `README.md`) and `tests/test_rnn_ctc.py`, explaining each step and its alternatives/failure cases before editing;
  - extracted the committed proof folders (`m1-bilstm3-h256-sub/`, `m1-bilstm4-h512-sub-specaug/`) from Bernard's downloaded Kaggle outputs, uploaded the `best.pt` checkpoints + loading READMEs to Google Drive, and computed real test-set sample juxtapositions against M3 Whisper;
  - drafted `run.md` for both runs, the GPU log rows, four atomic `learnings/` notes, `report/drafts/m1-rnn-ctc.md`, and this change file.
- **What Bernard did himself:**
  - directed the step-by-step plan and reviewed every change before approving edits;
  - caught the risk of downloading the 55 GB `train` split locally and verified the pipeline on 8 real `dev` clips in Git Bash (including testing `--resume` across 200 epochs);
  - set up Kaggle, uploaded and executed both full GPU training sessions (Run 1: 7.3 h; Run 2: 9.3 h), downloaded the outputs, and verified the results against `scores.json` and team conventions.
- **How Bernard checked the AI's part:** ran the local overfit checks and both Kaggle training/scoring runs himself, verified all 11 unit tests pass, checked `git diff origin/main --stat` to confirm no other member's files were disrupted, and checked all reported WER/CER figures against `eval/results/m1-*/scores.json`.

## Produced

- Learnings:
  - `learnings/m1-specaugment-and-capacity-cut-rnn-wer.md`
  - `learnings/m1-ctc-cer-vs-wer-phonetic-spelling.md`
  - `learnings/m1-from-scratch-rnn-trails-pretrained-transformers.md`
  - `learnings/m1-stream-parquet-shards-and-verify-on-one-dev-shard.md`
- Results:
  - `eval/results/m1-bilstm3-h256-sub/`
  - `eval/results/m1-bilstm4-h512-sub-specaug/`
- Report & slides draft:
  - `report/drafts/m1-rnn-ctc.md`
- GPU: 2 Kaggle Tesla T4 runs, 16.6 GPU hours total, 0 USD (`docs/gpu-log.md`).
- Drive checkpoints: `prosit 3/models/m1-bilstm4-h512-sub-specaug/` and `prosit 3/models/m1-bilstm3-h256-sub/`.
