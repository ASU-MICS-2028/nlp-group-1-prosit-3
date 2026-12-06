# GPU log

Every run on the shared GPU account gets one row, added by whoever ran it, in the same PR as its results. Budget and approval rule: decision 0005.

| Date | Who | Issue | Provider / GPU | Hours | Cost (USD) | What ran |
|---|---|---|---|---|---|---|
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 0.35 | 0 | Pipeline trial: 20 steps + predict + score (`eval/results/m3-kaggle-smoke/`) |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 2.8 | 0 | Full fine-tune whisper-small, 4,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech/`); queued 4 h before starting |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 1.45 | 0 | Zero-shot tiny, base, and small with language detection (`eval/results/m3-whisper-zeroshot-extra/`) |
| 2026-11-25 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 5.6 | 0 | Full fine-tune whisper-small, 8,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech-8k/`) |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / CPU only (2 cores, 8 GiB) | 0 | 0.04 | Copy AfriSpeech-200 (46 parquet files) and the 1,000 test clips as WAV to a Modal Volume, once for all M4 runs |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / NVIDIA L40S | 0.05 | 0.10 | Trial: 50 steps of M3's script and 60 of M4's on the same machine (`eval/results/m4-trial/`) |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / NVIDIA L40S | 0.15 | 0.37 | LoRA learning-rate check, 1e-3, 1,000 steps, dev only (`eval/results/m4-lora-lr1e-3/`) |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / NVIDIA L40S | 0.16 | 0.39 | LoRA learning-rate check, 5e-4, 1,000 steps, dev only (`eval/results/m4-lora-lr5e-4/`) |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / NVIDIA L40S | 0.14 | 0.34 | LoRA learning-rate check, 1e-4, 1,000 steps, dev only (`eval/results/m4-lora-lr1e-4/`) |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / NVIDIA L40S | 0.83 | 2.04 | LoRA rank 8, 4,000 steps + predict + score (`eval/results/m4-whisper-small-lora-r8/`) |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / NVIDIA L40S | 0.80 | 1.92 | LoRA rank 32, 4,000 steps + predict + score (`eval/results/m4-whisper-small-lora-r32/`) |
| 2026-12-03 | Joseph (run by Claude) | #6 follow-up | Kaggle / Tesla T4 | 0.33 | 0 | Fine-tuned whisper-small (4k) with a medical-vocabulary prompt: predict + score (`eval/results/m3-whisper-small-afrispeech-prompt/`); queued 17.5 h before starting |
| 2026-12-03 | Alice | #5 | Kaggle / Tesla T4 | 2.3 | 0 | Zero-shot wav2vec2-base-960h (`eval/results/m2-wav2vec2-base-960h-zeroshot/`), smoke test, run 1: wav2vec2-base 5,000 steps, stuck on blanks, WER 1.000 (`eval/results/m2-wav2vec2-base-afrispeech/`) |
| 2026-12-03 | Alice | #5 | Kaggle / Tesla T4 | 0.65 | 0 | Run 2: wav2vec2-base-960h with a new letter layer, stopped by the guard at step 1,500, dev WER 1.000 (`eval/results/m2-wav2vec2-base-960h-afrispeech/`) |
| 2026-12-03 | Alice (run by Claude) | #5 | Kaggle / Tesla T4 | 0.17 | 0 | One-batch overfit check, set-ups A-C (`eval/results/m2-overfit-check/`); queued about 4 h before starting |
| 2026-12-04 | Alice (run by Claude) | #5 | Kaggle / Tesla T4 | 1.9 | 0 | Check D + run 3: wav2vec2-base-960h keeping its own letter layer, 5,000 steps + predict + score, test WER 0.421 (0.373 with `<unk>` removed) (`eval/results/m2-wav2vec2-base-960h-keephead/`); queued about 2 h before starting |
| 2026-12-03 | Bernard | #4 | Kaggle / Tesla T4 | 7.3 | 0 | Run 1: 3-layer BiLSTM + CTC from scratch (hidden 256, 4x Conv2d subsampling, 20 epochs) + predict + score, test WER 0.612 (`eval/results/m1-bilstm3-h256-sub/`) |
| 2026-12-05 | Bernard | #4 | Kaggle / Tesla T4 | 9.3 | 0 | Run 2: 4-layer BiLSTM + CTC from scratch (hidden 512, dropout 0.3, 4x Conv2d subsampling, SpecAugment, 25 epochs) + predict + score, test WER 0.496 (`eval/results/m1-bilstm4-h512-sub-specaug/`) |
| 2026-12-06 | Joseph (run by Claude) | #36 | Modal / NVIDIA L4 | about 0.8 (estimate, six attempts) | about 2 (estimate) | M1 h512 checkpoint decoded with a word 4-gram LM (no training): dev grid + test, test WER 0.342 (`eval/results/m1-bilstm4-h512-lm4/`) |
