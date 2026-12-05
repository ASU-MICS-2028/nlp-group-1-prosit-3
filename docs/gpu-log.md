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
