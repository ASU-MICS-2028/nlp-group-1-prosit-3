# GPU log

Every run on the shared GPU account gets one row, added by whoever ran it, in the same PR as its results. Budget and approval rule: decision 0005.

| Date | Who | Issue | Provider / GPU | Hours | Cost (USD) | What ran |
|---|---|---|---|---|---|---|
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 0.35 | 0 | Pipeline trial: 20 steps + predict + score (`eval/results/m3-kaggle-smoke/`) |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 2.8 | 0 | Full fine-tune whisper-small, 4,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech/`); queued 4 h before starting |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 1.45 | 0 | Zero-shot tiny, base, and small with language detection (`eval/results/m3-whisper-zeroshot-extra/`) |
| 2026-11-25 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 5.6 | 0 | Full fine-tune whisper-small, 8,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech-8k/`) |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / CPU only (2 cores, 8 GiB) | 0 | about 0.02 | Copy AfriSpeech-200 (46 parquet files) and the 1,000 test clips as WAV to a Modal Volume, once for all M4 runs |
| 2026-12-01 | Eric (run by Claude) | #7 | Modal / NVIDIA L40S | 0.05 | about 0.12 | Trial: 50 steps of M3's script and 60 of M4's on the same machine (`eval/results/m4-trial/`) |
