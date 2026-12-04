# GPU log

Every run on the shared GPU account gets one row, added by whoever ran it, in the same PR as its results. Budget and approval rule: decision 0005.

| Date | Who | Issue | Provider / GPU | Hours | Cost (USD) | What ran |
|---|---|---|---|---|---|---|
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 0.35 | 0 | Pipeline trial: 20 steps + predict + score (`eval/results/m3-kaggle-smoke/`) |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 2.8 | 0 | Full fine-tune whisper-small, 4,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech/`); queued 4 h before starting |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 1.45 | 0 | Zero-shot tiny, base, and small with language detection (`eval/results/m3-whisper-zeroshot-extra/`) |
| 2026-11-25 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 5.6 | 0 | Full fine-tune whisper-small, 8,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech-8k/`) |
| 2026-12-03 | Joseph (run by Claude) | #6 follow-up | Kaggle / Tesla T4 | 0.33 | 0 | Fine-tuned whisper-small (4k) with a medical-vocabulary prompt: predict + score (`eval/results/m3-whisper-small-afrispeech-prompt/`); queued 17.5 h before starting |
