# GPU log

Every run on the shared GPU account gets one row, added by whoever ran it, in the same PR as its results. Budget and approval rule: decision 0005.

| Date | Who | Issue | Provider / GPU | Hours | Cost (USD) | What ran |
|---|---|---|---|---|---|---|
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 0.35 | 0 | Pipeline trial: 20 steps + predict + score (`eval/results/m3-kaggle-smoke/`) |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 2.8 | 0 | Full fine-tune whisper-small, 4,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech/`); queued 4 h before starting |
| 2026-11-24 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 1.45 | 0 | Zero-shot tiny, base, and small with language detection (`eval/results/m3-whisper-zeroshot-extra/`) |
| 2026-11-25 | Joseph (run by Claude) | #6 | Kaggle / Tesla T4 | 5.6 | 0 | Full fine-tune whisper-small, 8,000 steps + predict + score (`eval/results/m3-whisper-small-afrispeech-8k/`) |
| 2026-12-03 | Joseph (run by Claude) | #6 follow-up | Kaggle / Tesla T4 | 0.33 | 0 | Fine-tuned whisper-small (4k) with a medical-vocabulary prompt: predict + score (`eval/results/m3-whisper-small-afrispeech-prompt/`); queued 17.5 h before starting |
| 2026-12-03 | Alice | #5 | Kaggle / Tesla T4 | 2.3 | 0 | Zero-shot wav2vec2-base-960h (`eval/results/m2-wav2vec2-base-960h-zeroshot/`), smoke test, run 1: wav2vec2-base 5,000 steps, stuck on blanks, WER 1.000 (`eval/results/m2-wav2vec2-base-afrispeech/`) |
| 2026-12-03 | Alice | #5 | Kaggle / Tesla T4 | 0.65 | 0 | Run 2: wav2vec2-base-960h with a new letter layer, stopped by the guard at step 1,500, dev WER 1.000 (`eval/results/m2-wav2vec2-base-960h-afrispeech/`) |
| 2026-12-03 | Alice (run by Claude) | #5 | Kaggle / Tesla T4 | 0.17 | 0 | One-batch overfit check, set-ups A-C (`eval/results/m2-overfit-check/`); queued about 4 h before starting |
| 2026-12-04 | Alice (run by Claude) | #5 | Kaggle / Tesla T4 | 1.9 | 0 | Check D + run 3: wav2vec2-base-960h keeping its own letter layer, 5,000 steps + predict + score, test WER 0.421 (0.373 with `<unk>` removed) (`eval/results/m2-wav2vec2-base-960h-keephead/`); queued about 2 h before starting |
