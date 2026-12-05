---
title: "wav2vec2-base-960h zero-shot on the test set (no AfriSpeech training)"
model: facebook/wav2vec2-base-960h, as published (fine-tuned on 960 h of LibriSpeech audiobooks)
owner: Alice Kare-Acquah
issue: "#5"
wer: "0.759"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-03
ai-use: Claude wrote predict.py and the notebook, downloaded the outputs with the Kaggle command-line tool and wrote this record; Alice started the run on Kaggle and reviews
---

# wav2vec2-base-960h zero-shot on the test set

- **Kaggle notebook:** private, `aliceiris/wav2vec` version 1, cell "4. Zero-shot baseline". Started at 03:09 UTC on 2026-12-03.
- **Code:** commit `a0fce1c` on `5-wav2vec2`. Commands: `uv run python -m models.wav2vec2.predict facebook/wav2vec2-base-960h`, then `common.score`.
- **Decoding:** greedy CTC with no language model. The model's own 32-symbol layer writes capitals, the apostrophe and a word separator, so it **cannot write digits**.
- **Time:** 61 s for the 1,000 clips on the T4.

## Results on the 1,000-clip test set (`scores.json`)

| | WER | CER |
|---|---|---|
| **Overall** | **0.759** | 0.412 |
| Clinical | 0.857 | 0.436 |
| General | 0.688 | 0.393 |
| Hausa (35) | 0.733 | 0.388 |
| Igbo (49) | 0.822 | 0.464 |
| Swahili (90) | 0.599 | 0.345 |
| Yoruba (100) | 0.760 | 0.415 |
| Zulu (34) | 0.603 | 0.305 |
