---
title: Fine-tuning narrows the accent gap; clips over 20 seconds are hardest for Whisper
tags: [M3, error-analysis]
source: "issue #9; eval/results/error-analysis/"
author: Joseph Etse
ai-use: Claude wrote the analysis script and drafted this note; the numbers come from the script's saved output
---

# Fine-tuning narrows the accent gap; clips over 20 seconds are hardest for Whisper

**Question:** do some accents or clip lengths fail more than others?

**Options compared and how:** WER per accent (accents with 30+ test clips) and per clip length, on the 1,000 test clips.

| Slice | RNN | RNN + LM | wav2vec2 | Whisper zero-shot | Whisper fine-tuned |
|---|---:|---:|---:|---:|---:|
| Swahili (90) | 0.490 | 0.330 | 0.323 | 0.269 | **0.111** |
| Zulu (34) | 0.594 | 0.445 | 0.382 | 0.306 | **0.135** |
| Yoruba (100) | 0.509 | 0.371 | 0.371 | 0.345 | **0.161** |
| under 5 s (229) | 0.504 | 0.370 | 0.372 | 0.428 | 0.184 |
| 10–20 s (348) | 0.500 | 0.342 | 0.360 | 0.314 | **0.135** |
| over 20 s (57) | 0.471 | 0.309 | 0.465 | 0.403 | 0.211 |

**Winner and why:** fine-tuned Whisper, on every accent. Its spread across the five large accents is 0.111–0.161, against 0.440–0.594 for the RNN, which is worst on Zulu. All models do worse on very short clips, which give little context. Whisper also does worse on clips over 20 s, near its 30-second window.

**Limits:** only five accents have 30+ test clips; the other 99 are too small to compare. Long dictations will need splitting before Whisper.

Related: [[rare-words-separate-fine-tuned-whisper-from-the-rest]]
