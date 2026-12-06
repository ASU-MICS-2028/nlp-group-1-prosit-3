| Words recovered | n | M1 RNN (greedy) | M1 RNN + word LM | M2 wav2vec2 fine-tuned | M3 Whisper-small zero-shot | M3 Whisper-small fine-tuned | M4 Whisper-small LoRA r32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all words | 16461 | 55% | 69% | 65% | 79% | 87% | 86% |
| freq: common (100+) | 10925 | 67% | 78% | 77% | 86% | 93% | 92% |
| freq: uncommon (5-99) | 4211 | 36% | 59% | 49% | 73% | 85% | 82% |
| freq: rare (1-4) | 838 | 16% | 41% | 27% | 49% | 60% | 57% |
| freq: unseen in train (0) | 487 | 9% | 3% | 16% | 31% | 34% | 36% |
| rare words in clinical clips | 487 | 19% | 31% | 21% | 34% | 43% | 41% |
| drug names | 60 | 50% | 75% | 20% | 40% | 67% | 58% |
| numbers | 720 | 56% | 64% | 0% | 58% | 76% | 76% |

| WER by clip length | n | M1 RNN (greedy) | M1 RNN + word LM | M2 wav2vec2 fine-tuned | M3 Whisper-small zero-shot | M3 Whisper-small fine-tuned | M4 Whisper-small LoRA r32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| under 5 s | 229 | 0.504 | 0.370 | 0.372 | 0.428 | 0.184 | 0.199 |
| 5-10 s | 366 | 0.495 | 0.344 | 0.362 | 0.364 | 0.159 | 0.171 |
| 10-20 s | 348 | 0.500 | 0.342 | 0.360 | 0.314 | 0.135 | 0.155 |
| over 20 s | 57 | 0.471 | 0.309 | 0.465 | 0.403 | 0.211 | 0.242 |

| Accent (30+ clips) | n | M1 RNN (greedy) | M1 RNN + word LM | M2 wav2vec2 fine-tuned | M3 Whisper-small zero-shot | M3 Whisper-small fine-tuned | M4 Whisper-small LoRA r32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| hausa | 35 | 0.440 | 0.276 | 0.349 | 0.315 | 0.145 | 0.180 |
| igbo | 49 | 0.494 | 0.339 | 0.407 | 0.404 | 0.158 | 0.180 |
| swahili | 90 | 0.490 | 0.330 | 0.323 | 0.269 | 0.111 | 0.134 |
| yoruba | 100 | 0.509 | 0.371 | 0.371 | 0.345 | 0.161 | 0.193 |
| zulu | 34 | 0.594 | 0.445 | 0.382 | 0.306 | 0.135 | 0.145 |
