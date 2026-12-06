---
title: Rare words are where fine-tuned Whisper pulls away; words never seen in training stay hard for every model
tags: [M5, error-analysis]
source: "issue #9; eval/results/error-analysis/"
author: Joseph Etse
ai-use: Claude wrote the analysis script and drafted this note; the numbers come from the script's saved output
---

# Rare words are where fine-tuned Whisper pulls away; words never seen in training stay hard for every model

**Question:** which words separate the models? We bucketed every test reference word by how often it appears in the training transcripts.

**Options compared and how:** the 16,461 words of the 1,000 test clips. A word counts as recovered when the WER alignment marks it as a hit.

| Words recovered | n | RNN | RNN + LM | wav2vec2 | Whisper zero-shot | Whisper fine-tuned | LoRA |
|---|---:|---:|---:|---:|---:|---:|---:|
| common (100+ in train) | 10,925 | 67% | 78% | 77% | 86% | **93%** | 92% |
| uncommon (5–99) | 4,211 | 36% | 59% | 49% | 73% | **85%** | 82% |
| rare (1–4) | 838 | 16% | 41% | 27% | 49% | **60%** | 57% |
| never in train | 487 | 9% | 3% | 16% | 31% | 34% | **36%** |

**Winner and why:** fine-tuned Whisper. The gap to the RNN grows as words get rarer: 26 points on common words, 44 on rare ones. Whisper brings spelling knowledge from pre-training that the RNN can only get from our 173 hours.

**Limits:** "never in train" words are mostly names, places and rare drug names, and even the best model gets only about a third of them. That is where a clinician's review matters most.

Related: [[a-word-lm-cannot-write-words-it-never-saw]], [[fine-tuning-whisper-small-halves-wer]]
