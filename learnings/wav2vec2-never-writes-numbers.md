---
title: wav2vec2 never writes a number, and doses are numbers
tags: [M2, error-analysis]
source: "issue #9; eval/results/error-analysis/"
author: Joseph Etse
ai-use: Claude wrote the analysis script and drafted this note; the numbers come from the script's saved output
---

# wav2vec2 never writes a number, and doses are numbers

**Question:** how well does each model get the numbers right (doses, times, ages, dates)?

**Options compared and how:** the 720 reference words that contain a digit, on the 1,000 test clips.

| Model | Numbers recovered |
|---|---:|
| wav2vec2 fine-tuned (kept its own letter head) | **0%** |
| RNN greedy | 56% |
| Whisper zero-shot | 58% |
| RNN + word LM | 64% |
| Whisper fine-tuned / LoRA | **76%** |

**Winner and why:** fine-tuned Whisper. wav2vec2 kept its LibriSpeech letter head, which has no digits (the fix for its all-blank failure), so "50mg" can only come out as letters, and the scorer counts it wrong.

**Limits:** a quarter of numbers are still wrong even for the best model ("lasix 220mg" → "lasix 120mg"). In a clinical note that is a safety problem, not a style one, so doses need a human check.

Related: [[new-ctc-letter-layer-gets-stuck-on-blanks]]
