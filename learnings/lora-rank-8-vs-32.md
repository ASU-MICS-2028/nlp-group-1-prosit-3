---
title: "[YOUR WORDS: one sentence: what dropping LoRA from rank 32 to rank 8 cost in WER, and what it saved]"
tags: [M4, whisper, lora, rank]
source: "issue #7; eval/results/m4-whisper-small-lora-r32/, m4-whisper-small-lora-r8/"
author: Eric Sunu
ai-use: "Claude ran both runs, filled in the measured numbers and wrote the prompts; Eric writes every sentence marked YOUR WORDS (still to come) and checks each number against eval/results/"
---

# [YOUR WORDS: same sentence as the title]

**Question:** [YOUR WORDS: what does the rank control? Hint: each A is 768 × r and each B is r × 768, beside 72 weight grids, so the number of trained weights grows with r.]

**Options compared and how:** two 4,000-step LoRA runs, identical except the rank. alpha / rank was kept at 2 (alpha 64 at rank 32, alpha 16 at rank 8) so the adapters' scaling stays the same. Learning rate 1e-3 for both. Same data, same dev check, same test set and scorer.

| Option | Test WER | Clinical | General | Weights trained | Adapter file | Best dev WER | Loops / spoken punctuation |
|---|---|---|---|---|---|---|---|
| Rank 32, alpha 64 | **0.1743** | 0.2185 | 0.1420 | 3,538,944 | 14,176,064 bytes | 0.1832 (step 4,000) | 13 / 10 |
| Rank 8, alpha 16 | 0.1853 | 0.2379 | 0.1469 | 884,736 | 3,558,936 bytes | 0.1852 (step 3,500) | 14 / 6 |

Both took about the same time and money (0.80 and 0.83 GPU hours, 1.92 and 2.04 USD), and peak GPU memory over the full runs was within 100 MiB (12,828 and 12,744 MiB, both reached in the first minute of training), so the rank barely changes time, cost or memory at this size.

**Winner and why:** [YOUR WORDS: which rank, by how much, and is a quarter of the weights worth 1.1 WER points? Hint: where is the gap bigger, clinical or general speech?]

**Limits:** [YOUR WORDS: hints: one seed each; the learning rate was chosen at rank 32; the dev gap (0.1832 against 0.1852) was much smaller than the test gap; two ranks only.]

Related: [[lora-vs-full-fine-tuning]], [[lora]]
