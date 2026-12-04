---
title: "Dropping LoRA from rank 32 to rank 8 cost 1.1 WER points (0.174 to 0.185), almost all on clinical speech, and saved no time, money or memory"
tags: [M4, whisper, lora, rank]
source: "issue #7; eval/results/m4-whisper-small-lora-r32/, m4-whisper-small-lora-r8/"
author: Eric Sunu
ai-use: "Claude ran the runs, filled in the measured numbers and wrote every sentence as a stand-in so nobody is blocked; Eric rewrites them in his own words and checks each number against eval/results/"
---

# Dropping LoRA from rank 32 to rank 8 cost 1.1 WER points (0.174 to 0.185), almost all on clinical speech, and saved no time, money or memory

**Question:** How much does the LoRA rank matter? The rank r sets the size of the two small matrices: each A is 768 × r and each B is r × 768, beside 72 weight grids. So the number of trained weights grows in step with r, and rank 8 trains a quarter of what rank 32 trains. How much accuracy does that lose?

**Options compared and how:** two 4,000-step LoRA runs, identical except the rank. alpha / rank was kept at 2 (alpha 64 at rank 32, alpha 16 at rank 8) so the adapters' scaling stays the same. Learning rate 1e-3 for both. Same data, same dev check, same test set and scorer.

| Option | Test WER | Clinical | General | Weights trained | Adapter file | Best dev WER | Loops / spoken punctuation |
|---|---|---|---|---|---|---|---|
| Rank 32, alpha 64 | **0.1743** | 0.2185 | 0.1420 | 3,538,944 | 14,176,064 bytes | 0.1832 (step 4,000) | 13 / 10 |
| Rank 8, alpha 16 | 0.1853 | 0.2379 | 0.1469 | 884,736 | 3,558,936 bytes | 0.1852 (step 3,500) | 14 / 6 |

Both took about the same time and money (0.80 and 0.83 GPU hours, 1.92 and 2.04 USD), and peak GPU memory over the full runs was within 100 MiB (12,828 and 12,744 MiB, both reached in the first minute of training), so the rank barely changes time, cost or memory at this size.

**Winner and why:** Rank 32 wins by 1.1 WER points (0.1743 against 0.1853). Almost all of the gap is clinical speech: 1.94 points on clinical (0.2185 against 0.2379) against 0.49 on general (0.1420 against 0.1469). One possible reason is that medical words need more room to learn, but we did not test that. Rank 8 saves only file size (3.6 MB against 14 MB), and both files are small. So a quarter of the weights is not worth 1.1 points, and rank 32 is the better choice for Ayamra.

**Limits:** One seed each. The learning rate was chosen at rank 32, so rank 8 might do better with its own. The dev gap was much smaller than the test gap (0.1832 against 0.1852, 0.2 points), so 200 dev clips were too few to show the difference. Only two ranks were tried.

Related: [[lora-vs-full-fine-tuning]], [[lora]]
