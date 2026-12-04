---
title: "LoRA on whisper-small needs a learning rate near 1e-3, 100 times M3's 1e-5; at 1e-4 it was 0.021 dev WER behind after 1,000 steps"
tags: [M4, whisper, lora, learning-rate]
source: "issue #7; eval/results/m4-lora-lr1e-4/, m4-lora-lr5e-4/, m4-lora-lr1e-3/"
author: Eric Sunu
ai-use: "Claude ran the runs, filled in the measured numbers and wrote every sentence as a stand-in so nobody is blocked; Eric rewrites them in his own words and checks each number against eval/results/"
---

# LoRA on whisper-small needs a learning rate near 1e-3, 100 times M3's 1e-5; at 1e-4 it was 0.021 dev WER behind after 1,000 steps

**Question:** Why could M4 not reuse M3's learning rate of 1e-5? LoRA's B matrices start at zero and only 1.46% of whisper-small's weights train, so with a small rate each step changes the model very little. Which rate lets LoRA learn in the steps we can afford?

**Options compared and how:** three LoRA runs (rank 32, alpha 64, on `q_proj`, `v_proj`), 1,000 steps each with 125 warm-up steps (M3's one-eighth ratio), 16 clips per step, on the same L40S. Judged on dev WER over the same 200 dev clips; the test set was not used, so it stays a fair final judge.

| Learning rate | Dev WER, step 500 | Dev WER, step 1,000 |
|---|---|---|
| 1e-4 | 0.2260 | 0.2220 |
| 5e-4 | 0.2101 | 0.2011 |
| 1e-3 | 0.2114 | 0.2008 |
| M3, full fine-tune at 1e-5, for reference (4,000-step schedule) | 0.2124 | 0.1995 |

**Winner and why:** 1e-3 went into the 4,000-step runs, but it was not a clear win over 5e-4: at step 1,000 they differ by 0.0003, about one word in the 200 dev clips. The clear finding is the 1e-4 row: it ended 0.021 behind 1e-3 (0.2220 against 0.2008), so a rate that is too low costs real accuracy. At 1e-3, LoRA was about level with M3 at the same step (0.2008 against 0.1995), though M3 was on its longer schedule.

**Limits:** These were 1,000-step runs with their own short schedule, not the 4,000-step one, so the order could change on a longer run. One seed each and only 200 dev clips, so the 5e-4 against 1e-3 difference could be noise. The rank 8 run reused the rate chosen at rank 32 without its own check.

Related: [[lora-vs-full-fine-tuning]], [[lora]]
