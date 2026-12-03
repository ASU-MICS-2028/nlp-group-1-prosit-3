---
title: "[YOUR WORDS: one sentence: which learning rate suits LoRA on whisper-small, and how far off was the lowest one?]"
tags: [M4, whisper, lora, learning-rate]
source: "issue #7; eval/results/m4-lora-lr1e-4/, m4-lora-lr5e-4/, m4-lora-lr1e-3/"
author: Eric Sunu
ai-use: "Claude ran the three runs, filled in the measured numbers and wrote the prompts; Eric writes every sentence marked YOUR WORDS (still to come) and checks each number against eval/results/"
---

# [YOUR WORDS: same sentence as the title]

**Question:** [YOUR WORDS: why could M4 not simply copy M3's learning rate of 1e-5? Hint: LoRA's B matrices start at zero and only 1.46% of whisper-small's weights train.]

**Options compared and how:** three LoRA runs (rank 32, alpha 64, on `q_proj`, `v_proj`), 1,000 steps each with 125 warm-up steps (M3's one-eighth ratio), 16 clips per step, on the same L40S. Judged on dev WER over the same 200 dev clips; the test set was not used, so it stays a fair final judge.

| Learning rate | Dev WER, step 500 | Dev WER, step 1,000 |
|---|---|---|
| 1e-4 | 0.2260 | 0.2220 |
| 5e-4 | 0.2101 | 0.2011 |
| 1e-3 | 0.2114 | 0.2008 |
| M3, full fine-tune at 1e-5, for reference (4,000-step schedule) | 0.2124 | 0.1995 |

**Winner and why:** [YOUR WORDS: which rate went into the 4,000-step runs, and was it a clear win? Hint: 0.0003 is about one word in 200 clips. What does the 1e-4 row show?]

**Limits:** [YOUR WORDS: hints: 1,000-step schedule, not 4,000; one seed each; 200 dev clips; the rank 8 run reused the rate chosen at rank 32.]

Related: [[lora-vs-full-fine-tuning]], [[lora]]
