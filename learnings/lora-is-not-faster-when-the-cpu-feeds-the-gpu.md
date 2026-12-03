---
title: "[YOUR WORDS: one sentence: on the same L40S, how did LoRA's speed per step compare with full fine-tuning, and why?]"
tags: [M4, whisper, lora, speed, gpu]
source: "issue #7; eval/results/m4-trial/"
author: Eric Sunu
ai-use: "Claude ran the trial, filled in the measured numbers and wrote the prompts; Eric writes every sentence marked YOUR WORDS (still to come) and checks each number against eval/results/m4-trial/"
---

# [YOUR WORDS: same sentence as the title]

**Question:** [YOUR WORDS: what did we want to know? Hint: Liu et al. 2024 found LoRA trained 5.6 times faster than full fine-tuning on Whisper-large-v2. Does that hold for whisper-small on our setup?]

**Options compared and how:** Joseph's M3 script (every weight trained) and M4's script (LoRA rank 32 on `q_proj`, `v_proj`), each run for a few steps on the **same** Modal L40S, same data, 16 clips per step. Speed from steps 10 to 40 (`train_log.csv`); GPU use from `nvidia-smi` once a second (`gpu-probe-*.csv`).

| Option | Seconds per step | GPU busy while training | Peak GPU memory |
|---|---|---|---|
| Full fine-tune (M3 script), L40S | 0.40 | 69% | 17,106 MiB |
| LoRA rank 32 (M4 script), L40S | 0.40 | 62% | 11,974 MiB |

Memory here is the peak over the trial's 50 to 60 steps; the full LoRA run reached 12,828 MiB.
| Full fine-tune (M3 script), Kaggle T4, for reference | 2.25 (9,015 s / 4,000) | not recorded | not recorded |

**Winner and why:** [YOUR WORDS: which is faster, and why? Hints: for every step, `clips()` decodes and resamples 16 clips with `librosa` on one CPU core, and `make_batch` turns them into spectrograms. What is the GPU doing while that happens? Careful: we measured equal step times and an idle GPU, not the CPU itself, so say "consistent with", not "proved". What does LoRA save on the GPU, and why does that not make the step shorter?]

**Limits:** [YOUR WORDS: what this does not show. Hints: only 50 and 60 steps; `nvidia-smi` memory includes PyTorch's cache; with more CPU workers preparing data in parallel, the GPU would become the limit and LoRA could pull ahead.]

Related: [[lora-vs-full-fine-tuning]], [[lora]], [[peft]]
