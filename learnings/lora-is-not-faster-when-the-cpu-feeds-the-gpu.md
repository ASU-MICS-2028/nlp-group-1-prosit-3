---
title: "On the same L40S, LoRA was no faster than full fine-tuning (0.40 seconds per step each), and the GPU sat idle about a third of the time"
tags: [M4, whisper, lora, speed, gpu]
source: "issue #7; eval/results/m4-trial/"
author: Eric Sunu
ai-use: "Claude ran the trial, filled in the measured numbers and wrote every sentence as a stand-in so nobody is blocked; Eric rewrites them in his own words and checks each number against eval/results/m4-trial/"
---

# On the same L40S, LoRA was no faster than full fine-tuning (0.40 seconds per step each), and the GPU sat idle about a third of the time

**Question:** Liu et al. (2024) found LoRA trained 5.6 times faster than full fine-tuning on Whisper-large-v2. Does LoRA also train faster for whisper-small on our setup? If not, why not?

**Options compared and how:** Joseph's M3 script (every weight trained) and M4's script (LoRA rank 32 on `q_proj`, `v_proj`), each run for a few steps on the **same** Modal L40S, same data, 16 clips per step. Speed from steps 10 to 40 (`train_log.csv`); GPU use from `nvidia-smi` once a second (`gpu-probe-*.csv`).

| Option | Seconds per step | GPU busy while training | Peak GPU memory |
|---|---|---|---|
| Full fine-tune (M3 script), L40S | 0.40 | 69% | 17,106 MiB |
| LoRA rank 32 (M4 script), L40S | 0.40 | 62% | 11,974 MiB |
| Full fine-tune (M3 script), Kaggle T4, for reference | 2.25 (9,015 s / 4,000) | not recorded | not recorded |

Memory here is the peak over the trial's 50 to 60 steps; the full LoRA run reached 12,828 MiB.

**Winner and why:** Neither is faster: both took 0.40 seconds per step. The GPU was busy only 62 to 69% of the time. For every step, `clips()` decodes and resamples 16 clips with `librosa` on one CPU core, and `make_batch` turns them into spectrograms, while the GPU waits. Equal step times plus an idle GPU are consistent with the CPU setting the pace, but we did not measure the CPU, so this is not proved. LoRA does save GPU work and memory (11,974 against 17,106 MiB, 30% less), most likely because it keeps no gradients or optimizer state for the frozen weights. But a shorter GPU part cannot shorten the step while the GPU is already waiting for data.

**Limits:** Only 50 and 60 steps were timed. `nvidia-smi` memory includes PyTorch's cache, so it overstates what the model needs. With several CPU workers preparing audio in parallel, the GPU would become the limit and LoRA could pull ahead; we did not test that.

Related: [[lora-vs-full-fine-tuning]], [[lora]], [[peft]]
