---
title: "[YOUR WORDS: one sentence with the headline: LoRA's test WER against full fine-tuning, and what it trains and saves]"
tags: [M4, whisper, lora, fine-tuning, cost]
source: "issue #7; eval/results/m4-whisper-small-lora-r32/, m3-whisper-small-afrispeech/, m3-whisper-small-zeroshot-fallback/, m4-trial/"
author: Eric Sunu
ai-use: "Claude ran the runs, filled in the measured numbers and wrote the prompts; Eric writes every sentence marked YOUR WORDS (still to come) and checks each number against eval/results/"
---

# [YOUR WORDS: same sentence as the title]

**Question:** [YOUR WORDS: the question M4 answers for Ayamra. Hint: can a hospital get most of M3's accuracy while training only a small part of the model, and what does it save?]

**Options compared and how:** the same whisper-small, the same 28 train files, 4,000 steps of 16 clips, the same 200-clip dev check, and the same test set and scorer (`common.score`). Learning rate: 1e-5 for full fine-tuning (M3), 1e-3 for LoRA (chosen on dev).

| Option | Test WER | Clinical | General | Weights trained | Saved model folder | Peak GPU memory, same L40S |
|---|---|---|---|---|---|---|
| whisper-small, zero-shot | 0.3502 | 0.3889 | 0.3220 | none | none | not measured |
| Full fine-tune (M3) | **0.1557** | 0.1998 | 0.1235 | 241,734,912 (all) | 926M | 17,106 MiB |
| LoRA rank 32 (M4) | 0.1743 | 0.2185 | 0.1420 | 3,538,944 (1.46%) | 18M (adapter 14,176,064 bytes) | 11,974 MiB |

Percentages are of whisper-small's own 241,734,912 weights (peft prints 1.44%, dividing by the model plus the adapters). Memory and folder sizes come from the same-machine trial (`eval/results/m4-trial/`): 50 to 60 steps each, so the memory figures are short-window peaks (the full LoRA run reached 12,828 MiB; M3's full-run peak on the L40S was not measured). The folder size is from `du -h`, which counts MiB: 926M is the same 967 MB (966,939,648 bytes) quoted elsewhere. Loops (clips with WER above 1) and spoken punctuation: zero-shot 45 and 347, M3 10 and 12, LoRA 13 and 10 (`failure-checks.csv`).

Time and money: LoRA's whole run (training, dev checks and prediction) took 0.80 GPU hours on the L40S, 1.92 USD. The trial ran both scripts at the same 0.40 s per step, so a full fine-tune on the same L40S would take about as long (see [[lora-is-not-faster-when-the-cpu-feeds-the-gpu]]). M3 itself took 2.8 GPU hours on a free Kaggle T4.

**Winner and why:** [YOUR WORDS: which wins on accuracy, and by how much? Hints: LoRA is 1.86 WER points behind and recovers 90.4% of full fine-tuning's gain over zero-shot ((0.3502 - 0.1743) / (0.3502 - 0.1557)). What does LoRA win instead? When would a hospital pick it? Think of several clinics, or one model per accent or specialty: 14 MB each instead of 967 MB.]

**Limits:** [YOUR WORDS: hints: one seed each; the learning rates differ on purpose; both trained 4,000 steps; M3's dev WER was still falling at step 4,000 (0.164 to 0.161), LoRA's had levelled off (0.1835 to 0.1832); both scripts ran at the same speed with the GPU often idle (consistent with one CPU core preparing the audio, not profiled), so LoRA's speed advantage (5.6 times in Liu et al. 2024, on a larger model) did not show.]

Related: [[lora-needs-a-learning-rate-near-1e-3]], [[lora-rank-8-vs-32]], [[fine-tuning-whisper-small-halves-wer]], [[lora]]
