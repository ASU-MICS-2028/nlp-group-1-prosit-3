---
title: Train M4 on a Modal L40S, paid from Eric's own account
status: Accepted
date: 2026-12-01
decided-by: Eric
ai-use: Claude compared GPUs and estimated costs; Eric chose the L40S
---

# 0015. Train M4 on a Modal L40S, paid from Eric's own account

## Context

M3 trained on Kaggle's free T4 (decision 0012). It worked, but each run waited about 4 hours in Kaggle's queue, and the T4 took about 2.25 s per step (9,015 s for 4,000 steps). Eric has 30 USD of Modal credit on his own account. Decision 0005 (a shared paid account) is still Proposed, with no provider or ceiling chosen.

One finding shaped the choice: M3's training loop decodes each audio clip on a single CPU core while the GPU waits. A faster GPU only helps until the CPU becomes the limit.

## Options considered

Modal prices read on 2026-12-01, per hour, GPU only:

- **Kaggle T4 (16 GB):** 0 USD, about 2.5 h per run plus the queue, 30 GPU hours a week.
- **Modal A10 (24 GB):** 1.10 USD. Cheapest paid option, but a slower GPU.
- **Modal L40S (48 GB):** 1.95 USD, about 2.40 USD with 4 CPU cores and 32 GiB memory. Fast, and enough memory for 16 clips in one batch.
- **Modal H100 (80 GB):** 3.95 USD. Most of that speed would be spent waiting for audio decoding.

## Decision

Train M4 on a Modal L40S with 4 CPU cores and 32 GiB memory. AfriSpeech-200 is copied once to a Modal Volume that every run shares. It is paid from Eric's own account, so no key is shared: the Modal token stays in Eric's home folder, never in the repo. As 0005 asks, each run's cost is estimated in the plan before it starts and logged in `docs/gpu-log.md` after it ends.

## Consequences

- Costs real money: about 2.30 to 3.63 USD for the must-do runs, inside the 30 USD credit (estimates in `docs/plans/7-whisper-lora.md`).
- No queue, so a run starts within minutes.
- M3 and M4 ran on different GPUs, so their times cannot be compared directly. The trial runs M3's unchanged script for 50 steps on the same L40S, which gives a fair speed and memory comparison.
- If the trial shows the GPU idle more than half the time, the main run moves to the cheaper A10.
- The Volume (about 63 GB) is deleted when M4 is finished.
