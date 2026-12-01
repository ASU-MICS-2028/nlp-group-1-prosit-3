---
title: "LoRA learning-rate check: 1e-3, 1,000 steps, dev WER only"
model: openai/whisper-small + LoRA rank 32, alpha 64, on q_proj and v_proj
owner: Eric Sunu
issue: "#7"
wer: "no test WER (dev only, by design); dev WER 0.2008 on 200 clips at step 1,000"
gpu: Modal NVIDIA L40S (48 GB), 4 CPU cores, 32 GiB memory
cost: "0.37 USD (Modal billing report, app ap-RZ1sKD8Yr1VbbgT4gbCofp)"
date: 2026-12-01
ai-use: Claude ran the check with the Modal command-line tool and wrote this record; Eric approved the runs
---

# LoRA learning-rate check: 1e-3, 1,000 steps, dev WER only

**Purpose:** one of three short runs (learning rates 1e-4, 5e-4 and 1e-3) to choose the learning rate for the 4,000-step LoRA runs. The choice is made on dev WER only. The test set is not touched, so it stays a fair final judge.

- **Command:** `modal run --detach models/whisper_lora/modal_app.py::train --name lora-lr1e-3 --flags="--lr 1e-3 --steps 1000 --warmup 125" --no-predict`, at commit `1b24bf3`. Everything else as in the main run: whisper-small, all 28 train files, 16 clips per step, fp16, dev check on the same 200 clips every 500 steps.
- **Warm-up of 125 steps** keeps M3's ratio (500 of 4,000 steps, one eighth) on the shorter schedule.
- **Machine:** NVIDIA L40S; GPU samples every 5 s from 15:16:59 to 15:25:59 UTC (`gpu-*.csv`).

| Measure | Value | Proof |
|---|---|---|
| Dev WER, step 500 | 0.2114 | `train_log.csv` |
| Dev WER, step 1,000 | 0.2008 | `train_log.csv` |
| Training session | 533 s, including two dev checks | `train.log` |
| Peak GPU memory | 12823 MiB | `gpu-*.csv` |
| Adapter file | 14,176,064 bytes | `adapter-size.log` |

All three checks side by side: 1e-4 reached 0.2220, 5e-4 reached 0.2011, 1e-3 reached 0.2008. The 4,000-step runs use 1e-3, the lowest dev WER, the rule set before the runs. 5e-4 is level with it (0.0003 is about one word in 200 clips); 1e-4 is clearly too low.
