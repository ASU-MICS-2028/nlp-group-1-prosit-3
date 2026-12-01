---
title: "Modal trial: M3's script and M4's script, a few steps each on the same L40S"
model: openai/whisper-small (50 and 60 steps, effectively untrained)
owner: Eric Sunu
issue: "#7"
wer: "none (no test set prediction; 0.369 dev WER on 20 clips is a pipeline check only)"
gpu: Modal NVIDIA L40S (48 GB), 4 CPU cores, 32 GiB memory
cost: "0.10 USD (Modal billing report, app ap-MlriOu07VOVtu7gOeDIIfb)"
date: 2026-12-01
ai-use: Claude wrote the Modal app, ran the trial with the Modal command-line tool and wrote this record; Eric approved the hardware and the spend
---

# Modal trial: M3's script and M4's script, a few steps each on the same L40S

**Purpose:** before the 4,000-step LoRA run, check that the Modal setup works, and measure speed and memory for **both** methods on the **same** machine. M3 trained on Kaggle's T4, so its times cannot be compared with an L40S directly. This is **not** an accuracy result.

- **Modal app:** `ap-MlriOu07VOVtu7gOeDIIfb`, started with `modal run --detach models/whisper_lora/modal_app.py::trial` on 2026-12-01; machine log at 15:09:11 UTC, GPU monitor stopped at 15:11:41 UTC.
- **Code:** commit `034c27c` on branch `7-whisper-lora`. probe-full is Joseph's `models/whisper_full/finetune.py`, unchanged: `--model openai/whisper-small --batch 16 --accumulate 1 --steps 50 --eval-clips 0`. probe-lora is `models/whisper_lora/finetune.py` (rank 32, alpha 64, on `q_proj,v_proj`): the same options plus `--lr 1e-3 --steps 60 --eval-every 60 --eval-clips 20`.
- **Data:** all 28 train files, read from the Modal Volume.
- **Machine** (`machine.log`): NVIDIA L40S 48 GB, driver 620.70.06, 4 CPU cores. torch sees the GPU (`torch 2.15.0+cu132 cuda 13.2`).
- **Libraries** (`environment-*.json`): Python 3.13.3, torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0 (from `uv.lock`).

## What the logs show

| | probe-full (M3, all weights) | probe-lora (M4) | Proof |
|---|---|---|---|
| Weights trained | 241,734,912 (all) | 3,538,944 (1.46% of 241,734,912) | `stdout-probe-lora.log` (peft prints 1.44%: it divides by 245,273,856, the model plus the adapters) |
| Seconds per step, steps 10 to 40 | **0.40** | **0.40** | `train_log.csv` |
| GPU busy while training | 69% (21 s sampled) | 62% (22 s sampled) | `gpu-probe-*.csv`, one sample a second |
| Peak GPU memory | 17,106 MiB | 11,974 MiB | `gpu-probe-*.csv` |
| Saved `best` folder | 926M | 18M | `saved-size-*.log` (`du -sh`) |
| Dev check | none | WER 0.369 on 20 clips, 30 s (GPU busy 10%) | `train.log`, `gpu-probe-lora.csv` |

On Kaggle's T4, M3 took about 2.25 s per step (9,015 s for 4,000 steps, `eval/results/m3-whisper-small-afrispeech/`). The L40S runs the same script about 5.6 times faster.

## What it means

- **LoRA is not faster per step here.** Both scripts take 0.40 s. The GPU is idle about a third of the time in both, and more so with LoRA. That is consistent with one CPU core preparing the 16 clips for each step (the script decodes and resamples audio in the main loop) and the GPU waiting for it; we did not profile the CPU to prove it. LoRA lightens the GPU's work, but that does not shorten a step the GPU spends partly waiting.
- **LoRA needs 30% less GPU memory** at the same batch (11,974 against 17,106 MiB), consistent with Adam keeping its two extra numbers, and gradients, only for the 3.5 million trained weights (not measured separately; that alone does not account for the whole 5.1 GB gap).
- **The saved model shrinks from 926M to 18M.** Most of the 18M is tokenizer files; the adapter itself is about 14 MB.
- **Stay on the L40S.** Decision 0015 said to switch the main run to an A10 if the GPU sat idle more than half the time. It was idle about a third of the time.

Limits: 50 and 60 steps only, with the first 10 left out (cold reads). nvidia-smi memory includes the CUDA context and PyTorch's cache, the same for both. These are short-window peaks: the full 4,000-step LoRA run reached 12,828 MiB (`m4-whisper-small-lora-r32/`), and M3's full-run peak on the L40S was not measured, so the 30% compares like with like but both numbers are lower bounds. Learning rates were still in warm-up, so the losses say nothing about learning.

## Harmless warnings in the logs

- `lr_scheduler.step() before optimizer.step()`: with fp16, the first step is skipped while the gradient scale calibrates. Normal, as in M3.
- `unauthenticated requests to the HF Hub`: the mirror is public; a token would only raise rate limits.
- `max_new_tokens (=440) and max_length (=448)`: Joseph's dev check sets both; `max_new_tokens` wins.
