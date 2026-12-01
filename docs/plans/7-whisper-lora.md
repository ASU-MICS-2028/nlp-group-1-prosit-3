---
title: "M4: Whisper + LoRA"
owner: Eric Sunu
issue: "#7"
status: doing
ai-use: Claude drafted the plan and the M4 scripts; Eric reviews every step
---

# Plan for #7: Whisper + LoRA

## Goal

Fine-tune `whisper-small` by training only small LoRA adapters, then compare it with M3's full fine-tune (WER 0.156 at 4,000 steps, `eval/results/m3-whisper-small-afrispeech/`). The question for Ayamra: can LoRA get most of that accuracy for a fraction of the cost? So we measure WER and also trainable weights, GPU time, peak GPU memory and the size of the saved adapter.

## Steps

1. Plan, decision 0014 (`peft`) and decision 0015 (train on Modal).
2. Read `knowledge/lora.md`, `knowledge/peft.md`, the Prosit 1 LoRA notes and the Ghimire et al. paper (#16).
3. Code: `models/whisper_lora/finetune.py` adds LoRA and then runs M3's training loop unchanged, so the two models differ only in what is trained. Test: `tests/test_whisper_lora.py`. Smoke test on the Mac with `whisper-tiny` on a few dev clips.
4. Copy AfriSpeech-200 to a Modal Volume once (`modal_app.py::copy_data`). Trial on the L40S (`::trial`): 50 steps of M3's script and 60 of M4's on the same machine, so speed and memory are compared fairly.
5. Main run: rank 32 on `q_proj,v_proj`, 4,000 steps, learning rate 1e-3 (`::train`). Predict on the test set with `--fallback` and score.
6. If time and credit allow: a short learning-rate check and a rank 8 run.
7. Learnings, Section B subsection, slide segment, then `finish-task`.

## Held the same as M3, so the comparison is fair

Base model `whisper-small`; all 28 train files; 4,000 steps of 16 clips each; warmup 500; fp16; best checkpoint picked on 200 dev clips every 500 steps; decoding forced to English with `--fallback`; same test set and scorer.

Two differences, on purpose:
- **Learning rate**: M3 used 1e-5. LoRA starts its B matrices at zero and trains far fewer weights, so it needs a much higher rate (1e-3 in Liu et al. 2024).
- **Batch**: 16 clips × accumulate 1 instead of M3's 8 × 2. Each update still sees 16 clips; the L40S has the memory to take them in one go.

## Alternatives to compare

- **Rank**: 32 (Liu et al. 2024) against 8 (a quarter of the weights: 884,736 against 3,538,944, which is 0.37% against 1.46% of whisper-small's 241.7M).
- **Learning rate**: 1e-4, 5e-4 and 1e-3, compared on dev WER after a few hundred steps.
- **Where LoRA goes**: query and value only (`q_proj,v_proj`) against all four attention grids (more weights, slower).
- **Hardware**: Modal L40S against Modal A10 and Kaggle's free T4 (decision 0015).

What was actually run (1 Dec): rank 32 and 8, and the three learning rates (`eval/results/m4-*`). Not run: LoRA on all four attention grids, the A10 and the T4. The trial found the GPU busy 69% (M3's script) and 62% (LoRA) of the time, above the half-busy line, so every run stayed on the L40S (`eval/results/m4-trial/run.md`).

## Failure cases

- **Torch cannot see the GPU** (the locked torch needs a CUDA 13 driver). M3's script would quietly fall back to the CPU, so `modal_app.py` checks first and stops the run.
- **GPU waiting for the CPU**: M3's loop decodes audio on one core. The trial records how busy the GPU is every second; under half busy, we switch the main run to the cheaper A10.
- **Modal restarts the machine** (preemption): checkpoints sit on the Volume, and M3's script resumes from its last saved step.
- **Learning rate too high**: loss climbs or turns NaN. Watch `train_log.csv`; dev WER every 500 steps.
- **Adapters not learning**: WER stays near zero-shot (0.350). The Mac overfit test showed they can learn (loss 1.895 to 0.000 on one batch).
- **Clips over 30 s and hallucination**: same chunked pipeline as M3, and the same checks for answers much longer than the reference.
- **Network drop during the copy**: `snapshot_download` picks up where it stopped.

## GPU cost estimate

Modal, Eric's own account ($30 Starter credit, decision 0015). L40S 48 GB with 4 CPU cores and 32 GiB memory: about 2.40 USD an hour. Modal prices read on 2026-12-01.

| Run | Time (estimate) | USD (estimate) | Ceiling (time limit in the code) |
|---|---|---|---|
| Copy data (CPU only) | 20 to 40 min | 0.05 to 0.11 | 0.16 (1 h; it resumes if cut off) |
| Trial | 6 to 12 min | 0.24 to 0.48 | 0.64 (16 min) |
| Main run, 4,000 steps + predict | 0.7 to 1.2 h | 1.76 to 2.83 | 7.19 (3 h) |
| Learning-rate check (optional) | 12 to 22 min | 0.50 to 0.90 | |
| Rank 8 run (optional) | 0.7 to 1.2 h | 1.76 to 2.83 | |

Must-do (copy, trial, main run): 2.05 to 3.42 USD. Machine start-up (about a minute a run) comes on top of each ceiling. Everything: 4.31 to 7.15 USD. These are estimates until the trial measures real seconds per step; the main run is re-quoted after the trial. The Volume holds about 63 GB, inside Modal's free 1 TiB, and is deleted when M4 is done.

## Done when

- `eval/results/<run>/predictions.csv` and `run.md` exist for every run you report, and `scores.json` was produced by `uv run python -m common.score`
- Learnings written in `learnings/`, one finding per file, including the options that lost
- Section B subsection drafted (about half a page; length still pending, decision 0006) and your slide segment added
- Every GPU run logged in `docs/gpu-log.md`
- Change file in `docs/changes/` and PR merged
