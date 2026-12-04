---
title: "M4: Whisper-small + LoRA on a Modal L40S, rank 32 and rank 8"
owner: Eric Sunu
issue: "#7"
pr: "#24"
ai-use: "Claude Code wrote the code, ran every Modal run and drafted all the text, including stand-ins for the learnings, Section B, the slide and this file; Eric chose the platform, approved each spend, and is rewriting the stand-ins in his own words"
---

# M4: Whisper-small + LoRA

## What changed

- **LoRA training** (`models/whisper_lora/finetune.py`): freezes Whisper, adds LoRA matrices on the query and value grids with `peft`, then runs M3's training loop (`models/whisper_full/finetune.py`) unchanged, so the two models differ only in what is trained. Options `--rank`, `--alpha`, `--targets`. Test: `tests/test_whisper_lora.py` (only the adapters train; an untrained adapter changes nothing).
- **Modal app** (`models/whisper_lora/modal_app.py`): copies AfriSpeech-200 to a Modal Volume once, runs a same-machine trial of M3's and M4's scripts, and trains, predicts and scores on an L40S. It stops at once if torch sees no GPU, keeps every log as proof, and its time limits cap each run's cost.
- **Decisions:** 0014 (`peft`), 0015 (train M4 on a Modal L40S paid from Eric's own account).
- **Results** (same 1,000 test clips and scorer as every model):

  | Run | WER | Weights trained | Cost |
  |---|---|---|---|
  | **LoRA rank 32, 4,000 steps** | **0.174** | 3,538,944 | 1.92 USD |
  | LoRA rank 8, 4,000 steps | 0.185 | 884,736 | 2.04 USD |
  | M3 full fine-tune, for reference | 0.156 | 241,734,912 | 0 USD (Kaggle) |

  Plus a same-machine trial and a learning-rate check on dev only. M4 spent 5.20 USD in all on Modal (`docs/gpu-log.md`).

## AI use in detail

- **What AI did** (Claude Code): wrote the LoRA wrapper, its test and the Modal app; rehearsed the Modal functions on the Mac; ran every Modal run through the Modal command-line tool; wrote the plan, decisions 0014 and 0015, the run records and GPU-log rows; drafted the learnings, Section B, the slide and this change file as stand-ins (marked in each file's ai-use line) so the report is not blocked.
- **What Eric did himself** (stand-in, Eric to confirm): chose to train on a Modal L40S after the Kaggle queue, paid from his own account (decision 0015); agreed the plan's choices (same base model and data as M3, rank 32 as the headline, rank 8 as the comparison); approved each run and its cost before it started; arranged with Joseph to keep the adapters on the team Drive. Still to do: rewrite the learnings, Section B and the slide in his own words.
- **How Eric checked the AI's part** (stand-in, not yet done): Eric still has to read the code and decisions 0014 and 0015, check the numbers against `eval/results/`, and explain them back. Joseph re-scored the M4 predictions himself and got the same numbers (comment on PR #24).

## Produced

- Learnings: `learnings/lora-vs-full-fine-tuning.md`, `learnings/lora-rank-8-vs-32.md`, `learnings/lora-needs-a-learning-rate-near-1e-3.md`, `learnings/lora-is-not-faster-when-the-cpu-feeds-the-gpu.md`, `learnings/rehearse-a-cloud-run-on-the-laptop-first.md`
- Decisions: `docs/decisions/0014-peft-for-lora.md`, `docs/decisions/0015-m4-on-modal-l40s.md`
- Results: `eval/results/m4-whisper-small-lora-r32/`, `eval/results/m4-whisper-small-lora-r8/`, `eval/results/m4-lora-lr1e-4/`, `eval/results/m4-lora-lr5e-4/`, `eval/results/m4-lora-lr1e-3/`, `eval/results/m4-trial/`
- Section B and slide: `report/drafts/m4-whisper-lora.md`
