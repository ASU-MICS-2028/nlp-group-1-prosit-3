---
title: "Whisper-small + LoRA rank 8 on AfriSpeech-200 (4,000 steps, Modal L40S)"
model: openai/whisper-small, frozen, + LoRA rank 8, alpha 16, on q_proj and v_proj
owner: Eric Sunu
issue: "#7"
wer: "0.185"
gpu: Modal NVIDIA L40S (48 GB), 4 CPU cores, 32 GiB memory
cost: "2.04 USD (Modal billing report, app ap-hj602XwyKNCPGz8BSCvZWo)"
date: 2026-12-01
ai-use: Claude wrote the LoRA wrapper and Modal app, ran the run with the Modal command-line tool and wrote this record; Eric approved the run and reviews
---

# Whisper-small + LoRA rank 8 on AfriSpeech-200 (4,000 steps, Modal L40S)

**Rank comparison: a quarter of rank 32's weights.** Whisper-small stays frozen; only small LoRA matrices beside the query and value grids train. Everything else matches M3's 4,000-step full fine-tune (`eval/results/m3-whisper-small-afrispeech/`), except the learning rate, chosen on dev (`eval/results/m4-lora-lr*/`).

- **Command:** `modal run --detach models/whisper_lora/modal_app.py::train --name whisper-small-lora-r8 --flags="--lr 1e-3 --rank 8 --alpha 16"`, at commit `1b24bf3`. GPU samples every 5 s from 15:44:32 to 16:34:37 UTC (`gpu-*.csv`).
- **Settings:** all 28 train files; 4,000 steps of 16 clips (batch 16 × accumulate 1; M3 used 8 × 2); AdamW, learning rate 1e-3, 500 warm-up steps then linear decay; fp16; gradient clipping 1.0; seed 42; best checkpoint by WER on the same 200 dev clips, checked every 500 steps.
- **Prediction:** `models/whisper_full/zero_shot.py checkpoints/whisper-small-lora-r8/best --fallback` (M3's script, unchanged; it loads the base model plus the adapter), then `common.score`. `predict.log` names the folder `m3-whisper-small-lora-r8`: Joseph's scripts write `m3-`, and the Modal app renames the folder `m4-` at the end.
- **Libraries** (`environment-*.json`): Python 3.13.3, torch 2.15.0+cu132, transformers 5.24.0, peft 0.22.0.

## Results

| Measure | Value | Proof |
|---|---|---|
| Test WER (1,000 clips) | **0.1853** | `scores.json` |
| Test CER | 0.0855 | `scores.json` |
| Clinical / general WER | 0.2379 / 0.1469 | `scores.json` |
| By accent (30 or more test clips) | Hausa 0.197, Igbo 0.190, Swahili 0.129, Yoruba 0.179, Zulu 0.154 | `scores.json` |
| Clips with WER above 1 (loops) | 14 | `failure-checks.csv` |
| Clips with spoken punctuation not in the reference | 6 | `failure-checks.csv` |
| Weights trained | 884,736, which is 0.37% of whisper-small's 241,734,912 weights (peft prints 0.36% because it adds the adapters to the total: 242,619,648) | `stdout-train.log` |
| Adapter file | 3,558,936 bytes | `adapter-size.log` |
| Best dev WER | 0.185 at step 3,500 | `train.log` |
| Dev WER every 500 steps | 0.2293, 0.2373, 0.2117, 0.1938, 0.1948, 0.1908, 0.1852, 0.1948 | `train_log.csv` |
| Training | 2,103 s for 4,000 steps, including 8 dev checks | `train.log` |
| Prediction, 1,000 test clips with fallback | 878 s | `predict.log` |
| Peak GPU memory | 12,744 MiB, reached in the first minute of training and held to the end (PyTorch keeps freed GPU memory reserved); prediction, a separate process, used up to 3,194 MiB | `gpu-*.csv` |
| GPU busy, whole run | 45% on average | `gpu-*.csv` |
| GPU time and cost | 0.83 h, 2.04 USD | Modal billing report |

Against M3 (whisper-small, every weight trained, test WER 0.1557) and zero-shot whisper-small (0.3502): this run is 2.96 WER points behind M3, and recovers 84.8% of the improvement full fine-tuning made over zero-shot ((0.3502 - 0.1853) / (0.3502 - 0.1557)).

Limits: one seed; the dev check uses 200 clips; the learning rate was chosen at rank 32 on 1,000-step runs. M3 trained on a Kaggle T4, so its time is not comparable with this run's; `eval/results/m4-trial/` compares the two scripts on the same L40S.

## Harmless warnings in the logs

- `lr_scheduler.step() before optimizer.step()`: fp16 skips the first step while the gradient scale calibrates, as in M3.
- `unauthenticated requests to the HF Hub` and `chunk_length_s is very experimental`: the same as in M3's runs.
