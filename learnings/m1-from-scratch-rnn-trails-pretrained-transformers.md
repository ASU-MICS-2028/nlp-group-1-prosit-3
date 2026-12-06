---
title: A tuned BiLSTM trained from scratch (WER 0.496) still trails every pretrained transformer on AfriSpeech-200
tags: [M1, rnn, transformers, recommendation]
source: "issue #4; eval/results/m1-bilstm4-h512-sub-specaug/; eval/results/m2-wav2vec2-base-960h-keephead/; eval/results/m3-whisper-small-afrispeech/; eval/results/m4-whisper-small-lora-r32/"
author: Bernard Marfo
ai-use: Antigravity assembled the cross-model numbers from each run's committed scores.json and drafted this note; Bernard reviewed the numbers and argument
---

# A tuned BiLSTM trained from scratch (WER 0.496) still trails every pretrained transformer on AfriSpeech-200

**Question:** Should Ayamra follow the consultant's suggestion and build their hospital dictation system with an RNN trained on AfriSpeech-200, or adopt a pretrained transformer?

**Options compared and how:** Every model below was evaluated on the exact same 1,000 test clips (`common/test_set.csv`, 500 clinical + 500 general) using `uv run python -m common.score`:

| Model | Training regime | Params | GPU hours | Overall WER | Overall CER | Clinical WER | General WER |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 Run 1: BiLSTM + CTC (`3L x 256`) | From scratch (AfriSpeech-200) | 5.0M | 7.3 h (T4) | 0.612 | 0.252 | 0.567 | 0.645 |
| **M1 Run 2: BiLSTM + CTC (`4L x 512 + SpecAug`)** | **From scratch (AfriSpeech-200)** | **23.7M** | **9.3 h (T4)** | **0.496** | **0.198** | **0.445** | **0.533** |
| M2: `wav2vec2-base-960h` + CTC | Self-supervised + 960 h + fine-tuned | 95M | 1.9 h (T4) | 0.373 | 0.157 | 0.412 | 0.345 |
| M3: `whisper-small` zero-shot | Pretrained 680k h (no AfriSpeech) | 244M | — | 0.350 | 0.204 | 0.389 | 0.322 |
| M4: `whisper-small` + LoRA (r=32) | Pretrained 680k h + PEFT | 244M (1.5% trained) | 0.8 h (L40S) | 0.174 | 0.080 | 0.219 | 0.141 |
| **M3: `whisper-small` full fine-tune (4k)** | **Pretrained 680k h + fine-tuned** | **244M** | **2.8 h (T4)** | **0.156** | **0.071** | **0.200** | **0.123** |

**Winner and why:** Pretrained fine-tuned Whisper wins decisively (`0.156` WER vs. `0.496` for the best RNN — more than **3x lower word error rate** in **one-third the GPU time**, 2.8 h vs. 9.3 h on the same Kaggle T4). Even after giving the BiLSTM a modern Conv2d + BatchNorm frontend, LayerNorm, SpecAugment, and 25 full epochs across AfriSpeech-200, it must learn acoustics, English spelling, and clinical terms entirely from ~180 hours of speech while stepping sequentially frame by frame. One notable detail: M1 actually scored better on clinical clips (`0.445`) than general clips (`0.533`) because AfriSpeech-200's training split is clinical-heavy, whereas pretrained Whisper brings broad general-English knowledge (`0.123` general WER).

**Limits:** Comparing M1 (from scratch) against M2–M4 (pretrained) bundles two factors together: architecture (recurrent vs. transformer) and pretraining data (0 hours vs. 960–680,000 hours). Our experiment directly answers Ayamra's practical engineering question ("train an RNN on AfriSpeech-200 vs. adapt an open pretrained transformer"), rather than isolating a from-scratch transformer trained only on AfriSpeech-200.

Related: [[m1-specaugment-and-capacity-cut-rnn-wer]], [[m1-ctc-cer-vs-wer-phonetic-spelling]], [[fine-tuning-whisper-small-halves-wer]], [[team-agrees-on-one-recommendation]]
