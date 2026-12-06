---
title: "BiLSTM + CTC (hidden 512) decoded with a word 4-gram language model"
model: Bernard's M1 Run 2 checkpoint (4 layers, hidden 512, 23.7M params), unchanged; pyctcdecode beam search + KenLM word 4-gram
owner: Joseph Etse
issue: "#36"
wer: "0.342"
gpu: Modal, NVIDIA L4 (decoding only, no training)
cost: "about 2 USD (estimate, all attempts)"
date: 2026-12-06
ai-use: Claude wrote the Modal script and ran it; Joseph chose the experiment and its scope; the greedy re-run reproducing 0.496 is the check
---

# BiLSTM + CTC (hidden 512) + word 4-gram language model

Tests limitation (4) of the M1 write-up: greedy CTC has no language model, so it spells phonetically. Only the decoding changes; the acoustic model is Bernard's checkpoint (`best.pt`, SHA-256 `2012B529…3DC8`, as recorded in `../m1-bilstm4-h512-sub-specaug/run.md`).

- **Language model:** KenLM word 4-gram (modified Kneser-Ney, `lmplz -o 4 --discount_fallback`) over the normalized AfriSpeech-200 **train** transcripts only: 57,819 sentences, 58,846 unigrams, 442,714 bigrams, 740,782 trigrams, 803,636 4-grams (`lmplz.log`, `lmplz-export.log`). Kept in the team Drive, `prosit 3/models/m1-bilstm4-h512-lm4/lm4.arpa.gz` (22.8 MB, SHA-256 `3b8b6944…e5a9`).
- **Decoder:** pyctcdecode 0.5.0, beam width 64, score = log P_CTC + α log P_LM + β · words. Labels in the checkpoint's order: blank, space, a–z, 0–9, `'`.
- **Tuning on dev only:** 15 (α, β) pairs on the first 500 dev clips; best α = 0.5, β = 0 (dev WER 0.3465 vs greedy 0.4921). Grid in `summary.json`.
- **Test, decoded once** with the chosen pair, scored with `common.score` (`scores.json`, `stdout-score.log`).
- **Setup check:** greedy decoding of the same checkpoint in the same container gives test WER 0.4957, matching Bernard's 0.496 (`greedy-check/`).
- **Leakage check:** 121 of the 1,000 test sentences also appear verbatim in the train transcripts. The gain holds on the other 879 (`run.log`).
- **Code:** `models/rnn_ctc/lm_decode_modal.py`. Five failed attempts (package clash, KenLM binary in Modal's sandbox, pyctcdecode worker pool, network drop) are kept in `attempts/`.

## Results on the 1,000-clip test set

| Slice | Greedy (Bernard) | + 4-gram LM |
|---|---:|---:|
| **Overall WER** | 0.496 | **0.342** |
| Overall CER | 0.198 | 0.174 |
| Clinical WER (n=500) | 0.445 | 0.298 |
| General WER (n=500) | 0.533 | 0.373 |
| Test sentences not in LM text (n=879) | 0.496 | 0.352 |
| Test sentences in LM text (n=121) | 0.493 | 0.275 |
| Hausa (n=35) | 0.440 | 0.276 |
| Igbo (n=49) | 0.494 | 0.339 |
| Swahili (n=90) | 0.490 | 0.330 |
| Yoruba (n=100) | 0.509 | 0.371 |
| Zulu (n=34) | 0.594 | 0.445 |

## Examples

| Reference | Greedy | + LM | Fine-tuned Whisper (M3) |
|---|---|---|---|
| He was then transferred to the ICU for further stabilization. | he was ten transer to the icu for furter stigiaiation | he was then transfer to the icu for further stabilization | He was then transferred to the ICU for further stabilization . |
| Lopressor and Digoxin held today dt low HR. | slgro and di wsng nin today at low hr | soro and i was in today at low hr | Lopressor and digoxin held today at low HR. |

The LM fixes words the RNN nearly heard; it cannot recover words it heard badly (the drug names in row 2).
