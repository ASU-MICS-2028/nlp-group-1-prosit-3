---
title: Greedy character-level CTC spells phonetically, leaving WER 2.5x higher than CER
tags: [M1, ctc, error-analysis]
source: "issue #4; eval/results/m1-bilstm3-h256-sub/predictions.csv; eval/results/m1-bilstm4-h512-sub-specaug/predictions.csv; eval/results/m3-whisper-small-afrispeech/predictions.csv"
author: Bernard Marfo
ai-use: Antigravity extracted real test-set examples from the committed predictions.csv files and drafted this note; Bernard reviewed the examples and numbers
---

# Greedy character-level CTC spells phonetically, leaving WER 2.5x higher than CER

**Question:** Why does a from-scratch BiLSTM + CTC model get roughly 80% of characters right yet still get half of all words wrong?

**Options compared and how:** Comparing corpus CER vs. WER across both M1 runs and M3 fine-tuned Whisper on the same 1,000 test clips (`common/test_set.csv`), alongside real clinical and general test transcriptions:

| Model | Overall CER | Overall WER | WER / CER ratio |
|---|---:|---:|---:|
| M1 Run 1 (`3L x 256`, greedy CTC) | 0.252 | 0.612 | 2.43x |
| M1 Run 2 (`4L x 512 + SpecAug`, greedy CTC) | 0.198 | 0.496 | 2.50x |
| M3 `whisper-small` fine-tuned 4k (encoder-decoder) | 0.071 | 0.156 | 2.20x |

**Real test-set juxtapositions (`common/test_set.csv` vs. committed `predictions.csv`):**

1. **Clinical (`ijaw`, `0807ca3e-.../35e5a5f2...`):**
   - **Reference:** `he was then transferred to the icu for further stabilization`
   - **M1 Run 1 (WER 0.70):** `he was ten trae swrptothy arsiin for thestis redlagh`
   - **M1 Run 2 (WER 0.40):** `he was ten transer to the icu for furter stigiaiation`
   - **M3 Whisper fine-tuned (WER 0.00):** `he was then transferred to the icu for further stabilization`

2. **Clinical drug names (`angas`, `06e98541-.../a0e9d73e...`):**
   - **Reference:** `lopressor and digoxin held today dt low hr`
   - **M1 Run 1 (WER 0.75):** `logrsor and i osn nartoday at low h`
   - **M1 Run 2 (WER 0.62):** `slgro and di wsng nin today at low hr`
   - **M3 Whisper fine-tuned (WER 0.12):** `lopressor and digoxin held today at low hr`

3. **General (`eggon`, `089e33a4-.../90a6be25...`):**
   - **Reference:** `idowu appealed to the lagos state government to enforce the law banning okada riders in the state`
   - **M1 Run 1 (WER 0.53):** `dough appualed to the ligal stane goverment to enforce the low mbanning ukarda riders in the strate`
   - **M1 Run 2 (WER 0.41):** `edou ape pealed to the lagos stane government to enforcte the la baning okada riders in the state`
   - **M3 Whisper fine-tuned (WER 0.00):** `idowu appealed to the lagos state government to enforce the law banning okada riders in the state`

**Winner and why:** An autoregressive decoder (Whisper) wins sharply on word accuracy because it predicts each token conditioned on previous words and brings a huge English + medical spelling prior. Greedy character-level CTC assumes frames are conditionally independent given the BiLSTM hidden states, so it writes plausible-sounding phonetic approximations (`transer`, `furter`, `baning`, `stigiaiation`) where a single dropped or swapped letter marks the entire word wrong — and on rare drug names (`lopressor`, `digoxin`) a missing language prior makes recovery nearly impossible.

**Limits:** We did not add an external n-gram language model with CTC beam search, which would fix common spelling errors (such as `furter` -> `further`) and narrow the WER/CER gap, though it still would not add pretrained acoustic knowledge for rare medical vocabulary.

Related: [[m1-specaugment-and-capacity-cut-rnn-wer]], [[m1-from-scratch-rnn-trails-pretrained-transformers]], [[ctc]], [[word-error-rate]]
