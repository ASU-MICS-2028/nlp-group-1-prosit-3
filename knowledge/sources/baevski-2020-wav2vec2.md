---
title: "Baevski et al. 2020: wav2vec 2.0 learns speech from unlabelled audio, then needs very little transcribed audio"
source: "Alexei Baevski, Henry Zhou, Abdelrahman Mohamed and Michael Auli. 2020. wav2vec 2.0: A framework for self-supervised learning of speech representations. In Advances in Neural Information Processing Systems 33 (NeurIPS 2020). arXiv:2006.11477 (open access)"
author: Alice Kare-Acquah
ai-use: Alice read the paper and Claude drafted the note from the PDF and checked every number against Tables 1, 2, 4, 6, 9 and 10; Alice reviews
---

# Baevski et al. 2020: wav2vec 2.0


## In one paragraph
Speech recognisers usually need thousands of hours of transcribed audio, which most languages don't have. wav2vec 2.0 splits learning into two stages:
1. **Pre-training, with no labels:** the model listens to a lot of untranscribed audio and learns what speech sounds like by filling in hidden parts of it.
2. **Fine-tuning, with labels:** one small output layer is added and trained with CTC on a little transcribed audio.

With only **10 minutes** of transcribed speech (plus a language model) it reaches 4.8 / 8.2 WER on LibriSpeech test-clean / test-other. With **1 hour** it beats the previous best system trained on 100 hours.

## The model (§2, Figure 1)

| Part | What it does |
|---|---|
| **CNN feature encoder** | Reads the **raw waveform** (no spectrogram) and outputs one vector every 20 ms, each covering 25 ms of audio. Seven conv blocks, 512 channels |
| **Transformer** | Reads all the vectors together, so each sound is seen in context. Uses a convolution for position instead of fixed positional embeddings |
| **Quantizer** | Snaps each CNN vector to a "sound code" from a learned codebook (2 groups × 320 entries). Used only as the **answers** during pre-training |

Two sizes: **Base**, 12 blocks, width 768, **95M** parameters; **Large**, 24 blocks, width 1,024, **317M** parameters.

## Stage 1: Pre-training, with no labels (§3.1–3.2, §4.2)
1. **Mask** about **49%** of the CNN vectors. Each masked span starts as 10 steps (M = 10, about 200 ms); because spans overlap, the masked stretches average about 15 steps (about 300 ms).
2. For each masked step, the Transformer must pick the **true sound code** out of the true one plus **100 decoys** taken from other masked steps of the same clip. This is the **contrastive loss**.
3. A small **diversity loss** (weight 0.1) pushes the model to use all its codes.
4. **Data:** 960 h of LibriSpeech audio (LS-960) or 53.2k h of LibriVox audio (LV-60k), transcripts thrown away.
5. **Cost:** 64 V100 GPUs for 1.6 days (Base); 128 V100s for 2.3–5.2 days (Large).

## Stage 2: Fine-tuning, with labels (§3.3, §4.3, Appendix B)
- Add one **randomly initialised linear layer** that outputs characters (29 tokens plus a word boundary). Train with **CTC**.
- The **CNN stays frozen**; the paper does not say why. For the first 10k updates only the output layer trains, then the Transformer too.
- Adam, learning rate 2e-5 or 3e-5 (1e-4 for Base on 960 h). Warm up for 10% of updates, hold for 40%, decay linearly for the rest.
- SpecAugment-style **masking of time steps and channels** during fine-tuning, plus LayerDrop, both to delay overfitting.
- Updates (Table 6): from 12k (10 min) to 320k (960 h).
- Checkpoint and settings picked on **dev-other**, over 3 seeds.
- Decoding: beam search with a 4-gram or Transformer **language model (LM)**.

## Results (WER %, LibriSpeech test-clean / test-other)

**Little labelled data, with and without an LM** (Table 1 and Table 9; Large model pre-trained on LV-60k):

| Labelled data | No LM | Transformer LM |
|---|---|---|
| 10 min | 40.2 / 38.7 | **4.8 / 8.2** |
| 1 h | 17.2 / 20.3 | 2.9 / 5.8 |
| 10 h | 6.3 / 10.0 | 2.6 / 4.9 |
| 100 h | 3.1 / 6.3 | 2.0 / 4.0 |

**Base model** (pre-trained on LS-960), the size we can afford, without an LM (Table 9): 46.9 / 50.9 at 10 min, 24.5 / 29.7 at 1 h, 11.1 / 17.6 at 10 h, 6.1 / 13.3 at 100 h.

**Base fine-tuned on all 960 h, without an LM** (Table 10): **3.4 / 8.5**. This is the published `wav2vec2-base-960h` checkpoint that M2 starts from.

**Key comparisons:**
- **100 h labelled:** previous best (noisy student) 4.2 / 8.6, against 2.3 / 5.0 for Large pre-trained on LS-960, a like-for-like setup. That is a 45% / 42% relative cut.
- **1 h labelled** (Large, LS-960) scores 3.9 / 7.6, still better than that 100-hour system.
- **All 960 h labelled** (Table 2): 1.8 / 3.3. The same Large architecture trained **from scratch** gets 2.1 / 4.6, so pre-training helps even when labels are plentiful.
- **TIMIT phonemes** (Table 3): 8.3 test PER, the best result at the time.

**Ablation** (Table 4, average dev WER over 3 seeds): continuous inputs with quantized targets scored **7.97**, the best. Continuous/continuous scored 8.58, quantized inputs with continuous targets 11.18, and quantized/quantized 12.18. The model should see the full vectors but predict the codes. With continuous targets the task is too easy, because the model can match speaker and background details instead of the speech itself.

## The authors' conclusions
- Pre-training on unlabelled audio makes speech recognition possible with **very little labelled data**, which matters for the thousands of languages without big transcribed corpora.
- It also sets a new best result on full LibriSpeech.
- They expect gains from a seq2seq decoder and word-piece vocabulary, instead of CTC over characters.

## Limits (ours, reading it)
- **Clean audiobooks only:** LibriSpeech is read American and British English. No accented, clinical or noisy hospital speech.
- **English-only pre-training:** the model has never heard African-accented English before fine-tuning.
- **The headline numbers need an LM:** without one, results are 5–10 times worse at 10 min and 1 h of labels, but the gap shrinks as labels grow: 2.4 times at 10 h and 1.5 times at 100 h (Large, test-clean, Tables 1 and 9).
- **Settings chosen on dev-other**, which is fair, but the compute (8–24 V100s for fine-tuning) is far beyond ours.

## What it means for us
- **M2 (Alice):** this paper is the M2 recipe. M2 starts from `wav2vec2-base-960h`, the Base model already fine-tuned with CTC on all 960 h of LibriSpeech, so it **keeps that letter layer** instead of adding a new one: M2's run 2 showed that a new layer stalls on blanks. Freeze the CNN and fine-tune with CTC. **Base** (95M) fits a Kaggle T4; Large (317M) may not.
- **Expect no-LM numbers:** M2 will most likely decode greedily without an LM. Use Table 10 (BASE, LS-960 labelled, no LM: 3.4 / 8.5) as the guide, not Table 1, and expect AfriSpeech to be harder than LibriSpeech.
- **Options to compare in #5:** Base against Large, and an English-only checkpoint against a multilingual one. The multilingual XLS-R comes from a later paper, not this one.
- **M1 against M2:** both use CTC, so the comparison isolates what **pre-training plus a Transformer** adds over a BiLSTM trained from scratch.
- **Section A:** with [[fine-tuning-whisper-small-halves-wer]] and the Liu et al. note, this is evidence that pre-trained models adapt with hours, not thousands of hours, of labels.

Related: [[ctc]], [[self-supervised-pretraining]], [[contrastive-pretraining-on-masked-audio]], [[raw-waveform-vs-spectrogram]], [[ctc-leans-on-a-language-model-when-labels-are-few]], [[mel-spectrogram]], [[cnn-is-cross-correlation]], [[liu-2024-whisper-fine-tuning]]
