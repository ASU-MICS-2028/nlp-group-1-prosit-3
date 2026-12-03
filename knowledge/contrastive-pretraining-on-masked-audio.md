---
title: wav2vec2 pre-trains by hiding parts of the audio and picking the true hidden sound out of 100 decoys
tags: [asr, pre-training, M2]
source: knowledge/sources/baevski-2020-wav2vec2.md (§3.1–3.2)
author: Alice Kare-Acquah
ai-use: Claude drafted from the paper; Alice checks it against §3 of the paper
---

# wav2vec2 pre-trains by hiding parts of the audio and picking the true hidden sound out of 100 decoys

Transcribed audio is scarce, but untranscribed audio is plentiful. wav2vec2 learns from audio alone with a **multiple-choice quiz**:

1. A CNN turns the audio into one vector every 20 ms.
2. About **half** of those vectors are hidden (masked), in spans of about 300 ms.
3. For each hidden spot, the Transformer must pick the **true sound** from a list of it plus **100 decoys** taken from elsewhere in the same clip.
4. The **contrastive loss** rewards it for being close to the true answer and far from the decoys.

The answers come from the audio itself, so nobody has to label anything. This is [[self-supervised-pretraining]] applied to sound. BERT does the same with hidden words, but BERT **predicts** the word, while wav2vec2 **chooses** among candidates.

**Example:** in a clip of "the patient has a fever", the 300 ms covering "fe" is hidden. The model sees "the patient has a ___ver" and must pick the real "fe" sound out of 100 other sounds from that same clip.

Related: [[self-supervised-pretraining]], [[ctc]], [[raw-waveform-vs-spectrogram]]
