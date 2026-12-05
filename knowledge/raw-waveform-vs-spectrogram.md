---
title: wav2vec2 reads the raw waveform with a CNN; Whisper reads a mel spectrogram
tags: [asr, features, architectures, M2, M3]
source: knowledge/sources/baevski-2020-wav2vec2.md (§2, §4.2)
author: Alice Kare-Acquah
ai-use: Claude drafted from the paper; Alice checks it against §2 and §4.2 of the paper
---

# wav2vec2 reads the raw waveform with a CNN; Whisper reads a mel spectrogram

ASR models differ in what they take as input:

- **Whisper (M3, M4)** first turns audio into a [[mel-spectrogram]], a fixed, hand-designed time-by-frequency picture, and the model reads that.
- **wav2vec2 (M2)** takes the **raw waveform** (16,000 numbers per second). A small CNN *learns* its own features from it, outputting one vector every **20 ms**, each covering **25 ms** of audio.

So in wav2vec2 the feature extraction is learned during pre-training, not fixed by hand. During fine-tuning that CNN is **frozen**. The paper does not say why; a likely reason (our reading, not the paper's) is that it already extracts good features from pre-training, and freezing it saves memory and time.

**Example:** a 5-second AfriSpeech clip is 80,000 samples. wav2vec2's CNN turns it into about 250 vectors (one per 20 ms), which the Transformer then reads.

Related: [[mel-spectrogram]], [[cnn-is-cross-correlation]], [[contrastive-pretraining-on-masked-audio]], [[encoder-decoder]]
