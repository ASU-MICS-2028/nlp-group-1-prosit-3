---
title: Sampling rate sets the Nyquist frequency limit, and frame subsampling shrinks long audio sequences for RNNs
tags: [asr, features, M1]
source: knowledge/sources/jurafsky-martin-ch15-17-asr.md
author: Bernard Marfo
ai-use: Antigravity drafted this note from Jurafsky & Martin §15.5 and §16.2 and M1's Conv2d frontend; Bernard reviewed it
---

# Sampling rate sets the Nyquist frequency limit, and frame subsampling shrinks long audio sequences for RNNs

Before an ASR model sees speech, continuous sound is converted into discrete numbers in three steps (Jurafsky & Martin §15.5: sampling and windowing; §16.2: strided convolutions):

1. **Sampling rate & Nyquist limit:** Sampling at rate $f_s$ can only capture frequencies up to $f_s / 2$ (the **Nyquist frequency**). Standard 16 kHz audio preserves speech frequencies up to 8 kHz (enough for fricatives like *s* and *f*), while 8 kHz telephony cuts off at 4 kHz. All models in Prosit 3 resample audio to a single rate (`16 kHz` mono in `common/data.py`) so mismatched microphones do not shift frequencies.
2. **Short-time windowing:** Audio is sliced into overlapping **25 ms windows** stepping every **10 ms** (`N_FFT=400`, `HOP_LENGTH=160` at 16 kHz), producing 100 mel-spectrogram frames per second.
3. **Time subsampling:** At 100 frames/second, a 20-second clip has 2,000 steps — slow for an RNN and far longer than the ~200 characters in its transcript. Applying two stride-2 `Conv2d` layers before the BiLSTM reduces time by **4x** (40 ms/frame, 25 frames/second), cutting RNN compute by ~4x while still keeping $T \ge U$ so CTC can align every character.

**Example:** In M1 (`models/rnn_ctc/model.py`), two stride-2 `Conv2d` + `BatchNorm2d` + `ReLU` layers shrink an 80-band spectrogram from `(T, 80)` to `(T/4, 20 × 32)` before the BiLSTM, enabling 20–25 full epochs across 57,819 AfriSpeech-200 clips on a single Kaggle T4.

Related: [[mel-spectrogram]], [[asr-challenges]], [[cnn-is-cross-correlation]], [[jurafsky-martin-ch15-17-asr]]
