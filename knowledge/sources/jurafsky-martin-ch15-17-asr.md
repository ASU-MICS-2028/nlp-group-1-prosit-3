---
title: "Jurafsky & Martin (3rd ed.) ch. 14-17: RNNs and LSTMs, Phonetics, Automatic Speech Recognition (CTC, Encoder-Decoder), and TTS"
source: "Daniel Jurafsky and James H. Martin. Speech and Language Processing (3rd ed. draft, open access at https://web.stanford.edu/~jurafsky/slp3/), Chapters 15-17 (mainly Ch. 16: Automatic Speech Recognition); also referenced in Lecture 12"
author: Bernard Marfo
ai-use: Antigravity drafted this source note from Jurafsky & Martin (3rd ed. draft) and aligned it with Prosit 3 and Lecture 12; Bernard checked the concepts against the course readings and M1 results
---

# Jurafsky & Martin (3rd ed.) ch. 15–17: Automatic Speech Recognition

*(Note on draft numbering: in the current 3rd edition draft on Stanford's SLP3 site, ASR is **Chapter 16**, preceded by phonetics and acoustic feature extraction in **Chapter 15** and followed by text-to-speech in **Chapter 17**. Older 2020–2022 drafts placed ASR in Chapter 26.)*

## In one paragraph

Chapter 16 of Jurafsky & Martin lays out the complete modern pipeline for Automatic Speech Recognition (ASR): turning a sampled acoustic waveform into log-mel filterbank frames (§15.5), mapping variable-length acoustic frames to text with either **Connectionist Temporal Classification (CTC)** or an **attention-based encoder-decoder**, decoding sequences with or without an external language model, and measuring accuracy with **Word Error Rate (WER)**. Chapter 15 explains the acoustic and phonetic foundations behind those features (sampling rate, Nyquist frequency, formants, spectrograms, mel scale), while Chapter 17 covers the reverse task — Text-to-Speech (TTS) — which is outside Ayamra's dictation brief (as the instructor noted in [[lecture-12]], "you are not generating speech, this is mostly Chapter 16").

## 1. Acoustic foundations & feature extraction (§15.5; strided convolutions in §16.2)

- **Sampling & quantization:** A microphone samples continuous air pressure at a fixed **sampling rate** (commonly **16 kHz** for broadband speech or **8 kHz** for narrowband telephony). By the **Nyquist theorem**, a signal sampled at $f_s$ can faithfully represent frequencies only up to $f_s / 2$ (8 kHz for 16 kHz audio; 4 kHz for 8 kHz audio — explaining the "Hz divided by 2" remark in [[lecture-12]]).
- **Windowing (frames):** Speech is non-stationary overall, but roughly stationary over short windows. Standard ASR slices audio into **25 ms windows** stepping every **10 ms** (100 frames/second), multiplied by a Hamming/Hann window to reduce edge artefacts.
- **Log-mel filterbank features:** Applying the Short-Time Fourier Transform (STFT) gives power across linear frequencies; passing it through triangular **mel-spaced filterbanks** (the book's Whisper example uses 128 bands; our M1 uses 80) and taking the logarithm compresses frequencies the way human hearing perceives pitch and loudness. See [[mel-spectrogram]] and [[speech-frame-subsampling-and-nyquist]].
- **Why models subsample frames:** At 100 frames/second, a 15-second clinical sentence has 1,500 frames while its transcript has ~150 characters. Putting strided convolutional layers (or pyramidal RNN layers) before the sequence encoder downsamples time by 2x–4x, speeding up training and improving alignment.

## 2. ASR task dimensions (Ch. 16.1)

Jurafsky & Martin classify ASR difficulty along the same axes covered in [[asr-challenges]]:
- **Vocabulary size:** small vocabularies (2 words for yes/no, 11 for digits) vs. large-vocabulary continuous speech recognition (LVCSR, 60,000+ words, plus open-ended clinical drug and pathology names).
- **Speaking style:** read speech (LibriSpeech audiobooks, clean and fluent) vs. spontaneous or dictated conversational speech (disfluencies, hesitations, spoken punctuation like "comma").
- **Channel, noise & speaker variation:** close-talking studio mics vs. noisy hospital wards, varied recording devices, and diverse regional accents.

## 3. Sequence models for ASR: RNNs, BiLSTMs, and Transformers (Ch. 14: §14.4 bidirectional RNNs, §14.5 the LSTM; Ch. 16 has no RNN content)

- **Simple RNNs:** Process frames one step at a time, updating hidden state $h_t = f(W x_t + U h_{t-1} + b)$. Because gradients multiply through $U$ at every step during Backpropagation Through Time (BPTT), plain RNNs suffer from **vanishing gradients** over long utterances (hundreds of audio frames) and cannot parallelise across time steps on GPUs.
- **LSTMs and BiLSTMs:** Add a **cell state** highway controlled by forget, add (input) and output gates (§14.5) so acoustic evidence persists across longer spans without vanishing ([[vanishing-gradients-and-lstm-gating]]). A **Bidirectional LSTM** runs forward and backward across the whole clip so each frame uses both left and right phonetic context (ideal for full-clip dictation, though unsuitable for zero-latency streaming).
- **Transformers in speech:** Replace sequential recurrence with self-attention across all frames in parallel, capturing long-range context in $O(1)$ sequential steps and scaling cleanly to self-supervised pretraining (`wav2vec 2.0`) or massive weak supervision (`Whisper`).

## 4. Mapping frames to text: CTC vs. Encoder-Decoder (§16.3 and §16.5)

Chapter 16 contrasts the two main end-to-end neural ASR architectures:

| Dimension | CTC (§16.5; Graves et al., 2006) | Attention Encoder-Decoder (§16.3; LAS / Whisper) |
|---|---|---|
| **Alignment** | Hard monotonic alignment via `<blank>` token + collapsing function $B(\pi)$ | Soft cross-attention weights between decoder states and encoder frames |
| **Training loss** | Sums probabilities of **all** valid frame-level paths collapsing to $Y$ via dynamic programming (forward-backward) | Autoregressive cross-entropy predicting $y_i$ given encoder states and previous tokens $y_{<i}$ |
| **Output independence** | Assumes frame outputs are conditionally independent given the encoder states (no internal LM) | Models $P(y_i \mid y_{<i}, X)$ directly — acts as a built-in language model |
| **Constraint** | Requires encoder output length $T \ge U$ (target length) | No hard $T \ge U$ constraint, but can hallucinate or enter repetition loops |
| **Decoding** | Greedy argmax (fast, phonetic errors) or beam search + external n-gram/neural LM | Beam search or temperature-fallback decoding |

See [[ctc]] and [[ctc-conditional-independence-vs-encoder-decoder]].

## 5. Evaluation: Word Error Rate and significance (Ch. 16.6)

- **WER** aligns hypothesis $H$ to reference $R$ by minimum word edit distance (Levenshtein dynamic programming):
  $$\text{WER} = \frac{S + D + I}{N}$$
  where $S$ = substitutions, $D$ = deletions, $I$ = insertions, and $N$ = total reference words. Because insertions are unbounded, **WER can exceed 1.0 (100%)** (as seen in Whisper zero-shot repetition loops).
- **Character Error Rate (CER)** applies the same formula at the character level and separates *acoustic/phonetic hearing* from *word-boundary and spelling accuracy*.
- **Significance testing:** §16.6 uses the Matched-Pair Sentence-Segment Word Error (MAPSSWE) test to decide whether one system's WER improvement over another is significant. We did not run it. What we did do is score every model on the same 1,000-clip `common/test_set.csv` with the same text normalisation in `common/score.py` (Decision 0009), which is what makes our WERs comparable at all.

## 6. Chapter 17 (Text-to-Speech) — brief contrast

Chapter 17 covers the inverse problem, text-to-speech, using a neural audio codec: EnCodec turns audio into discrete tokens with residual vector quantisation (§17.2), and VALL-E generates those tokens with a two-stage language model for zero-shot TTS (§17.3). Ayamra's brief asks strictly for speech-to-text dictation, so Ch. 17 is not needed for our implementation.

## What this means for Prosit 3

- **Brief Q1 (What are RNNs and how do they solve ASR?):** Ch. 14 (RNNs, LSTMs), §15.5 (features) and §16.5 (CTC) ground our M1 design — 80-band log-mel features (25 ms / 10 ms), 4x Conv2d subsampling, stacked BiLSTM with `pack_padded_sequence`, and CTC loss over characters (`models/rnn_ctc/`).
- **Brief Q2 (Strengths and weaknesses vs. other approaches):** Ch. 16 explains *both* why our tuned from-scratch BiLSTM + CTC improved sharply with SpecAugment (`0.612 -> 0.496` WER, CER `0.198`) **and** why it still loses to pretrained transformers (`wav2vec2` `0.373`, `Whisper + LoRA` `0.174`, `Whisper` full fine-tune `0.156`):
  1. Sequential recurrence is slow to train (9.3 h on T4 vs. 2.8 h for `whisper-small`).
  2. CTC's conditional independence assumption has no built-in language model, causing phonetic spellings (`furter stigiaiation`, `slgro and di wsng`) where CER is `0.198` but WER is `0.496` (2.5x higher).
  3. Training from scratch on ~180 h of AfriSpeech-200 cannot match 680,000 h of weakly supervised pretraining.
- **Brief Q3–Q4 (Recommendation):** Ch. 16's contrast between CTC and encoder-decoder ASR — combined with our empirical test-set results across M1–M4 — provides the scholarly foundation for recommending fine-tuned `whisper-small` (or `Whisper + LoRA`) over a from-scratch RNN for Ayamra.

Related: [[rnn]], [[ctc]], [[mel-spectrogram]], [[word-error-rate]], [[encoder-decoder]], [[asr-challenges]], [[vanishing-gradients-and-lstm-gating]], [[ctc-conditional-independence-vs-encoder-decoder]], [[speech-frame-subsampling-and-nyquist]], [[lecture-12]]
