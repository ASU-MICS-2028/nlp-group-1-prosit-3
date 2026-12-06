---
title: CTC predicts each frame independently with no internal language model, unlike encoder-decoder ASR
tags: [asr, ctc, architectures, M1, M2, M3]
source: knowledge/sources/jurafsky-martin-ch15-17-asr.md
author: Bernard Marfo
ai-use: Antigravity drafted this note from Jurafsky & Martin Ch. 16 and M1/M3 test predictions; Bernard reviewed it
---

# CTC predicts each frame independently with no internal language model, unlike encoder-decoder ASR

In **CTC** (Jurafsky & Martin §16.5, eq. 16.16), the probability of an alignment path $\pi = (\pi_1, \dots, \pi_T)$ factorises across time frames independently given the encoder states:

$$P(\pi \mid X) = \prod_{t=1}^{T} P(\pi_t \mid h_t)$$

Because the output layer at frame $t$ is not conditioned on the characters emitted at earlier frames, a greedy CTC model has **no built-in language model**. It must rely solely on the encoder's hidden states (or an external n-gram/neural LM during beam search) to spell valid English and medical words.

By contrast, an **attention-based encoder-decoder** (§16.3, such as Whisper) factorises the transcript autoregressively:

$$P(Y \mid X) = \prod_{i=1}^{U} P(y_i \mid y_{<i}, X)$$

Every output token is conditioned on all previously generated tokens, so the decoder acts as an internal language model — at the cost of slower sequential decoding and occasional repetition loops.

**Example:** On an AfriSpeech-200 clinical test clip (`he was then transferred to the icu for further stabilization`), M1's greedy BiLSTM + CTC wrote `he was ten transer to the icu for furter stigiaiation` (phonetically close, CER 0.198 overall, but WER 0.496), while fine-tuned Whisper (encoder-decoder) transcribed every word accurately (overall WER 0.156).

Related: [[ctc]], [[encoder-decoder]], [[ctc-leans-on-a-language-model-when-labels-are-few]], [[jurafsky-martin-ch15-17-asr]]
