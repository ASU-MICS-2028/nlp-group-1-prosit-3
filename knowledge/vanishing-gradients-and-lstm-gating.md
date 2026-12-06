---
title: Plain RNNs forget long speech sequences via vanishing gradients; LSTM gates keep memory open
tags: [asr, architectures, M1, rnn]
source: knowledge/sources/jurafsky-martin-ch15-17-asr.md
author: Bernard Marfo
ai-use: Antigravity drafted this note from Jurafsky & Martin (3rd ed.) §14.5; Bernard checked it against M1's BiLSTM architecture
---

# Plain RNNs forget long speech sequences via vanishing gradients; LSTM gates keep memory open

When training a recurrent network with Backpropagation Through Time (BPTT), the gradient at step $t$ is multiplied repeatedly by the recurrent weight matrix $U$ across every earlier time step. Over hundreds of audio frames, those repeated multiplications either shrink exponentially toward zero (**vanishing gradients**, so early sounds stop influencing later letters) or blow up (**exploding gradients**, handled by gradient norm clipping).

An **LSTM** fixes vanishing gradients by adding a separate **cell state** $c_t$ that carries information forward through simple addition, regulated by three learned gates (sigmoid layers outputting values in $[0, 1]$):
- **Forget gate ($f_t$):** decides how much of the old cell state $c_{t-1}$ to keep.
- **Add (input) gate ($i_t$):** decides how much new acoustic information to write into $c_t$.
- **Output gate ($o_t$):** decides what part of $c_t$ becomes the hidden state $h_t$.

A **Bidirectional LSTM (BiLSTM)** runs one LSTM left-to-right and one right-to-left, concatenating both hidden states so each audio frame sees both preceding and following phonemes (co-articulation).

**Example:** In M1 (`models/rnn_ctc/model.py`), a 10-second AfriSpeech-200 clip has 1,000 mel frames (250 frames after 4x Conv2d subsampling). Using a 3- or 4-layer BiLSTM with gradient norm clipping (`max_norm=5.0`) allows CTC gradients to flow across the full clinical sentence without vanishing or exploding.

Related: [[rnn]], [[backprop-and-gradient-descent]], [[jurafsky-martin-ch15-17-asr]], [[speech-frame-subsampling-and-nyquist]]
