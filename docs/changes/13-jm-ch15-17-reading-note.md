---
title: "Reading note on Jurafsky & Martin ch. 15-17 (mainly ch. 16: RNNs, CTC, ASR), with three atomic notes"
owner: Bernard Marfo
issue: "#13"
pr: "#35"
ai-use: "Antigravity drafted the plan, source note, three atomic notes, and this change file from Jurafsky & Martin (3rd ed. draft), Lecture 12, and M1 results; Bernard directed the task and reviewed the notes against the course readings and M1 implementation"
---

# Reading note on Jurafsky & Martin ch. 15–17

## What changed

The team now has a structured textbook reference for the ASR foundations behind Prosit 3 (Brief Q1–Q2, M1–M4):

- `knowledge/sources/jurafsky-martin-ch15-17-asr.md`: source note covering Ch. 15 (sampling rate, Nyquist limit, windowing, log-mel filterbanks), Ch. 16 (ASR task dimensions, RNNs/BiLSTMs, CTC forward-backward vs. attention encoder-decoder ASR, WER/CER evaluation), a brief contrast with Ch. 17 (TTS), and what it means for Prosit 3.
- Three new atomic notes (avoiding duplication of existing `rnn.md`, `ctc.md`, `mel-spectrogram.md`, and `word-error-rate.md`):
  - `knowledge/vanishing-gradients-and-lstm-gating.md`: why plain RNNs forget long speech sequences and how LSTM gates + cell state solve it;
  - `knowledge/ctc-conditional-independence-vs-encoder-decoder.md`: why greedy CTC predicts frames independently with no internal LM while encoder-decoders condition on output history;
  - `knowledge/speech-frame-subsampling-and-nyquist.md`: Nyquist frequency limit ($f_s / 2$), 25 ms / 10 ms windowing, and 4x frame subsampling for RNNs.
- Cross-checked existing `knowledge/rnn.md` against Ch. 14 and `knowledge/ctc.md` against §16.5 and linked them to the new source note.
- `docs/plans/13-jm-ch15-17-reading-note.md`: the plan, marked done.

## AI use in detail

- **What AI did (Antigravity):** verified chapter numbering against Stanford's open-access SLP3 site, checked existing `knowledge/` notes to avoid duplicates, drafted the source note, three atomic notes, plan, and change file, rebuilt indexes, and verified CI checks.
- **What Bernard did himself:** directed the reading-note task, connected the Ch. 16 theory directly to his M1 BiLSTM + CTC implementation and results, and reviewed the notes. Joseph's review (Claude Code, checked against the SLP3 draft of Aug 19, 2026) corrected the section numbers, the Ch. 17 summary and the significance-testing line on 2026-12-06.
- **How Bernard checked the AI's part:** verified the concepts against Lecture 12, his M1 implementation (`models/rnn_ctc/`), and the committed test-set WER/CER figures.

## Produced

- Learnings: none (a reading task)
- Decisions: none
- Results: none
