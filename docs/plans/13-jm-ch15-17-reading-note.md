---
title: "Reading note: Jurafsky & Martin ch. 15-17 (mainly ch. 16: RNNs, CTC, ASR)"
owner: Bernard Marfo
issue: "#13"
status: done
ai-use: Antigravity drafted this plan and the reading notes from Jurafsky & Martin (3rd ed. draft) and Lecture 12; Bernard reviewed and approved the notes
---

# Plan for #13: Reading note on Jurafsky & Martin ch. 15–17

## Goal

Summarise Jurafsky & Martin (*Speech and Language Processing*, 3rd ed. draft), chapters 15–17 — focusing mainly on Chapter 16 (Automatic Speech Recognition: acoustic features, RNNs/BiLSTMs, CTC, encoder-decoder ASR, and WER evaluation) — in one source note in `knowledge/sources/`, plus atomic notes for key concepts missing from `knowledge/`, and brief the team on Issue #13.

## Steps

1. Verify chapter scope and existing `knowledge/` notes (`rnn.md`, `ctc.md`, `mel-spectrogram.md`, `word-error-rate.md`) so nothing is duplicated.
2. Write the source note `knowledge/sources/jurafsky-martin-ch15-17-asr.md` covering Ch. 15 (phonetics and acoustic feature extraction), Ch. 16 (ASR architecture families, CTC vs. encoder-decoder, decoding, WER), Ch. 17 (TTS contrast), and what it means for Prosit 3 (M1–M4 and Section A).
3. Write three atomic notes for concepts not yet covered individually in `knowledge/`:
   - `knowledge/vanishing-gradients-and-lstm-gating.md`
   - `knowledge/ctc-conditional-independence-vs-encoder-decoder.md`
   - `knowledge/speech-frame-subsampling-and-nyquist.md`
4. Cross-check `knowledge/rnn.md` and `knowledge/ctc.md` against Ch. 16 and link them to the new source note.
5. Write `docs/changes/13-jm-ch15-17-reading-note.md`, rebuild indexes, verify CI checks, open the PR, and post a short summary comment on Issue #13.

## Alternatives to compare

None: a reading note, no experiments.

## Failure cases

- Duplicating existing atomic notes (`rnn`, `ctc`, `mel-spectrogram`, `word-error-rate`): link to them with `[[slug]]` instead of rewriting them.
- Citing shifted chapter numbers across J&M 3rd ed. drafts without noting it: state explicitly that ASR is Ch. 16 in the current 3rd ed. draft (Ch. 26 in older drafts).

## GPU cost estimate

None.

## Done when

- [x] Source note plus atomic notes written (ready to merge via PR)
- [x] Short summary comment on this issue
