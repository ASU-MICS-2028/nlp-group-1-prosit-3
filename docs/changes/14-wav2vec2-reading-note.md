---
title: Reading note on wav2vec 2.0 (Baevski et al., 2020), with three concept notes
owner: Alice Kare-Acquah
issue: "#14"
pr: "#TBD"
ai-use: Claude drafted the source note and three atomic notes from the paper; Alice read the paper alongside, checked the notes and fixed details
---

# Reading note on wav2vec 2.0

## What changed

The team can now read, in plain words, how wav2vec 2.0 works and what its numbers mean for M2 (#5):

- `knowledge/sources/baevski-2020-wav2vec2.md`: the source note. It covers the model (a CNN on the raw waveform, a Transformer, a quantizer used only in pre-training), both training stages, the result tables (checked against Tables 1, 2, 4, 6, 9 and 10), the authors' conclusions, our limits, and what it means for M2.
- Three atomic notes, one idea each:
  - `knowledge/contrastive-pretraining-on-masked-audio.md`: how the model learns from unlabelled audio;
  - `knowledge/raw-waveform-vs-spectrogram.md`: why wav2vec2 reads the waveform, unlike Whisper and M1;
  - `knowledge/ctc-leans-on-a-language-model-when-labels-are-few.md`: why our greedy, no-LM numbers will be worse than the paper's headline ones (Table 9 against Table 1).
- `docs/plans/14-wav2vec2-reading-note.md`: the plan, now done.

## AI use in detail

- **What AI did:** Claude Code (Claude Opus) drafted the source note and the three atomic notes from the paper PDF, and checked each number against the paper's tables.
- **What the owner did themselves:** Alice read the paper alongside, with Claude explaining the sections she asked about. She removed the one-line summary section and fixed the author surname.
- **How the owner checked the AI's part:** read the notes against the paper. The model and training sections were checked against §2 and §3, and the numbers against the tables named above.

## Produced

- Learnings: none (a reading task)
- Decisions: none
- Results: none
