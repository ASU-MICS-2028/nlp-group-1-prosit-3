---
title: "Section A draft: the case against RNNs and for fine-tuned Whisper"
owner: Joseph Etse
issue: "#12"
pr: "#TBD"
ai-use: "Claude drafted Section A, found and checked every reference, and filled the model numbers; Joseph chose the argument, asked for the additions and reviewed the draft, and the group will review and rewrite it once all results are in"
---

# Section A draft: the case against RNNs and for fine-tuned Whisper

## What changed

- **`report/drafts/section-a.md`:** the joint report's Section A (decision 0006), answering brief questions 1–3, about 2,000 words.
  - **A.1:** what RNNs are and how they would transcribe dictation, including CTC and RNN-T.
  - **A.2:** strengths and weaknesses against the alternatives. Table A1 compares M1–M4 on our shared test set. A.2.4 lists what we did not test: a transformer from scratch, XLS-R/MMS, Canary, and the medical-prompt result.
  - **A.3:** the recommendation (fine-tuned Whisper-small; LoRA when each hospital needs its own small model) and its limits.
- **`report/drafts/section-a-references-check.md`:** every reference checked against its source (Crossref, arXiv, publisher pages or the PDF), with the claims we cite from each.
- **Numbers:** M2 0.373, M3 0.156 and M4 0.174, each from `scores.json` in `eval/results/`. **[M1] is still a placeholder** until #4 is pushed.

## AI use in detail

- **What AI did (Claude Code):** wrote the draft; searched for and checked the references; filled the M2–M4 numbers from the committed results; added the RNN-T, prompt-experiment and "what we did not test" points; corrected the LoRA cost lines after Eric's same-GPU trial.
- **What Joseph did himself:** chose the argument (pre-trained Whisper over an RNN) and what Section A should cover; asked for the additions; reviewed the draft. The group will go through the draft, review it and rewrite it in their own words once every result is in.
- **How Joseph checked the AI's part:** checked the WER numbers against `eval/results/`, and relied on Claude's reference check, which is logged in `report/drafts/section-a-references-check.md`.

## Produced

- Draft: `report/drafts/section-a.md`
- Reference check: `report/drafts/section-a-references-check.md`
- Decisions used: `docs/decisions/0006-*.md` (one joint report), `docs/decisions/0013-deck-analogy-nurse-learning-the-ward.md`
- Results cited: `eval/results/m2-wav2vec2-base-960h-keephead-nounk/`, `eval/results/m3-whisper-small-afrispeech/`, `eval/results/m3-whisper-small-afrispeech-prompt/`, `eval/results/m4-whisper-small-lora-r32/`
