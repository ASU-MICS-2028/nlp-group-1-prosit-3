---
title: M1 decoded with a word 4-gram language model (test WER 0.496 -> 0.342)
owner: Joseph Etse
issue: "#36"
pr: "#37"
ai-use: Claude wrote and ran the Modal decoding script and drafted the write-up; Joseph chose the experiment and reviewed the results
---

# M1 decoded with a word 4-gram language model

## What changed

Bernard's best RNN checkpoint (hidden 512) can now be decoded with beam search and a word 4-gram language model instead of greedy CTC. Nothing was retrained.

- `models/rnn_ctc/lm_decode_modal.py`: the Modal script. It builds the 4-gram from the train transcripts only, runs the checkpoint over 500 dev clips and the 1,000 test clips, re-runs greedy as a setup check, picks α/β on dev and decodes the test set once.
- `eval/results/m1-bilstm4-h512-lm4/`: predictions, `scores.json` (test WER 0.342), the greedy re-check (0.496), the dev grid, logs, and the five failed attempts.
- `learnings/m1-a-word-language-model-cuts-rnn-wer-by-a-third.md`, a GPU log row, and the result added to `report/drafts/section-a.md` and `report/drafts/m1-rnn-ctc.md`.
- The language model file (`lm4.arpa.gz`, 22.8 MB) is in the team Drive, `prosit 3/models/m1-bilstm4-h512-lm4/`, with a README.

## AI use in detail

- **What AI did:** Claude Code wrote the Modal script, ran it, fixed the failed attempts, scored the predictions with `common.score`, and drafted the run record, learning note, report text and this file.
- **What the owner did themselves:** Joseph proposed the experiment, kept it on a separate branch until it worked, chose Modal for the compute, and decided to bring it into the project.
- **How the owner checked the AI's part:** Joseph reviewed the results, including the split for test sentences that also appear in the language model's text. The greedy re-run in the same pipeline reproduces Bernard's recorded 0.496.

## Produced

- Learnings: [learnings/m1-a-word-language-model-cuts-rnn-wer-by-a-third.md](../../learnings/m1-a-word-language-model-cuts-rnn-wer-by-a-third.md)
- Decisions: none
- Results: [eval/results/m1-bilstm4-h512-lm4/](../../eval/results/m1-bilstm4-h512-lm4/)
