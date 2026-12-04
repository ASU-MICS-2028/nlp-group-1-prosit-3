---
title: "M3 follow-up: a medical-vocabulary prompt on the fine-tuned whisper-small (no gain: WER 0.160 vs 0.156)"
owner: Joseph Etse
issue: "#6 (follow-up)"
pr: "#27"
ai-use: "Claude proposed the experiment, wrote the --prompt option, its tests and the Kaggle notebook, ran it and wrote the records; Joseph approved the GPU run, reviewed the results, read the code diff and checked the numbers"
---

# M3 follow-up: medical-vocabulary prompt

## What changed

- **`models/whisper_full/zero_shot.py`** has a `--prompt` option. It gives Whisper a fixed prompt of clinical words (`MEDICAL_PROMPT`) and writes the results to a `-prompt` folder. Two new tests are in `tests/test_zero_shot.py`.
- **`models/whisper_full/kaggle_prompt.ipynb`** runs the 4,000-step model with the prompt on the 1,000 test clips. It loads the model from the original Kaggle run's output, so nothing is uploaded.
- **Result:** the prompt made the model slightly worse. Test WER rose from 0.156 to 0.160, and every domain and accent got slightly worse. We keep decoding without a prompt.

## AI use in detail

- **What AI did** (Claude Code):
  - proposed the experiment, as one of the options when we asked "if not RNN, what else?";
  - chose the prompt words without looking at the test transcripts;
  - wrote the option, its tests and the notebook;
  - started the run with the Kaggle command-line tool, downloaded the output and re-scored it locally;
  - wrote the prompt-word check, the run record, the learning and the GPU-log row;
  - added the result to Section A.
- **What Joseph did himself:** approved the GPU run before it started, and reviewed the results.
- **How Joseph checked the AI's part:**
  - read the code diff;
  - checked the numbers in `run.md` against `scores.json` for both runs;
  - relied on Claude's local re-score, which matched Kaggle's, for the scoring itself.

## Produced

- Learnings: [learnings/a-medical-prompt-does-not-help-the-fine-tuned-whisper.md](../../learnings/a-medical-prompt-does-not-help-the-fine-tuned-whisper.md)
- Decisions: none (the headline decoding is unchanged)
- Results: [eval/results/m3-whisper-small-afrispeech-prompt/](../../eval/results/m3-whisper-small-afrispeech-prompt/)
