---
title: "M3 follow-up: medical-vocabulary prompt on the fine-tuned whisper-small (4,000 steps)"
model: whisper-small fine-tuned 4,000 steps (the M3 headline model), decoded with a prompt
owner: Joseph Etse
issue: "#6 (follow-up)"
wer: "0.160"
gpu: Kaggle Tesla T4 (16 GB), free
cost: "0 USD"
date: 2026-12-03
ai-use: Claude added the --prompt option and its tests, wrote the notebook, started the run with the Kaggle command-line tool, downloaded and re-scored the output and wrote this record; Joseph asked for the experiment and reviews
---

# Medical-vocabulary prompt on the fine-tuned whisper-small

**Question:** does giving Whisper a prompt of clinical words ("previous text") lower the error on Ayamra-style dictation, especially clinical speech?

**Answer: no.** WER went from 0.156 to 0.160, and every domain and accent got slightly worse.

- **Kaggle notebook:** private, `josephetse/m3-whisper-small-afrispeech-prompt` version 1. Pushed 04:54 UTC on 2026-12-03, queued about 17.5 hours, ran from 22:25 UTC. The session took 1,172 s (about 0.33 GPU hours); prediction took 952 s.
- **Code:** commit `ec67285` on `6-whisper-prompt`, notebook `models/whisper_full/kaggle_prompt.ipynb`.
- **Command:** `zero_shot <4k best checkpoint> --fallback --prompt`, then `common.score`. The checkpoint came from the original run's output (`josephetse/m3-whisper-small-afrispeech`), so nothing was uploaded.
- **The only difference from the headline run is the prompt.** Same model, same 1,000 test clips, same decoding (English forced, temperature fallback, 30 s chunks). Same machine type (Tesla T4).
- **Prompt** (`MEDICAL_PROMPT` in `zero_shot.py`, also in `environment-predict.json`): common clinical words chosen without looking at the test transcripts.
- **Re-scored locally** with `common.score` (`stdout-score-local.log`): the same numbers as on Kaggle.

## Results on the 1,000-clip test set (WER)

| Group | n | No prompt (headline) | With prompt | Change |
|---|---|---|---|---|
| **Overall** | 1,000 | **0.156** | **0.160** | +0.004 |
| Clinical | 500 | 0.200 | 0.203 | +0.003 |
| General | 500 | 0.124 | 0.128 | +0.004 |
| Hausa | 35 | 0.145 | 0.156 | +0.011 |
| Igbo | 49 | 0.158 | 0.164 | +0.006 |
| Swahili | 90 | 0.111 | 0.114 | +0.003 |
| Yoruba | 100 | 0.161 | 0.166 | +0.005 |
| Zulu | 34 | 0.135 | 0.145 | +0.010 |

## Why (`prompt-word-check.log`)

- **The prompt text never leaked** into the output (0 of 1,000 transcripts start with it) and there were no empty outputs. The prompt changed the output of 421 clips.
- **The prompt pulled its own words in.** It added them where the doctor did not say them. Examples: "sepsis" appears in 2 outputs but 0 references, "diagnosis" in 7 against 5, "hypertension" and "prognosis" once each against 0.
- **Nothing to gain on these words.** The drug names in the prompt (amoxicillin, metformin, ceftriaxone) never occur in the test set, and the fine-tuned model already got the common words right (fever, malaria and paracetamol match the references without the prompt).

The fine-tuning already taught the model AfriSpeech's clinical vocabulary. A generic prompt only adds a bias, which costs a little everywhere. A prompt might still help for one hospital's own drug list, but that would need its own test.
