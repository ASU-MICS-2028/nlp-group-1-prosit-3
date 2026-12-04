---
title: A generic medical-vocabulary prompt made the fine-tuned Whisper slightly worse
date: 2026-12-03
owner: Joseph Etse
issue: "#6 (follow-up)"
evidence: eval/results/m3-whisper-small-afrispeech-prompt/
ai-use: Claude ran the experiment and wrote this note from the run record; Joseph reviews and rewrites it in his own words
---

# A generic medical-vocabulary prompt made the fine-tuned Whisper slightly worse

**Finding.** Prompting the fine-tuned whisper-small (4,000 steps) with a list of common clinical words raised test WER from 0.156 to 0.160. Clinical speech went from 0.200 to 0.203. Every domain and accent was slightly worse.

**Why.** Fine-tuning on AfriSpeech had already taught the model the clinical words the test set uses. The prompt then biased the model towards its own words, adding "sepsis", "diagnosis" and others where the speaker did not say them.

**Options compared.** No prompt (kept, the headline), against a fixed clinical prompt (lost). We did not try a prompt built from one hospital's own vocabulary, which is the case where prompting is most likely to help.

**So.** For Ayamra, keep decoding without a prompt. If a hospital needs rare drug names, test a prompt built from its own formulary before using it.
