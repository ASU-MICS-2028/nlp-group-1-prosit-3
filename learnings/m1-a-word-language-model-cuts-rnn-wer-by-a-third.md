---
title: A word 4-gram language model cuts the RNN's WER by a third, but it stays behind Whisper
tags: [M1, decoding]
source: "issue #36; eval/results/m1-bilstm4-h512-lm4/"
author: Joseph Etse
ai-use: Claude wrote and ran the Modal script; the greedy re-run reproducing Bernard's 0.496 checks the setup
---

# A word 4-gram language model cuts the RNN's WER by a third, but it stays behind Whisper

**Question:** does adding a word language model to CTC decoding fix the BiLSTM's phonetic spelling ("furter stigiaiation")?

**Options compared and how:** the same M1 checkpoint (hidden 512), the same 1,000 test clips and scorer; only the decoder changes. LM = KenLM 4-gram on train transcripts only; α, β picked on 500 dev clips.

| Option | Test WER |
|---|---|
| Greedy CTC (Bernard's) | 0.496 |
| Beam search + 4-gram LM (α 0.5, β 0) | **0.342** |
| … on the 879 test sentences not in the LM text | 0.352 |
| Fine-tuned Whisper-small (M3), for reference | 0.156 |

**Winner and why:** the LM, by 15 points, with no retraining and a few minutes of decoding: it picks real words among sound-alike spellings. Giving the LM too much weight (α 1.5) makes it worse than greedy (dev 0.53–0.60).

**Limits:** it only fixes words the acoustic model nearly heard; badly heard drug names stay wrong. 12% of test sentences also occur in the training text (those clips gain more: 0.275). Even the best RNN set-up has more than twice Whisper's errors, so the recommendation does not change.

Related: [[m1-ctc-cer-vs-wer-phonetic-spelling]], [[m1-from-scratch-rnn-trails-pretrained-transformers]]
