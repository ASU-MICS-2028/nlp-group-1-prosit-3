---
title: A smoke test that only checks "the loss fell" passed a model that writes nothing; check what it writes
tags: [M2, training, debugging]
source: "issue #5; eval/results/m2-smoke/, eval/results/m2-wav2vec2-base-afrispeech/"
author: Alice Kare-Acquah
ai-use: Claude wrote the smoke test and drafted this note from the logs; Alice reviews
---

# A smoke test that only checks "the loss fell" passed a model that writes nothing; check what it writes

**Question:** was the M2 smoke test (100 steps on dev clips before the long run) a good enough check?

**Options compared and how:** the same smoke-test run, judged by two different rules.

| Rule | What the smoke test showed | Verdict |
|---|---|---|
| The loss must fall by 30% (the rule we used) | loss 12.46 → 3.31 (average of the first three and of the last three logged losses; single values 20.81 → 3.12, `m2-smoke/train_log.csv`) | pass |
| The model must write real words (dev WER below 1.000) | dev WER 1.000 on 20 clips | **fail** |

The run that followed used 2.2 GPU hours and ended at WER 1.000 (`eval/results/m2-wav2vec2-base-afrispeech/`).

**Winner and why:** check what the model writes, not only the loss. With CTC, the loss falls a lot just by learning to output blanks ([[new-ctc-letter-layer-gets-stuck-on-blanks]]), so "the loss fell" says nothing about whether the model has learned any letters.

**What we changed:**
- `finetune.py` now stops a run whose dev WER is still at least 0.999 at step 1,500. This stopped run 2 after about 40 minutes instead of 2.5 hours.
- The one-batch overfit check (`models/wav2vec2/overfit_check.py`) prints what the model writes next to what was expected.

**Limits:** the WER rule needs a few hundred steps before it means anything; at step 100 even a healthy CTC model may still write little. The overfit check on one fixed batch is the faster test.

Related: [[check-a-training-loop-by-overfitting-one-batch]]
