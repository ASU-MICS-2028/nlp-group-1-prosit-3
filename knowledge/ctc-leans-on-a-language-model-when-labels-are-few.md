---
title: A CTC model trained on little labelled data leans heavily on a language model to spell words right
tags: [asr, decoding, M1, M2]
source: knowledge/sources/baevski-2020-wav2vec2.md (Tables 1 and 9)
author: Alice Kara-Acquah
ai-use: Claude drafted from the paper's Tables 1 and 9; Alice checks the numbers against the PDF
---

# A CTC model trained on little labelled data leans heavily on a language model to spell words right

[[ctc]] picks a letter at each 20 ms step on its own, with no sense of which words exist. A **language model (LM)**, used during decoding, prefers letter sequences that form real words, so it fixes errors like "hospitl" → "hospital".

The less labelled data the model was fine-tuned on, the more it needs the LM. wav2vec2 Large on LibriSpeech test-clean (Tables 1 and 9):

| Labelled data | No LM | With LM |
|---|---|---|
| 10 min | 40.2 | 4.8 |
| 1 h | 17.2 | 2.9 |
| 100 h | 3.1 | 2.0 |

**For us:** M1 and M2 will likely decode greedily without an LM. Their WER will be higher than an LM-decoded score, and Whisper, whose decoder already acts as a built-in LM, gets this benefit for free. Adding an LM to M2 is an option, at the cost of more code.

Related: [[ctc]], [[decoding-strategies]], [[n-gram-language-model]], [[word-error-rate]]
