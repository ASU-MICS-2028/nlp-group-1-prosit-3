---
title: wav2vec2-base-960h without AfriSpeech training gets 76% of words wrong; Whisper-small zero-shot gets 35% wrong
tags: [M2, wav2vec2, zero-shot]
source: "issue #5; eval/results/m2-wav2vec2-base-960h-zeroshot/, eval/results/m3-whisper-small-zeroshot-fallback/"
author: Alice Kare-Acquah
ai-use: Claude ran the prediction and scoring on Kaggle and drafted this note from scores.json; Alice reviews
---

# wav2vec2-base-960h without AfriSpeech training gets 76% of words wrong; Whisper-small zero-shot gets 35% wrong

**Question:** how well does wav2vec2, trained only on audiobooks read by American and British speakers, transcribe African-accented speech without any extra training?

**Options compared and how:** both models are used as published, on the same 1,000 test clips, scored with `common.score`.

| Model (zero-shot) | Overall WER | Clinical | General |
|---|---|---|---|
| wav2vec2-base-960h (95M, LibriSpeech 960 h, greedy CTC, no language model) | **0.759** | 0.857 | 0.688 |
| whisper-small (244M, 680k h of web audio), M3 | 0.350 | 0.389 | 0.322 |

By accent, wav2vec2's WER is 0.599 (Swahili), 0.603 (Zulu), 0.733 (Hausa), 0.760 (Yoruba) and 0.822 (Igbo).

**What it shows:**
- wav2vec2-base-960h is not usable as it is: about 3 words in 4 are wrong, and nearly 6 in 7 on clinical speech.
- Whisper was trained on far more varied audio and does about twice as well with no AfriSpeech training at all.
- Clinical speech is hardest for both models, because of drug names and medical terms.

**Limits:**
- wav2vec2 here has no language model, and cannot write digits or anything except capitals and the apostrophe. The paper's best numbers use a language model ([[ctc-leans-on-a-language-model-when-labels-are-few]]).
- Whisper-small is also 2.5 times bigger. This compares two published models, not two architectures at equal size.

Related: [[new-ctc-letter-layer-gets-stuck-on-blanks]]
