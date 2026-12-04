---
title: "M2: wav2vec2 fine-tune (CTC)"
owner: Alice Kare-Acquah
issue: "#5"
status: done
ai-use: Claude drafted this plan from the issue, the wav2vec 2.0 paper (#14), the M3 code and the M1 plan; Alice reviews each step before it runs
---

# Plan for #5: M2, wav2vec2 fine-tune (CTC)

## Goal

Fine-tune a pre-trained wav2vec2 with CTC on AfriSpeech-200 and score it on `common/test_set.csv`. M1 uses the same output method (CTC) on an RNN trained from scratch, so M1 against M2 shows what **pre-training plus a Transformer** adds. M2 against M3 shows CTC against an encoder-decoder (Whisper).

## Steps

1. **Zero-shot baseline (laptop, no training).** Predict the 1,000 test clips with `facebook/wav2vec2-base-960h`, already fine-tuned on LibriSpeech audiobooks, and score it. This gives the "before" number and proves the predict-and-score code works. Code: `models/wav2vec2/predict.py`.
2. **Training script (`models/wav2vec2/finetune.py`).** Same shape as M3's `finetune.py`: stream train clips, AdamW with warm-up and decay, dev WER every N steps, save `best/` and `last/`, resume after a stop, logs as proof. Changes for wav2vec2:
   - **vocabulary** = what the scorer keeps: `a-z 0-9 '` plus word separator, blank and padding (the same letters as M1);
   - train on `normalize(transcript)`, so the model never has to learn case or punctuation the scorer throws away;
   - **freeze the CNN** feature encoder (as the paper does);
   - CTC loss; greedy decoding.
3. **Laptop smoke test.** Overfit a few dev clips: the loss must fall and the transcripts come back. Catches bugs before any GPU time (see the learning *check a training loop by overfitting one batch*).
4. **Kaggle run 1:** fine-tune `facebook/wav2vec2-base` (pre-trained only, never saw transcripts). Predict, score, write `run.md`, add a GPU-log row.
5. **Kaggle run 2:** the best alternative below, chosen after seeing run 1.
6. **Learnings:** one file per finding, including the losers.
7. **Section B subsection and slide segment**, change file, PR.

## Alternatives to compare

All scored the same way: `uv run python -m common.score` on `common/test_set.csv`. Choices are made on **dev**, never on test.

- **Starting checkpoint (the main comparison):**
  - `wav2vec2-base`: pre-trained only. This is the paper's setup.
  - `wav2vec2-base-960h`: already fine-tuned on 960 h of LibriSpeech. It might adapt faster, because it already knows English letters.
  - `wav2vec2-xls-r-300m`: multilingual pre-training, 300M parameters. It might handle accents better, but it's 3 times bigger and slower on a T4.
  - Run 1 is `base`. Run 2 is whichever of the other two looks more promising, given time.
- **Zero-shot against fine-tuned:** step 1 against step 4 shows how much fine-tuning on AfriSpeech buys.
- **Learning rate:** start at 1e-4 (the paper's value for Base); try 3e-5 only if training is unstable.
- **Decoding:** greedy only. A language model would cut WER (the paper's Table 9), but it adds a library and code. Noted as a known gap, not built.

## Failure cases

- **Model outputs only blanks** (empty predictions, common early in CTC training): watch dev WER. The smoke test must show real letters.
- **CTC loss becomes infinite** when a transcript is longer than the audio frames: `ctc_zero_infinity=True`, and drop such clips.
- **Empty transcripts or silent clips:** filtered out when loading, as in M3.
- **Out of GPU memory on long clips:** cap training clips at 20 s, use a small batch with gradient accumulation, and fp16.
- **Divergence** (loss goes up or NaN): gradient clipping at 1.0, warm-up, and a lower learning rate.
- **Kaggle session ends at 12 h:** `--max-hours` saves and stops cleanly; the next session resumes.
- **Digits and abbreviations** ("50s", "mg"): kept in the vocabulary. Check how many test errors involve them.

## GPU cost estimate

- **Step 1 (zero-shot):** laptop (Apple GPU), about 15–30 min. 0 USD. Not a GPU-account run.
- **Steps 4–5:** Kaggle T4 (free, decision 0012). wav2vec2-base (95M) is smaller than whisper-small (244M), so expect **about 3–5 h per run**, 2 runs, about **6–10 of the 30 free hours a week**. XLS-R 300M would be slower, about 6–8 h. 0 USD. Each run gets a row in `docs/gpu-log.md`.

## Done when

- [x] `eval/results/<run>/predictions.csv` and `run.md` exist for every run you report, and `scores.json` was produced by `uv run python -m common.score`
- [x] Learnings written in `learnings/`, one finding per file, including the options that lost
- [x] Section B subsection drafted (about half a page; length still pending, decision 0006) and your slide segment added
- [x] Every GPU run logged in `docs/gpu-log.md`
- [ ] Change file in `docs/changes/` and PR merged

## Outcome (4 Dec)

- Zero-shot base-960h: test WER 0.759.
- Run 1 (base, new letter layer) and run 2 (base-960h, new letter layer) got stuck on the CTC blank plateau.
- The one-batch check showed the new letter layer was the cause, not fp16 or the learning rate.
- Run 3 kept base-960h's own letter layer: test WER 0.373. The xls-r-300m alternative was not run.
