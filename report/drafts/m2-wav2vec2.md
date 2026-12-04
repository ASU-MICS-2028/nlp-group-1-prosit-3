---
title: "Section B draft: M2, wav2vec2 fine-tuned with CTC"
owner: Alice Kare-Acquah
issue: "#5"
status: draft for Alice's review
ai-use: Claude drafted the text, tables and slide plan from the committed run records; Alice reviews, rewrites in her own words and checks every number against eval/results/
---

# Section B draft: M2, wav2vec2 fine-tuned with CTC

Every number below comes from a committed run record: `eval/results/m2-*/run.md` and `scores.json`. All runs are finished.

---

## B.x wav2vec2: pre-trained on speech, fine-tuned with CTC

**Model and setup.** wav2vec 2.0 (Baevski et al., 2020) reads the raw waveform with a CNN, which outputs one vector every 20 ms, followed by a Transformer. It is pre-trained without any transcripts, by masking parts of the audio and learning to pick out the hidden part. It is then fine-tuned with a linear letter layer and the CTC loss, which writes one letter (or a "blank") per 20 ms step. This is the same output method as M1, but on a pre-trained Transformer instead of an RNN trained from scratch.
- We use **wav2vec2-base** (95M parameters).
- Decoding is greedy, with **no language model**.
- The test set and scorer are those of every model: 1,000 AfriSpeech-200 clips, half clinical and half general.

**Zero-shot.** `wav2vec2-base-960h`, already fine-tuned on 960 hours of LibriSpeech audiobooks, reaches **WER 0.759** on our test set: 0.857 on clinical speech and 0.688 on general. It mangles medical terms ("progesterone" becomes "projest tron"). It also cannot write digits, because its letter layer has only capitals, the apostrophe and a word separator.

**Fine-tuning, and a failure we had to diagnose.**
- **Data:** the train split, clips of 20 s or less (to fit a 16 GB T4), transcripts normalised as the scorer does.
- **Schedule:** 5,000 steps at an effective batch of 16. AdamW at a learning rate of 1e-4, with 500 warm-up steps and a linear decay.
- **Precision and checkpoint:** fp16, with the CNN frozen as in the paper; best checkpoint by WER on 200 dev clips.

Our first two runs replaced the model's letter layer with a new, random one that has 40 symbols, so that it could also write digits. Both got stuck on the CTC **blank plateau**: the loss fell quickly to about 3 by predicting the blank symbol everywhere, then stayed flat, and dev WER stayed at 1.000.
- **Run 1** (wav2vec2-base, pre-trained only) ran 5,000 steps and wrote nothing useful.
- **Run 2** (base-960h) was stopped by a guard at step 1,500.

To find the cause, we trained on **one fixed batch of 8 clips** for 200 steps; a correct training loop must memorise it (Table 1). A new letter layer failed in fp16 and in fp32, and at two learning rates. Keeping the model's own trained letter layer memorised the batch.

| Set-up (8 fixed dev clips, 200 steps) | Batch WER |
|---|---|
| New letter layer, fp16, lr 1e-4 | 1.000 |
| New letter layer, fp32, lr 1e-4 | 1.000 |
| New letter layer, fp32, lr 3e-5 | 1.000 |
| **Own letter layer kept, fp16, lr 1e-4** | **0.056** |

*Table 1: The one-batch check. Neither precision nor the learning rate explains the failure; the new letter layer does.*

The paper avoids this by training only the new layer for the first 10,000 updates of a much longer schedule (12k to 320k updates), which our GPU budget did not allow. Run 3 therefore keeps base-960h's own letter layer and trains on upper-cased transcripts. It took 1.9 hours on one free Kaggle T4 GPU, at no cost.

**Results.** Table 2 shows the results.

| Model | WER | CER | Clinical WER | General WER |
|---|---|---|---|---|
| wav2vec2-base-960h, zero-shot | 0.759 | 0.412 | 0.857 | 0.688 |
| wav2vec2-base, new letter layer (run 1) | 1.000 | 0.961 | 1.000 | 1.000 |
| **wav2vec2-base-960h, fine-tuned, own letter layer (run 3)** | **0.373** | **0.157** | **0.412** | **0.345** |
| *for comparison:* whisper-small, zero-shot (M3) | 0.350 | 0.204 | 0.389 | 0.322 |
| *for comparison:* whisper-small, fine-tuned (M3) | 0.156 | 0.071 | 0.200 | 0.123 |

*Table 2: Word and character error rates on the 1,000-clip test set. wav2vec2 uses greedy CTC with no language model.*

- **Fine-tuning roughly halves the errors**, from 0.759 to 0.373. Every accent with at least 30 test clips improved; Swahili ended lowest at 0.323 and Igbo highest at 0.405.
- **Dev WER was still falling slowly** at the end (0.423 at step 4,000, then 0.406 at 4,500), so more steps would help a little.
- **The `<unk>` mark:** the model writes `<unk>` where it hears something it cannot spell, mostly digits. The scorer counted the letters as a wrong word, giving 0.421. We drop the mark, which changes no weights: 0.373 (both numbers are in `eval/results/`).

**What it means.** Fine-tuned wav2vec2 only reaches the level of whisper-small with **no** training on African speech (0.373 against 0.350), and is far behind fine-tuned Whisper (0.156). Three likely reasons:
- Whisper's pre-training on 680,000 hours of varied web audio is closer to accented, clinical speech than 960 hours of audiobooks.
- Whisper's decoder writes whole sentences and acts as a built-in language model. Greedy CTC writes each letter on its own, and the paper itself shows CTC without a language model is much worse (Table 9 against Table 1 of Baevski et al.).
- Our model cannot write digits, which matter for doses and dates.

**Limits.**
- Single runs with one seed, and a 200-clip dev check.
- No language model.
- We did not try the paper's recipe for a new letter layer (train it alone first), so the 40-symbol model might work with more GPU time.
- The `<unk>` clean-up was found by reading test predictions, not on dev.

---

## Slide segment (about 1 minute, one slide)

**Title:** *The nurse who listened but never wrote: wav2vec2 halves its errors, but Whisper still wins*

**In the deck's analogy (decision 0013):** wav2vec2 is a nurse who has listened to a great deal of speech but never written any of it down.
- Hand her a blank notebook with new symbols (a new letter layer) and she freezes: she writes nothing (runs 1 and 2).
- Let her keep the notebook she already knows (her own letter layer), and after training on our ward she writes about two words in three correctly.

**On the slide:**
1. A bar chart of WER: zero-shot 0.759, new letter layer 1.000 (marked "wrote nothing"), fine-tuned **0.373**. A dashed line marks whisper-small zero-shot at 0.350.
2. One line: "Diagnosed with a one-batch check: new letter layer → stuck; own letter layer → learns."
3. A footer: "1.9 GPU hours on a free Kaggle T4. Cost: 0 USD. No digits, no language model."

**Speaker notes:** "Pre-training on speech helps: fine-tuning halved wav2vec2's errors. But it needed the right start: swap its letter layer and it never learned to write. Even fine-tuned, it only matches Whisper before any training, which is why we recommend Whisper."
