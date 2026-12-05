---
title: "Section B: M2, wav2vec 2.0 fine-tuned with CTC"
owner: Alice Kare-Acquah
issue: "#5"
status: submission draft, for Alice's final read
ai-use: Claude drafted and then rewrote this text for submission from the committed run records; Alice checked every number against eval/results/m2-*/scores.json and reads it to be able to explain every sentence
---

# Section B: M2, wav2vec 2.0 fine-tuned with CTC

*Report text starts here. Every number comes from `eval/results/m2-*/`.*

---

### B.2 wav2vec 2.0 with CTC

**Model.** wav2vec 2.0 (Baevski et al., 2020) encodes the raw waveform with a convolutional network, which produces one frame every 20 ms, followed by a Transformer that contextualises the frames. It is pre-trained on unlabelled speech: spans of frames are masked, and the model must identify the true quantised representation of each masked frame among distractors. For recognition, a linear output layer over characters is added and the model is fine-tuned with the CTC loss (Graves et al., 2006). M2 therefore shares its output method with the BiLSTM baseline (B.1), but replaces a recurrent network trained from scratch with a pre-trained Transformer. We use the Base model (95M parameters) and decode greedily, without a language model.

**Training.** We start from `wav2vec2-base-960h`, the Base model already fine-tuned on 960 hours of LibriSpeech. We fine-tune it on the AfriSpeech-200 training split (clips of up to 20 s) for 5,000 steps with an effective batch of 16. We use AdamW at a learning rate of 1e-4, with 500 warm-up steps and a linear decay, and mixed precision. As in the original recipe, the convolutional encoder is kept frozen. The checkpoint with the lowest WER on 200 development clips is kept. Training took about 1.8 hours (6,531 s) on a single free Kaggle T4 GPU.

**A failure, and its diagnosis.** Our first two runs replaced the model's output layer with a newly initialised one covering 40 symbols, so that the model could also write digits. Both stalled on the CTC *blank plateau*: the loss fell quickly to about 3 by predicting the blank symbol at every frame, then stopped improving, and development WER stayed at 1.000. This happened when starting from the pre-trained-only model (5,000 steps) and from `base-960h` (stopped after 1,500 steps). To locate the cause, we trained on a single fixed batch of eight clips, which a working training loop must memorise. With a new output layer, the batch WER after 200 steps was 1.000 in half and in full precision, and at learning rates of 1e-4 and 3e-5. Keeping the model's original output layer, with everything else unchanged, reduced it to 0.056. A new layer is therefore the cause. Baevski et al. avoid this by training only the new layer for the first 10,000 of 12k–320k updates, a schedule beyond our budget. The final model keeps the original layer (capital letters, apostrophe and word boundary) and is trained on upper-cased transcripts. The cost is that it cannot output digits.

**Results.** Table 3 shows that fine-tuning halves the error, from 0.759 to 0.373, and every accent with at least 30 test clips improves (from 0.323 for Swahili to 0.407 for Igbo). Clinical speech remains harder than general speech (0.412 against 0.345). The model writes an `<unk>` symbol where it hears characters it cannot produce, mostly digits. Because the scorer would count this symbol as a word, we replace it with a space before scoring; keeping it gives a WER of 0.421.

| Model | WER | CER | Clinical | General |
|---|---|---|---|---|
| wav2vec2-base-960h, zero-shot | 0.759 | 0.412 | 0.857 | 0.688 |
| wav2vec2-base, new output layer | 1.000 | 0.961 | 1.000 | 1.000 |
| **wav2vec2-base-960h, fine-tuned** | **0.373** | **0.157** | **0.412** | **0.345** |
| Whisper-small, zero-shot (B.3) | 0.350 | 0.204 | 0.389 | 0.322 |
| Whisper-small, fine-tuned (B.3) | 0.156 | 0.071 | 0.200 | 0.123 |

*Table 3: WER and CER on the 1,000-clip test set. wav2vec 2.0 uses greedy CTC decoding without a language model.*

**Discussion.** Even after fine-tuning, wav2vec 2.0 only matches Whisper-small *without* any in-domain training (0.373 against 0.350), and remains far behind fine-tuned Whisper (0.156). We see three likely reasons:
- Whisper's 680,000 hours of diverse web audio (Radford et al., 2023) are closer to accented clinical speech than 960 hours of read audiobooks.
- Whisper's decoder conditions each token on the text already written and so acts as a language model, whereas greedy CTC predicts each character independently. Baevski et al. report that their results degrade sharply without a language model.
- Our model cannot write the digits that doses and dates require.

These results support recommending Whisper over CTC models for Ayamra.

**Limitations.** Each configuration was trained once, with one seed, and model selection used only 200 development clips. We did not add a language model, nor test the original recipe for a new output layer. The `<unk>` replacement was decided after inspecting test predictions; it changes no model parameters.

---

## Not part of the report: slide segment (about 1 minute)

**Title:** *The nurse who listened but never wrote: wav2vec2 halves its errors, but Whisper still wins*

**In the deck's analogy (decision 0013):** wav2vec2 is a nurse who has listened to a great deal of speech but never written any of it down.
- Hand her a blank notebook with new symbols (a new output layer) and she freezes: she writes nothing.
- Let her keep the notebook she already knows, and after training on our ward she writes about two words in three correctly.

**On the slide:**
1. A bar chart of WER: zero-shot 0.759, new output layer 1.000 ("wrote nothing"), fine-tuned **0.373**, with a dashed line for Whisper-small zero-shot at 0.350.
2. One line: "One-batch check: new output layer → stuck; original layer → learns."
3. A footer: "1.9 GPU hours on a free Kaggle T4. Cost: 0 USD. No digits, no language model."

**Speaker notes:** "Pre-training on speech helps: fine-tuning halved wav2vec2's errors. But it needed the right start: replace its output layer and it never learned to write. Even fine-tuned, it only matches Whisper before any training, which is why we recommend Whisper."

---

## References used (already in Section A's list, except Graves et al. 2006 which is there too)

- Baevski, Zhou, Mohamed and Auli (2020). wav2vec 2.0. NeurIPS 33.
- Graves, Fernández, Gomez and Schmidhuber (2006). Connectionist temporal classification. ICML.
- Radford, Kim, Xu, Brockman, McLeavey and Sutskever (2023). Robust speech recognition via large-scale weak supervision. ICML.
