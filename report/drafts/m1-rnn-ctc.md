---
title: "Section B: M1, BiLSTM + CTC baseline trained from scratch"
owner: Bernard Marfo
issue: "#4"
status: submission draft, for Bernard's final read
ai-use: Antigravity drafted the report subsection and slide segment from the committed run logs, scores.json, and predictions.csv files; Bernard ran both Kaggle sessions, reviewed the prose, and verified every number against eval/results/m1-*/
---

# Section B: M1, BiLSTM + CTC baseline trained from scratch

*Report text starts here. Every number comes from `eval/results/m1-*/` and the team's shared `eval/results/` records.*

---

### B.1 BiLSTM + CTC baseline

**Model and implementation.** To test the consultant's recommendation fairly, we built a stacked Bidirectional LSTM acoustic model trained from scratch with Connectionist Temporal Classification (CTC; Graves et al., 2006) in PyTorch (`models/rnn_ctc/`). Raw waveforms are resampled to 16 kHz mono and converted into 80-band log-mel spectrograms using a 25 ms window (`N_FFT = 400`) and a 10 ms hop (`HOP_LENGTH = 160`), with per-clip zero-mean, unit-variance standardisation (`models/rnn_ctc/data.py`). Feeding 100 frames per second directly into an RNN makes long clinical utterances slow and harder to align, so we place a lightweight 2-layer strided convolutional frontend (`Conv2d(1, 32, k=3, s=2, p=1) -> BatchNorm2d -> ReLU`, repeated twice) before the recurrent stack, downsampling both time and frequency by 4x (40 ms per frame, `32 x 20 = 640` features per step). The recurrent encoder is a stacked Bidirectional LSTM (`pack_padded_sequence` / `pad_packed_sequence` so zero-padding never corrupts backward hidden states), followed by `LayerNorm` and a linear projection to 39 output classes: `<blank>` (index 0), space, `a-z`, `0-9`, and `'` — matching `common.score.normalize` so the model can output digits for clinical doses and dates (`models/rnn_ctc/model.py`). Decoding uses greedy CTC (frame-wise argmax, collapsing consecutive repeats and removing `<blank>`), with no external language model.

**Training pipeline and verification.** Because the AfriSpeech-200 training split spans 28 Parquet shards (~55 GB), loading all audio bytes into RAM exceeds free cloud memory limits. We therefore stream one shard at a time via a PyTorch `IterableDataset` (`AfriSpeechCTCStreamDataset`), shuffling shard order and 128-row batches each epoch, filtering out clips over 20 s, empty transcripts, and any clip whose subsampled frame count cannot satisfy the CTC alignment constraint (`T >= U + 2`), and partitioning shards across `DataLoader` workers. Before using GPU time, we validated the entire pipeline with 11 unit tests (`tests/test_rnn_ctc.py`) and a local CPU overfit check on 8 real AfriSpeech `dev` clips from one shard, confirming loss dropped from 5.59 to 0.87 (`CER 1.00 -> 0.26` over 200 epochs) and verifying atomic checkpoint resuming (`last.pt`).

We ran two controlled full-dataset training configurations on a free Kaggle Tesla T4 (16 GB VRAM, 0 USD) using `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `ReduceLROnPlateau` (`factor = 0.5`, `patience = 2` on dev loss), gradient norm clipping at 5.0, CUDA mixed precision with float32 `CTCLoss(zero_infinity=True)`, batch size 32, and model selection by best WER across all 3,036 valid `dev` clips (<= 20 s):

- **Run 1 (baseline, `m1-bilstm3-h256-sub`):** 3-layer BiLSTM, hidden size 256 per direction (5.0M parameters), dropout 0.2, no SpecAugment, 20 epochs (**7.3 GPU hours**). Training loss fell steadily (`2.09 -> 0.41`), but dev loss bottomed at Epoch 12 (`1.12`) and crept up to `1.19` by Epoch 20 (best dev WER `0.639`, dev CER `0.259`), showing clear overfitting to training speakers.
- **Run 2 (scaled + regularised, `m1-bilstm4-h512-sub-specaug`):** 4-layer BiLSTM, hidden size 512 per direction (23.7M parameters), dropout 0.3, **SpecAugment** (2 frequency masks up to 12 mel bands and 2 time masks up to 35 frames), 25 epochs (**9.3 GPU hours**). After a brief 1-epoch blank plateau under SpecAugment, dev loss decreased monotonically to Epoch 25 (`0.848`), eliminating Run 1's overfitting and reaching best dev WER `0.518` (dev CER `0.200`).

**Results.** Table 1 compares both RNN runs on the shared 1,000-clip test set (`common/test_set.csv`) alongside the team's pretrained transformer models.

| Model | Params | GPU hours | WER | CER | Clinical WER | General WER |
|---|---:|---:|---:|---:|---:|---:|
| M1 Run 1: BiLSTM + CTC (`3L x 256`, no SpecAug) | 5.0M | 7.3 h (T4) | 0.612 | 0.252 | 0.567 | 0.645 |
| **M1 Run 2: BiLSTM + CTC (`4L x 512` + SpecAug)** | **23.7M** | **9.3 h (T4)** | **0.496** | **0.198** | **0.445** | **0.533** |
| M1 Run 2 + word 4-gram LM at decoding (#36) | 23.7M | 0.8 h (L4, decoding only) | 0.342 | 0.174 | 0.298 | 0.373 |
| M2: `wav2vec2-base-960h` + CTC, fine-tuned (B.2) | 95M | 1.9 h (T4) | 0.373 | 0.157 | 0.412 | 0.345 |
| M3: `whisper-small`, zero-shot (B.3) | 244M | — | 0.350 | 0.204 | 0.389 | 0.322 |
| M4: `whisper-small` + LoRA r=32 (B.4) | 244M (1.5% trained) | 0.8 h (L40S) | 0.174 | 0.080 | 0.219 | 0.141 |
| M3: `whisper-small`, fine-tuned 4k (B.3) | 244M | 2.8 h (T4) | 0.156 | 0.071 | 0.200 | 0.123 |

*Table 1: Test-set WER and CER across all 1,000 clips (500 clinical, 500 general). M1 Runs 1–2 use greedy CTC decoding with no external language model; the LM row decodes the same Run 2 checkpoint with beam search and a word 4-gram (`eval/results/m1-bilstm4-h512-lm4/`).*

Scaling capacity and adding SpecAugment (Run 2) reduced overall WER by **11.6 percentage points** (`0.612 -> 0.496`) and improved every accent with at least 30 test clips: Hausa (`0.575 -> 0.440`), Swahili (`0.581 -> 0.490`), Igbo (`0.625 -> 0.494`), Yoruba (`0.636 -> 0.509`), and Zulu (`0.708 -> 0.594`). Notably, unlike the pretrained transformers, M1 achieved lower error on clinical speech (`0.445`) than general speech (`0.533`), because AfriSpeech-200's training split is heavily clinical and M1 has no outside general-English pretraining.

**Error behaviour and sample comparison.** Although Run 2 reaches **80.2% character accuracy** (CER `0.198`), its word error rate (`0.496`) is **2.5x higher** than its CER. Because greedy CTC predicts characters frame-by-frame with no language model, it produces phonetically readable approximations where a single dropped or swapped letter ruins the entire word, and it fails on rare clinical drug names:

| Domain / Accent | Reference (`common/test_set.csv`) | M1 Run 2 (`4L x 512`, WER 0.496) | M3 Whisper fine-tuned (WER 0.156) |
|---|---|---|---|
| Clinical (Ijaw) | `he was then transferred to the icu for further stabilization` | `he was ten transer to the icu for furter stigiaiation` | `he was then transferred to the icu for further stabilization` |
| Clinical (Angas) | `lopressor and digoxin held today dt low hr` | `slgro and di wsng nin today at low hr` | `lopressor and digoxin held today at low hr` |
| General (Eggon) | `idowu appealed to the lagos state government to enforce the law banning okada riders in the state` | `edou ape pealed to the lagos stane government to enforcte the la baning okada riders in the state` | `idowu appealed to the lagos state government to enforce the law banning okada riders in the state` |

**Discussion and limitations.** Giving the consultant's RNN recommendation a fair, regularised architecture confirms that a BiLSTM + CTC model genuinely learns African-accented speech from AfriSpeech-200 alone (cutting WER from `0.612` to `0.496` with SpecAugment). Yet even our best RNN has **more than 3x the word error rate** of fine-tuned `whisper-small` (`0.496` vs. `0.156`) while taking **3.3x longer to train** on the same Kaggle T4 (9.3 h vs. 2.8 h) — and cannot even match zero-shot `whisper-small` (`0.350`). For hospital dictation, mishearing drugs such as `lopressor` and `digoxin` is clinically unsafe. Our comparison has four limits: (1) M1 vs. M2–M4 bundles architecture (recurrent vs. transformer) with pretraining (0 h vs. 960–680,000 h); (2) each RNN configuration was trained once with a single seed; (3) dev loss was still gently falling at Epoch 25 (`0.882 -> 0.848`); and (4) the headline M1 numbers use greedy decoding without a language model.

**Testing limitation (4): adding a word language model.** We decoded the same Run 2 checkpoint with beam search (width 64) and a KenLM word 4-gram built from the training transcripts only, choosing its weight on 500 dev clips (α = 0.5, β = 0). Test WER fell from `0.496` to **`0.342`** (CER `0.198 -> 0.174`; clinical `0.445 -> 0.298`; general `0.533 -> 0.373`), with no retraining. 121 test sentences also appear in the training text; on the other 879 the gain holds (`0.496 -> 0.352`). The LM fixes near-misses (`he was ten transer to the icu for furter stigiaiation` → `he was then transfer to the icu for further stabilization`) but not words the RNN heard badly (`slgro and di wsng nin` → `soro and i was in` for *lopressor and digoxin*). The decoded RNN now edges past zero-shot `whisper-small` (`0.350`) and greedy `wav2vec2` (`0.373`), but fine-tuned Whisper still makes less than half its errors (`0.156`), so the recommendation stands.

---

## Not part of the report: slide segment (Slides 5–6, about 1.5 minutes)

*Follows the team slide plan on Issue #11 and Decision 0013 (the nurse-learning-the-ward analogy).*

### Slide 5
- **Section label:** `2 · THE TRAINEE` | **Adinkra:** *Nea onnim no sua a, ohu* ("by learning, one comes to know")
- **Title:** *How the consultant's RNN hears: one frame at a time*
- **On the slide:**
  - **Analogy line:** A brand-new trainee with zero prior experience — trained only on our ward's recordings.
  - **Simple 4-box pipeline diagram (builds in one step at a time):**
    1. **Audio → Log-Mel Spectrogram** (80 frequency bands every 10 ms)
    2. **2-layer Conv2d (4x subsampling)** (compresses time 10 ms → 40 ms + `BatchNorm2d`)
    3. **Stacked BiLSTM** (reads forward & backward, carrying a hidden state step by step)
    4. **CTC output (`<blank>` + 38 chars)** (aligns audio to letters without frame labels; merges repeats)
  - **Bottom source line:** `Source: models/rnn_ctc/ (model.py, data.py, train.py); Graves et al. (2006).`
- **Speaker notes:**
  `BERNARD (about 1.5 minutes for slides 5 and 6).` "The consultant suggested an RNN. In our analogy, an RNN trained from scratch is a brand-new trainee with no prior clinical or English listening experience — everything she knows comes only from our ward's recordings. Here is how our BiLSTM works: we turn raw speech into an 80-band log-mel spectrogram, compress it 4x with two convolution layers so long clinical notes fit, and pass it through a bidirectional LSTM that reads one frame at a time forward and backward. Because nobody labeled which millisecond matches which letter, CTC loss adds a blank token so the network learns alignment automatically."

### Slide 6
- **Section label:** `2 · THE TRAINEE`
- **Title:** *Trained only on our ward: 0.612 → 0.496 WER, still 3× behind Whisper*
- **Big number callout:** **0.612 → 0.496 WER** *(CER 0.198)*
- **On the slide (builds in one item at a time):**
  1. **Run 1 (`3L × 256`, 5.0M params, 7.3 h T4):** **0.612 WER** — overfit after Epoch 12 (`dev_loss` rose 1.12 → 1.19).
  2. **Run 2 (`4L × 512` + SpecAugment, 23.7M params, 9.3 h T4):** **0.496 WER** (Clinical **0.445**, General **0.533**).
  3. **Why it still falls short (Q2):**
     - **No prior language model → phonetic spelling:** *"transferred to the icu for further stabilization"* → *"transer to the icu for furter stigiaiation"* (CER 0.198 vs. WER 0.496).
     - **Unsafe on rare drug names:** *"lopressor and digoxin"* → *"slgro and di wsng"*.
     - **3.3× slower to train than Whisper-small** on the same free Kaggle T4 (9.3 h vs. 2.8 h), yet still **3.2× worse** (0.496 vs. 0.156).
  - **Bottom source line:** `Source: eval/results/m1-bilstm3-h256-sub/, eval/results/m1-bilstm4-h512-sub-specaug/, docs/gpu-log.md.`
- **Speaker notes:**
  "We gave the RNN a fair shot across two full Kaggle T4 runs at zero cost. Our 3-layer baseline hit 0.612 WER and started overfitting after epoch 12. Scaling to 4 layers with 512 hidden units and adding SpecAugment fixed the overfitting and cut word error by 11.6 points down to 0.496 — and clinical WER dropped to 0.445. That proves the RNN genuinely learned from our recordings, getting 80% of characters right. But without prior listening or a language model, it spells phonetically — turning 'further stabilization' into 'furter stigiaiation' and scrambling drug names like 'lopressor' and 'digoxin' — while taking 9.3 hours on a T4 compared to 2.8 hours for Whisper. Next, Alice shows what happens when a model has listened to speech before arriving on the ward."

---

## References used

- Graves, Fernández, Gomez and Schmidhuber (2006). Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks. ICML.
- Olatunji et al. (2023). AfriSpeech-200: Pan-African accented speech dataset for clinical and general domain ASR. TACL.
- Park et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. Interspeech.
