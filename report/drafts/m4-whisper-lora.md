---
title: "Section B draft: M4, Whisper + LoRA"
owner: Eric Sunu
issue: "#7"
status: stand-in draft by Claude; Eric rewrites it in his own words
ai-use: "Claude drafted the whole subsection and the slide from the committed run records as a stand-in, so Michael is not blocked; Eric rewrites it in his own words and checks every number against eval/results/ before it is final"
---

# Section B draft: M4, Whisper + LoRA

> **Stand-in draft.** Claude wrote the text below so the report and the deck are not blocked. Eric rewrites it in his own words before it is final. Every number comes from `eval/results/m4-*` and M3's records. Length: half a page to a page (decision 0006, one joint report).

---

## B.x Whisper + LoRA: training a small part of Whisper

**Method.** LoRA (Hu et al., 2022) keeps every weight of the pre-trained model frozen and learns a small correction beside chosen weight grids. For a frozen 768 × 768 grid W, it trains two thin matrices, A (768 × r) and B (r × 768), and the layer computes xW + xAB × (α / r). B starts at zero, so training starts from exactly the original Whisper. Following Liu et al. (2024), we put LoRA on the query and value grids of every attention block (72 grids), with rank r = 32 and α = 64. That trains 3,538,944 weights, 1.46% of whisper-small's 241.7M. We used the peft library.

**Training.** Everything else matched M3, so any difference comes from what is trained: the same base model and training data, 4,000 steps of 16 clips, the same warm-up and schedule, the same 200 dev clips to pick the best checkpoint, and the same decoding (English forced, temperature fallback). The one deliberate change is the learning rate. LoRA starts from zero and trains few weights, so it needs a larger rate than M3's 1e-5. Of three 1,000-step runs judged on dev, 1e-4 was clearly worst (dev WER 0.222) and 1e-3 best (0.201, tied with 5e-4). Ghimire et al. (2024) used the same rank, α and learning rate for LoRA on Whisper in Nepali. Training ran on one rented L40S GPU.

**Results.** Table 3 compares LoRA with zero-shot Whisper and M3's full fine-tune.

| Model | Weights trained | Saved size | WER | CER | Clinical WER | General WER |
|---|---|---|---|---|---|---|
| whisper-small, zero-shot | none | none | 0.350 | 0.204 | 0.389 | 0.322 |
| whisper-small, full fine-tune (M3) | 241.7M (100%) | 967 MB | **0.156** | **0.071** | **0.200** | **0.123** |
| **whisper-small + LoRA, rank 32** | 3.54M (1.46%) | 14 MB | 0.174 | 0.080 | 0.218 | 0.142 |
| whisper-small + LoRA, rank 8 | 0.88M (0.37%) | 3.6 MB | 0.185 | 0.086 | 0.238 | 0.147 |

*Table 3: Results on the shared 1,000-clip test set. Every run forces English and uses temperature fallback. Saved size is the file a hospital would store: the whole model for M3, only the adapter for LoRA.*

**What LoRA buys, and what it costs.**
- **Accuracy:** LoRA rank 32 is 1.9 WER points behind full fine-tuning (0.1743 against 0.1557), so it keeps 90% of full fine-tuning's gain over zero-shot (90.4%, from the unrounded scores). The gap is the same on clinical and general speech. Liu et al. (2024) saw a 4.0-point gap on Whisper-large-v2.
- **Failures:** it fixes Whisper's two typical failures almost as well as M3. Repetition loops fell from 45 clips to 13 (M3: 10), and spoken punctuation (writing the word *comma*) from 347 clips to 10 (M3: 12).
- **Storage:** the trained file is 14 MB instead of 967 MB. A hospital network could keep one base model and a small adapter for each clinic or specialty.
- **Memory:** in a short trial on the same GPU, LoRA used 30% less GPU memory (11,974 against 17,106 MiB).
- **Time:** not faster on our setup. Both methods took 0.40 s per step on the same GPU, which sat idle about a third of the time, consistent with one CPU core preparing the audio. The full rank-32 run took 0.80 GPU hours and cost 1.92 USD.
- **Rank:** rank 8 trains a quarter of the weights but loses 1.1 more points, mostly on clinical speech (0.238 against 0.218).

**Limits.** One training run per setting, a 200-clip dev set, and a learning rate chosen at rank 32 on short runs. M3 trained on a different GPU, so we compare speed only through the same-machine trial.

---

## Slide segment (about 1 minute, one slide)

**Title:** A pocket guide, not a retrain: LoRA keeps 90% of the gain with 1.5% of the weights

**Story hook (decision 0013, the deck's analogy):** the nurse keeps everything she already knows. Instead of sending her back to school, we hand her a short pocket guide for our ward, and she gets nearly as good.

**On the slide:**
1. Three bars of test WER: zero-shot 0.350, full fine-tune 0.156, LoRA 0.174.
2. Two side-by-side numbers: weights trained 241.7M against 3.5M; saved size 967 MB against 14 MB.
3. Footer: LoRA rank 32: 0.80 GPU hours and 1.92 USD on one rented L40S. M3: 2.8 hours on a free Kaggle T4.

**Speaker notes:** LoRA keeps Whisper frozen and trains a small add-on, 1.5% of the weights. It recovers 90% of what full fine-tuning gained and fixes the same failures, loops and spoken punctuation. It gives up 1.9 WER points (0.1743 against 0.1557), spread evenly over clinical and general speech. A hospital network would choose it to keep one base model and swap in a 14 MB adapter per clinic, not to train faster: on our setup it was not faster.

---

## Facts behind the draft (for checking and rewriting)

**Model and setup.**
Facts: Whisper-small stays frozen (241,734,912 weights). Beside each query and value weight grid (72 grids of 768 × 768, in every encoder and decoder attention block) LoRA adds two small matrices, A (768 × r) and B (r × 768), so the layer computes x·W + x·A·B × (alpha / r). B starts at zero, so training starts from exactly the original Whisper. Rank 32, alpha 64: 3,538,944 trained weights, 1.46% of whisper-small's 241,734,912 weights (peft prints 1.44% because it divides by the model plus the adapters; say which one you use). Settings from Liu et al., 2024 (`knowledge/sources/liu-2024-whisper-fine-tuning.md`). The original LoRA paper is Hu et al., 2022 (ICLR), summarised in `knowledge/sources/hu-2022-lora.md`: B starts at zero, the alpha / r scaling, and query plus value as the paper's best pair. Read the note (and ideally the paper) before citing it. Library: `peft` (decision 0014).

**Training.**
Facts: same base model, all 28 train files, 4,000 steps of 16 clips, 500 warm-up steps then linear decay, fp16, best checkpoint by WER on the same 200 dev clips, forced English with temperature fallback, same test set and scorer. Learning rate 1e-3 instead of M3's 1e-5, chosen on dev from three 1,000-step runs (1e-4: 0.222, 5e-4: 0.201, 1e-3: 0.201). Hardware: one Modal L40S (decision 0015).

**Results.** Table 3 is in the draft above. Every number is from `scores.json` in `eval/results/m3-whisper-small-zeroshot-fallback/`, `m3-whisper-small-afrispeech/`, `m4-whisper-small-lora-r32/` and `m4-whisper-small-lora-r8/`.

Model size: Joseph's Table 1 says 244M (OpenAI's published figure); our count from the model itself is 241,734,912. Use one, and say which.

Where the sizes come from: LoRA adapters are measured files (`adapter-size.log`: 14,176,064 and 3,558,936 bytes). M3's 967 MB is its 241,734,912 weights × 4 bytes (fp32) = 966,939,648 bytes; the same-machine trial measured its saved folder at 926M with `du -h`, which counts MiB (`eval/results/m4-trial/saved-size-probe-full.log`).

**What LoRA buys, and what it costs.**
Facts to draw on:
- Accuracy: LoRA rank 32 is 1.86 WER points behind full fine-tuning and recovers 90% of its gain over zero-shot. Liu et al. (2024) saw 4.0 points on Whisper-large-v2.
- Failures fixed just as well: loops 45 → 13 (M3: 10); spoken punctuation 347 → 10 (M3: 12).
- Memory: on the same L40S, 11,974 MiB against 17,106 MiB at 16 clips per step (30% less), measured over a 50- to 60-step trial. The full LoRA run reached 12,828 MiB; M3's full-run peak on the L40S was not measured.
- Storage: a 14 MB adapter instead of a 967 MB model; many clinics or specialties could share one base model.
- Time: no faster here. Both scripts ran at 0.40 s per step on the same L40S, with the GPU idle about a third of the time; consistent with one CPU core preparing the audio (not profiled). The rank 32 run took 0.80 GPU hours and 1.92 USD in all.
- Rank: rank 8 trains a quarter of the weights and loses 1.1 more points, mostly on clinical speech (0.238 against 0.218).

**Limits.** Facts: one seed per run; 200 dev clips; learning rate chosen at rank 32 on short runs; M3 ran on a different GPU, so wall-clock times are compared only through the same-machine trial.
