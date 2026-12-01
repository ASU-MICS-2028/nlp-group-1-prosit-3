---
title: "Section B skeleton: M4, Whisper + LoRA"
owner: Eric Sunu
issue: "#7"
status: skeleton, waiting for Eric's words
ai-use: "Claude laid out the structure, the tables and the facts from the committed run records; every sentence marked YOUR WORDS is Eric's, and Eric checks every number against eval/results/"
---

# Section B skeleton: M4, Whisper + LoRA

Every number below comes from a committed run record: `eval/results/m4-*/run.md`, `scores.json`, `failure-checks.csv`, and M3's records for comparison. Target length: about half a page (decision 0006). Replace each `[YOUR WORDS: ...]` with your own sentences; the facts under each prompt are there to draw on, not to copy.

---

## B.x Whisper + LoRA: training a small part of Whisper

**Model and setup.** [YOUR WORDS: what LoRA does, in two or three sentences.]
Facts: Whisper-small stays frozen (241,734,912 weights). Beside each query and value weight grid (72 grids of 768 × 768, in every encoder and decoder attention block) LoRA adds two small matrices, A (768 × r) and B (r × 768), so the layer computes x·W + x·A·B × (alpha / r). B starts at zero, so training starts from exactly the original Whisper. Rank 32, alpha 64: 3,538,944 trained weights, 1.46% of whisper-small's 241,734,912 weights (peft prints 1.44% because it divides by the model plus the adapters; say which one you use). Settings from Liu et al., 2024 (`knowledge/sources/liu-2024-whisper-fine-tuning.md`). The original LoRA paper is Hu et al., 2022 (ICLR), summarised in `knowledge/sources/hu-2022-lora.md`: B starts at zero, the alpha / r scaling, and query plus value as the paper's best pair. Read the note (and ideally the paper) before citing it. Library: `peft` (decision 0014).

**Training.** [YOUR WORDS: what was kept the same as M3 and why, and the one deliberate difference.]
Facts: same base model, all 28 train files, 4,000 steps of 16 clips, 500 warm-up steps then linear decay, fp16, best checkpoint by WER on the same 200 dev clips, forced English with temperature fallback, same test set and scorer. Learning rate 1e-3 instead of M3's 1e-5, chosen on dev from three 1,000-step runs (1e-4: 0.222, 5e-4: 0.201, 1e-3: 0.201). Hardware: one Modal L40S (decision 0015).

**Results.** [YOUR WORDS: one sentence introducing Table 3.]

| Model | Weights trained | Saved size | WER | CER | Clinical WER | General WER |
|---|---|---|---|---|---|---|
| whisper-small, zero-shot | none | none | 0.350 | 0.204 | 0.389 | 0.322 |
| whisper-small, full fine-tune (M3) | 241.7M (100%) | 967 MB | **0.156** | **0.071** | **0.200** | **0.123** |
| **whisper-small + LoRA, rank 32** | 3.54M (1.46%) | 14 MB | 0.174 | 0.080 | 0.218 | 0.142 |
| whisper-small + LoRA, rank 8 | 0.88M (0.37%) | 3.6 MB | 0.185 | 0.086 | 0.238 | 0.147 |

*Table 3: [YOUR WORDS: caption. Facts: 1,000-clip test set; every run uses forced English and temperature fallback; saved size is the trained file only (M3: the whole model; LoRA: the adapter).]*

Model size: Joseph's Table 1 says 244M (OpenAI's published figure); our count from the model itself is 241,734,912. Use one, and say which.

Where the sizes come from: LoRA adapters are measured files (`adapter-size.log`: 14,176,064 and 3,558,936 bytes). M3's 967 MB is its 241,734,912 weights × 4 bytes (fp32) = 966,939,648 bytes; the same-machine trial measured its saved folder at 926M with `du -h`, which counts MiB (`eval/results/m4-trial/saved-size-probe-full.log`).

**What LoRA buys, and what it costs.** [YOUR WORDS: two to four short points.]
Facts to draw on:
- Accuracy: LoRA rank 32 is 1.86 WER points behind full fine-tuning and recovers 90% of its gain over zero-shot. Liu et al. (2024) saw 4.0 points on Whisper-large-v2.
- Failures fixed just as well: loops 45 → 13 (M3: 10); spoken punctuation 347 → 10 (M3: 12).
- Memory: on the same L40S, 11,974 MiB against 17,106 MiB at 16 clips per step (30% less), measured over a 50- to 60-step trial. The full LoRA run reached 12,828 MiB; M3's full-run peak on the L40S was not measured.
- Storage: a 14 MB adapter instead of a 967 MB model; many clinics or specialties could share one base model.
- Time: no faster here. Both scripts ran at 0.40 s per step on the same L40S, with the GPU idle about a third of the time; consistent with one CPU core preparing the audio (not profiled). The rank 32 run took 0.80 GPU hours and 1.92 USD in all.
- Rank: rank 8 trains a quarter of the weights and loses 1.1 more points, mostly on clinical speech (0.238 against 0.218).

**Limits.** [YOUR WORDS: one or two sentences. Facts: one seed per run; 200 dev clips; learning rate chosen at rank 32 on short runs; M3 ran on a different GPU, so wall-clock times are compared only through the same-machine trial.]

---

## Slide segment (about 1 minute, one slide)

**Title:** [YOUR WORDS: a short claim, like Joseph's "Teach the listener our clinic: fine-tuned Whisper halves the errors"]

**Story hook (decision 0013, the deck's analogy):** the skilled nurse from abroad is not retrained from scratch; she gets a short pocket guide for our ward. [YOUR WORDS: one or two sentences in your own voice.]

**On the slide:**
1. Three bars of test WER: zero-shot 0.350, full fine-tune 0.156, LoRA 0.174.
2. Two side-by-side numbers: weights trained 241.7M against 3.5M; saved size 967 MB against 14 MB.
3. Footer: [YOUR WORDS: one line on cost, e.g. GPU time and USD from `eval/results/m4-whisper-small-lora-r32/run.md`.]

**Speaker notes:** [YOUR WORDS: three or four sentences: what the pocket guide gets right, what it gives up (1.9 points, mostly clinical words), and when a hospital would choose it.]
