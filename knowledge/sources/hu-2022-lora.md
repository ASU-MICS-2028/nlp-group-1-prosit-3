---
title: "Hu et al. 2022: LoRA freezes a big model and trains a small low-rank update beside chosen weight matrices"
source: "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen. 2022. LoRA: Low-Rank Adaptation of Large Language Models. In International Conference on Learning Representations (ICLR 2022). arXiv:2106.09685 (v2 read). https://openreview.net/forum?id=nZeVKeeFYf9"
author: Eric Sunu
ai-use: "Claude drafted this from the arXiv v2 full text, checked every number against the paper's tables, and checked the venue against the authors' own citation in github.com/microsoft/LoRA; Eric reads the paper and reviews this note before Section B cites it"
---

# Hu et al. 2022: LoRA (Low-Rank Adaptation)

## In one paragraph
Full fine-tuning trains every weight. For a model the size of GPT-3 (175 billion weights), that means a full copy of the model per task, plus memory for the optimizer's numbers for every weight. Earlier work showed that big trained models have a low *intrinsic dimension*, meaning the useful changes live in a much smaller space (Li et al. 2018; Aghajanyan et al. 2020). The paper guesses that the *change* a model needs for a new task also has low rank. So LoRA freezes the pre-trained weights and trains only a low-rank update beside chosen weight matrices. Against GPT-3 175B fully fine-tuned with Adam, it trains about 10,000 times fewer weights and needs about 3 times less GPU memory. It matches or beats full fine-tuning on the three GPT-3 tasks tested. Unlike adapter layers, it adds no delay when the model is used.

## The method (Section 4)
- **The update:** a frozen weight matrix W0 (d × k) gets a trainable update ΔW = BA, where B is d × r and A is r × k. The rank r is much smaller than d and k. The layer computes h = W0·x + B·A·x.
- **Start:** A starts random (Gaussian) and B starts at zero, so ΔW is zero and training begins from exactly the original model.
- **Scaling:** the update is multiplied by alpha / r. The authors set alpha once and do not tune it. With Adam, tuning alpha is roughly the same as tuning the learning rate. Scaling by r means fewer settings need re-tuning when r changes.
- **No delay at use:** after training, W0 + BA can be added into one matrix, so the model runs exactly as fast as before. To switch task, subtract BA and add another task's B'A'.
- **A generalisation of full fine-tuning:** with LoRA on every matrix and r equal to the matrix's full rank, it can express roughly what full fine-tuning can. The paper argues this; it does not test it directly.
- **Where it goes:** attention weights only (query, key, value, output); the feed-forward (MLP) layers stay frozen, for simplicity and to save weights. Most experiments adapt query and value only.

## What it saves (Section 4.2, GPT-3 175B)
- **Memory:** training memory falls from 1.2 TB to 350 GB (up to two-thirds less), because frozen weights need no optimizer state.
- **Storage:** with r = 4 on query and value, the saved file shrinks from 350 GB to 35 MB.
- **Speed:** 25% faster training than full fine-tuning (43.1 against 32.5 tokens per second per V100 GPU), because most weights need no gradient.

## Results (Table 4, GPT-3 175B)

| Method | Weights trained | WikiSQL | MNLI-m | SAMSum (R1/R2/RL) |
|---|---|---|---|---|
| Full fine-tuning | 175,255.8M | 73.8 | 89.5 | 52.0/28.0/44.5 |
| Adapters (AdapterH) | 40.1M | 73.2 | 91.5 | 53.2/29.0/45.1 |
| **LoRA** | **4.7M** | 73.4 | **91.7** | **53.8/29.8/45.9** |
| LoRA | 37.7M | **74.0** | 91.6 | 53.4/29.2/45.1 |

It also matches or beats full fine-tuning on RoBERTa, DeBERTa (GLUE) and GPT-2 (E2E NLG). Every experiment is on text; there is no speech model.

## Which weights, and what rank (Section 7, GPT-3 175B)
- **Which weights (Table 5):** with a fixed budget of 18M weights, adapting query and value together (rank 4) scored 73.7 on WikiSQL and 91.3 on MNLI. Query alone (rank 8) scored only 70.4 and 91.0. The authors judge query plus value best overall. All four attention matrices at rank 2 scored as well or better (73.7 and 91.7).
- **What rank (Table 6):** for query plus value, ranks from 1 to 64 all scored 73.3 to 73.8 on WikiSQL. A rank as small as 1 was enough on these two tasks; query alone needed a higher rank.
- **But not everywhere:** the authors do not expect a small rank to work for every task. Their example: a task in a different language from pre-training might need a much larger rank, or full fine-tuning.
- **What the update does (Table 7):** ΔW boosts directions that are already present in W but not emphasised there. At rank 4 the boost is about 21 times.

## Limits the paper states
- Merged weights make it hard to mix tasks with different adapters in one batch (keeping them separate allows it, at some speed cost).
- Which matrices get LoRA is chosen by rules of thumb (heuristics).

## Limits (ours, reading it)
- **Text only:** no speech or audio. The authors say the idea applies to any dense layer, but Whisper is not tested.
- **One huge model:** the rank and weight-choice findings come from GPT-3 175B on two tasks. They may not hold for whisper-small (241.7M weights) on accented clinical speech.
- **No repeats reported** for the GPT-3 results.

## What it means for us (M4)
- **Our setup follows the paper:** B starts at zero (our test checks that an untrained adapter changes nothing); the update is scaled by alpha / r; and we put LoRA on query and value. We used alpha = 2r, following Liu et al. 2024 ([[liu-2024-whisper-fine-tuning]]), not alpha = r, and kept alpha / r at 2 when we changed the rank, as the paper's scaling intends.
- **Rank mattered more for us than in Table 6.** Rank 8 was 1.1 WER points worse than rank 32 on our test set (0.1853 against 0.1743), mostly on clinical speech (0.2379 against 0.2185). That is consistent with the paper's warning that a task far from pre-training may need a higher rank. We ran one seed per rank, so treat it as a hint ([[lora-rank-8-vs-32]]).
- **Memory:** the paper's reason (no optimizer state for frozen weights) fits our trial, where LoRA used 30% less GPU memory over 50 to 60 steps.
- **Speed:** the paper's 25% speed-up did not show on our L40S; both scripts ran at 0.40 s per step ([[lora-is-not-faster-when-the-cpu-feeds-the-gpu]]).
- **Storage:** same story as the paper at a smaller scale: a 14 MB adapter (14,176,064 bytes) instead of a 967 MB model.
- **For the demo (M5):** the adapter can be merged into Whisper, so dictation would be as fast as with M3's model. We have not measured merged against unmerged speed.

Related: [[lora]], [[peft]], [[liu-2024-whisper-fine-tuning]], [[lora-vs-full-fine-tuning]]
