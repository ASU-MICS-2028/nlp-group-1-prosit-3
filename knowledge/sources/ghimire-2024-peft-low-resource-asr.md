---
title: "Ghimire et al. 2024: LoRA adapters trained on Whisper's weak spots, then merged, cut Nepali WER from 36.2% to 27.9%"
source: "Rupak Raj Ghimire, Prakash Poudyal and Bal Krishna Bal. 2024. Improving on the Limitations of the ASR Model in Low-Resourced Environments Using Parameter-Efficient Fine-Tuning. In Proceedings of the 21st International Conference on Natural Language Processing (ICON), pages 408–415, Chennai, India. NLPAI. https://aclanthology.org/2024.icon-1.47/ (open access)"
author: Eric Sunu
ai-use: "Stand-in: Claude read the paper and drafted this note, checking every number against the PDF's Table 1 and Section 4; Eric reviews it and rewrites it in his own words"
---

# Ghimire et al. 2024: targeted LoRA adapters for low-resource ASR

## In one paragraph

Whisper does badly on Nepali out of the box, so the authors improve it in three stages. First they fully fine-tune Whisper-large-v2 on 4 hours of Nepali. Then they find the clips the model still gets wrong, pull more clips like them from a spare pool, and train a small LoRA adapter on just those. They repeat this three times. Finally they merge the three adapters into one weighted average and add it to the model. WER falls from 47.1% (zero-shot) to 36.2% (full fine-tune) to 27.9% (with the merged adapters).

## Setup

- **Data:** SLR54, a public Nepali speech corpus: 157K clips, 165 hours, 527 speakers. They use 4 hours to train, 20 minutes to validate, and keep the rest as a spare "stock" pool for the adapters.
- **Model:** Whisper-large-v2 (1,550M weights). Zero-shot, its output drifted towards Hindi.
- **Stage 1, full fine-tune:** all weights trained on the 4 hours. They call the result FT_base.
- **Stage 2, targeted adapters (their Algorithm 1):**
  - score every validation clip by CER (character error rate);
  - a clip is "weak" if its CER is above a threshold, set to the CER of the previous merged adapter;
  - clips in the stock pool with the same transcript label as a weak clip become the training set for the next adapter;
  - a LoRA adapter is trained on FT_base with those clips, while FT_base stays frozen.
- **Stage 3, merge:** the adapters are added together with weights β = 0.7, 0.2 and 0.1 (found by a search), into one adapter on top of FT_base.
- **LoRA settings:** rank 32, alpha 64, dropout 10%, learning rate 1e-3, batch 4, 5 epochs per adapter, fp16, 8-bit AdamW, the `peft` library.

## Results (WER, from Table 1)

| Model | What is trained | WER |
|---|---|---|
| Whisper-large-v2, zero-shot | nothing | 47.1% |
| FT_base, full fine-tune | all weights | 36.2% |
| Adapter 1 on FT_base | LoRA only | 31.1% |
| Adapter 2 on FT_base | LoRA only | 33.1% |
| Adapter 3 on FT_base | LoRA only | 30.1% |
| **Three adapters merged, on FT_base** | LoRA only | **27.9%** |

- The merged model is 8.3 points better than FT_base and 19.2 points better than zero-shot. These are points, not percent of the old value. The paper calls them "more than 8%" and, in the abstract, "more than 19% improvement" (the results section says "more than 20%"), so read its percentages as points.
- Training more adapters stopped helping after three: the model began to overfit, because the data is small.
- They compare with older Nepali systems: an HMM at 29.45% and a CNN-GRU at 37.50% WER. Those were scored on other data splits, so this is not a like-for-like comparison.

## The authors' conclusions

- Full fine-tuning first, to bring the language back into the model, then LoRA adapters aimed at its weak spots, works better than full fine-tuning alone.
- Merging several adapters gives one model that fixes more weak spots than any single adapter.
- Their own limits: the "weak clip" test uses a simple CER threshold, and they only tried Whisper.

## Limits (ours, reading it)

- **No separate test set is named.** The 20 validation minutes pick the weak clips, set the threshold and choose β, and the paper does not say which data Table 1 is scored on. If it is the same validation set, the numbers are optimistic.
- **One run per setting** and only 20 minutes of validation audio, so small gaps (31.1% against 30.1%) could be noise.
- **No cost reported:** no training time, GPU memory or adapter size, so the paper cannot tell us whether LoRA was cheaper.
- **The weak-clip search matches whole transcript labels.** It only finds new training clips if the stock pool repeats the same sentences.

## What it means for us

- **M4 uses the same LoRA settings** (rank 32, alpha 64, learning rate 1e-3). Ghimire et al. found them by their own search, on another language and a model about six times larger than whisper-small. That is independent support for our choice, which we checked on our own dev clips (`learnings/lora-needs-a-learning-rate-near-1e-3.md`).
- **They put LoRA on top of a fully fine-tuned model; M4 puts it on the original Whisper.** Their result suggests the two can stack: M3's full fine-tune plus a LoRA adapter might beat both. We have not tested that.
- **Targeted adapters fit our weakest area.** Our models do worst on clinical speech (M4 rank 32: 0.2185 clinical against 0.1420 general WER). Training an adapter on the clinical clips the model gets wrong is a concrete next step for Ayamra, but untested.
- **Merging keeps it to one model.** Several adapters (say one per clinic or specialty) can be merged so that the hospital still runs a single model. See [[model-merging]].
- **For Section A and B:** cite it as a second study that used these LoRA settings on Whisper for a low-resource language, alongside Liu et al. 2024. Do not compare its WER with ours: different language, model and data.

Related: [[lora]], [[peft]], [[model-merging]], [[word-error-rate]]
