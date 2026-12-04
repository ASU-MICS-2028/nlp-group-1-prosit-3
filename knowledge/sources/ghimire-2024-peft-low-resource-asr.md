---
title: "Ghimire et al. 2024: LoRA adapters trained on Whisper's weak spots, then merged, cut Nepali WER from 36.2% to 27.9%"
source: "Rupak Raj Ghimire, Prakash Poudyal and Bal Krishna Bal. 2024. Improving on the Limitations of the ASR Model in Low-Resourced Environments Using Parameter-Efficient Fine-Tuning. In Proceedings of the 21st International Conference on Natural Language Processing (ICON), pages 408–415, Chennai, India. NLPAI. https://aclanthology.org/2024.icon-1.47/ (open access)"
author: Eric Sunu
ai-use: "Eric read the paper and rewrote this note in his own words from a Claude-drafted reading note. Claude, Joseph and Eric each checked the numbers against Table 1 and Section 4 of the paper."
---

# Ghimire et al. 2024: targeted LoRA adapters for low-resource ASR

## In one paragraph

Out of the box, Whisper struggles with Nepali, so the authors use a three-stage pipeline to improve it. They start by fully fine-tuning Whisper-large-v2 on 4 hours of Nepali audio. Next, they identify the clips the model still misses, pull similar examples from a reserve pool of audio, and train a LoRA adapter specifically on those weak spots, repeating this loop three times. Finally, they combine the three adapters into a single weighted average and apply it to the fine-tuned model. This approach drops WER from 47.1% zero-shot to 36.2% after full fine-tuning, and down to 27.9% with the merged adapters.

## Setup

- **Data:** The SLR54 public Nepali speech corpus (157K clips, 165 hours, 527 speakers). They split off 4 hours for initial training and 20 minutes for validation, keeping the remainder as a reserve "stock" pool for targeted adapter training.
- **Model:** Whisper-large-v2 (1,550M parameters). Without fine-tuning, its transcriptions tended to drift into Hindi.
- **Stage 1 (Full fine-tuning):** All parameters are updated on the 4-hour training set to produce their baseline fine-tuned model, `FT_base`.
- **Stage 2 (Targeted adapters, Algorithm 1):**
  - Score each validation clip using CER (character error rate).
  - Flag a clip as "weak" if its CER exceeds a threshold set by the CER of the previous merged adapter.
  - Pull clips from the stock pool that share the same transcript label as those weak clips to form a new training subset.
  - Freeze `FT_base` and train a new LoRA adapter on that subset.
- **Stage 3 (Merging):** The three resulting adapters are combined into a single weighted average on top of `FT_base` using weights β = 0.7, 0.2, and 0.1 (selected via search).
- **LoRA settings:** Rank 32, alpha 64, 10% dropout, learning rate 1e-3, batch size 4, 5 epochs per adapter, fp16 precision, and 8-bit AdamW, implemented with the `peft` library.

## Results (WER, from Table 1)

| Model | What is trained | WER |
|---|---|---|
| Whisper-large-v2, zero-shot | nothing | 47.1% |
| FT_base, full fine-tune | all weights | 36.2% |
| Adapter 1 on FT_base | LoRA only | 31.1% |
| Adapter 2 on FT_base | LoRA only | 33.1% |
| Adapter 3 on FT_base | LoRA only | 30.1% |
| **Three adapters merged, on FT_base** | LoRA only | **27.9%** |

- Merging the three adapters cuts WER by 8.3 percentage points over `FT_base` and 19.2 points over zero-shot. Note that the paper refers to these as "more than 8%" and "more than 19% improvement" (and "more than 20%" in the results section), which are absolute percentage points rather than relative reductions.
- After three rounds the model began to overfit, which the authors put down to the small dataset.
- The authors mention earlier Nepali ASR baselines (an HMM at 29.45% WER and a CNN-GRU at 37.50% WER), but those come from other papers, and this one does not say they used the same test data, so they cannot be compared directly.

## The authors' conclusions

- Doing a full fine-tune first to adapt the model to the target language, then layering on LoRA adapters aimed at specific failure cases, beats full fine-tuning on its own.
- Merging multiple targeted adapters produces a single model that handles more weak spots than any individual adapter.
- They note two limitations of their own: relying on a simple CER threshold to flag weak clips, and only testing the method on Whisper.

## Limits (ours, reading it)

- **Unclear test split:** The 20-minute validation set is used to find weak clips, set the CER threshold, and tune β, yet the paper never specifies what split Table 1 was evaluated on. If those numbers come from the same validation set, the gains are likely overstated.
- **Small validation set and single runs:** With only one run per setup and 20 minutes of validation audio, small differences (like 31.1% vs. 30.1%) could easily be noise.
- **Missing efficiency metrics:** The paper omits training time, GPU memory usage, and adapter file sizes, so it offers no evidence on whether LoRA saved compute or storage.
- **Rigid weak-clip matching:** Pulling new training clips by matching exact transcript labels only works when the reserve pool contains repeated sentences.

## What it means for us

- **Supports M4's settings:** Ghimire et al. independently landed on the exact same LoRA settings we use in M4 (rank 32, alpha 64, learning rate 1e-3), despite working with a different language and a model roughly six times larger than whisper-small. This matches the learning rate we picked on our own dev clips (`learnings/lora-needs-a-learning-rate-near-1e-3.md`).
- **Stacking full fine-tuning and LoRA:** While M4 applies LoRA directly to the base Whisper model, their setup stacks LoRA on top of a fully fine-tuned model. That points to a possible next experiment: adding a LoRA adapter on top of M3's full fine-tune to see if it beats both.
- **Targeting clinical speech:** Our models struggle most with clinical audio (M4 rank 32 gets 0.2185 clinical WER vs. 0.1420 general WER). Training a targeted adapter specifically on missed clinical clips is a practical, untested next step for Ayamra.
- **Single-model deployment via merging:** Merging adapters lets a hospital combine specialized adapters (for example, per clinic or specialty) while still serving just one model. See [[model-merging]].
- **How to cite it in Sections A and B:** Use it alongside Liu et al. (2024) as a second study supporting our LoRA settings on Whisper for low-resource speech. Avoid comparing their WER directly to ours, since the language, model size, and dataset are all different.

Related: [[lora]], [[peft]], [[model-merging]], [[word-error-rate]]
