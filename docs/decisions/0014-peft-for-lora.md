---
title: peft for M4's LoRA adapters
status: Accepted
date: 2026-12-01
decided-by: Eric
ai-use: Claude proposed and wrote the record; Eric approved
---

# 0014. peft for M4's LoRA adapters

## Context

M4 trains LoRA adapters on Whisper. Decision 0011 said M4 would add `peft` in its own decision, and every new dependency needs one (0008).

## Options considered

- **`peft` (Hugging Face):** two calls (`LoraConfig`, `get_peft_model`) freeze Whisper and add the adapters. It saves only the adapter (about 14 MB at rank 32), and the `transformers` pipeline that M3 uses for prediction loads that folder as it is.
- **Writing LoRA ourselves:** a wrapper around each weight grid, about 30 lines, plus our own saving and loading. More code to defend in the viva, for no gain.
- **`loralib` (Microsoft):** older, and not tied into `transformers`' saving and loading, so prediction would need extra code.

## Decision

Add `peft>=0.22.0`. It also brings `accelerate` and `psutil` into `uv.lock`.

## Consequences

- M4's training script is a short wrapper around M3's loop, and M3's prediction and scoring scripts work on M4's adapters unchanged.
- `uv sync` downloads three more small packages for everyone. Nobody else's code imports them.
