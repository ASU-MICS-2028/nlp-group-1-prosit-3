---
title: "Run 3 predictions with the <unk> marks replaced by spaces"
model: facebook/wav2vec2-base-960h fine-tuned on AfriSpeech, own letter layer kept (run 3)
owner: Alice Kare-Acquah
issue: "#5"
wer: "0.373"
gpu: none (laptop, text only)
cost: "0 USD"
date: 2026-12-04
ai-use: Claude made the file and scored it; Alice reviews
---

# Run 3 predictions with the `<unk>` marks replaced by spaces

- **From:** `../m2-wav2vec2-base-960h-keephead/predictions.csv`, the same model and the same decoding.
- **Command:** `sed 's/<unk>/ /g' predictions.csv > this folder/predictions.csv`, then `uv run python -m common.score` on it (`scores.json`, `stdout-score.log`).
- **Why:** `<unk>` is the symbol the model writes when it hears something it cannot spell, mostly digits. It is not a word, but the scorer keeps its letters (`unk`) and counts each one as a wrong word. `models/wav2vec2/predict.py` now does the same when it predicts.
- **Space, not nothing (Joseph's review, PR #30):** in about 20 places `<unk>` sits between two letters (`A<unk>B`), so deleting it glued two words into one. A space keeps them apart. Overall WER, CER and both domains are unchanged to three decimals; only Igbo moves, from 0.405 (deleted) to 0.407 (space).
- **Result:** WER **0.373**, CER 0.157 (clinical 0.412, general 0.345), against 0.421 and 0.185 as first decoded. See `../m2-wav2vec2-base-960h-keephead/run.md`.
