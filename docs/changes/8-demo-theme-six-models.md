---
title: Demo - slide theme, six headline models, Transcribe locked while the clip uploads
owner: Joseph Delali Kodzo Etse
issue: "#8"
pr: "#42, #43"
ai-use: Claude Code wrote the styling, the six-model loading and the upload-aware button, and ran the VM checks; Joseph set the style and scope, tried the live site, and checked the summaries and skimmed the changes
---

# Demo: slide theme, six models, no more "no audio"

## What changed

- **#42, theme:** `demo/app.py` uses the slide deck's look:
  - brown, kente gold, a darker sand background, near-black;
  - Bookman headings and Calibri body text, with fallbacks;
  - a kente strip on the header and footer;
  - the light theme is pinned, so phones in dark mode keep the colours;
  - all model cards are the same height.
- **#43, six models:** the Live tab shows all six headline models in two rows of three: M3 fine-tuned, M4 LoRA, M3 zero-shot, M2 wav2vec2, M1 + LM and M1 greedy.
  - M2, M4 and zero-shot Whisper are optional (`M2_DIR`, `M4_DIR`, `M3_ZEROSHOT`).
  - Each column fills in as soon as its model finishes.
- **#43, upload fix:** the Transcribe button is locked while a recording uploads, and its label shows the state: Recording..., Uploading audio..., Transcribing.... Transcription starts by itself once the clip is on the server, so a slow phone upload no longer gives a "no audio" message.
- **Docs and checks:**
  - `demo/README.md`, `demo/requirements.txt` (adds `peft`) and `demo/ayamra-demo.service` are updated.
  - VM check: `demo/checks/vm-test-six-models-2026-12-06.md`. 17 of 18 outputs are identical to the saved test predictions; the exception is zero-shot Whisper's random fallback sampling on one 2 s clip.

## AI use in detail

- **What AI did:** Claude Code wrote the code, the tests and the README changes, deployed to the VM and ran the six-model check.
- **What the owner did themselves:** Joseph decided the live site's style, follows the slides, with a darker background. He found the "no audio" problem on his phone and asked for the button to wait for the upload and for all headline models to be shown. He recorded the demo video on the live site.
- **How the owner checked the AI's part:** Joseph used the live site, checked the summaries and skimmed the changes. The tests pass (62) and the VM check compares the outputs with the saved test predictions.

## Produced

- Results: [demo/checks/vm-test-six-models-2026-12-06.md](../../demo/checks/vm-test-six-models-2026-12-06.md)
