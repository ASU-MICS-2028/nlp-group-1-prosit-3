---
title: Dictation demo, RNN vs fine-tuned Whisper side by side
owner: Michael Boadi (built the Colab prototype); Joseph Etse (finishing touches)
issue: "#8"
pr: "#39"
ai-use: Michael built the Colab prototype; Claude rebuilt it into one side-by-side app, set up the VM and ran the real-model test; Joseph set the scope, chose the VM project and tried the live demo
---

# Dictation demo, RNN vs fine-tuned Whisper side by side

## What changed

- `demo/app.py`: one Gradio page. **Live** tab: record or upload a clip and M3 (fine-tuned Whisper-small), M1 (BiLSTM-CTC, greedy) and, when the LM is available, M1 + word 4-gram LM transcribe it side by side, each with its time. Transcribes by itself when a recording stops or an upload finishes, and shows "still uploading, try again" instead of failing when a phone has not finished uploading. **Test clips** tab: 30 short test clips with the reference and each model's saved transcript from `eval/results/*/predictions.csv`, wrong, missed and extra words highlighted, no model needed. Model cards read their test WER from `eval/results/*/scores.json`. Reuses `models/rnn_ctc/` (load_model, waveform_to_log_mel, greedy_decode), `models/whisper_full/zero_shot.py::generate_kwargs` and `common.data.load_audio`.
- `demo/colab_demo.ipynb`: Michael's Colab notebook, moved from `tests/` (that folder is for pytest). Header numbers corrected (M3: WER 15.6%, CER 7.1%; M1: 4 layers, hidden 512, 23.7M parameters, WER 49.6%, CER 19.8%); outputs cleared (one held a gradio.live link).
- `demo/README.md`, `demo/requirements.txt`, `demo/ayamra-demo.service`: how to get the models from the Drive, run it locally, and run it on a Google Compute Engine CPU VM under systemd; firewall, https-for-microphone and 504 troubleshooting notes.
- `tests/test_demo.py`: the page's helpers (scores, word highlighting, clip lookup, the uploading message), without loading any model or Gradio.
- Gradio stays out of `pyproject.toml`; the demo has its own `demo/requirements.txt`, so `uv run pytest` needs nothing new.

## AI use in detail

- **What AI did:** Claude Code:
  - rebuilt Michael's two Colab apps into `demo/app.py`, with a live tab and a test-clip tab;
  - wrote the README, requirements, systemd unit and helper tests;
  - created and set up the Google Compute Engine VM (`ayamra-demo`, project agroconnect-highlanders);
  - ran the first test with the real models.
- **What the owners did themselves:**
  - Michael built the first Colab version (`demo/colab_demo.ipynb`) and tested it with the team.
  - Joseph set the scope (fix Michael's version, one good-looking page, deployed on a Google VM), chose the VM project, unlocked SSH access and tried the live demo.
- **How the owners checked the AI's part:**
  - On the VM, the real-model run matched each model's saved test predictions word for word (`demo/checks/vm-test-2026-12-06.md`).
  - Joseph tried the live page.
  - The helper tests pass (`tests/test_demo.py`).

## Produced

- Learnings: none yet
- Checks: [demo/checks/vm-test-2026-12-06.md](../../demo/checks/vm-test-2026-12-06.md)
- Decisions: none
- Results: none (the demo reads `eval/results/m3-whisper-small-afrispeech`, `m1-bilstm4-h512-sub-specaug` and, once #36 merges, `m1-bilstm4-h512-lm4`)
