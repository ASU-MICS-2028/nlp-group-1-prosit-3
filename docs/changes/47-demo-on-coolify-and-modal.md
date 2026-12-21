---
title: Demo page on the class Coolify server, models on Modal
owner: Joseph Etse
issue: "#47"
pr: "#TBD"
ai-use: Claude Code wrote the Modal endpoint, the page image, the checks and these records, and ran them; Joseph chose Modal, owns the Coolify and Modal accounts, and deletes the VM
---

# Demo page on the class Coolify server, models on Modal

## What changed

The dictation demo is live at https://nlp1-ayamra.asumics.online without the Google VM `ayamra-demo`.

- `demo/modal_models.py`: one Modal web endpoint that loads the six models with `load_models()` from the Modal volume `ayamra-models` and transcribes one clip with one model. A key keeps strangers out (HTTP 401). It stops after 5 idle minutes.
- `demo/app.py`: when `MODELS_URL` and `MODELS_KEY` are set, each column calls Modal (`remote_models`). The idle button update is now built fresh each time.
- `demo/Dockerfile`, `demo/requirements-page.txt`, `.dockerignore`: the page alone, with no PyTorch, for Coolify.
- `demo/README.md`: section 4 says how the live copy is set up and how to update it.
- Decision 0016, two learnings, and `eval/results/demo-modal/`.

## AI use in detail

- **What AI did:** Claude Code wrote `demo/modal_models.py`, `remote_models`, the Dockerfile, `check.py` and `live.py`. It uploaded the models to Modal, created the Coolify app, ran every check, found and fixed the two page bugs, and drafted the decision, learnings, run.md and this file.
- **What the owner did themselves:** Joseph asked to move the demo off the paid VM and chose Modal over a Hugging Face PRO Space. He owns the Modal and Coolify accounts and deletes the VM and its firewall rule.
- **How the owner checked the AI's part:** the transcripts were compared with each model's saved test predictions, on Modal directly and through the live page: 17 of 18 match both times, and the one difference is explained in run.md. A wrong key is refused.

## Produced

- Learnings: `learnings/librosa-needs-a-writable-numba-cache.md`, `learnings/gradio-update-objects-are-single-use.md`
- Decisions: `docs/decisions/0016-demo-page-on-coolify-models-on-modal.md`
- Results: `eval/results/demo-modal/`
