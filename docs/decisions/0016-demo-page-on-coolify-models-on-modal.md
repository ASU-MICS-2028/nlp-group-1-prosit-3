---
title: Run the demo page on the class Coolify server and its six models on Modal
status: Accepted
date: 2026-12-21
decided-by: Joseph
ai-use: Claude compared the hosts, built the Modal endpoint and the page image, and ran the checks; Joseph chose Modal
---

# 0016. Run the demo page on the class Coolify server and its six models on Modal

## Context

The dictation demo (#8) ran on a Google Compute Engine VM, `ayamra-demo` (e2-standard-4, europe-west9-b). The VM was billed all day, but people only use the page for a few minutes at a time. The class now has a shared Coolify server (`asumics-apps`, 4 CPUs, 8 GB, shared by every group), where each app should start at 512 MB of memory. Loading the six models needs several GB, so they cannot all load on that server.

## Options considered

- **Keep the VM:** works as it is, but it is billed every hour whether anyone uses it or not.
- **Everything on Coolify:** no extra service, but the six models need far more than the 512 MB to 1 GB an app should take on a shared server.
- **Hugging Face Space (free CPU):** creating the Space was refused with HTTP 402. Gradio Spaces need a PRO account (US$9 a month).
- **Page on Coolify, models on Modal:** the page alone used 325 MB in a local test. Modal starts a 4 CPU, 8 GB container only when someone transcribes and stops it after 5 idle minutes, so idle time costs nothing. The first clip after a quiet spell waits for that container to start.

## Decision

The Gradio page (`demo/Dockerfile`, no PyTorch) runs on Coolify at `https://nlp1-ayamra.asumics.online` with a 768 MB limit. The six models run in one Modal app, `ayamra-models` (`demo/modal_models.py`), loaded from the Modal volume `ayamra-models` with the same `load_models()` as before. The page sends each clip to Modal when `MODELS_URL` and `MODELS_KEY` are set. A wrong key gets HTTP 401. Then the VM and its firewall rule `allow-ayamra-demo` are deleted.

## Consequences

- No bill while nobody uses the demo. While Modal is awake it costs about US$0.25 an hour.
- The first clip after more than 5 idle minutes waits for Modal to start and load the models (see `eval/results/demo-modal/run.md`). Later clips take a few seconds per model.
- The times on the page now include the trip to Modal and back.
- The key is a Modal secret (`ayamra-demo-key`) and a Coolify env var, never in the repo.
- Running the demo on a laptop or a VM (`python -m demo.app` without `MODELS_URL`) works as before.
