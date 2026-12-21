---
title: "Demo on the class Coolify server with its six models on Modal: same transcripts, cold start timed"
model: all six demo models (M3, M4, M3 zero-shot, M2, M1 + LM, M1), unchanged, loaded by demo/app.py's load_models on Modal
owner: Joseph Etse
issue: "#47"
gpu: none. Modal CPU container (4 CPUs, 8 GB), us-east
cost: "under 1 USD (Modal image builds and these checks)"
date: 2026-12-21
ai-use: Claude wrote the Modal endpoint, the page image and both check scripts, and ran them; the saved test predictions are the reference
---

# Demo page on Coolify, models on Modal (#47)

Decision 0016. The page is `https://nlp1-ayamra.asumics.online`. The models are the Modal app `ayamra-models` (`demo/modal_models.py`).

The check uses the three shortest test clips, run through every model. Each transcript is compared with that model's saved test prediction (`eval/results/<run>/predictions.csv`), after `common.score.normalize`. The saved predictions were decoded the same way, so a correct setup gives the same words.

## 1. The models on Modal, called directly (`check.py`, `check.log`, `check.json`)

- A wrong key is refused with HTTP 401.
- 17 of 18 transcripts match the saved predictions.
- Warm, per clip and model: Whisper models (M3, M4, M3 zero-shot) 3.8 to 5.5 s, M2 and both M1 columns 1.1 to 1.4 s.

## 2. Through the live page (`live.py`, `live.log`, `live.json`)

The script uploads each clip on the page and waits until all six columns are filled and the button reads "Transcribe" again. It was run after the models had been idle for more than 5 minutes, so the first clip includes Modal's cold start.

| Clip (seconds of audio) | All six columns back | Same as saved |
|---|---|---|
| `3b32dd6b…` (1.0 s), cold start | 121.3 s | 5 of 6 |
| `83f4e63f…` (1.0 s) | 17.2 s | 6 of 6 |
| `d9543dce…` (1.2 s) | 21.8 s | 6 of 6 |

The page opened in 1.6 s. In a separate call during setup, Modal took 84.2 s from cold to the first answer, so most of the 121 s is Modal starting the container and loading six models.

## The one difference

The same model and clip differ in both checks: M3 zero-shot on `3b32dd6b…` gives "CUP to Prevail", saved "CUP Supreme Health". This model decodes with temperature fallback, which samples at random when the first try fails its checks, so a 1-second clip can come out differently on each run. The other five models on that clip match.

## Two bugs found by the page check, both fixed

- **Every column showed "Error":** librosa compiles with numba, which writes its cache next to the installed package. The page runs as uid 1000 and cannot write there. Fixed with `NUMBA_CACHE_DIR=/tmp/numba` in `demo/Dockerfile`.
- **The button stayed on "Transcribing..." after every column was filled:** the page reused one `gr.update(...)` object for the idle button, and Gradio 6.34 did not apply it a second time. Fixed by building a fresh update each time (`idle()` in `demo/app.py`). Found with a local copy of the page image, then rechecked on the live page (above).

Memory: the page used 325 MiB after start in a local Docker test (1 GB limit). The Coolify limit is 768 MB.
