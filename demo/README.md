# M5: Ayamra dictation demo (issue #8)

One web page, two tabs, built with Gradio (`demo/app.py`):

- **Live: speak or upload.** Dictate a sentence (or upload a clip in any format) and the same audio is transcribed side by side by:
  1. **M3, fine-tuned Whisper-small** (our recommendation), decoded exactly like its test run: forced English, temperature fallback (`models/whisper_full/zero_shot.py::generate_kwargs`).
  2. **M1, BiLSTM + CTC, greedy** (the consultant's RNN, 4 layers, hidden 512), through `models/rnn_ctc/`.
  3. **M1 + word 4-gram LM** (beam 64, alpha 0.5, beta 0.0, from issue #36). Shown only when `M1_LM` is set and `pyctcdecode` and `kenlm` are installed.
  4. **M4, Whisper-small + LoRA r32** (`M4_DIR`, needs `peft`), decoded like M3.
  5. **M3, Whisper-small zero-shot** (`M3_ZEROSHOT=openai/whisper-small`), decoded like M3.
  6. **M2, wav2vec 2.0 fine-tuned** (`M2_DIR`), greedy, `<unk>` replaced by a space as in its test run.

  Columns 3 to 6 are optional: an unset variable hides that column. Each column shows the transcript and how long that model took; columns fill in one model at a time. Transcription starts by itself once the clip has finished uploading. While it uploads the button is locked and reads "Uploading audio...", then "Transcribing...", so a slow phone upload no longer gives a "no audio" message.
- **Test clips: saved results.** Pick one of 30 short test clips: the page shows the reference transcript and each model's saved transcript from `eval/results/<run>/predictions.csv`, with wrong, missed and extra words highlighted, and that clip's WER. No model runs, so this tab still works if the live models fail. The clip plays only if its audio is already on the machine (`data/afrispeech-test/`, written by `common.data.fetch_test_audio`); the page never downloads it.

The test WER on each model card is read from `eval/results/<run>/scores.json` when the page starts, never typed in. The LM column shows "not saved on this branch" until `eval/results/m1-bilstm4-h512-lm4/` (issue #36) is merged.

**Credit.** Michael Boadi built the first version in Colab: `demo/colab_demo.ipynb` (two separate apps, one per model; its header numbers were corrected when it moved here). `demo/app.py` puts both in one screen and adds the test-clip tab.

## 1. Get the models (never commit them)

From the team Google Drive folder `prosit 3/models/` (link on issue #8), download into `~/models/`:

| Drive folder | Put it at | Env var |
|---|---|---|
| `m3-whisper-small-afrispeech-4k/` (whole folder, about 1 GB) | `~/models/m3-whisper-small-afrispeech-4k/` | `M3_DIR` |
| `m1-bilstm4-h512-sub-specaug/best.pt` (271 MB) | `~/models/m1-bilstm4-h512-sub-specaug/best.pt` | `M1_CKPT` |
| `m1-bilstm4-h512-lm4/lm4.arpa.gz` | `~/models/m1-bilstm4-h512-lm4/lm4.arpa` after `gunzip lm4.arpa.gz` | `M1_LM` (optional) |
| `m2-wav2vec2-base-960h-keephead/` (378 MB; skip the README and try_it files) | `~/models/m2-wav2vec2-base-960h-keephead/` | `M2_DIR` (optional) |
| `m4-whisper-small-lora-r32/` (14 MB adapter; the base model comes from the Hub) | `~/models/m4-whisper-small-lora-r32/` | `M4_DIR` (optional) |
| none: downloaded from the Hugging Face Hub | | `M3_ZEROSHOT=openai/whisper-small` (optional) |

On a VM, the simplest way is to download them in your browser and copy them up: `gcloud compute scp --recurse ~/models <vm-name>:~ --zone <zone>`.

## 2. Run it on your laptop (about 3 GB of RAM with three models, about 6 GB with all six)

```bash
uv venv --python 3.12 .venv-demo && source .venv-demo/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip the index on a CUDA machine
uv pip install -r demo/requirements.txt    # kenlm compiles: needs cmake and a C++ compiler (or drop that line)
export M3_DIR=~/models/m3-whisper-small-afrispeech-4k
export M1_CKPT=~/models/m1-bilstm4-h512-sub-specaug/best.pt
export M1_LM=~/models/m1-bilstm4-h512-lm4/lm4.arpa      # optional
python -m demo.app                          # from the repo root; open http://127.0.0.1:7860
```

A missing `M3_DIR` or `M1_CKPT` stops the app at start with a message naming the variable. `PORT` changes the port; `SHARE=1` also prints a public `https://….gradio.live` link.

## 3. Run it on a Google Compute Engine VM (CPU)

A CPU VM is enough: `e2-standard-4` (4 vCPU, 16 GB) with Debian 12 or Ubuntu 24.04 and a 30 GB disk.

```bash
# on the VM
sudo apt-get update && sudo apt-get install -y git build-essential cmake libboost-program-options-dev \
  libboost-system-dev libboost-thread-dev libboost-test-dev zlib1g-dev libbz2-dev liblzma-dev
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
git clone https://github.com/ASU-MICS-2028/nlp-group-1-prosit-3.git && cd nlp-group-1-prosit-3
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r demo/requirements.txt
# copy the models to ~/models (step 1), then try it once by hand:
M3_DIR=~/models/m3-whisper-small-afrispeech-4k M1_CKPT=~/models/m1-bilstm4-h512-sub-specaug/best.pt \
  M1_LM=~/models/m1-bilstm4-h512-lm4/lm4.arpa python -m demo.app
```

**Keep it running with systemd.** Edit `demo/ayamra-demo.service` (replace `USER` with your VM user name, check the paths), then:

```bash
sudo cp demo/ayamra-demo.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now ayamra-demo
journalctl -u ayamra-demo -f        # logs; "Running on local URL" means it is ready (models take a minute to load)
```

**Open the port.** GCE blocks 7860 by default. Allow it for this VM only, and close it after the talk (the page has no login):

```bash
gcloud compute firewall-rules create allow-ayamra-demo --allow tcp:7860 --target-tags ayamra-demo
gcloud compute instances add-tags <vm-name> --tags ayamra-demo --zone <zone>
# afterwards: gcloud compute firewall-rules delete allow-ayamra-demo
```

Then open `http://<external-ip>:7860`.

**Microphone on a phone needs https.** Browsers only allow the microphone on `https://` pages (or `localhost`). Over `http://<external-ip>:7860` uploads and the test-clip tab work, but recording does not. For live recording from a phone, set `SHARE=1` (uncomment it in the service file) and use the `https://….gradio.live` link from the logs, or put the app behind any https proxy or tunnel.

## 4. The live copy: page on Coolify, models on Modal

The public copy is at **https://nlp1-ayamra.asumics.online** (decision 0016). The page runs on the class Coolify server (app `ayamra-demo` in project `nlp-group-1`, built from `demo/Dockerfile`, 768 MB limit). It loads no models. Each column sends the clip to the Modal app `ayamra-models` (`demo/modal_models.py`), which holds all six models and stops after 5 idle minutes. The first clip after a quiet spell waits for Modal to wake up (`eval/results/demo-modal/run.md`).

The page talks to Modal when two env vars are set (in Coolify, not in the repo):

| Variable | Value |
|---|---|
| `MODELS_URL` | the Modal endpoint, printed by `modal deploy` (`https://<workspace>--ayamra-models-models-transcribe.us-east.modal.run`) |
| `MODELS_KEY` | the same key as the Modal secret `ayamra-demo-key` (`DEMO_KEY`) |

**Update the models side** (after changing `demo/app.py`'s `load_models` or `demo/modal_models.py`): `modal deploy demo/modal_models.py` from the repo root. The model folders live on the Modal volume `ayamra-models` under the names in `demo/modal_models.py`; `modal volume put ayamra-models <folder> /<name>` replaces one.

**Update the page:** push to the branch the Coolify app builds from and press Deploy in Coolify (auto-deploy is off).

**Check both:** `MODELS_URL=... MODELS_KEY=... python eval/results/demo-modal/check.py` sends 3 test clips to every model on Modal and compares them with the saved predictions; `uv run --with playwright python eval/results/demo-modal/live.py <page url>` does the same through the page.

## Troubleshooting

- **The gradio.live link gives 504:** first open `http://127.0.0.1:7860` on the machine running the app. If that fails too, the app crashed or is still loading the models (check the terminal or `journalctl`). If it works, the network is blocking the share tunnel: try a phone hotspot. For the talk itself, the local address is enough.
- **"No audio yet… still uploading":** on a phone, the recording uploads after you press stop. Wait a second and press Transcribe.
- **Every column says "Error" on the Coolify page:** the page could not reach Modal, or `MODELS_KEY` does not match the secret (Modal answers 401). Run `check.py` above.
- **No LM column:** `M1_LM` is unset, the file is missing, or `pyctcdecode`/`kenlm` did not install (the startup log says which).
- **`pyarrow requires NumPy 2.0`:** keep the `numpy<2` and `pyarrow==15.0.2` pins from `demo/requirements.txt`; `pyctcdecode` needs `numpy<2`.

## Tests

`uv run pytest -q tests/test_demo.py` checks the helpers (scores, word highlighting, clip lookup, the "still uploading" message) without loading any model or Gradio.
