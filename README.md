# Prosit 3: Dictation for Ayamra Hospitals (Speech Recognition with Transformers)

ICS554 Natural Language Processing, Ashesi University. NLP Group 1: Michael Boadi, Bernard Adjei Marfo, Alice Iris Kare-Acquah, Joseph Delali Kodzo Etse, Eric Elikplim Sunu.

Ayamra is a network of hospitals in major African cities. Its doctors spend too long writing notes and want to dictate them instead. A consultant suggested a recurrent neural network (RNN) trained on the AfriSpeech-200 dataset. We tested that advice: we trained the RNN and three transformer models on the same data, scored them all on the same 1,000 test clips (500 clinical, 500 general, 104 African accents), recommend one, and built a dictation demo with it.

**Our advice:** fine-tune Whisper-small on AfriSpeech and force English decoding. It makes 3.2 times fewer errors than the consultant's RNN. If each hospital needs its own model, use LoRA adapters (a 14 MB file per hospital) for about 2 points of WER. A clinician still reviews every note, because rare drug names and doses are where every model fails most.

## Results at a glance

Word error rate (WER) is the share of words the model gets wrong (lower is better). CER is the same for characters. All numbers are on the shared 1,000-clip test set and come from `eval/results/<run>/scores.json`.

| Model | What it is | WER | CER | Clinical WER | General WER |
|---|---|---:|---:|---:|---:|
| M1 RNN, greedy | BiLSTM + CTC trained from scratch (4 layers, hidden 512, SpecAugment) | 0.496 | 0.198 | 0.445 | 0.533 |
| M1 RNN + word LM | The same checkpoint, decoded by beam search with a KenLM word 4-gram | 0.342 | 0.174 | 0.298 | 0.373 |
| M2 wav2vec 2.0 | `facebook/wav2vec2-base-960h` fine-tuned with CTC, its letter layer kept | 0.373 | 0.157 | 0.412 | 0.345 |
| M3 Whisper-small, zero-shot | `openai/whisper-small` as downloaded, forced English, temperature fallback | 0.350 | 0.204 | 0.389 | 0.322 |
| M4 Whisper-small + LoRA r32 | Whisper frozen, rank-32 adapters on attention q and v (1.46% of weights trained) | 0.174 | 0.080 | 0.218 | 0.142 |
| **M3 Whisper-small, fine-tuned** | All weights fine-tuned 4,000 steps on AfriSpeech (**recommended**) | **0.156** | **0.071** | **0.200** | **0.123** |

Fine-tuning for 8,000 steps reaches 0.152, at twice the training time. The full table, with every run that lost, is in [`eval/results/`](eval/results/README.md). The error analysis (rare words, drug names, numbers, accents, clip length) is in [`eval/results/error-analysis/`](eval/results/error-analysis/README.md).

## How it works

1. **One test set, one scorer** (`common/`). `common/test_set.csv` fixes 1,000 test clips. `common/data.py` loads audio as 16 kHz mono. `common/score.py` normalizes text the same way for every model (lowercase, punctuation removed) and writes WER and CER overall, by domain and by accent to `scores.json`.
2. **Four models** (`models/`), each writing `predictions.csv` (`audio_id,hypothesis`) for the test set:
   - `rnn_ctc/` (M1): log-mel features, a convolution that shortens time 4 times, a bidirectional LSTM, and CTC loss over 38 characters plus a blank. Greedy decoding takes the best character per frame, merges repeats and drops blanks. `lm_decode_modal.py` re-decodes the same model with beam search and a word 4-gram language model.
   - `wav2vec2/` (M2): a self-supervised speech encoder with a CTC letter layer, fine-tuned on AfriSpeech.
   - `whisper_full/` (M3): Whisper zero-shot and full fine-tuning. Whisper is an encoder-decoder that writes text token by token; we force English and retry at higher temperature when the output repeats.
   - `whisper_lora/` (M4): the same Whisper with small low-rank adapters, so only 3.5M of 242M weights train.
3. **Error analysis** (`eval/error_analysis.py`): aligns every model's words with the references and counts which words each model recovers, grouped by how often the word appears in training.
4. **Demo** (`demo/app.py`): a Gradio page where you record or upload a clip and six models transcribe it side by side. See [`demo/README.md`](demo/README.md).
5. **Report** (`report/`): the ACL-format technical report and its figures.

Training ran on free Kaggle GPUs (M1, M2, M3) and Modal (M4, and the M1 language-model decoding). Each run's exact command, settings, time and cost are in its `eval/results/<run>/run.md`.

## Folder guide

| Folder | What is in it |
|---|---|
| `common/` | The test set, audio loading and the scorer every model uses |
| `models/` | One folder per model (M1 to M4): training, prediction, Kaggle/Modal launchers |
| `eval/` | [`eval/results/`](eval/results/README.md): every saved result; `error_analysis.py` |
| `demo/` | The dictation demo |
| `report/` | The report (`drafts/ProSit3_Technical_Report.tex`, PDF) and `figures/` |
| [`learnings/`](learnings/README.md) | What we found while building, one finding per file |
| [`knowledge/`](knowledge/README.md) | Lectures, the brief, ASR concepts, setup |
| [`docs/decisions/`](docs/decisions/README.md) | Numbered decision records |
| [`docs/plans/`](docs/plans/README.md), [`docs/changes/`](docs/changes/README.md) | One plan per issue; one change record per merged PR, saying who did it and how AI was used |
| `tests/` | `uv run pytest -q` |

Slides are in the group's shared Drive (`NLP-GROUP-1/prosit 3/`).

## Who did what

| Slot | What | Owner |
|---|---|---|
| S0 | Fixed test set and shared scorer | Joseph |
| M1 | RNN baseline (BiLSTM + CTC) | Bernard; word language model decoding: Joseph |
| M2 | wav2vec 2.0 fine-tune (CTC) | Alice |
| M3 | Whisper zero-shot and full fine-tune | Joseph |
| M4 | Whisper + LoRA | Eric |
| M5 | Demo (first version), report | Michael; error analysis, final demo and slides: Joseph |

## Running it

Setup is in [`knowledge/environment.md`](knowledge/environment.md): install [uv](https://docs.astral.sh/uv/), run `uv sync`, and run `git config core.hooksPath .githooks`.

```bash
uv run pytest -q                                                            # tests
uv run python -m common.score eval/results/<run>/predictions.csv            # score a run
uv run python -m models.whisper_full.zero_shot openai/whisper-small --fallback   # M3 zero-shot predictions
uv run python -m eval.error_analysis                                        # error analysis tables
```

Training needs a GPU; use the notebooks (`models/*/kaggle_*.ipynb`) or the Modal apps (`models/whisper_lora/modal_app.py`, `models/rnn_ctc/lm_decode_modal.py`). Model weights are not in the repo; they are in the team Drive (`prosit 3/models/`).

## Data licence

[AfriSpeech-200](https://huggingface.co/datasets/intronhealth/afrispeech-200) by Intron Health, CC BY-NC-SA 4.0, for research use. We download it from the public copy [evie-8/afrispeech-200](https://huggingface.co/datasets/evie-8/afrispeech-200) because access to the official repo was not granted; Dr. Asamoah approved this (decision 0010). `common/test_set.csv` contains transcripts from its test split under the same licence. We make no attempt to identify speakers.
