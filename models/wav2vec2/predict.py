"""M2: transcribe the shared 1,000-clip test set with a wav2vec 2.0 CTC model (greedy decoding, no language model).

How it is run (from the repo root):

    uv run python -m models.wav2vec2.predict facebook/wav2vec2-base-960h   # zero-shot: trained on LibriSpeech only
    uv run python -m models.wav2vec2.predict checkpoints/<name>/best        # a model fine-tuned by finetune.py

Reads the test set list and its audio (common.data). Writes predictions.csv (audio_id, hypothesis), predict.log and
environment-predict.json to eval/results/m2-<model>-zeroshot/ for a Hub model, or to eval/results/m2-<name>/ (next
to its training logs) for a fine-tuned checkpoint. Next step: uv run python -m common.score <that folder>/predictions.csv.
demo/app.py reuses transcribe() so the demo decodes exactly like the test run.
"""

import csv
import sys
import time
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from common.data import fetch_test_audio, load_audio, load_test_set
from common.runlog import RunLog, environment, save_json


def run_dir(name: str) -> Path:
    """Pick the results folder for a model.

    Args:
        name: a Hugging Face id (e.g. "facebook/wav2vec2-base-960h") or a local folder such as checkpoints/<run>/best.

    Returns:
        eval/results/m2-<run> for a local folder (its parent's name when the folder is called "best"), so test
        predictions sit next to the training logs; eval/results/m2-<model>-zeroshot for a Hub model.
    """
    path = Path(name)
    if path.is_dir():
        return Path("eval/results") / f"m2-{path.parent.name if path.name == 'best' else path.name}"
    return Path("eval/results") / f"m2-{name.split('/')[-1]}-zeroshot"


def transcribe(audio, model, processor, device) -> str:
    """Transcribe one clip with greedy CTC decoding.

    Args:
        audio: 16 kHz mono waveform (numpy array).
        model: a Wav2Vec2ForCTC in eval mode.
        processor: its Wav2Vec2Processor (feature extractor plus tokenizer).
        device: where the model is.

    Steps:
    1. Normalise the waveform (processor) and run the model: logits of shape (1, frames, vocabulary), one frame
       per 20 ms.
    2. Greedy: take the highest-scoring token in every frame (argmax). No beam search, no language model.
    3. batch_decode applies the CTC rules: merge repeated tokens, drop blanks, turn "|" into spaces.
    4. <unk> handling: "<unk>" marks a symbol the model has no letter for (mostly digits), so it is not text.
       It becomes a space, not "", so "A<unk>B" does not glue two words together; split/join then removes the
       extra spaces.

    Returns:
        The transcript (base-960h writes capitals; common.score lower-cases before scoring).
    """
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(device)
    with torch.no_grad():
        logits = model(inputs).logits
    text = processor.batch_decode(logits.argmax(dim=-1))[0]
    return " ".join(text.replace(processor.tokenizer.unk_token, " ").split())


def main() -> None:
    """Load the model named on the command line, transcribe every test clip, and write predictions.csv.

    Also records the environment (git commit, device, versions) and logs progress every 50 clips.
    """
    name = sys.argv[1] if len(sys.argv) > 1 else "facebook/wav2vec2-base-960h"
    if torch.cuda.is_available():
        device = "cuda"  # NVIDIA GPU
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple GPU
    else:
        device = "cpu"
    processor = Wav2Vec2Processor.from_pretrained(name)
    model = Wav2Vec2ForCTC.from_pretrained(name).to(device).eval()

    out = run_dir(name)
    log = RunLog(out / "predict.log")
    env = environment()  # machine, library versions, git commit, start time
    env["model"] = name
    env["decoding"] = "greedy CTC, no language model"
    save_json(out / "environment-predict.json", env)
    log(f"=== predicting with {name} on {env['device']}, commit {env['git_commit'][:7]}")

    paths = fetch_test_audio()
    rows = load_test_set()
    start = time.time()
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audio_id", "hypothesis"])
        for i, row in enumerate(rows, 1):
            w.writerow([row["audio_id"], transcribe(load_audio(paths[row["audio_id"]]), model, processor, device)])
            if i % 50 == 0:
                log(f"{i}/{len(rows)}  {time.time() - start:.0f}s")
    log(f"=== done in {time.time() - start:.0f}s on {device}: {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
