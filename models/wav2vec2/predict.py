"""M2: transcribe the shared test set with a wav2vec2 CTC model (greedy decoding, no language model).

    uv run python -m models.wav2vec2.predict facebook/wav2vec2-base-960h   # zero-shot: trained on LibriSpeech only
    uv run python -m models.wav2vec2.predict checkpoints/<name>/best        # a model fine-tuned on AfriSpeech

Writes predictions.csv, predict.log and environment-predict.json to eval/results/m2-<model>-zeroshot/,
or for a fine-tuned checkpoint to eval/results/m2-<name>/ next to its training logs. Then score with common.score.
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
    """Hub models get a zero-shot folder; a local checkpoints/<name>/best goes to eval/results/m2-<name>."""
    path = Path(name)
    if path.is_dir():
        return Path("eval/results") / f"m2-{path.parent.name if path.name == 'best' else path.name}"
    return Path("eval/results") / f"m2-{name.split('/')[-1]}-zeroshot"


def transcribe(audio, model, processor, device) -> str:
    """Greedy CTC: take the most likely token at every 20 ms step; batch_decode merges repeats and drops blanks."""
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(device)
    with torch.no_grad():
        logits = model(inputs).logits
    text = processor.batch_decode(logits.argmax(dim=-1))[0]
    # "<unk>" marks a symbol the model cannot write (mostly digits): not text. A space, not "",
    # so "A<unk>B" does not glue two words together; split/join then removes the extra spaces.
    return " ".join(text.replace(processor.tokenizer.unk_token, " ").split())


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "facebook/wav2vec2-base-960h"
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    processor = Wav2Vec2Processor.from_pretrained(name)
    model = Wav2Vec2ForCTC.from_pretrained(name).to(device).eval()

    out = run_dir(name)
    log = RunLog(out / "predict.log")
    env = environment() | {"model": name, "decoding": "greedy CTC, no language model"}
    save_json(out / "environment-predict.json", env)
    log(f"=== predicting with {name} on {env['device']}, commit {env['git_commit'][:7]}")

    paths = fetch_test_audio()
    rows = load_test_set()
    start = time.time()
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audio_id", "hypothesis"])
        for i, row in enumerate(rows, 1):
            text = transcribe(load_audio(paths[row["audio_id"]]), model, processor, device)
            w.writerow([row["audio_id"], text.strip()])
            if i % 50 == 0:
                log(f"{i}/{len(rows)}  {time.time() - start:.0f}s")
    log(f"=== done in {time.time() - start:.0f}s on {device}: {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
