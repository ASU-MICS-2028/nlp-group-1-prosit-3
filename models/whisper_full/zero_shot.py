"""M3/M4 prediction: transcribe the shared 1,000-clip test set with Whisper, as released (zero-shot) or fine-tuned.

How it is run (from the repo root; the commands in eval/results/m3-*/run.md and m4-*/run.md):

    uv run python -m models.whisper_full.zero_shot openai/whisper-small --fallback            # zero-shot
    uv run python -m models.whisper_full.zero_shot openai/whisper-small --fallback --detect   # let Whisper pick the language
    uv run python -m models.whisper_full.zero_shot checkpoints/<name>/best --fallback         # M3 fine-tuned, or an M4 LoRA adapter
    uv run python -m models.whisper_full.zero_shot checkpoints/<name>/best --fallback --prompt

Options:
--fallback  temperature fallback: if a greedy output looks like a loop or is unlikely, decode again with sampling
            at a higher temperature (see generate_kwargs). Whisper's own defence against "i do i do i do".
--detect    don't force English; let Whisper guess the language (accented English is sometimes taken for another one).
--prompt    give Whisper MEDICAL_PROMPT as "previous text", nudging it towards clinical words and spellings. The words
            were picked as common clinical vocabulary, without looking at the test transcripts.

The Hugging Face pipeline does the work: it turns audio into log-mel features, cuts clips longer than 30 s into
30 s chunks (13 test clips are longer), runs Whisper's generate() and joins the text. For an M4 folder holding only
a LoRA adapter, transformers loads the base model named in it and adds the adapter (needs peft).

Reads the test set list and audio (common.data). Writes predictions.csv (audio_id, hypothesis), predict.log and
environment-predict.json (with the exact generate settings) to the folder chosen by run_dir. Next step:
uv run python -m common.score <that folder>/predictions.csv. demo/app.py reuses generate_kwargs.
"""

import csv
import sys
import time
from pathlib import Path

import torch
from transformers import pipeline

from common.data import fetch_test_audio, load_audio, load_test_set
from common.runlog import RunLog, environment, save_json

MEDICAL_PROMPT = ("Clinical notes dictated by a doctor. The patient presents with fever, hypertension, "
                  "diabetes mellitus, malaria, pneumonia, tuberculosis, anaemia and sepsis. Diagnosis, prognosis, "
                  "blood pressure, haemoglobin, prescribed paracetamol, amoxicillin, metformin, ceftriaxone.")


def strip_prompt(text: str) -> str:
    """Remove MEDICAL_PROMPT from the front of a transcript, if it is there.

    Older transformers versions return the prompt in front of the transcript. Returns the text, stripped of
    surrounding spaces, without the prompt. Text without the prompt is only stripped.
    """
    text = text.strip()
    return text[len(MEDICAL_PROMPT):].strip() if text.startswith(MEDICAL_PROMPT) else text


def generate_kwargs(fallback: bool, detect: bool) -> dict:
    """The settings passed to Whisper's generate() for every clip.

    Args:
        fallback: add temperature fallback.
        detect: let Whisper detect the language instead of forcing English.

    Returns:
        A dict for generate():
        - task="transcribe" (write what is said; the alternative, "translate", writes English from other languages).
        - language="en" unless detect: forces the <|en|> token after <|startoftranscript|>, so Whisper does not
          guess the language from the accent and transcribe in, or translate into, the wrong one.
        - with fallback: temperature=(0.0, 0.2, ..., 1.0). First decode greedily (temperature 0). If the result's
          gzip compression ratio is above 1.35 (text that compresses that well repeats itself: a loop) or its average
          log-probability per token is below -1.0 (the model is unsure), decode again by sampling at the next
          temperature. A higher temperature flattens the token probabilities, which can break a loop.
    """
    gen = {"task": "transcribe"} if detect else {"language": "en", "task": "transcribe"}
    if fallback:
        gen |= {"temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0}
    return gen


def run_dir(name: str, fallback: bool, detect: bool = False, prompt: bool = False) -> Path:
    """Pick the results folder for a model and set of options.

    Args:
        name: a Hugging Face id (e.g. "openai/whisper-small") or a local folder such as checkpoints/<run>/best.
        fallback, detect, prompt: the command-line options; each gets its own suffix so runs don't overwrite.

    Returns:
        For a local folder: eval/results/m3-<run>[-prompt] (its parent's name when the folder is "best"), next to
        the training logs. For a Hub model: eval/results/m3-<model>-zeroshot[-fallback][-detect][-prompt].
    """
    path = Path(name)
    suffix = "-prompt" if prompt else ""
    if path.is_dir():
        return Path("eval/results") / f"m3-{path.parent.name if path.name == 'best' else path.name}{suffix}"
    return Path("eval/results") / (f"m3-{name.split('/')[-1]}-zeroshot" + ("-fallback" if fallback else "")
                                   + ("-detect" if detect else "") + suffix)


def main() -> None:
    """Read the model name and options, transcribe every test clip, and write predictions.csv.

    Steps: build the generate settings; load the speech-recognition pipeline with 30 s chunking; with --prompt,
    turn MEDICAL_PROMPT into prompt token ids; record the environment and settings; transcribe each clip and write
    one row per clip (prompt text removed), logging progress every 50 clips.
    """
    args = []  # the command-line words that are not --options
    for a in sys.argv[1:]:
        if not a.startswith("--"):
            args.append(a)
    name = args[0] if args else "openai/whisper-small"
    fallback = "--fallback" in sys.argv
    detect = "--detect" in sys.argv
    prompt = "--prompt" in sys.argv
    gen = generate_kwargs(fallback, detect)
    if torch.cuda.is_available():
        device = "cuda"  # NVIDIA GPU
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple GPU
    else:
        device = "cpu"
    asr = pipeline("automatic-speech-recognition", model=name, device=device, chunk_length_s=30)
    if prompt:
        gen["prompt_ids"] = asr.tokenizer.get_prompt_ids(MEDICAL_PROMPT, return_tensors="pt").to(device)
    out = run_dir(name, fallback, detect, prompt)
    log = RunLog(out / "predict.log")
    env = environment()  # machine, library versions, git commit, start time
    env["model"] = name
    env["generate_kwargs"] = {}
    for k, v in gen.items():
        env["generate_kwargs"][k] = str(v)  # as text, so every setting can be saved as JSON
    if prompt:
        env["prompt"] = MEDICAL_PROMPT
    else:
        env["prompt"] = None
    save_json(out / "environment-predict.json", env)
    log(f"=== predicting with {name} on {env['device']}, commit {env['git_commit'][:7]}, fallback={fallback}, detect={detect}, prompt={prompt}")

    paths = fetch_test_audio()
    rows = load_test_set()
    start = time.time()
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audio_id", "hypothesis"])
        for i, row in enumerate(rows, 1):
            text = asr(load_audio(paths[row["audio_id"]]), generate_kwargs=gen)["text"]
            w.writerow([row["audio_id"], strip_prompt(text)])
            if i % 50 == 0:
                log(f"{i}/{len(rows)}  {time.time() - start:.0f}s")
    log(f"=== done in {time.time() - start:.0f}s on {device}: {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
