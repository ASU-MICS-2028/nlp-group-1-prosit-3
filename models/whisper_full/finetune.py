"""M3: fine-tune all of Whisper's weights on AfriSpeech-200 (full fine-tune). M4 (models/whisper_lora) reuses this loop.

How it is run (from the repo root):

    # smoke test on the laptop: tiny model, a few dev clips, the loss should go down
    uv run python -m models.whisper_full.finetune --model openai/whisper-tiny --train-split dev --steps 30 --eval-clips 0
    # the recorded runs, on a Kaggle T4 (see knowledge/how-to-train-on-kaggle.md and eval/results/m3-*/run.md)
    uv run python -m models.whisper_full.finetune --name whisper-small-afrispeech --model openai/whisper-small --steps 4000 --batch 8 --accumulate 2 --max-hours 10

The model. Whisper is an encoder-decoder Transformer. The encoder reads 30 s of audio as a log-mel spectrogram; the
decoder writes the transcript one token (word piece) at a time, each time looking at the encoder's output
(cross-attention) and at the tokens written so far. Its output starts with special tokens that say what to do:
<|startoftranscript|><|en|><|transcribe|><|notimestamps|>, then the text, then <|endoftext|>.
Fine-tuning uses the ordinary next-token cross-entropy loss ("teacher forcing": the decoder is fed the true
previous tokens). Every weight is trained (about 244 M for whisper-small).

Reads: the AfriSpeech Parquet files (common.data.split_files). Writes:
- eval/results/m3-<name>/: train.log (every printed line), train_log.csv (step, loss, lr, time, dev WER) and one
  environment-session-*.json per session (git commit, GPU, library versions, command arguments). Committed as proof.
- checkpoints/<name>/best (best dev WER) and checkpoints/<name>/last (trainer.pt, to resume). Never committed.
Running the same command again resumes from last; --max-hours stops cleanly before a time-limited session
(Kaggle: 12 h) is killed. Next step in the pipeline:
    uv run python -m models.whisper_full.zero_shot checkpoints/<name>/best --fallback    # then common.score
"""

import argparse
import csv
import io
import os
import random
import time
from pathlib import Path

import jiwer
import librosa
import pyarrow.parquet as pq
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common.data import split_files
from common.runlog import RunLog, environment, save_json
from common.score import normalize

MAX_SECONDS = 30  # Whisper hears 30 s at most; longer training clips would be cut mid-sentence
MAX_LABEL_TOKENS = 448  # the longest output Whisper's decoder can write


def pad_labels(labels: list[list[int]], start_token: int | None = None) -> torch.Tensor:
    """Make one rectangular label tensor out of token lists of different lengths.

    Args:
        labels: one list of token ids per clip.
        start_token: id of <|startoftranscript|>. If a list begins with it, it is dropped: the model builds the
            decoder input by shifting the labels right and putting this start token in front itself, so keeping it
            would make the decoder see it twice and learn to predict it.

    Returns:
        A (batch, longest) tensor, shorter lists padded with -100. The cross-entropy loss ignores positions whose
        label is -100, so padding is never learned as text and never counts in the loss.
    """
    if start_token is not None:
        labels = [l[1:] if l and l[0] == start_token else l for l in labels]
    width = max(len(l) for l in labels)
    return torch.tensor([l + [-100] * (width - len(l)) for l in labels])


def save_state(path: Path, model, opt, sched, scaler, step: int, best: float) -> None:
    """Save everything needed to carry on after a stop: weights, optimizer, scheduler, scaler, step and best WER.

    Written to trainer.pt.tmp first, then renamed to trainer.pt (a rename is atomic), so a kill mid-save leaves
    the previous state intact. Also used by models/wav2vec2/finetune.py.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "scaler": scaler.state_dict(), "step": step, "best": best}
    torch.save(state, path / "trainer.pt.tmp")
    os.replace(path / "trainer.pt.tmp", path / "trainer.pt")


def load_state(path: Path, model, opt, sched, scaler) -> tuple[int, float]:
    """Restore what save_state wrote into the given objects.

    Returns:
        (step, best dev WER) of the saved run, or (0, inf) when path holds no trainer.pt (a fresh start).
    """
    file = Path(path) / "trainer.pt"
    if not file.exists():
        return 0, float("inf")
    state = torch.load(file, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    scaler.load_state_dict(state["scaler"])
    return state["step"], state["best"]


def clips(split: str, seed: int, limit: int | None = None):
    """Yield (audio, transcript) pairs forever, in a shuffled order.

    Args:
        split: "train", "dev" or "test" (AfriSpeech-200 Parquet files).
        seed: seed for the shuffle, so a run is repeatable (a resumed session passes a new one).
        limit: use only the first `limit` Parquet files (disk limit, smoke tests); None means all.

    Steps: shuffle the files; read one file at a time in chunks of 64 rows (train is 55 GB); keep clips of at most
    MAX_SECONDS with a non-empty transcript; shuffle; decode each clip to a 16 kHz mono waveform; yield it with its
    transcript (spaces tidied, case and punctuation kept: Whisper learns to write them). Repeats when done.
    """
    rng = random.Random(seed)
    files = split_files(split, limit)
    while True:
        rng.shuffle(files)
        for f in files:
            batch = []
            for part in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["audio", "transcript", "duration"]):
                for r in part.to_pylist():
                    if r["duration"] <= MAX_SECONDS and r["transcript"].strip():  # skip long clips and empty transcripts
                        batch.append(r)
            rng.shuffle(batch)
            for r in batch:
                audio, _ = librosa.load(io.BytesIO(r["audio"]["bytes"]), sr=16000, mono=True)
                yield audio, " ".join(r["transcript"].split())


def make_batch(items, processor, device):
    """Turn a list of (audio, transcript) pairs into Whisper inputs and labels (the data collator).

    Args:
        items: list of (waveform, transcript) from clips().
        processor: a WhisperProcessor made with language="en", task="transcribe", so the tokenizer puts
            <|startoftranscript|><|en|><|transcribe|><|notimestamps|> before the text and <|endoftext|> after it.
        device: where to put the tensors.

    Returns:
        (input_features, labels):
        - input_features: log-mel spectrograms, each padded or cut to 30 s (shape batch x 80 x 3000).
        - labels: token ids cut to MAX_LABEL_TOKENS, start token removed and padded with -100 (see pad_labels).
          The model computes the cross-entropy loss from these labels itself.
    """
    audio, text = zip(*items)  # items is a list of (audio, text) pairs: this splits it into all audios and all texts
    features = processor.feature_extractor(list(audio), sampling_rate=16000, return_tensors="pt").input_features
    labels = [l[:MAX_LABEL_TOKENS] for l in processor.tokenizer(list(text)).input_ids]
    sot = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    return features.to(device), pad_labels(labels, start_token=sot).to(device)


def dev_wer(model, processor, device, n: int) -> float:
    """Word error rate on the first n dev clips (the same clips every time, so numbers compare across steps).

    Decodes with model.generate, forcing English transcription (language="en", task="transcribe") and allowing up
    to MAX_LABEL_TOKENS - 8 new tokens (room for the special tokens at the start). Greedy, no temperature fallback,
    to keep the check quick. Both texts are normalised as the scorer does. The model goes back to train mode after.
    """
    model.eval()
    refs, hyps = [], []
    data = clips("dev", seed=0)
    with torch.no_grad():
        for _ in range(n):
            audio, text = next(data)
            feats = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=MAX_LABEL_TOKENS - 8)
            refs.append(normalize(text))
            hyps.append(normalize(processor.batch_decode(ids, skip_special_tokens=True)[0]))
    model.train()
    return jiwer.wer(refs, hyps)


def no_wrap(model):
    """Return the model unchanged: M3 trains every weight, so it adds nothing to Whisper."""
    return model


def main(argv: list[str] | None = None, wrap_model=no_wrap) -> None:
    """Parse the options, then fine-tune Whisper, checking dev WER and saving as it goes.

    Args:
        argv: command-line options; None reads them from the real command line.
        wrap_model: applied to the loaded Whisper before training. no_wrap here (every weight trains);
            models/whisper_lora/finetune.py passes a function that freezes Whisper and adds LoRA adapters.

    Steps:
    1. Load processor and model. forced_decoder_ids is cleared because language and task are passed to
       generate() instead. AdamW; the learning rate rises linearly for --warmup steps, then falls linearly to 0.
    2. Resume from checkpoints/<name>/last if it exists.
    3. Each step: --accumulate batches of --batch clips, each loss divided by --accumulate so the gradients add up
       to one batch of batch x accumulate clips. On a GPU the forward pass runs in float16 (autocast) and a
       GradScaler stops small gradients rounding to zero. Gradients are clipped to norm 1, then one update.
    4. Every --eval-every steps: dev WER on --eval-clips clips, save to best if it improved, save last.
    5. Stop and save after --max-hours; the same command resumes.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--train-files", type=int, default=None, help="use only the first N parquet files (disk limit)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accumulate", type=int, default=1, help="gradient accumulation: effective batch = batch x accumulate")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-clips", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=None, help="save and stop after this long (resume later)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    name = args.name or f"{args.model.split('/')[-1]}-afrispeech"
    results = Path("eval/results") / f"m3-{name}"
    log = RunLog(results / "train.log")
    best_dir = Path("checkpoints") / name / "best"
    last_dir = Path("checkpoints") / name / "last"

    if torch.cuda.is_available():
        device = "cuda"  # NVIDIA GPU
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple GPU
    else:
        device = "cpu"
    processor = WhisperProcessor.from_pretrained(args.model, language="en", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model = wrap_model(model).to(device)
    model.generation_config.forced_decoder_ids = None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    warm = max(1, args.warmup)  # at least 1, so the warm-up never divides by zero

    def lr_factor(step: int) -> float:
        """The number the learning rate is multiplied by at this step (1 = the full --lr)."""
        warm_up = (step + 1) / warm  # rises in a straight line, reaching 1 at the end of the warm-up
        decay = max(0.0, (args.steps - step) / max(1, args.steps - warm))  # falls in a straight line to 0 at the end
        return min(warm_up, decay)  # the lower line wins: warm-up first, then decay

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    done, best = load_state(last_dir, model, opt, sched, scaler)

    env = environment()  # machine, library versions, git commit, start time
    env["command_args"] = vars(args)
    env["resumed_from_step"] = done
    save_json(results / f"environment-session-{env['started'].replace(':', '')}.json", env)
    log(f"=== session start {env['started']} on {env['device']}, commit {env['git_commit'][:7]}, "
        + (f"resuming from step {done} (best dev WER {best:.3f})" if done else "fresh start"))
    log(f"settings: {vars(args)}")
    torch.manual_seed(args.seed + done)
    data = clips(args.train_split, args.seed + done, args.train_files)  # a resumed session sees a new shuffle

    new_csv = not (results / "train_log.csv").exists()
    with open(results / "train_log.csv", "a", newline="", encoding="utf-8") as table:
        rows = csv.writer(table)
        if new_csv:
            rows.writerow(["step", "loss", "lr", "session_seconds", "dev_wer"])

        model.train()
        start = time.time()
        step = done
        for step in range(done + 1, args.steps + 1):
            for _ in range(args.accumulate):
                feats, labels = make_batch([next(data) for _ in range(args.batch)], processor, device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = model(input_features=feats, labels=labels).loss / args.accumulate
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            wer = ""
            if args.eval_clips and (step % args.eval_every == 0 or step == args.steps):
                wer = dev_wer(model, processor, device, args.eval_clips)
                log(f"step {step}  dev WER {wer:.3f} on {args.eval_clips} clips")
                if wer < best:
                    best = wer
                    model.save_pretrained(best_dir)
                    processor.save_pretrained(best_dir)
                    log(f"  saved best to {best_dir}")
            if step % 10 == 0 or wer != "":
                lr, full_loss = sched.get_last_lr()[0], loss.item() * args.accumulate
                log(f"step {step}  loss {full_loss:.3f}  lr {lr:.2e}  {time.time() - start:.0f}s")
                rows.writerow([step, f"{full_loss:.4f}", f"{lr:.3e}", f"{time.time() - start:.0f}",
                               f"{wer:.4f}" if wer != "" else ""])
                table.flush()
            if step % args.eval_every == 0:
                save_state(last_dir, model, opt, sched, scaler, step, best)
            if args.max_hours and time.time() - start > args.max_hours * 3600:
                save_state(last_dir, model, opt, sched, scaler, step, best)
                log(f"=== stopped at step {step} after {args.max_hours} h; run the same command again to resume")
                return
    save_state(last_dir, model, opt, sched, scaler, step, best)
    if not args.eval_clips:  # no dev checks (smoke test): the final weights are the "best"
        model.save_pretrained(best_dir)
        processor.save_pretrained(best_dir)
    log(f"=== done: step {step}, {time.time() - start:.0f}s this session; best dev WER {best:.3f}; checkpoint {best_dir}")


if __name__ == "__main__":
    main()
