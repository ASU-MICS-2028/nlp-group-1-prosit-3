"""M2: fine-tune a pre-trained wav2vec2 with CTC on AfriSpeech-200 (the recipe of Baevski et al. 2020, §3.3).

    # smoke test on the laptop: a few dev clips, the loss should fall
    uv run python -m models.wav2vec2.finetune --train-split dev --train-files 1 --steps 60 --batch 4 --eval-clips 0 --name smoke
    # the real run, on Kaggle (see knowledge/how-to-train-on-kaggle.md)
    uv run python -m models.wav2vec2.finetune --model facebook/wav2vec2-base --steps 5000 --batch 8 --accumulate 2 --max-hours 10

What changes from the pre-trained model: a new output layer with one score per character (the 40 tokens in
VOCAB) on top of the Transformer; the CNN that reads the waveform stays frozen; the loss is CTC.
Proof of the run (committed): eval/results/m2-<name>/ holds train.log, train_log.csv and environment files.
Weights (never committed): checkpoints/<name>/best (best dev WER) and checkpoints/<name>/last (to resume).
Running the same command again resumes from last. Predict with:
    uv run python -m models.wav2vec2.predict checkpoints/<name>/best
"""

import argparse
import csv
import io
import json
import random
import tempfile
import time
from pathlib import Path

import jiwer
import librosa
import pyarrow.parquet as pq
import torch
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor

from common.data import split_files
from common.runlog import RunLog, environment, save_json
from common.score import normalize
from models.whisper_full.finetune import load_state, save_state  # resume after a stop (M3's, reused)

MAX_SECONDS = 20  # longer clips risk running out of memory on a 16 GB T4
# The characters the scorer keeps (common.score.normalize), the same as M1. "<pad>" is the CTC blank; "|" is a space.
VOCAB = ["<pad>", "<unk>", "|", "'"] + list("0123456789abcdefghijklmnopqrstuvwxyz")


def make_processor(model_name: str, keep_head: bool = False) -> Wav2Vec2Processor:
    """Our character tokenizer plus the model's own audio settings (how it normalises the waveform).
    keep_head: use the model's own tokenizer instead (base-960h: capital letters, apostrophe, space; no digits)."""
    if keep_head:
        return Wav2Vec2Processor.from_pretrained(model_name)
    with tempfile.TemporaryDirectory() as d:
        vocab = Path(d) / "vocab.json"
        vocab.write_text(json.dumps({c: i for i, c in enumerate(VOCAB)}))
        tokenizer = Wav2Vec2CTCTokenizer(str(vocab), unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|")
    return Wav2Vec2Processor(feature_extractor=Wav2Vec2FeatureExtractor.from_pretrained(model_name), tokenizer=tokenizer)


def load_model(model_name: str, processor: Wav2Vec2Processor, device: str, keep_head: bool = False) -> Wav2Vec2ForCTC:
    """The pre-trained model with a new output layer (one score per character in VOCAB), or with its own layer kept.
    A new, random layer must first learn to write at all; on AfriSpeech it never left the "blank plateau" (runs 1-2)."""
    new_head = {} if keep_head else dict(
        vocab_size=len(VOCAB), pad_token_id=processor.tokenizer.pad_token_id,
        ignore_mismatched_sizes=True,  # a model already fine-tuned (e.g. base-960h) has a 32-letter layer: replace it
    )
    model = Wav2Vec2ForCTC.from_pretrained(
        model_name,
        ctc_loss_reduction="mean", ctc_zero_infinity=True,  # a transcript longer than the audio gives loss 0, not inf
        mask_time_prob=0.05, layerdrop=0.05,  # the paper's guards against overfitting (Appendix B)
        **new_head,
    ).to(device)
    model.freeze_feature_encoder()  # the CNN is not trained during fine-tuning (paper §4.3)
    return model


def clips(split: str, seed: int, limit: int | None = None):
    """Yield (audio, normalised transcript) forever, shuffled, one Parquet file at a time (train is 55 GB)."""
    rng = random.Random(seed)
    files = split_files(split, limit)
    while True:
        rng.shuffle(files)
        for f in files:
            rows = pq.read_table(f, columns=["audio", "transcript", "duration"]).to_pylist()
            rows = [r for r in rows if r["duration"] <= MAX_SECONDS and normalize(r["transcript"])]
            rng.shuffle(rows)
            for r in rows:
                audio, _ = librosa.load(io.BytesIO(r["audio"]["bytes"]), sr=16000, mono=True)
                yield audio, normalize(r["transcript"])


def make_batch(items, processor, device):
    """Pad the waveforms to the longest one; pad the labels with -100, which the CTC loss ignores."""
    audio, text = zip(*items)
    if "e" not in processor.tokenizer.get_vocab():  # base-960h's own layer writes capitals
        text = [t.upper() for t in text]
    inputs = processor(list(audio), sampling_rate=16000, padding=True, return_tensors="pt")
    labels = processor.tokenizer(list(text), padding=True, return_tensors="pt")
    labels = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
    mask = inputs.get("attention_mask")  # only models that expect one (e.g. XLS-R) get it
    return inputs.input_values.to(device), None if mask is None else mask.to(device), labels.to(device)


def dev_wer(model, processor, device, n: int) -> float:
    """Greedy CTC on the same n dev clips every time, so the numbers compare across steps."""
    model.eval()
    refs, hyps = [], []
    data = clips("dev", seed=0)
    with torch.no_grad():
        for _ in range(n):
            audio, text = next(data)
            x = processor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(device)
            hyps.append(normalize(processor.batch_decode(model(x).logits.argmax(dim=-1))[0]))
            refs.append(text)
    model.train()
    return jiwer.wer(refs, hyps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/wav2vec2-base")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--train-files", type=int, default=None, help="use only the first N parquet files")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accumulate", type=int, default=2, help="effective batch = batch x accumulate")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-clips", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=None, help="save and stop after this long (resume later)")
    ap.add_argument("--keep-head", action="store_true", help="keep the model's own letter layer (base-960h: no digits)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    name = args.name or f"{args.model.split('/')[-1]}-afrispeech"
    results = Path("eval/results") / f"m2-{name}"
    log = RunLog(results / "train.log")
    best_dir, last_dir = Path("checkpoints") / name / "best", Path("checkpoints") / name / "last"

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    processor = make_processor(args.model, args.keep_head)
    model = load_model(args.model, processor, device, args.keep_head)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    warm = max(1, args.warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, then linear decay to 0
        opt, lambda s: min((s + 1) / warm, max(0.0, (args.steps - s) / max(1, args.steps - warm))))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    done, best = load_state(last_dir, model, opt, sched, scaler)

    env = environment() | {"command_args": vars(args), "resumed_from_step": done}
    save_json(results / f"environment-session-{env['started'].replace(':', '')}.json", env)
    log(f"=== session start {env['started']} on {env['device']}, commit {env['git_commit'][:7]}, "
        + (f"resuming from step {done} (best dev WER {best:.3f})" if done else "fresh start"))
    log(f"settings: {vars(args)}")
    torch.manual_seed(args.seed + done)
    data = clips(args.train_split, args.seed + done, args.train_files)  # a resumed session sees a new shuffle

    new_csv = not (results / "train_log.csv").exists()
    table = open(results / "train_log.csv", "a", newline="", encoding="utf-8")
    rows = csv.writer(table)
    if new_csv:
        rows.writerow(["step", "loss", "lr", "session_seconds", "dev_wer"])

    model.train()
    start = time.time()
    step = done
    for step in range(done + 1, args.steps + 1):
        for _ in range(args.accumulate):
            x, mask, labels = make_batch([next(data) for _ in range(args.batch)], processor, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(x, attention_mask=mask, labels=labels).loss / args.accumulate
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
            if step >= 1500 and wer >= 0.999:  # still only blanks (the CTC "blank plateau"): stop, don't burn GPU hours
                save_state(last_dir, model, opt, sched, scaler, step, best)
                log(f"=== stopped at step {step}: dev WER is still {wer:.3f}, the model outputs only blanks")
                table.close()
                return
        if step % 10 == 0 or wer != "":
            lr = sched.get_last_lr()[0]
            log(f"step {step}  loss {loss.item() * args.accumulate:.3f}  lr {lr:.2e}  {time.time() - start:.0f}s")
            rows.writerow([step, f"{loss.item() * args.accumulate:.4f}", f"{lr:.3e}", f"{time.time() - start:.0f}",
                           f"{wer:.4f}" if wer != "" else ""])
            table.flush()
        if step % args.eval_every == 0:
            save_state(last_dir, model, opt, sched, scaler, step, best)
        if args.max_hours and time.time() - start > args.max_hours * 3600:
            save_state(last_dir, model, opt, sched, scaler, step, best)
            log(f"=== stopped at step {step} after {args.max_hours} h; run the same command again to resume")
            table.close()
            return
    table.close()
    save_state(last_dir, model, opt, sched, scaler, step, best)
    if not args.eval_clips:
        model.save_pretrained(best_dir)
        processor.save_pretrained(best_dir)
    log(f"=== done: step {step}, {time.time() - start:.0f}s this session; best dev WER {best:.3f}; checkpoint {best_dir}")


if __name__ == "__main__":
    main()
