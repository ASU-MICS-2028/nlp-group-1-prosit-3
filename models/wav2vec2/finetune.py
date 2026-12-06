"""M2: fine-tune a pre-trained wav2vec 2.0 model with CTC on AfriSpeech-200 (Baevski et al. 2020, section 3.3).

How it is run (from the repo root):

    # smoke test on the laptop: a few dev clips, the loss should fall
    uv run python -m models.wav2vec2.finetune --train-split dev --train-files 1 --steps 60 --batch 4 --eval-clips 0 --name smoke
    # the recorded runs, on a Kaggle T4 (see knowledge/how-to-train-on-kaggle.md and eval/results/m2-*/run.md)
    uv run python -m models.wav2vec2.finetune --name wav2vec2-base-afrispeech --model facebook/wav2vec2-base --steps 5000 --batch 8 --accumulate 2 --max-hours 10
    uv run python -m models.wav2vec2.finetune --name wav2vec2-base-960h-keephead --model facebook/wav2vec2-base-960h --keep-head --steps 5000 --batch 8 --accumulate 2 --max-hours 10

The model. wav2vec 2.0 reads the raw 16 kHz waveform with a small CNN (one vector every 20 ms), then a Transformer
gives each vector context from the whole clip. For speech recognition a "CTC head" sits on top: one linear layer that
gives, every 20 ms, a score for each character plus a special "blank" (written <pad>). CTC (Connectionist Temporal
Classification) loss sums over every way the frame-by-frame characters could line up with the transcript, so no one
has to say which 20 ms belongs to which letter. At prediction time repeats are merged and blanks dropped.

Two ways to get the letter layer:
- a NEW layer for our 40 tokens (VOCAB: digits, a-z, apostrophe, space, blank, <unk>). It starts random and must first
  learn to write at all; on AfriSpeech it never left the "blank plateau" (it wrote only blanks; runs 1-2).
- --keep-head: KEEP the letter layer facebook/wav2vec2-base-960h already learned on LibriSpeech (capital letters,
  apostrophe, space; no digits). It can write from step 1, so fine-tuning only has to adapt it to the accents.
Either way the CNN stays frozen (paper section 4.3) and the Transformer plus letter layer are trained.

Reads: the AfriSpeech Parquet files (common.data.split_files). Writes:
- eval/results/m2-<name>/: train.log (every printed line), train_log.csv (step, loss, lr, time, dev WER) and one
  environment-session-*.json per session (git commit, GPU, library versions, command arguments). Committed as proof.
- checkpoints/<name>/best (best dev WER, for predict.py) and checkpoints/<name>/last (to resume). Never committed.
Running the same command again resumes from last. Next step in the pipeline:
    uv run python -m models.wav2vec2.predict checkpoints/<name>/best    # then: uv run python -m common.score ...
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
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

from common.data import split_files
from common.runlog import RunLog, environment, save_json
from common.score import normalize
from models.whisper_full.finetune import load_state, save_state

MAX_SECONDS = 20  # longer clips risk running out of memory on a 16 GB T4
# The characters the scorer keeps (common.score.normalize), the same as M1. "<pad>" is the CTC blank; "|" is a space.
VOCAB = ["<pad>", "<unk>", "|", "'"] + list("0123456789abcdefghijklmnopqrstuvwxyz")


def make_processor(model_name: str, keep_head: bool = False) -> Wav2Vec2Processor:
    """Build the processor: the part that turns audio into model input and text into token ids, and back.

    A Wav2Vec2Processor has two halves. The feature extractor normalises the waveform the way the pre-trained model
    expects; it always comes from model_name. The tokenizer maps characters to ids.

    Args:
        model_name: a Hugging Face model id (e.g. "facebook/wav2vec2-base") or a local folder.
        keep_head: if True, use the model's own tokenizer unchanged (base-960h: capital letters, apostrophe and
            "|" for space; no digits), so ids match the letter layer we keep. If False, build our own character
            tokenizer from VOCAB, to go with the new letter layer that load_model adds.

    Returns:
        The processor. Steps for our own tokenizer: write VOCAB as {character: id} to a temporary vocab.json
        (the tokenizer can only be built from a file), and declare <unk>, <pad> (the blank) and "|" (word gap).
    """
    if keep_head:
        return Wav2Vec2Processor.from_pretrained(model_name)
    with tempfile.TemporaryDirectory() as d:
        vocab = Path(d) / "vocab.json"
        vocab.write_text(json.dumps({c: i for i, c in enumerate(VOCAB)}))
        tokenizer = Wav2Vec2CTCTokenizer(str(vocab), unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|")
    return Wav2Vec2Processor(feature_extractor=Wav2Vec2FeatureExtractor.from_pretrained(model_name), tokenizer=tokenizer)


def load_model(model_name: str, processor: Wav2Vec2Processor, device: str, keep_head: bool = False) -> Wav2Vec2ForCTC:
    """Load the pre-trained wav2vec 2.0 with a CTC head, ready to fine-tune.

    Args:
        model_name: Hugging Face id or local folder of the pre-trained model.
        processor: from make_processor; gives the blank (pad) id for a new head.
        device: "cuda", "mps" or "cpu".
        keep_head: True keeps the model's own letter layer; False replaces it with a new, randomly initialised
            layer of len(VOCAB) outputs (ignore_mismatched_sizes lets base-960h's 32-output layer be swapped).

    Returns:
        The model on device, with these training settings:
        - ctc_loss_reduction="mean": the loss is averaged, so its size does not depend on transcript length.
        - ctc_zero_infinity=True: a transcript too long for its audio (more letters than 20 ms frames) has no
          valid alignment, so its loss would be infinite; it becomes 0 instead of wrecking the update.
        - mask_time_prob=0.05 and layerdrop=0.05: hide 5% of time steps and skip 5% of Transformer layers at
          random during training, the paper's guards against overfitting (Appendix B).
        - freeze_feature_encoder(): the CNN that reads the waveform is not trained (paper section 4.3).
    """
    new_head = {} if keep_head else {
        "vocab_size": len(VOCAB), "pad_token_id": processor.tokenizer.pad_token_id, "ignore_mismatched_sizes": True}
    model = Wav2Vec2ForCTC.from_pretrained(
        model_name,
        ctc_loss_reduction="mean", ctc_zero_infinity=True,
        mask_time_prob=0.05, layerdrop=0.05,
        **new_head,
    ).to(device)
    model.freeze_feature_encoder()
    return model


def clips(split: str, seed: int, limit: int | None = None):
    """Yield (audio, normalised transcript) pairs forever, in a shuffled order.

    Args:
        split: "train", "dev" or "test" (AfriSpeech-200 Parquet files).
        seed: seed for the shuffle, so a run is repeatable (and a resumed session can get a new order).
        limit: use only the first `limit` Parquet files (laptop smoke tests); None means all.

    Steps: shuffle the file list; open one file at a time (train is 55 GB, it does not fit in memory); keep clips of
    at most MAX_SECONDS whose transcript is not empty after normalize (lowercase, scorer's characters only);
    shuffle them; decode each clip's audio bytes to a 16 kHz mono float array; yield it with its transcript.
    When every file is used, start again (a new epoch).
    """
    rng = random.Random(seed)
    files = split_files(split, limit)
    while True:
        rng.shuffle(files)
        for f in files:
            rows = pq.read_table(f, columns=["audio", "transcript", "duration"]).to_pylist()
            kept = []
            for r in rows:
                if r["duration"] <= MAX_SECONDS and normalize(r["transcript"]):  # skip long clips and empty transcripts
                    kept.append(r)
            rows = kept
            rng.shuffle(rows)
            for r in rows:
                audio, _ = librosa.load(io.BytesIO(r["audio"]["bytes"]), sr=16000, mono=True)
                yield audio, normalize(r["transcript"])


def make_batch(items, processor, device):
    """Turn a list of (audio, transcript) pairs into model inputs and CTC labels (the data collator).

    Args:
        items: list of (waveform array, normalised transcript) from clips().
        processor: from make_processor.
        device: where to put the tensors.

    Returns:
        (input_values, attention_mask or None, labels).
        - input_values: the waveforms, normalised and zero-padded to the longest in the batch.
        - attention_mask: only for models whose feature extractor asks for one (e.g. XLS-R); the base models
          used here do not, so it is None.
        - labels: character ids, padded to the longest transcript with -100. CTC loss ignores -100, so padding
          is never learned as text.
    With --keep-head the tokenizer has capital letters only (no "e" in its vocabulary), so the text is upper-cased.
    """
    audio, text = zip(*items)  # items is a list of (audio, text) pairs: this splits it into all audios and all texts
    if "e" not in processor.tokenizer.get_vocab():
        text = [t.upper() for t in text]
    inputs = processor(list(audio), sampling_rate=16000, padding=True, return_tensors="pt")
    labels = processor.tokenizer(list(text), padding=True, return_tensors="pt")
    labels = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
    mask = inputs.get("attention_mask")
    return inputs.input_values.to(device), None if mask is None else mask.to(device), labels.to(device)


def dev_wer(model, processor, device, n: int) -> float:
    """Word error rate on the first n dev clips, with greedy CTC decoding.

    Greedy CTC: at every 20 ms frame take the highest-scoring token (argmax); batch_decode then merges repeated
    tokens and drops blanks. The same n clips (seed 0) are used every time, so numbers compare across steps.
    The model is put in eval mode (no masking or layer drop) and back in train mode afterwards.
    Returns jiwer's WER of the normalised hypotheses against the normalised references.
    """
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
    """Parse the command line, then train with CTC, checking dev WER and saving as it goes.

    Steps:
    1. Load processor and model (see make_processor, load_model); AdamW on the trainable weights; learning rate
       rises linearly for --warmup steps, then falls linearly to 0 at --steps.
    2. Resume from checkpoints/<name>/last if it exists (step, best WER, weights, optimizer, scheduler).
    3. Each step: --accumulate batches of --batch clips; each loss is divided by --accumulate so the gradients add
       up to one big batch's (effective batch = batch x accumulate). On a GPU the forward pass runs in float16
       (autocast) with a GradScaler so small gradients do not round to zero. Gradients are clipped to norm 1.
    4. Every --eval-every steps: dev WER on --eval-clips clips; save to best if it improved; save last.
       If dev WER is still about 1.0 after 1,500 steps the model writes only blanks: stop, don't burn GPU hours.
    5. Stop and save after --max-hours (a Kaggle session is killed at 12 h); the same command resumes.
    """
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
    best_dir = Path("checkpoints") / name / "best"
    last_dir = Path("checkpoints") / name / "last"

    if torch.cuda.is_available():
        device = "cuda"  # NVIDIA GPU
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple GPU
    else:
        device = "cpu"
    processor = make_processor(args.model, args.keep_head)
    model = load_model(args.model, processor, device, args.keep_head)

    trainable = []  # only the weights that are not frozen
    for p in model.parameters():
        if p.requires_grad:
            trainable.append(p)
    opt = torch.optim.AdamW(trainable, lr=args.lr)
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
                if step >= 1500 and wer >= 0.999:  # still only blanks (the CTC "blank plateau")
                    save_state(last_dir, model, opt, sched, scaler, step, best)
                    log(f"=== stopped at step {step}: dev WER is still {wer:.3f}, the model outputs only blanks")
                    return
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
