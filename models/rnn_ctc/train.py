"""Train M1, the BiLSTM + CTC speech recognizer, from scratch on AfriSpeech-200.

Run (the recorded Run 2, from models/rnn_ctc/kaggle_train.ipynb on a Kaggle T4, WER 0.496):
    uv run python -m models.rnn_ctc.train \
        --out-dir checkpoints/bilstm4-h512-sub-specaug \
        --log-dir eval/results/m1-bilstm4-h512-sub-specaug \
        --epochs 25 --batch-size 32 --lr 1e-3 --hidden-size 512 --num-layers 4 --dropout 0.3 \
        --subsample --spec-augment --num-workers 2 --max-hours 10 --resume
(Run 1, WER 0.612: --epochs 20 --hidden-size 256 --num-layers 3 --dropout 0.2, no --spec-augment.)

Reads: all 28 AfriSpeech-200 train shards (streamed) and the dev shards, via common.data.
Writes: in --out-dir, `last.pt` (every epoch, for --resume) and `best.pt` (lowest dev WER so far);
in --log-dir, `train.log`, `train_log.csv` (one row per epoch) and `environment.json`.
Next step in the pipeline: `models.rnn_ctc.predict` runs best.pt on the 1,000-clip test set.

One epoch = one pass over the train split, then greedy-decode the dev split and log loss/WER/CER.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import jiwer
import torch
from torch import nn
from torch.utils.data import DataLoader

from common.runlog import RunLog, environment, save_json
from models.rnn_ctc.data import (
    BLANK_IDX,
    AfriSpeechCTCDataset,
    AfriSpeechCTCStreamDataset,
    collate_ctc_batch,
)
from models.rnn_ctc.model import BiLSTMCTC, greedy_decode

SEED = 42
GRAD_CLIP = 5.0  # largest allowed gradient norm; LSTMs can otherwise take huge unstable steps


def pick_device() -> torch.device:
    """Return the fastest available device: an NVIDIA GPU (cuda), else Apple's GPU (mps), else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: BiLSTMCTC, loader: DataLoader, criterion: nn.CTCLoss, device: torch.device) -> dict:
    """Measure the model on the dev set without training it.

    Args:
        model: the BiLSTM-CTC model.
        loader: DataLoader over the dev set.
        criterion: the CTC loss.
        device: where the model lives.

    Returns:
        {"loss": mean CTC loss per batch, "wer": word error rate, "cer": character error rate,
         "sample_ref"/"sample_hyp": the first reference and its transcription, for the log}.

    Steps: switch to eval mode (no dropout, BatchNorm uses its running averages); for each batch,
    run the model, add up the CTC loss, greedy-decode the output to text; finally compare all
    hypotheses with the references using jiwer.
    """
    model.eval()
    total_loss = 0.0
    batches = 0
    refs: list[str] = []
    hyps: list[str] = []

    for batch in loader:
        features = batch["features"].to(device)
        feat_lens = batch["feature_lengths"].to(device)
        targets = batch["targets"].to(device)
        target_lens = batch["target_lengths"].to(device)

        log_probs, out_lens = model(features, feat_lens)
        total_loss += float(criterion(log_probs, targets, out_lens, target_lens).item())
        batches += 1
        refs.extend(batch["transcripts"])
        hyps.extend(greedy_decode(log_probs, out_lens))

    return {
        "loss": round(total_loss / max(1, batches), 4),
        "wer": round(jiwer.wer(refs, hyps), 4),
        "cer": round(jiwer.cer(refs, hyps), 4),
        "sample_ref": refs[0] if refs else "",
        "sample_hyp": hyps[0] if hyps else "",
    }


def save_checkpoint(path: Path, model: BiLSTMCTC, optimizer: torch.optim.Optimizer,
                    epoch: int, best_wer: float, config: dict) -> None:
    """Save everything needed to resume training or to reload the model for prediction.

    The file holds the epoch, best dev WER so far, the model settings (`config`, read back by
    predict.load_model to rebuild the same architecture), the model weights and the optimizer state.
    It is written to a .tmp file first and then renamed, so a crash mid-save never leaves a
    half-written checkpoint.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "best_wer": best_wer,
            "config": config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def append_csv_row(path: Path, row: dict) -> None:
    """Append one row (a dict) to a CSV file, writing the header line first if the file is new.
    Used to log one line per epoch to train_log.csv, so a resumed run continues the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def train(args: argparse.Namespace) -> None:
    """The whole training run.

    Args:
        args: the parsed command-line options (see `parse_args`).

    Steps:
        1. Data: stream the train split (with SpecAugment if asked) and hold the dev split in memory;
           both go through `collate_ctc_batch` to make padded batches.
        2. Model, loss and optimizer: `BiLSTMCTC`; CTC loss with blank = 0 (`zero_infinity` turns the
           loss of an impossible alignment into 0 instead of inf); AdamW (lr, weight decay 1e-4);
           ReduceLROnPlateau halves the learning rate when dev loss has not improved for 2 epochs.
        3. With --resume, reload weights, optimizer, epoch and best WER from last.pt.
        4. Each epoch, for each batch: forward pass, CTC loss, backward pass, clip the gradient norm
           to 5, optimizer step. On a GPU this runs in mixed precision (float16 where safe, with a
           GradScaler so small gradients do not round to zero), but the CTC loss is computed in float32.
        5. After each epoch: evaluate on dev, step the scheduler, log a CSV row and the log line,
           save last.pt, and save best.pt if dev WER improved.
        6. Stop after --epochs, or early after --max-hours (Kaggle sessions end after 12 h); the run
           can then be continued with --resume. "=== done" is logged only when all epochs finished.
    """
    torch.manual_seed(SEED)
    device = pick_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if args.log_dir else out_dir
    log = RunLog(log_dir / "train.log")

    # 1. Data
    subsample_factor = 4 if args.subsample else 1
    log(f"Device: {device} | Loading AfriSpeech-200 (train)...")
    train_ds = AfriSpeechCTCStreamDataset(
        split="train", subsample_factor=subsample_factor, augment=args.spec_augment, seed=SEED
    )
    dev_ds = AfriSpeechCTCDataset(split="dev", subsample_factor=subsample_factor)
    log(f"Streaming {len(train_ds.files)} train shard(s) and {len(dev_ds)} eval clips.")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers,
                              collate_fn=collate_ctc_batch, pin_memory=pin)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                            collate_fn=collate_ctc_batch, pin_memory=pin)

    # 2. Model, loss, optimizer
    config = {
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "subsample": args.subsample,
        "spec_augment": args.spec_augment,
        "lr": args.lr,
        "batch_size": args.batch_size,
    }
    env = environment()  # machine, library versions, git commit, start time
    env["config"] = config
    save_json(log_dir / "environment.json", env)
    model = BiLSTMCTC(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        subsample=args.subsample,
    ).to(device)
    log(f"BiLSTMCTC parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    # 3. Resume
    start_epoch = 1
    best_wer = float("inf")
    last_ckpt = out_dir / "last.pt"
    if args.resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        start_epoch = int(state["epoch"]) + 1
        best_wer = float(state["best_wer"])
        log(f"Resumed from {last_ckpt} at epoch {start_epoch} (best eval WER {best_wer:.4f})")

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    run_start = time.time()

    # 4-6. Epochs
    for epoch in range(start_epoch, args.epochs + 1):
        train_ds.epoch = epoch  # new shuffling order each epoch
        t0 = time.time()
        model.train()
        running_loss = 0.0
        batches = 0

        for batch in train_loader:
            features = batch["features"].to(device)
            feat_lens = batch["feature_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lens = batch["target_lengths"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                log_probs, out_lens = model(features, feat_lens)
                loss = criterion(log_probs.float(), targets, out_lens, target_lens)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # back to true gradient sizes before clipping
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            batches += 1

        train_loss = round(running_loss / max(1, batches), 4)
        dev_metrics = evaluate(model, dev_loader, criterion, device)
        scheduler.step(dev_metrics["loss"])
        elapsed = round(time.time() - t0, 1)

        append_csv_row(log_dir / "train_log.csv", {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_metrics["loss"],
            "dev_wer": dev_metrics["wer"],
            "dev_cer": dev_metrics["cer"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": elapsed,
        })
        log(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"eval_loss={dev_metrics['loss']:.4f} | eval_WER={dev_metrics['wer']:.4f} | "
            f"eval_CER={dev_metrics['cer']:.4f} | {elapsed:.1f}s"
        )
        log(f"  ref: {dev_metrics['sample_ref']}")
        log(f"  hyp: {dev_metrics['sample_hyp']}")

        save_checkpoint(last_ckpt, model, optimizer, epoch, best_wer, config)
        if dev_metrics["wer"] < best_wer:
            best_wer = dev_metrics["wer"]
            save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, best_wer, config)

        if args.max_hours is not None and (time.time() - run_start) / 3600.0 >= args.max_hours:
            log(f"Reached --max-hours {args.max_hours}; stopping cleanly after epoch {epoch}.")
            break
    else:  # runs only if the loop was not stopped by --max-hours
        log(f"=== done | best eval WER {best_wer:.4f} ===")


def parse_args() -> argparse.Namespace:
    """Read the command-line options. The recorded runs set all of them (see the module docstring)."""
    ap = argparse.ArgumentParser(description="Train M1 BiLSTM + CTC on AfriSpeech-200.")
    ap.add_argument("--out-dir", type=str, required=True, help="Directory for last.pt and best.pt (off-repo).")
    ap.add_argument("--log-dir", type=str, default=None, help="Directory for train.log, train_log.csv, environment.json.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--subsample", action="store_true", help="Add the two stride-2 Conv2d layers (4x fewer time frames).")
    ap.add_argument("--spec-augment", action="store_true", help="Apply SpecAugment to training clips.")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-hours", type=float, default=None, help="Stop cleanly after N hours, to --resume later.")
    ap.add_argument("--resume", action="store_true", help="Resume from <out-dir>/last.pt if present.")
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_args())
