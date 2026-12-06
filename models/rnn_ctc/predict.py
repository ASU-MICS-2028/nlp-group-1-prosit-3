"""Transcribe the shared 1,000-clip test set with a trained M1 (BiLSTM + CTC) checkpoint, greedy decoding.

Run (as in models/rnn_ctc/kaggle_train.ipynb, after training):
    uv run python -m models.rnn_ctc.predict \
        --checkpoint checkpoints/bilstm4-h512-sub-specaug/best.pt \
        --out eval/results/m1-bilstm4-h512-sub-specaug/predictions.csv
then score it with `uv run python -m common.score <predictions.csv>`.

Reads: the checkpoint written by models.rnn_ctc.train, and the test clips listed in
common/test_set.csv (downloaded by common.data.fetch_test_audio).
Writes: predictions.csv with columns audio_id, hypothesis.
`load_model` is also used by demo/app.py.
"""

import argparse
import csv
from pathlib import Path

import torch

from common.data import fetch_test_audio, load_audio, load_test_set
from models.rnn_ctc.data import waveform_to_log_mel
from models.rnn_ctc.model import BiLSTMCTC, greedy_decode
from models.rnn_ctc.train import pick_device


def load_model(checkpoint_path: Path, device: torch.device) -> BiLSTMCTC:
    """Rebuild a trained BiLSTMCTC from a checkpoint, ready for inference.

    Args:
        checkpoint_path: a best.pt/last.pt written by train.save_checkpoint.
        device: where to put the model.

    Returns:
        The model in eval mode (dropout off, BatchNorm uses its stored statistics).

    Steps: load the checkpoint (weights_only=True: tensors and plain values only, no code);
    build a model with the same settings as at training time, read from its "config"; copy in
    the trained weights.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = BiLSTMCTC(
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        subsample=cfg["subsample"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_test_set(checkpoint_path: Path, out_csv: Path) -> None:
    """Transcribe every test clip and write predictions.csv.

    Args:
        checkpoint_path: the trained checkpoint.
        out_csv: where to write the predictions.

    Steps, one clip at a time (batch of 1, so no padding): load the 16 kHz audio, compute its
    log-mel features, add a batch axis, run the model, greedy-decode, write one CSV row.
    Progress is printed every 200 clips.
    """
    device = pick_device()
    model = load_model(checkpoint_path, device)
    paths = fetch_test_audio()
    rows = load_test_set()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_id", "hypothesis"])
        for idx, row in enumerate(rows, start=1):
            features = waveform_to_log_mel(load_audio(paths[row["audio_id"]])).unsqueeze(0).to(device)
            lengths = torch.tensor([features.shape[1]], dtype=torch.long, device=device)
            log_probs, out_lens = model(features, lengths)
            writer.writerow([row["audio_id"], greedy_decode(log_probs, out_lens)[0]])
            if idx % 200 == 0 or idx == len(rows):
                print(f"Predicted {idx}/{len(rows)} clips")


def main() -> None:
    """Command-line entry point: read --checkpoint and --out, then run `predict_test_set`."""
    ap = argparse.ArgumentParser(description="Predict on common/test_set.csv with an M1 checkpoint.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="Output predictions.csv path.")
    args = ap.parse_args()
    predict_test_set(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
