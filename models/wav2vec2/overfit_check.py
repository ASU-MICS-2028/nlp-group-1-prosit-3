"""M2 sanity check: can the training loop memorise ONE fixed batch of 8 dev clips? A correct loop must.

Why: M2 runs 1 and 2 never left the CTC "blank plateau" (the model wrote only blanks). If a loop cannot even learn
8 clips by heart, the bug is in the set-up, not in the amount of data (learnings/check-a-training-loop-by-overfitting-one-batch.md).
This trains a fresh model on the same batch for a few set-ups and prints the loss and what the model then writes.

How it is run (arguments: model, steps, which set-ups by letter; recorded in eval/results/m2-overfit-check/):

    uv run python -m models.wav2vec2.overfit_check facebook/wav2vec2-base-960h            # all set-ups, 200 steps
    uv run python -m models.wav2vec2.overfit_check facebook/wav2vec2-base-960h 200 D      # only set-up D

Reads 30 dev clips through models.wav2vec2.finetune; writes only to the terminal (the run kept it as check*.log).
Result: A-C stayed at WER 1.000; D (keep base-960h's own letter layer) learned, which led to finetune --keep-head.
"""

import sys

import jiwer
import torch

from common.score import normalize
from models.wav2vec2.finetune import clips, load_model, make_batch, make_processor

SETUPS = [  # (name, half precision?, learning rate, keep the model's own letter layer?)
    ("A fp16 lr 1e-4 (as run 2)", True, 1e-4, False),
    ("B fp32 lr 1e-4", False, 1e-4, False),
    ("C fp32 lr 3e-5", False, 3e-5, False),
    ("D fp16 lr 1e-4, keep base-960h's own letter layer", True, 1e-4, True),
]


def overfit(model_name, items, fp16, lr, keep_head, steps, device):
    """Train a fresh model on one batch over and over; return its WER on that same batch.

    Args:
        model_name: pre-trained wav2vec 2.0 to start from.
        items: the fixed batch, a list of (audio, transcript).
        fp16: train in half precision (autocast plus GradScaler, as the real runs on a GPU).
        lr: AdamW learning rate.
        keep_head: keep the model's own letter layer instead of a new random one (see finetune.load_model).
        steps: how many updates on the batch.
        device: "cuda" or "cpu".

    Steps: build processor and model as finetune.py does; repeat forward, CTC loss, backward, clip, update
    `steps` times (printing the loss every 25); then decode the batch greedily and print the first clip's output
    next to its reference. Returns WER over the batch (near 0 means the loop can learn).
    """
    torch.manual_seed(0)
    processor = make_processor(model_name, keep_head)
    model = load_model(model_name, processor, device, keep_head)
    model.train()
    x, mask, labels = make_batch(items, processor, device)
    trainable = []  # only the weights that are not frozen
    for p in model.parameters():
        if p.requires_grad:
            trainable.append(p)
    opt = torch.optim.AdamW(trainable, lr=lr)
    scaler = torch.amp.GradScaler(enabled=fp16)
    for step in range(1, steps + 1):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
            loss = model(x, attention_mask=mask, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        if step % 25 == 0:
            print(f"  step {step}  loss {loss.item():.3f}", flush=True)
    model.eval()
    with torch.no_grad():
        hyps = [normalize(h) for h in processor.batch_decode(model(x, attention_mask=mask).logits.argmax(dim=-1))]
    refs = [text for _, text in items]
    print(f"  wrote:    {hyps[0]!r}\n  expected: {refs[0]!r}")
    return jiwer.wer(refs, hyps)


def main() -> None:
    """Read the command-line arguments, pick 8 dev clips of 10 s or less, and run each chosen set-up on them."""
    model_name = sys.argv[1] if len(sys.argv) > 1 else "facebook/wav2vec2-base-960h"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    which = sys.argv[3] if len(sys.argv) > 3 else "ABCD"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = clips("dev", seed=0)
    items = []
    for _ in range(30):  # draw 30 dev clips
        audio, text = next(data)
        if len(audio) <= 10 * 16000:  # keep clips of 10 s or less (16,000 samples a second)
            items.append((audio, text))
    items = items[:8]  # the first 8 kept
    print(f"one fixed batch: {len(items)} dev clips, {steps} steps each, model {model_name}")
    for name, fp16, lr, keep_head in SETUPS:
        if name[0] in which:
            print(f"=== {name}", flush=True)
            print(f"=== {name}: WER on the batch {overfit(model_name, items, fp16, lr, keep_head, steps, device):.3f}")


if __name__ == "__main__":
    main()
