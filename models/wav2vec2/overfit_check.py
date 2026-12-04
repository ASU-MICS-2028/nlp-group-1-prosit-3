"""M2: can the training loop memorise ONE fixed batch of 8 dev clips? A correct loop must.
(See learnings/check-a-training-loop-by-overfitting-one-batch.md.) Runs 1 and 2 never left the CTC "blank plateau",
so this tries a few set-ups on the same batch and shows the loss and what the model writes after each.

    uv run python -m models.wav2vec2.overfit_check facebook/wav2vec2-base-960h 200 D   # only set-up D
"""

import sys

import jiwer
import torch

from common.score import normalize
from models.wav2vec2.finetune import clips, load_model, make_batch, make_processor

SETUPS = [  # (name, half precision?, learning rate, keep the model's own letter layer?)
    ("A fp16 lr 1e-4 (as run 2)", True, 1e-4, False),  # A-C, 3 Dec: all WER 1.000 after 200 steps (still blanks)
    ("B fp32 lr 1e-4", False, 1e-4, False),
    ("C fp32 lr 3e-5", False, 3e-5, False),
    ("D fp16 lr 1e-4, keep base-960h's own letter layer", True, 1e-4, True),
]


def overfit(model_name, items, fp16, lr, keep_head, steps, device):
    """Train on the same batch `steps` times; return the WER of the model on that batch afterwards."""
    torch.manual_seed(0)
    processor = make_processor(model_name, keep_head)
    model = load_model(model_name, processor, device, keep_head)
    model.train()
    x, mask, labels = make_batch(items, processor, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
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
    model_name = sys.argv[1] if len(sys.argv) > 1 else "facebook/wav2vec2-base-960h"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    which = sys.argv[3] if len(sys.argv) > 3 else "ABCD"  # which set-ups to run, by letter
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = clips("dev", seed=0)
    items = [a for a in (next(data) for _ in range(30)) if len(a[0]) <= 10 * 16000][:8]  # 8 clips of 10 s or less
    print(f"one fixed batch: {len(items)} dev clips, {steps} steps each, model {model_name}")
    for name, fp16, lr, keep_head in SETUPS:
        if name[0] in which:
            print(f"=== {name}", flush=True)
            print(f"=== {name}: WER on the batch {overfit(model_name, items, fp16, lr, keep_head, steps, device):.3f}")


if __name__ == "__main__":
    main()
