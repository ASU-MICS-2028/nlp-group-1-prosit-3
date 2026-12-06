"""M4: Whisper-small with LoRA. Freeze Whisper, add small LoRA matrices, and train only those with M3's loop, unchanged.

How it is run (from the repo root):

    # smoke test on the laptop: tiny model, one dev file, the loss should go down
    uv run python -m models.whisper_lora.finetune --model openai/whisper-tiny --train-split dev --train-files 1 --steps 30 --batch 4 --eval-clips 0 --name lora-smoke
    # the recorded runs go through Modal (models/whisper_lora/modal_app.py), which calls e.g.
    python -m models.whisper_lora.finetune --model openai/whisper-small --batch 16 --accumulate 1 --name whisper-small-lora-r32 --lr 1e-3

LoRA (Low-Rank Adaptation, Hu et al. 2022). A weight grid W (d x d) in an attention layer is kept frozen; beside it
sit two small trainable matrices, A (r x d) and B (d x r), and the layer computes W x + (alpha / r) * B A x. The rank
r (--rank) is much smaller than d (32 against 768 in whisper-small), so the update B A has far fewer numbers than W.
alpha (--alpha) scales the update; alpha = 2r here, so the scale is 2. B starts at zero, so before training the
model behaves exactly like Whisper. Only the attention query and value projections (q_proj, v_proj) in the encoder
and decoder get adapters: changing what a layer looks for (query) and what it passes on (value) is enough to
adapt it, and keeping everything else frozen means few weights to train, less memory, and less risk of forgetting
what Whisper already knows.

This file adds --rank, --alpha and --targets; every other option (--steps, --batch, --lr, --eval-clips, ...) goes to
models/whisper_full/finetune.py and works as there. Writes what M3 writes (eval/results/m3-<name>/, checkpoints/<name>/);
modal_app.py renames the results folder m4-<name>. The saved "best" folder holds only the adapter (a few MB), and
models/whisper_full/zero_shot.py predicts with it as it is (transformers loads the base model plus the adapter).
"""

import argparse

from peft import LoraConfig, get_peft_model

import models.whisper_full.finetune as m3


def add_lora(model, rank: int, alpha: int, targets: list[str]):
    """Freeze every weight of model and add trainable LoRA matrices A and B beside each layer named in targets.

    Args:
        model: a WhisperForConditionalGeneration.
        rank: r, the inner size of A and B (more rank = more trainable numbers, more capacity).
        alpha: scale of the LoRA update, which is multiplied by alpha / rank.
        targets: names of the linear layers that get adapters, e.g. ["q_proj", "v_proj"] (every layer with that
            name, in encoder self-attention, decoder self-attention and decoder cross-attention).

    Returns:
        A peft PeftModel wrapping Whisper: its frozen weights plus the trainable adapters. It is used like the
        original model, and save_pretrained writes only the adapters. Prints the settings and the number of
        trainable weights (kept in the run's stdout-train.log).
    """
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets))
    print(f"LoRA rank {rank}, alpha {alpha}, on {','.join(targets)}", flush=True)
    model.print_trainable_parameters()
    return model


def main() -> None:
    """Read --rank, --alpha and --targets; pass every other option to M3's training loop with add_lora as its wrapper."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--targets", default="q_proj,v_proj", help="which weight grids get LoRA (Liu et al. 2024: query and value)")
    args, m3_args = ap.parse_known_args()

    def wrap(model):
        """Freeze the loaded Whisper and add LoRA adapters with this run's rank, alpha and target layers."""
        return add_lora(model, args.rank, args.alpha, args.targets.split(","))

    m3.main(m3_args, wrap_model=wrap)


if __name__ == "__main__":
    main()
