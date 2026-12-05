"""M4: Whisper + LoRA. Freezes Whisper, adds small LoRA matrices, and trains them with Joseph's M3 loop, unchanged.

    # smoke test on the laptop: tiny model, one dev file, loss should go down
    uv run python -m models.whisper_lora.finetune --model openai/whisper-tiny --train-split dev --train-files 1 --steps 30 --batch 4 --eval-clips 0 --name lora-smoke
    # the real runs go to Modal: see models/whisper_lora/modal_app.py

Every M3 option (--steps, --batch, --lr, --eval-clips, ...) works as in models/whisper_full/finetune.py;
this file adds --rank, --alpha and --targets. The saved "best" folder holds only the adapter (a few MB),
and models/whisper_full/zero_shot.py predicts with it as it is (transformers loads the base model plus adapter).
"""

import argparse
import sys

from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration

import models.whisper_full.finetune as m3


def add_lora(model, rank: int, alpha: int, targets: list[str]):
    """Freeze every weight of model and put trainable LoRA matrices A and B beside each grid named in targets."""
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets))
    print(f"LoRA rank {rank}, alpha {alpha}, on {','.join(targets)}", flush=True)
    model.print_trainable_parameters()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--targets", default="q_proj,v_proj", help="which weight grids get LoRA (Liu et al. 2024: query and value)")
    args, m3_args = ap.parse_known_args()

    class LoraWhisper:  # ponytail: stands in for the class M3's main() loads, so its loop trains LoRA, not every weight
        @staticmethod
        def from_pretrained(name):
            return add_lora(WhisperForConditionalGeneration.from_pretrained(name), args.rank, args.alpha, args.targets.split(","))

    m3.WhisperForConditionalGeneration = LoraWhisper
    sys.argv = [sys.argv[0], *m3_args]
    m3.main()


if __name__ == "__main__":
    main()
