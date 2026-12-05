import torch

from models.whisper_lora.finetune import add_lora
from tests.test_whisper_finetune import tiny_whisper


def test_lora_trains_only_the_adapters_and_starts_as_no_change():
    base = tiny_whisper()  # d_model 8, one encoder and one decoder layer
    feats, labels = torch.randn(1, 4, 16), torch.tensor([[3, 4]])
    base.eval()
    before = base(input_features=feats, labels=labels).logits

    model = add_lora(base, rank=2, alpha=4, targets=["q_proj", "v_proj"])
    trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    # 6 grids get LoRA: q and v in encoder self-attention, decoder self-attention and decoder cross-attention,
    # each with A (8 x 2) and B (2 x 8)
    assert all("lora_" in n for n in trainable)
    assert sum(trainable.values()) == 6 * 2 * (8 + 8)
    # B starts at zero, so before any training the model gives exactly what Whisper gave
    assert torch.allclose(model(input_features=feats, labels=labels).logits, before)
