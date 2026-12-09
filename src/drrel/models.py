import argparse

import timm
import torch

from . import config

RETFOUND_NEW_KEYS = {"head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias"}

def build_model(name: str, retfound_weights=None, full_finetune: bool = False, pretrained: bool = True, num_outputs: int = 1):
    spec = config.MODELS[name]
    if name != "retfound":
        return timm.create_model(spec["timm"], pretrained=pretrained, num_classes=num_outputs, **spec.get("kwargs", {}))
    model = timm.create_model(spec["timm"], pretrained=False, num_classes=num_outputs, global_pool="avg")
    if retfound_weights:
        load_retfound(model, retfound_weights)
    elif pretrained:
        raise ValueError("RETFound needs its weights: pass --retfound-weights path/to/RETFound_mae_natureCFP.pth")
    if not full_finetune:
        train_last_blocks(model, config.RETFOUND_TRAINABLE_BLOCKS)
    return model

def load_retfound(model, path):
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    state = {k: v for k, v in state.items() if not k.startswith(("head.", "decoder", "mask_token"))}
    missing, unexpected = model.load_state_dict(state, strict=False)
    wrong = set(missing) - RETFOUND_NEW_KEYS
    if wrong:
        raise RuntimeError(f"RETFound checkpoint does not match the model, missing: {sorted(wrong)[:5]}")
    print(f"RETFound weights loaded (new layers: {sorted(missing)}, unused: {sorted(unexpected)})")

def train_last_blocks(model, n_blocks: int):
    for p in model.parameters():
        p.requires_grad = False
    for module in [*model.blocks[-n_blocks:], model.fc_norm, model.head]:
        for p in module.parameters():
            p.requires_grad = True

def count_parameters(model) -> tuple:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def trainable_state(model) -> dict:
    params = dict(model.named_parameters())
    frozen = {n for n, p in params.items() if not p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k not in frozen}

def load_trainable_state(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    wrong = set(missing) - frozen
    if wrong or unexpected:
        raise RuntimeError(f"Saved weights do not match the model: missing {sorted(wrong)[:5]}, unexpected {sorted(unexpected)[:5]}")
