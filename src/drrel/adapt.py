import numpy as np
import torch
from torch import nn

from . import config
from .metrics import evaluate, sigmoid, threshold_for_sensitivity
from .models import build_model, load_trainable_state
from .recalibration import fit_platt
from .train import make_loader, predict, set_seed

MODEL = "dinov3"
MIN_POSITIVE_PATIENTS = 2

def load_base(run):
    return torch.load(config.RUNS_DIR / run / "model.pt", map_location="cpu")

def patient_folds(sample, k, seed):
    patients = sample.groupby("patient_id")["referable"].max()
    rng = np.random.default_rng(seed)
    pos = patients.index[patients == 1].to_numpy()
    neg = patients.index[patients == 0].to_numpy()
    order = np.concatenate([pos[rng.permutation(len(pos))], neg[rng.permutation(len(neg))]])
    folds = {p: i % k for i, p in enumerate(order)}
    return sample["patient_id"].map(folds).to_numpy()

def enough_positives(sample):
    return sample.groupby("patient_id")["referable"].max().sum() >= MIN_POSITIVE_PATIENTS

def finetune(base, images, lr, steps, device, seed, workers=2):
    set_seed(seed)
    spec = config.MODELS[MODEL]
    norm = (tuple(spec["mean"]), tuple(spec["std"]))
    model = build_model(MODEL, pretrained=False).to(device)
    load_trainable_state(model, base)
    y = images["referable"].to_numpy(dtype=float)
    pos_weight = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loader = make_loader(images, True, spec["batch_size"], seed, workers, norm=norm)
    model.train()
    step = 0
    while step < steps:
        for x, t in loader:
            x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = criterion(model(x).squeeze(1), t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), spec.get("clip_grad", 1))
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step >= steps:
                break
    return model

def cross_fit(base, sample, new_images, lr, steps, device, seed, folds=4, workers=2):
    spec = config.MODELS[MODEL]
    norm = (tuple(spec["mean"]), tuple(spec["std"]))
    fold = patient_folds(sample, folds, seed)
    oof = np.full(len(sample), np.nan)
    new = np.zeros(len(new_images))
    new_loader = make_loader(new_images, False, spec["batch_size"], seed, workers, norm=norm)
    for i in range(folds):
        model = finetune(base, sample[fold != i], lr, steps, device, seed + i, workers)
        held_out = make_loader(sample[fold == i], False, spec["batch_size"], seed, workers, norm=norm)
        oof[fold == i] = predict(model, held_out, device)
        new += predict(model, new_loader, device) / folds
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return oof, new

def decide(sample_scores, sample_y, new_images, new_scores, target):
    t = threshold_for_sensitivity(sample_y, sample_scores, target)
    a, b = fit_platt(sample_scores, sample_y)
    d = new_images.assign(score=new_scores, decision=new_scores >= t, prob=sigmoid(a * np.asarray(new_scores) + b))
    return t, {level: evaluate(d, level) for level in ("image", "patient")}
