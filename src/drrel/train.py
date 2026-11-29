import json
import platform
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from . import config
from .dataset import FundusDataset, image_table, prediction_images, training_images, validation_images
from .models import build_model, count_parameters

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def run_name(model: str, subset: int, seed: int, full_finetune: bool) -> str:
    tag = "_full" if full_finetune and model == "retfound" else ""
    return f"{model}{tag}_n{subset}_s{seed}"

def make_loader(df, train, batch_size, seed, workers):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        FundusDataset(df, train=train),
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        generator=g,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )

def predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, _, _ in loader:
            out.append(model(x.to(device, non_blocking=True)).float().squeeze(1).cpu())
    return torch.cat(out).numpy()

def auc(y, logits) -> float:
    return float(roc_auc_score(y, logits)) if len(np.unique(y)) == 2 else float("nan")

def small_sample(df, n, seed):
    parts = [g.sample(min(len(g), n // 2), random_state=seed) for _, g in df.groupby("referable")]
    return pd.concat(parts)

def run(model_name, seed, subset=100, epochs=None, workers=2, retfound_weights=None,
        full_finetune=False, pretrained=True, limit=None, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    spec = config.MODELS[model_name]
    set_seed(seed)

    df = image_table()
    train_df = training_images(df, subset)
    val_df = validation_images(df)
    pred_df = prediction_images(df)
    if limit:
        train_df = small_sample(train_df, limit, seed)
        val_df = small_sample(val_df, limit, seed)
        pred_df = pred_df.groupby(["dataset", "split"], group_keys=False).head(limit // 2)

    out_dir = config.RUNS_DIR / run_name(model_name, subset, seed, full_finetune)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(model_name, retfound_weights, full_finetune, pretrained).to(device)
    n_pos = float(train_df["referable"].sum())
    n_neg = float(len(train_df) - n_pos)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device=device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    train_loader = make_loader(train_df, True, spec["batch_size"], seed, workers)
    val_loader = make_loader(val_df, False, spec["batch_size"], seed, workers)
    total, trainable = count_parameters(model)
    print(f"{out_dir.name}: {len(train_df)} training images ({int(n_pos)} referable), "
          f"{len(val_df)} validation images, {trainable:,} of {total:,} parameters trained, device={device}")

    best_auc, bad_epochs, history = -1.0, 0, []
    for epoch in range(1, (epochs or config.MAX_EPOCHS) + 1):
        model.train()
        start, loss_sum, n_seen = time.time(), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = criterion(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(y)
            n_seen += len(y)

        val_auc = auc(val_df["referable"].to_numpy(), predict(model, val_loader, device))
        history.append({"epoch": epoch, "train_loss": loss_sum / n_seen, "val_auc": val_auc,
                        "seconds": round(time.time() - start, 1)})
        print(f"  epoch {epoch:2d}  loss {loss_sum / n_seen:.4f}  val AUC {val_auc:.4f}  ({history[-1]['seconds']} s)")

        if np.isnan(val_auc) or val_auc > best_auc:
            best_auc, bad_epochs = val_auc, 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= config.PATIENCE:
                print(f"  early stopping after epoch {epoch}")
                break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=device))
    logits = predict(model, make_loader(pred_df, False, spec["batch_size"], seed, workers), device)
    preds = pred_df[["dataset", "image_id", "patient_id", "split"]].copy()
    preds["logit"] = logits
    preds.to_csv(out_dir / "predictions.csv", index=False)

    info = {
        "model": model_name, "timm": spec["timm"], "seed": seed, "subset": subset,
        "full_finetune": full_finetune, "pretrained": pretrained, "limit": limit,
        "lr": spec["lr"], "batch_size": spec["batch_size"], "weight_decay": config.WEIGHT_DECAY,
        "pos_weight": n_neg / n_pos, "n_train": len(train_df), "n_val": len(val_df),
        "epochs_run": len(history), "best_val_auc": best_auc, "trainable_params": trainable,
        "torch": torch.__version__, "timm_version": timm.__version__, "python": platform.python_version(),
    }
    (out_dir / "run.json").write_text(json.dumps(info, indent=2))
    print(f"  best validation AUC {best_auc:.4f}; saved model, predictions and run.json to {out_dir}")
    return out_dir
