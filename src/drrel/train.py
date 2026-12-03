import json
import os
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

def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)

def rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def set_rng_state(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])

def run(model_name, seed, subset=100, epochs=None, workers=2, retfound_weights=None,
        full_finetune=False, pretrained=True, limit=None, device=None, restart=False):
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

    max_epochs = epochs or config.MAX_EPOCHS
    setting = {"model": model_name, "seed": seed, "subset": subset, "full_finetune": full_finetune,
               "pretrained": pretrained, "limit": limit, "lr": spec["lr"], "batch_size": spec["batch_size"],
               "max_epochs": max_epochs, "n_train": len(train_df), "n_val": len(val_df)}
    ckpt_path = out_dir / "last.pt"
    best_auc, bad_epochs, history, start_epoch, done, resumed = -1.0, 0, [], 1, False, []
    if ckpt_path.exists() and restart:
        ckpt_path.unlink()
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck["setting"] != setting:
            raise ValueError(f"{ckpt_path} was saved with other settings. Use --restart to start this run again.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        train_loader.generator.set_state(ck["generator"])
        set_rng_state(ck["rng"])
        best_auc, bad_epochs, history, done = ck["best_auc"], ck["bad_epochs"], ck["history"], ck["done"]
        start_epoch = ck["epoch"] + 1
        resumed = ck.get("resumed", []) + [ck["epoch"]]
        print(f"  resuming after epoch {ck['epoch']} (best validation AUC so far {best_auc:.4f})")

    for epoch in range(start_epoch, max_epochs + 1):
        if done:
            break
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
            save_checkpoint(out_dir / "model.pt", model.state_dict())
        else:
            bad_epochs += 1
        done = bad_epochs >= config.PATIENCE or epoch == max_epochs
        save_checkpoint(ckpt_path, {
            "setting": setting, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "generator": train_loader.generator.get_state(), "rng": rng_state(),
            "best_auc": best_auc, "bad_epochs": bad_epochs, "history": history, "done": done, "resumed": resumed,
        })
        if bad_epochs >= config.PATIENCE:
            print(f"  early stopping after epoch {epoch}")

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
        "epochs_run": len(history), "resumed_after_epochs": resumed, "best_val_auc": best_auc, "trainable_params": trainable,
        "torch": torch.__version__, "timm_version": timm.__version__, "python": platform.python_version(),
    }
    (out_dir / "run.json").write_text(json.dumps(info, indent=2))
    ckpt_path.unlink(missing_ok=True)
    print(f"  best validation AUC {best_auc:.4f}; saved model, predictions and run.json to {out_dir}")
    return out_dir
