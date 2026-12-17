import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from drrel import config
from drrel.dataset import image_table, training_images, validation_images
from drrel.models import build_model
from drrel.train import make_loader, small_sample

def features(model, loader, device, amp):
    out = []
    with torch.no_grad(), torch.autocast(device.type, enabled=amp and device.type == "cuda"):
        for x, _ in loader:
            z = model.forward_head(model.forward_features(x.to(device)), pre_logits=True)
            out.append(z.float().cpu())
    return torch.cat(out).numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["vit_b16", "dinov3"])
    p.add_argument("--limit", type=int, default=1380)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-pretrained", action="store_true")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = image_table()
    train = small_sample(training_images(df, 100), a.limit, 0)
    val = small_sample(validation_images(df), a.limit, 0)
    for name in a.models:
        spec = config.MODELS[name]
        norm = (spec["mean"], spec["std"])
        model = build_model(name, pretrained=not a.no_pretrained).to(device).eval()
        train_loader = make_loader(train, False, spec["batch_size"], 0, a.workers, norm=norm)
        val_loader = make_loader(val, False, spec["batch_size"], 0, a.workers, norm=norm)
        for amp in (False, True):
            x_train = features(model, train_loader, device, amp)
            x_val = features(model, val_loader, device, amp)
            finite = bool(np.isfinite(x_train).all() and np.isfinite(x_val).all())
            score = float("nan")
            if finite:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
                clf.fit(x_train, train["referable"].astype(int))
                score = roc_auc_score(val["referable"].astype(int), clf.decision_function(x_val))
            print(f"{name:10s} amp={amp!s:5s} finite={finite} frozen features, validation AUC {score:.4f}")

if __name__ == "__main__":
    main()
