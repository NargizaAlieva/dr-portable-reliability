import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))

def threshold_for_sensitivity(y, score, target=None) -> float:
    target = config.TARGET_SENSITIVITY if target is None else target
    pos = np.sort(np.asarray(score, dtype=float)[np.asarray(y) == 1])[::-1]
    if len(pos) == 0:
        return float("nan")
    k = max(1, math.ceil(target * len(pos) - 1e-9))
    return float(pos[k - 1])

def _rate(num, den):
    return float(num / den) if den > 0 else float("nan")

def ece(y, prob, bins=None) -> float:
    bins = bins or config.ECE_BINS
    y = np.asarray(y, dtype=float)
    prob = np.asarray(prob, dtype=float)
    idx = np.minimum((prob * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(prob[m].mean() - y[m].mean())
    return float(total / len(y)) if len(y) else float("nan")

def auc(y, score) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")

def binary_metrics(y, stdr, decision, prob, score=None) -> dict:
    y = np.asarray(y, dtype=int)
    stdr = np.asarray(stdr, dtype=int)
    d = np.asarray(decision, dtype=bool)
    tp = int((d & (y == 1)).sum())
    fn = int((~d & (y == 1)).sum())
    tn = int((~d & (y == 0)).sum())
    fp = int((d & (y == 0)).sum())
    out = {
        "n": len(y),
        "n_pos": int(y.sum()),
        "se": _rate(tp, tp + fn),
        "sp": _rate(tn, tn + fp),
        "ppv": _rate(tp, tp + fp),
        "npv": _rate(tn, tn + fn),
        "mr_stdr": _rate(int((~d & (stdr == 1)).sum()), int((stdr == 1).sum())),
        "referral_rate": float(d.mean()) if len(d) else float("nan"),
        "ece": ece(y, prob),
    }
    if score is not None:
        out["auc"] = auc(y, score)
    return out

def patient_frame(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("patient_id", sort=False)
    return pd.DataFrame({
        "referable": g["referable"].max(),
        "stdr": g["stdr"].max(),
        "decision": g["decision"].max(),
        "prob": g["prob"].max(),
        "score": g["score"].max(),
    }).reset_index()

def evaluate(df: pd.DataFrame, level: str = "image") -> dict:
    d = patient_frame(df) if level == "patient" else df
    return binary_metrics(d["referable"], d["stdr"], d["decision"], d["prob"], d["score"])

def bootstrap(df: pd.DataFrame, fn, n_boot=None, seed=0, level="image") -> pd.DataFrame:
    n_boot = n_boot or config.N_BOOTSTRAP
    groups = df.groupby("patient_id", sort=False).indices
    blocks = list(groups.values())
    rng = np.random.default_rng(seed)
    point = fn(df, level)
    draws = []
    sizes = np.array([len(b) for b in blocks])
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        rows = np.concatenate([blocks[i] for i in pick])
        sample = df.iloc[rows].assign(patient_id=np.repeat(np.arange(len(pick)), sizes[pick]))
        draws.append(fn(sample, level))
    draws = pd.DataFrame(draws)
    rows = []
    for key, value in point.items():
        if key in ("n", "n_pos"):
            rows.append({"metric": key, "value": value, "ci_low": np.nan, "ci_high": np.nan})
            continue
        values = draws[key].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(values, [2.5, 97.5]) if np.isfinite(values).any() else (np.nan, np.nan)
        rows.append({"metric": key, "value": value, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
