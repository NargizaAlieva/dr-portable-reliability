import math

import numpy as np
import pandas as pd

from . import config
from .metrics import auc, threshold_for_sensitivity

REJECTION_RATES = (0.05, 0.10, 0.20)
RANDOM_REPEATS = 200

def reject_top(score, rate):
    score = np.asarray(score, dtype=float)
    k = int(math.floor(rate * len(score) + 1e-9))
    rejected = np.zeros(len(score), dtype=bool)
    if k > 0:
        rejected[np.argsort(-score, kind="stable")[:k]] = True
    return rejected

def reject_random(n, rate, rng):
    k = int(math.floor(rate * n + 1e-9))
    rejected = np.zeros(n, dtype=bool)
    rejected[rng.permutation(n)[:k]] = True
    return rejected

def _rate(num, den):
    return float(num / den) if den > 0 else float("nan")

def image_outcome(d: pd.DataFrame, rejected) -> dict:
    rejected = np.asarray(rejected, dtype=bool)
    acc = ~rejected
    y = d["referable"].to_numpy(dtype=int)
    s = d["stdr"].to_numpy(dtype=int)
    dec = d["decision"].to_numpy(dtype=bool)
    missed = acc & ~dec & (y == 1)
    return {
        "rejected": float(rejected.mean()),
        "se_accepted": _rate((acc & dec & (y == 1)).sum(), (acc & (y == 1)).sum()),
        "sp_accepted": _rate((acc & ~dec & (y == 0)).sum(), (acc & (y == 0)).sum()),
        "missed": int(missed.sum()),
        "missed_share": _rate(missed.sum(), (y == 1).sum()),
        "missed_stdr_share": _rate((acc & ~dec & (s == 1)).sum(), (s == 1).sum()),
        "referable_in_rejected": _rate((rejected & (y == 1)).sum(), rejected.sum()),
    }

def patient_outcome(d: pd.DataFrame, rejected) -> dict:
    t = pd.DataFrame({
        "patient_id": d["patient_id"].to_numpy(),
        "referable": d["referable"].to_numpy(dtype=int),
        "stdr": d["stdr"].to_numpy(dtype=int),
        "rejected": np.asarray(rejected, dtype=bool),
        "referred": d["decision"].to_numpy(dtype=bool) & ~np.asarray(rejected, dtype=bool),
    })
    g = t.groupby("patient_id", sort=False).agg(referable=("referable", "max"), stdr=("stdr", "max"),
                                                 rejected=("rejected", "all"), referred=("referred", "any"))
    acc = ~g["rejected"]
    missed = acc & ~g["referred"] & (g["referable"] == 1)
    return {
        "rejected": float(g["rejected"].mean()),
        "se_accepted": _rate((acc & g["referred"] & (g["referable"] == 1)).sum(), (acc & (g["referable"] == 1)).sum()),
        "sp_accepted": _rate((acc & ~g["referred"] & (g["referable"] == 0)).sum(), (acc & (g["referable"] == 0)).sum()),
        "missed": int(missed.sum()),
        "missed_share": _rate(missed.sum(), (g["referable"] == 1).sum()),
        "missed_stdr_share": _rate((acc & ~g["referred"] & (g["stdr"] == 1)).sum(), (g["stdr"] == 1).sum()),
        "referable_in_rejected": _rate((g["rejected"] & (g["referable"] == 1)).sum(), g["rejected"].sum()),
    }

OUTCOME = {"image": image_outcome, "patient": patient_outcome}

def rejection_table(d: pd.DataFrame, methods, rates=REJECTION_RATES, repeats=RANDOM_REPEATS, seed=0) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for level, fn in OUTCOME.items():
        base = fn(d, np.zeros(len(d), dtype=bool))
        rows.append({"level": level, "method": "none", "rate": 0.0, **base})
        for rate in rates:
            for m in methods:
                rows.append({"level": level, "method": m, "rate": rate, **fn(d, reject_top(d[m], rate))})
            draws = pd.DataFrame([fn(d, reject_random(len(d), rate, rng)) for _ in range(repeats)])
            row = {"level": level, "method": "random", "rate": rate, **draws.mean().to_dict()}
            row["missed_p05"], row["missed_p95"] = np.percentile(draws["missed"], [5, 95])
            rows.append(row)
    return pd.DataFrame(rows)

def paired_bootstrap(d: pd.DataFrame, pairs, rates=REJECTION_RATES, n_boot=None, seed=0, level="patient") -> pd.DataFrame:
    n_boot = n_boot or config.N_BOOTSTRAP
    fn = OUTCOME[level]
    blocks = list(d.groupby("patient_id", sort=False).indices.values())
    sizes = np.array([len(b) for b in blocks])
    rng = np.random.default_rng(seed)

    def diffs(x):
        out = {}
        for rate in rates:
            for a, b in pairs:
                ma = fn(x, reject_top(x[a], rate))["missed_share"]
                mb = fn(x, reject_top(x[b], rate))["missed_share"]
                out[(rate, a, b)] = ma - mb
        return out

    point = diffs(d)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        rows = np.concatenate([blocks[i] for i in pick])
        x = d.iloc[rows].assign(patient_id=np.repeat(np.arange(len(pick)), sizes[pick]))
        draws.append(diffs(x))
    rows = []
    for key, value in point.items():
        v = np.array([dr[key] for dr in draws], dtype=float)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        rows.append({"level": level, "rate": key[0], "method_a": key[1], "method_b": key[2],
                     "missed_share_diff": value, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)

def risk_coverage(d: pd.DataFrame, methods, coverages=None) -> pd.DataFrame:
    coverages = np.round(np.arange(1.0, 0.495, -0.01), 2) if coverages is None else coverages
    rows = []
    for m in methods:
        for c in coverages:
            out = image_outcome(d, reject_top(d[m], 1.0 - c))
            rows.append({"method": m, "coverage": c, "miss_rate_accepted": 1.0 - out["se_accepted"],
                         "missed_share": out["missed_share"], "sp_accepted": out["sp_accepted"]})
    return pd.DataFrame(rows)

def quality_detection(q_val: pd.DataFrame, q_test: pd.DataFrame, target=None) -> dict:
    target = config.TARGET_SENSITIVITY if target is None else target
    t = threshold_for_sensitivity(q_val["bad_quality"].to_numpy(dtype=int), q_val["q_score"].to_numpy(), target)
    flagged = q_test["q_score"].to_numpy() >= t
    bad = q_test["bad_quality"].to_numpy(dtype=int) == 1
    ungraded = ~q_test["graded"].to_numpy(dtype=bool)
    out = {
        "threshold_logit": t,
        "n": len(q_test), "n_bad": int(bad.sum()), "n_ungraded": int(ungraded.sum()),
        "auc_bad": auc(bad.astype(int), q_test["q_score"]),
        "auc_ungraded": auc(ungraded.astype(int), q_test["q_score"]),
        "flagged": float(flagged.mean()),
        "se_bad": _rate((flagged & bad).sum(), bad.sum()),
        "sp_bad": _rate((~flagged & ~bad).sum(), (~bad).sum()),
        "se_ungraded": _rate((flagged & ungraded).sum(), ungraded.sum()),
    }
    for rate in REJECTION_RATES:
        r = reject_top(q_test["q_score"], rate)
        out[f"ungraded_caught_at_{int(rate * 100)}"] = _rate((r & ungraded).sum(), ungraded.sum())
    return out
