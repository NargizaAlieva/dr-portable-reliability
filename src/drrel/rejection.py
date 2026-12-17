import math

import numpy as np
import pandas as pd

from . import config
from .metrics import auc, ratio, threshold_for_sensitivity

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

def outcome(referable, stdr, referred, rejected) -> dict:
    accepted = ~rejected
    not_referred = accepted & ~referred
    sick = referable == 1
    healthy = referable == 0
    return {
        "rejected": float(rejected.mean()),
        "se_accepted": ratio((accepted & referred & sick).sum(), (accepted & sick).sum()),
        "sp_accepted": ratio((not_referred & healthy).sum(), (accepted & healthy).sum()),
        "missed": int((not_referred & sick).sum()),
        "missed_share": ratio((not_referred & sick).sum(), sick.sum()),
        "missed_stdr_share": ratio((not_referred & (stdr == 1)).sum(), (stdr == 1).sum()),
        "referable_in_rejected": ratio((rejected & sick).sum(), rejected.sum()),
    }

def image_outcome(d: pd.DataFrame, rejected) -> dict:
    return outcome(d["referable"].to_numpy(), d["stdr"].to_numpy(), d["decision"].to_numpy(dtype=bool), rejected)

def patient_outcome(d: pd.DataFrame, rejected) -> dict:
    referred = d["decision"].astype(bool) & ~rejected
    images = d[["patient_id", "referable", "stdr"]].assign(rejected=rejected, referred=referred)
    patients = images.groupby("patient_id", sort=False).agg(
        referable=("referable", "max"), stdr=("stdr", "max"),
        rejected=("rejected", "all"), referred=("referred", "any"))
    return outcome(patients["referable"], patients["stdr"], patients["referred"], patients["rejected"])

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
        "se_bad": ratio((flagged & bad).sum(), bad.sum()),
        "sp_bad": ratio((~flagged & ~bad).sum(), (~bad).sum()),
        "se_ungraded": ratio((flagged & ungraded).sum(), ungraded.sum()),
    }
    for rate in REJECTION_RATES:
        r = reject_top(q_test["q_score"], rate)
        out[f"ungraded_caught_at_{int(rate * 100)}"] = ratio((r & ungraded).sum(), ungraded.sum())
    return out

def risk_coverage(d: pd.DataFrame, methods, coverages=None) -> pd.DataFrame:
    coverages = np.round(np.arange(1.0, 0.495, -0.01), 2) if coverages is None else coverages
    rows = []
    for m in methods:
        for c in coverages:
            out = image_outcome(d, reject_top(d[m], 1.0 - c))
            rows.append({"method": m, "coverage": c, "miss_rate_accepted": 1.0 - out["se_accepted"],
                         "missed_share": out["missed_share"], "sp_accepted": out["sp_accepted"]})
    return pd.DataFrame(rows)