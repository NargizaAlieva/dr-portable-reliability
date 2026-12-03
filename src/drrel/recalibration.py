from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config
from .metrics import binary_metrics, sigmoid, threshold_for_sensitivity

def fit_platt(z, y, c=1e4):
    lr = LogisticRegression(C=c, max_iter=1000)
    lr.fit(np.asarray(z, dtype=float).reshape(-1, 1), np.asarray(y, dtype=int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])

def _nll(beta, l, y):
    s = beta * l
    return float(np.mean(np.logaddexp(0.0, s) - y * s))

def fit_temperature(l, y, lo=1e-3, hi=50.0, iters=100):
    l = np.asarray(l, dtype=float)
    y = np.asarray(y, dtype=float)
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = _nll(c, l, y), _nll(d, l, y)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = _nll(c, l, y)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = _nll(d, l, y)
    return 1.0 / ((a + b) / 2)

def adjust_prior(p, prior_source, prior_target):
    p = np.asarray(p, dtype=float)
    up = prior_target / prior_source * p
    down = (1 - prior_target) / (1 - prior_source) * (1 - p)
    return up / (up + down)

def saerens_prior(p, prior_source, tol=1e-6, max_iter=1000):
    prior = prior_source
    for _ in range(max_iter):
        new = float(adjust_prior(p, prior_source, prior).mean())
        if abs(new - prior) < tol:
            return new
        prior = new
    return prior

@dataclass
class Source:
    t_logit: float
    a: float
    b: float
    t_prob: float
    prior: float

    @classmethod
    def fit(cls, z, y):
        t = threshold_for_sensitivity(y, z)
        a, b = fit_platt(z, y)
        return cls(t, a, b, float(sigmoid(a * t + b)), float(np.mean(y)))

    def logit(self, z):
        return self.a * np.asarray(z, dtype=float) + self.b

    def prob(self, z):
        return sigmoid(self.logit(z))

def expected_threshold(z, p, target=None) -> float:
    target = config.TARGET_SENSITIVITY if target is None else target
    order = np.argsort(-np.asarray(z, dtype=float))
    z, p = np.asarray(z, dtype=float)[order], np.asarray(p, dtype=float)[order]
    share = np.cumsum(p) / p.sum()
    return float(z[min(int(np.searchsorted(share, target - 1e-12)), len(z) - 1)])

def apply_method(method, source, z_test, z_sample=None, y_sample=None, z_unlabeled=None, target=None):
    target = config.RECAL_SELECTION_TARGET if target is None else target
    z_test = np.asarray(z_test, dtype=float)
    p_source = source.prob(z_test)
    labeled = y_sample is not None and len(np.unique(y_sample)) == 2
    info = {"fallback": False}
    if method == "fixed":
        return z_test >= source.t_logit, p_source, info
    z_unlabeled = np.asarray(z_sample if z_unlabeled is None else z_unlabeled, dtype=float)
    if method == "prior":
        prior = saerens_prior(source.prob(z_unlabeled), source.prior)
        calibrate = lambda z: adjust_prior(source.prob(z), source.prior, prior)
        info["prior"] = prior
    elif not labeled:
        info["fallback"] = True
        return z_test >= source.t_logit, p_source, info
    elif method == "threshold":
        t = threshold_for_sensitivity(y_sample, z_sample, target)
        info["threshold"] = t
        return z_test >= t, p_source, info
    elif method == "platt":
        a, b = fit_platt(z_sample, y_sample)
        calibrate = lambda z: sigmoid(a * np.asarray(z, dtype=float) + b)
        info.update(a=a, b=b)
    elif method == "temperature":
        temp = fit_temperature(source.logit(z_sample), y_sample)
        calibrate = lambda z: sigmoid(source.logit(z) / temp)
        info["temperature"] = temp
    else:
        raise ValueError(f"Unknown method: {method}")
    t = expected_threshold(z_unlabeled, calibrate(z_unlabeled), target)
    info["threshold"] = t
    return z_test >= t, calibrate(z_test), info

def sample_patients(pool: pd.DataFrame, n_images: int, rng) -> pd.DataFrame:
    ids = np.asarray(pool["patient_id"].unique(), dtype=object)
    ids = ids[rng.permutation(len(ids))]
    counts = pool.groupby("patient_id").size().reindex(ids).to_numpy()
    k = int(np.searchsorted(np.cumsum(counts), n_images) + 1)
    return pool[pool["patient_id"].isin(ids[:k])]

def recalibration_runs(pool, test, source, sizes=None, repeats=None, methods=None, seed=0, target=None) -> pd.DataFrame:
    sizes = sizes or config.RECAL_SIZES
    repeats = repeats or config.RECAL_REPEATS
    methods = methods or config.RECAL_METHODS
    rng = np.random.default_rng(seed)
    z_test = test["score"].to_numpy()
    z_pool = pool["score"].to_numpy()
    rows = []
    for n in sizes:
        for r in range(repeats):
            s = sample_patients(pool, n, rng)
            z_s, y_s = s["score"].to_numpy(), s["referable"].to_numpy(dtype=int)
            for m in methods:
                d, p, info = apply_method(m, source, z_test, z_s, y_s, z_pool, target)
                met = binary_metrics(test["referable"], test["stdr"], d, p)
                rows.append({"selection_target": target or config.RECAL_SELECTION_TARGET, "size": n, "repeat": r, "method": m, "n_sample": len(s),
                             "n_pos_sample": int(y_s.sum()), **info, **met})
    return pd.DataFrame(rows)

def summarize(runs: pd.DataFrame, target=None) -> pd.DataFrame:
    target = config.TARGET_SENSITIVITY if target is None else target
    runs = runs.assign(success=(runs["se"] >= target) & ~runs["fallback"].astype(bool))
    g = runs.groupby(["selection_target", "size", "method"], sort=False)
    out = pd.DataFrame({
        "S": g["success"].mean(),
        "se_median": g["se"].median(),
        "se_p05": g["se"].quantile(0.05),
        "sp_median": g["sp"].median(),
        "mr_stdr_median": g["mr_stdr"].median(),
        "ece_median": g["ece"].median(),
        "fallback_rate": g["fallback"].mean(),
        "n_sample_mean": g["n_sample"].mean(),
        "n_pos_sample_mean": g["n_pos_sample"].mean(),
    })
    return out.reset_index()
