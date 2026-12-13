
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import evaluate as ev
from drrel import config
from drrel.metrics import auc
from evaluate_extra import se_at_sp

METRICS = ("auc", "se", "sp", "mr_stdr", "se_at_sp90")
SETS = (("BRSET test", "BRSET"), ("mBRSET test", "mBRSET"))
LEVELS = ("image", "patient")

def load_models(names):
    table, thresholds, n_runs = None, {}, {}
    for name in names:
        path = config.EVAL_DIR / name / "source.json"
        if not path.exists():
            raise SystemExit(f"{path} is missing, run evaluate.py with --name {name} first")
        source = json.loads(path.read_text())
        df = ev.load_table(source["runs"]).rename(columns={"score": name})
        thresholds[name], n_runs[name] = source["t_logit"], len(source["runs"])
        if table is None:
            table = df
            continue
        merged = table.merge(df[["dataset", "image_id", name]], on=["dataset", "image_id"], how="inner")
        if len(merged) != len(table) or len(df) != len(table):
            raise ValueError(f"{name} was predicted on different images.")
        table = merged
    return table, thresholds, n_runs

def model_metrics(y, stdr, score, threshold):
    positive = score >= threshold
    return (
        auc(y, score),
        float(positive[y == 1].mean()) if (y == 1).any() else np.nan,
        float((~positive[y == 0]).mean()) if (y == 0).any() else np.nan,
        float((~positive[stdr == 1]).mean()) if (stdr == 1).any() else np.nan,
        se_at_sp(y, score, 0.90),
    )

def all_metrics(y, stdr, scores, thresholds):
    return np.array([model_metrics(y, stdr, scores[:, j], t) for j, t in enumerate(thresholds)])

def draws_for_set(d, names, thresholds, boot, rng):
    groups = d.groupby("patient_id", sort=False)
    blocks = list(groups.indices.values())
    patients = groups[["referable", "stdr", *names]].max()
    data = {}
    for level, x in (("image", d), ("patient", patients)):
        data[level] = (x["referable"].to_numpy(dtype=int), x["stdr"].to_numpy(dtype=int), x[names].to_numpy(dtype=float))
    t = [thresholds[n] for n in names]
    point = {level: all_metrics(*data[level], t) for level in LEVELS}
    draws = {level: np.empty((boot, len(names), len(METRICS))) for level in LEVELS}
    for b in range(boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        rows = {"image": np.concatenate([blocks[i] for i in pick]), "patient": pick}
        for level in LEVELS:
            y, stdr, scores = data[level]
            r = rows[level]
            draws[level][b] = all_metrics(y[r], stdr[r], scores[r], t)
    return point, draws

def interval(values, alpha):
    return np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])

def differences(points, draws, names, reference, n_comparisons):
    i = names.index(reference)
    rows = []
    for set_name in points:
        for level in LEVELS:
            for j, other in enumerate(names):
                if j == i:
                    continue
                for k, metric in enumerate(METRICS):
                    p, d = points[set_name][level], draws[set_name][level]
                    delta = d[:, i, k] - d[:, j, k]
                    lo, hi = interval(delta, 0.05)
                    alo, ahi = interval(delta, 0.05 / n_comparisons)
                    rows.append({"set": set_name, "level": level, "metric": metric, "model_a": reference, "model_b": other,
                                 "value_a": p[i, k], "value_b": p[j, k], "difference": p[i, k] - p[j, k],
                                 "ci_low": lo, "ci_high": hi, "adjusted_low": alo, "adjusted_high": ahi})
    return pd.DataFrame(rows)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--reference", default=None)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    reference = a.reference or a.models[0]
    if reference not in a.models or len(set(a.models)) != len(a.models) or len(a.models) < 2:
        raise SystemExit("--models needs at least two different names and must include the reference")

    table, thresholds, n_runs = load_models(a.models)
    rng = np.random.default_rng(a.seed)
    points, draws = {}, {}
    for set_name, dataset in SETS:
        d = ev.part(table, dataset, "test").reset_index(drop=True)
        print(f"{set_name}: {len(d)} images, {d['patient_id'].nunique()} patients")
        points[set_name], draws[set_name] = draws_for_set(d, a.models, thresholds, a.boot, rng)
    brset, mbrset = SETS[0][0], SETS[1][0]
    change = "change (mBRSET minus BRSET)"
    points[change] = {v: points[mbrset][v] - points[brset][v] for v in LEVELS}
    draws[change] = {v: draws[mbrset][v] - draws[brset][v] for v in LEVELS}

    n_comparisons = len(a.models) - 1
    t = differences(points, draws, a.models, reference, n_comparisons)
    out = config.EVAL_DIR / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / f"{reference}.csv", index=False)
    settings = {"models": a.models, "reference": reference, "seeds_per_model": n_runs, "boot": a.boot, "seed": a.seed,
                "comparisons": n_comparisons}
    (out / f"{reference}_settings.json").write_text(json.dumps(settings, indent=2))

    print("Seeds per model: " + ", ".join(f"{k} {v}" for k, v in n_runs.items()))
    print(f"Difference = {reference} minus the other model, same patients in every bootstrap sample ({a.boot} samples)")
    print(f"95% CI, and CI adjusted for {n_comparisons} comparisons (Bonferroni). * = the adjusted CI excludes 0")
    for (set_name, level), g in t.groupby(["set", "level"], sort=False):
        g = g.copy()
        g["text"] = [f"{d:+.3f} ({lo:+.3f} to {hi:+.3f}) [{al:+.3f} to {ah:+.3f}]{'*' if al > 0 or ah < 0 else ' '}"
                     for d, lo, hi, al, ah in zip(g["difference"], g["ci_low"], g["ci_high"], g["adjusted_low"], g["adjusted_high"])]
        print(f"\n{set_name}, {level} level")
        print(g.pivot(index="metric", columns="model_b", values="text").loc[list(METRICS), [m for m in a.models if m != reference]].T.to_string())
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
