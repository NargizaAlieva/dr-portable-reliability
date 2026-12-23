import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from drrel import config
from drrel.adapt import cross_fit, decide, enough_positives, load_base
from drrel.dataset import image_table
from drrel.recalibration import sample_patients
from evaluate import load_scores

SIZES = (50, 100, 200, 400)
TARGETS = (0.90, 0.95)

def score_table(runs):
    df = image_table()
    df = df[(df["dataset"] == "mBRSET") & df["graded"]]
    single = load_scores(runs[:1]).rename(columns={"score": "single"})
    ensemble = load_scores(runs).rename(columns={"score": "ensemble"})
    df = df.merge(single, on=["dataset", "image_id"]).merge(ensemble, on=["dataset", "image_id"])
    return df[df["split"] == "pool"].copy(), df[df["split"] == "test"].copy()

def rows_for(method, target, info, metrics):
    return [{**info, "method": method, "target": target, "level": level, **m} for level, m in metrics.items()]

def summary(runs):
    repeats = runs.groupby("size")["repeat"].nunique()
    runs = runs[~runs["fallback"].astype(bool)].assign(success=lambda d: d["se"] >= config.TARGET_SENSITIVITY)
    keys = ["target", "level", "size", "method"]
    table = runs.groupby(keys).agg(repeats=("se", "size"), S=("success", "sum"), se=("se", "median"), sp=("sp", "median"),
                                   mr_stdr=("mr_stdr", "median"), referred=("referral_rate", "median"), auc=("auc", "median"))
    table["S"] = table["S"] / repeats.reindex(table.index.get_level_values("size")).to_numpy()
    wide = runs.pivot_table(index=["target", "level", "size", "repeat"], columns="method", values="sp")
    diffs = []
    for other in ("threshold_single", "threshold_ensemble"):
        d = (wide["finetune"] - wide[other]).groupby(["target", "level", "size"])
        diffs.append(pd.DataFrame({"versus": other, "sp_diff": d.median(), "p05": d.quantile(0.05), "p95": d.quantile(0.95)}))
    return table.round(3), pd.concat(diffs).round(3)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[f"dinov3_mvp_s{s}" for s in range(5)])
    p.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--final", action="store_true")
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--limit-new", type=int, default=None)
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()

    out = config.EVAL_DIR / "finetune" / a.name
    out.mkdir(parents=True, exist_ok=True)
    runs_file = out / "runs.csv"
    done = pd.read_csv(runs_file) if runs_file.exists() else pd.DataFrame()
    if len(done) and (done["final"] != a.final).any():
        raise ValueError(f"{runs_file} holds runs with another evaluation set. Use another --name.")
    if a.summary_only:
        table, diffs = summary(done)
        print(table.to_string())
        print(diffs.to_string())
        return

    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pool, test = score_table(a.runs)
    base = load_base(a.runs[0])
    finished = set(zip(done.get("size", []), done.get("repeat", [])))
    rng = np.random.default_rng(a.seed)
    print(f"Pool images {len(pool)}, test images {len(test)}, evaluation on {'TEST' if a.final else 'pool patients not in the sample'}")

    for n in a.sizes:
        for r in range(a.repeats):
            sample = sample_patients(pool, n, rng)
            if (n, r) in finished:
                continue
            new = test if a.final else pool[~pool["patient_id"].isin(sample["patient_id"])]
            if a.limit_new:
                new = new.head(a.limit_new)
            y = sample["referable"].to_numpy(dtype=int)
            info = {"size": n, "repeat": r, "n_sample": len(sample), "n_pos_sample": int(y.sum()),
                    "lr": a.lr, "steps": a.steps, "final": a.final, "fallback": not enough_positives(sample)}
            rows, start = [], time.time()
            if info["fallback"]:
                rows.append({**info, "method": "none", "target": np.nan, "level": "image"})
            else:
                oof, scores = cross_fit(base, sample, new, a.lr, a.steps, device, a.seed + 1000 * n + r, a.folds, a.workers)
                pd.DataFrame({"image_id": new["image_id"].to_numpy(), "score": scores}).to_csv(
                    out / f"scores_n{n}_r{r}.csv.gz", index=False)
                for target in TARGETS:
                    for method, s_sample, s_new in [("threshold_single", sample["single"], new["single"]),
                                                    ("threshold_ensemble", sample["ensemble"], new["ensemble"]),
                                                    ("finetune", oof, scores)]:
                        t, metrics = decide(np.asarray(s_sample), y, new, np.asarray(s_new), target)
                        rows += rows_for(method, target, {**info, "threshold": t}, metrics)
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(runs_file, index=False)
            print(f"size {n}, repeat {r}: {len(sample)} images, {int(y.sum())} with referable DR, {time.time() - start:.0f} s")

    table, diffs = summary(done)
    print(table.to_string())
    print(diffs.to_string())
    print(f"Saved to {out}")

if __name__ == "__main__":
    main()
