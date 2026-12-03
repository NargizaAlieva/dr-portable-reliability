import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from drrel import config, labels
from drrel.metrics import sigmoid, threshold_for_sensitivity
from drrel.recalibration import Source
from drrel.rejection import paired_bootstrap, quality_detection, rejection_table, risk_coverage

def read_predictions(name, column="logit"):
    p = pd.read_csv(config.RUNS_DIR / name / "predictions.csv", dtype={"image_id": str, "patient_id": str})
    return p.set_index(["dataset", "image_id"])[column].rename(name)

def load_table(runs, quality_run):
    b = labels.load_brset().merge(pd.read_csv(config.SPLITS_DIR / "brset_splits.csv", dtype=str)[["image_id", "split"]], on="image_id")
    m = labels.load_mbrset().merge(pd.read_csv(config.SPLITS_DIR / "mbrset_splits.csv", dtype=str)[["image_id", "split"]], on="image_id")
    df = pd.concat([b, m], ignore_index=True)
    df["bad_quality"] = (~df["quality_ok"].astype(bool)).astype(int)
    z = pd.concat([read_predictions(r) for r in runs], axis=1, join="inner")
    scores = pd.DataFrame({"score": z.mean(axis=1)})
    if len(runs) > 1:
        scores["disagreement"] = sigmoid(z.to_numpy()).std(axis=1, ddof=1)
    scores["q_score"] = read_predictions(quality_run)
    return df.merge(scores.reset_index(), on=["dataset", "image_id"], how="inner")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--quality-run", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--boot", type=int, default=config.N_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recalibrated", action="store_true")
    a = p.parse_args()

    out = config.EVAL_DIR / "rejection" / (a.name or "+".join(a.runs))
    out.mkdir(parents=True, exist_ok=True)
    df = load_table(a.runs, a.quality_run)
    part = lambda ds, sp: df[(df["dataset"] == ds) & (df["split"] == sp)].copy()

    q = quality_detection(part("BRSET", "val"), part("mBRSET", "test"))
    print("Stage 1. Quality classifier on mBRSET test (all images, threshold from BRSET validation)")
    print(pd.Series(q).round(3).to_string())

    val = part("BRSET", "val")
    val = val[val["graded"]]
    source = Source.fit(val["score"].to_numpy(), val["referable"].to_numpy(dtype=int))
    t = source.t_logit
    if a.recalibrated:
        pool = part("mBRSET", "pool")
        pool = pool[pool["graded"]]
        t = threshold_for_sensitivity(pool["referable"].to_numpy(dtype=int), pool["score"].to_numpy())
    test = part("mBRSET", "test")
    test = test[test["graded"]].copy()
    test["decision"] = test["score"].to_numpy() >= t
    test["margin"] = -np.abs(test["score"].to_numpy() - t)
    methods = ["q_score", "margin"] + (["disagreement"] if "disagreement" in test else [])
    print(f"\nStage 2. Graded mBRSET test images: {len(test)}, patients: {test['patient_id'].nunique()}, "
          f"threshold logit {t:.3f} ({'recalibrated on mBRSET pool' if a.recalibrated else 'from BRSET validation'})")

    table = rejection_table(test, methods, seed=a.seed)
    table.to_csv(out / "rejection.csv", index=False)
    cols = ["method", "rate", "rejected", "se_accepted", "sp_accepted", "missed", "missed_share", "missed_stdr_share", "referable_in_rejected"]
    for level, t_ in table.groupby("level", sort=False):
        print(f"\n{level} level")
        print(t_[cols].round(3).to_string(index=False))

    pairs = [(x, y) for i, x in enumerate(methods) for y in methods[i + 1:]]
    diff = pd.concat([paired_bootstrap(test, pairs, n_boot=a.boot, seed=a.seed, level=lv) for lv in ("image", "patient")])
    diff.to_csv(out / "paired_differences.csv", index=False)
    print("\nPaired bootstrap, difference in share of missed referable cases (a minus b, 95% CI over patients)")
    print(diff.round(3).to_string(index=False))

    risk_coverage(test, methods).to_csv(out / "risk_coverage.csv", index=False)
    (out / "settings.json").write_text(json.dumps({"runs": a.runs, "quality_run": a.quality_run, "threshold_logit": t,
                                                   "recalibrated": a.recalibrated, "quality_detection": q}, indent=2))
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
