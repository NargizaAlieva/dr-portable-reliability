import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from drrel import config, labels
from drrel.metrics import bootstrap, evaluate
from drrel.recalibration import Source, apply_method, recalibration_runs, summarize

def load_scores(runs):
    frames = []
    for name in runs:
        p = pd.read_csv(config.RUNS_DIR / name / "predictions.csv", dtype={"image_id": str, "patient_id": str})
        frames.append(p.set_index(["dataset", "image_id"])["logit"].rename(name))
    scores = pd.concat(frames, axis=1, join="inner")
    if any(len(f) != len(scores) for f in frames):
        raise ValueError("The runs were predicted on different images.")
    return scores.mean(axis=1).rename("score").reset_index()

def load_table(runs):
    b = labels.load_brset().merge(pd.read_csv(config.SPLITS_DIR / "brset_splits.csv", dtype=str)[["image_id", "split"]], on="image_id")
    m = labels.load_mbrset().merge(pd.read_csv(config.SPLITS_DIR / "mbrset_splits.csv", dtype=str)[["image_id", "split"]], on="image_id")
    df = pd.concat([b, m], ignore_index=True).merge(load_scores(runs), on=["dataset", "image_id"], how="inner")
    return df[df["graded"]].copy()

def part(df, dataset, split):
    return df[(df["dataset"] == dataset) & (df["split"] == split)].copy()

def with_decisions(d, method, source, sample=None):
    zs = None if sample is None else sample["score"].to_numpy()
    ys = None if sample is None else sample["referable"].to_numpy(dtype=int)
    decision, prob, _ = apply_method(method, source, d["score"].to_numpy(), zs, ys)
    return d.assign(decision=decision, prob=prob)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--boot", type=int, default=config.N_BOOTSTRAP)
    p.add_argument("--repeats", type=int, default=config.RECAL_REPEATS)
    p.add_argument("--sizes", type=int, nargs="+", default=list(config.RECAL_SIZES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selection-targets", type=float, nargs="+",
                   default=[config.RECAL_SELECTION_TARGET, *config.RECAL_EXTRA_TARGETS])
    p.add_argument("--skip-recal", action="store_true")
    a = p.parse_args()

    out = config.EVAL_DIR / (a.name or "+".join(a.runs))
    out.mkdir(parents=True, exist_ok=True)
    df = load_table(a.runs)
    val, btest = part(df, "BRSET", "val"), part(df, "BRSET", "test")
    pool, mtest = part(df, "mBRSET", "pool"), part(df, "mBRSET", "test")
    source = Source.fit(val["score"].to_numpy(), val["referable"].to_numpy(dtype=int))
    (out / "source.json").write_text(json.dumps({**asdict(source), "runs": a.runs}, indent=2))
    print(f"Runs: {', '.join(a.runs)}")
    print(f"Graded images: BRSET val {len(val)}, BRSET test {len(btest)}, mBRSET pool {len(pool)}, mBRSET test {len(mtest)}")
    print(f"Threshold from BRSET validation: logit {source.t_logit:.3f}, calibrated probability {source.t_prob:.3f}, prevalence {source.prior:.3f}")

    tables, fixed = [], []
    for name, d in [("BRSET val", val), ("BRSET test", btest), ("mBRSET test", mtest)]:
        d = with_decisions(d, "fixed", source)
        fixed.append(d[["dataset", "image_id", "patient_id", "icdr", "referable", "stdr", "quality_ok", "score", "prob", "decision"]].assign(set=name))
        for level in ("image", "patient"):
            t = bootstrap(d, evaluate, n_boot=a.boot, seed=a.seed, level=level)
            tables.append(t.assign(set=name, level=level))
    transfer = pd.concat(tables, ignore_index=True)
    transfer.to_csv(out / "transfer.csv", index=False)
    pd.concat(fixed, ignore_index=True).to_csv(out / "predictions_fixed.csv", index=False)
    show = transfer[transfer["metric"].isin(["n", "n_pos", "se", "sp", "mr_stdr", "ece", "auc"])].copy()
    show["text"] = [f"{v:.0f}" if m in ("n", "n_pos") else f"{v:.3f} ({lo:.3f}-{hi:.3f})"
                    for m, v, lo, hi in zip(show["metric"], show["value"], show["ci_low"], show["ci_high"])]
    print("\nFixed threshold (95% bootstrap CI over patients)")
    print(show.pivot_table(index=["set", "level"], columns="metric", values="text", aggfunc="first", sort=False)
              [["n", "n_pos", "se", "sp", "mr_stdr", "ece", "auc"]].to_string())

    if a.skip_recal:
        return
    runs = pd.concat([recalibration_runs(pool, mtest, source, sizes=a.sizes, repeats=a.repeats, seed=a.seed, target=t)
                      for t in a.selection_targets], ignore_index=True)
    runs.to_csv(out / "recalibration_runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out / "recalibration_summary.csv", index=False)
    for t, s in summary.groupby("selection_target", sort=False):
        kind = "main analysis" if t == config.RECAL_SELECTION_TARGET else "additional analysis"
        print(f"\nRecalibration, {kind}: threshold aimed at sensitivity {t:.2f} on mBRSET pool samples, evaluated on "
              f"mBRSET test ({a.repeats} repeats per size, S = share with sensitivity >= {config.TARGET_SENSITIVITY:.2f})")
        print(s.drop(columns="selection_target").round(3).to_string(index=False))
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
