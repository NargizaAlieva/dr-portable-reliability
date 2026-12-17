import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import evaluate as ev
import evaluate_rejection as er
from drrel import config
from drrel.metrics import bootstrap, evaluate
from drrel.recalibration import Source, sample_patients
from drrel.rejection import REJECTION_RATES, RANDOM_REPEATS, patient_outcome, reject_random, reject_top

SPECIFICITY_TARGETS = (0.90, 0.95)

def threshold_for_specificity(y, score, target):
    neg = np.sort(np.asarray(score, dtype=float)[np.asarray(y) == 0])
    if len(neg) == 0:
        return float("nan")
    k = max(1, math.ceil(target * len(neg) - 1e-9))
    return float(np.nextafter(neg[k - 1], np.inf))

def se_at_sp(y, score, target):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    t = threshold_for_specificity(y, score, target)
    return float((score[y == 1] >= t).mean())

def ci_table(df, fn, boot, seed, levels=("image", "patient")):
    rows = []
    for level in levels:
        t = bootstrap(df, fn, n_boot=boot, seed=seed, level=level)
        rows.append(t.assign(level=level))
    return pd.concat(rows, ignore_index=True)

def fmt(t, metrics, index):
    t = t[t["metric"].isin(metrics)].copy()
    t["text"] = [f"{v:.0f}" if m in ("n", "n_pos") else f"{v:.3f} ({lo:.3f}-{hi:.3f})" if np.isfinite(lo) else f"{v:.3f}"
                 for m, v, lo, hi in zip(t["metric"], t["value"], t["ci_low"], t["ci_high"])]
    out = t.pivot_table(index=index, columns="metric", values="text", aggfunc="first", sort=False)
    return out[[m for m in metrics if m in out.columns]].to_string()

def matched_specificity(sets, val, source, boot, seed):
    rows = []
    for target in SPECIFICITY_TARGETS:
        t = threshold_for_specificity(val["referable"], val["score"], target)
        for name, d in sets:
            d = d.assign(decision=d["score"].to_numpy() >= t, prob=source.prob(d["score"]))
            rows.append(ci_table(d, evaluate, boot, seed).assign(set=name, sp_target=target))
    transferred = pd.concat(rows, ignore_index=True)

    def own(df, level):
        x = ev_patients(df) if level == "patient" else df
        return {f"se_at_sp{int(t * 100)}": se_at_sp(x["referable"], x["score"], t) for t in SPECIFICITY_TARGETS}

    own_rows = [ci_table(d, own, boot, seed).assign(set=name) for name, d in sets]
    return transferred, pd.concat(own_rows, ignore_index=True)

def ev_patients(df):
    g = df.groupby("patient_id", sort=False)
    out = pd.DataFrame({"referable": g["referable"].max(), "stdr": g["stdr"].max(), "score": g["score"].max()})
    for col in ("decision", "prob", "icdr", "edema"):
        if col in df:
            out[col] = g[col].max()
    return out.reset_index()

def by_camera(btest, boot, seed):
    counts = btest["camera"].value_counts()
    cams = sorted(counts[counts >= 100].index)
    if len(cams) < 2:
        return None, cams
    a, b = cams[:2]

    def fn(df, level):
        out = {}
        for c in (a, b):
            m = evaluate(df[df["camera"] == c], level)
            for k in ("n", "n_pos", "se", "sp", "mr_stdr", "auc", "ece", "referral_rate"):
                out[f"{k}|{c}"] = m[k]
        for k in ("se", "sp", "mr_stdr", "auc"):
            out[f"{k}|difference"] = out[f"{k}|{a}"] - out[f"{k}|{b}"]
        return out

    t = ci_table(btest, fn, boot, seed)
    t[["metric", "camera"]] = t["metric"].str.split("|", expand=True)
    n_rows = t["metric"].isin(["n", "n_pos"])
    t.loc[n_rows, ["ci_low", "ci_high"]] = np.nan
    return t, cams

def diabetes_subset(btest):
    diab = btest.groupby("patient_id")["diabetes"].apply(lambda s: bool((s == True).any()))
    return btest[btest["patient_id"].map(diab)]

def by_grade(sets, boot, seed):
    rows = []
    for name, d in sets:
        for level in ("image", "patient"):
            x = ev_patients(d) if level == "patient" else d
            x = x.assign(group=np.where(x["edema"].fillna(0) == 1, "DME", "ICDR " + x["icdr"].astype(int).astype(str)))
            groups = sorted(x["group"].unique())

            def fn(df, _level, groups=groups):
                return {g: float(df.loc[df["group"] == g, "decision"].mean()) if (df["group"] == g).any() else float("nan")
                        for g in groups}

            t = bootstrap(x, fn, n_boot=boot, seed=seed, level="image")
            t = t.rename(columns={"metric": "group", "value": "referred_share"})
            t["n"] = t["group"].map(x["group"].value_counts())
            rows.append(t.assign(set=name, level=level))
    return pd.concat(rows, ignore_index=True)

def by_quality(sets, boot, seed):
    rows = []
    for name, d in sets:
        for ok in (True, False):
            sub = d[d["quality_ok"].astype(bool) == ok]
            if sub["referable"].nunique() < 2:
                continue
            t = ci_table(sub, evaluate, boot, seed, levels=("image",))
            rows.append(t.assign(set=name, quality="adequate" if ok else "inadequate"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

def patient_any_rule(codes, n_patients, referable, stdr, decision, rejected):
    rej = np.bincount(codes, weights=rejected.astype(float), minlength=n_patients) > 0
    pos = np.bincount(codes, weights=(decision & ~rejected).astype(float), minlength=n_patients) > 0
    referred = rej | pos
    missed = referable & ~referred
    neg = ~referable
    return {
        "rejected_patients": float(rej.mean()),
        "missed_share": float(missed.sum() / max(referable.sum(), 1)),
        "missed_stdr_share": float((stdr & ~referred).sum() / max(stdr.sum(), 1)),
        "referral_rate": float(referred.mean()),
        "sp": float((neg & ~referred).sum() / max(neg.sum(), 1)),
    }

def rejection_rules(test, methods, boot, seed):
    codes, uniq = pd.factorize(test["patient_id"])
    n = len(uniq)
    g = pd.DataFrame({"c": codes, "r": test["referable"].to_numpy(dtype=int), "s": test["stdr"].to_numpy(dtype=int)}).groupby("c")
    referable = g["r"].max().to_numpy() == 1
    stdr = g["s"].max().to_numpy() == 1
    decision = test["decision"].to_numpy(dtype=bool)
    rng = np.random.default_rng(seed)
    rows = []
    none = np.zeros(len(test), dtype=bool)
    base_all = patient_outcome(test, none)
    rows.append({"rule": "none", "method": "none", "rate": 0.0,
                 **patient_any_rule(codes, n, referable, stdr, decision, none), "missed_share_all_rule": base_all["missed_share"]})
    for rate in REJECTION_RATES:
        for m in methods:
            rej = reject_top(test[m], rate)
            row = {"rule": "any rejected -> refer", "method": m, "rate": rate,
                   **patient_any_rule(codes, n, referable, stdr, decision, rej),
                   "missed_share_all_rule": patient_outcome(test, rej)["missed_share"]}
            rejected_patient = np.bincount(codes, weights=rej.astype(float), minlength=n) > 0
            positive_patient = np.bincount(codes, weights=(decision & ~rej).astype(float), minlength=n) > 0
            missed = referable & ~rejected_patient & ~positive_patient
            draws = []
            for _ in range(boot):
                w = np.bincount(rng.integers(0, n, n), minlength=n)
                draws.append(w[missed].sum() / max(w[referable].sum(), 1))
            row["missed_share_ci_low"], row["missed_share_ci_high"] = np.percentile(draws, [2.5, 97.5])
            rows.append(row)
        draws = pd.DataFrame([patient_any_rule(codes, n, referable, stdr, decision, reject_random(len(test), rate, rng))
                              for _ in range(RANDOM_REPEATS)])
        rows.append({"rule": "any rejected -> refer", "method": "random", "rate": rate, **draws.mean().to_dict()})
    return pd.DataFrame(rows)

def recalibration_in_patients(name, pool, sizes, repeats, seed):
    path = config.EVAL_DIR / name / "recalibration_runs.csv"
    if not path.exists():
        return None, None
    rng = np.random.default_rng(seed)
    pos_patients = pool.groupby("patient_id")["referable"].max()
    rows = []
    for size in sizes:
        for r in range(repeats):
            s = sample_patients(pool, size, rng)
            ids = s["patient_id"].unique()
            rows.append({"size": size, "patients": len(ids), "referable_patients": int(pos_patients.loc[ids].sum())})
    samples = pd.DataFrame(rows).groupby("size").agg(images_target=("size", "first"), patients_mean=("patients", "mean"),
                                                     referable_patients_mean=("referable_patients", "mean")).reset_index()
    runs = pd.read_csv(path)
    target = config.TARGET_SENSITIVITY
    runs["success"] = (runs["se"] >= target) & ~runs["fallback"].astype(bool)
    burden = runs.groupby(["selection_target", "size", "method"], sort=False).agg(
        S=("success", "mean"), referred_per_1000=("referral_rate", lambda x: 1000 * x.median()),
        sp_median=("sp", "median")).reset_index()
    return samples, burden

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--quality-run", default=None)
    p.add_argument("--boot", type=int, default=config.N_BOOTSTRAP)
    p.add_argument("--repeats", type=int, default=config.RECAL_REPEATS)
    p.add_argument("--sizes", type=int, nargs="+", default=list(config.RECAL_SIZES))
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    name = a.name or "+".join(a.runs)
    out = config.EVAL_DIR / "extra" / name
    out.mkdir(parents=True, exist_ok=True)
    df = ev.load_table(a.runs)
    val, btest = ev.part(df, "BRSET", "val"), ev.part(df, "BRSET", "test")
    pool, mtest = ev.part(df, "mBRSET", "pool"), ev.part(df, "mBRSET", "test")
    source = Source.fit(val["score"].to_numpy(), val["referable"].to_numpy(dtype=int))
    fixed = lambda d: d.assign(decision=d["score"].to_numpy() >= source.t_logit, prob=source.prob(d["score"]))
    btest, mtest = fixed(btest), fixed(mtest)
    sets = [("BRSET test", btest), ("mBRSET test", mtest)]
    print(f"Runs: {', '.join(a.runs)}")

    transferred, own = matched_specificity(sets, val, source, a.boot, a.seed)
    transferred.to_csv(out / "matched_specificity.csv", index=False)
    own.to_csv(out / "se_at_specificity.csv", index=False)
    print("\n1. Threshold chosen on BRSET validation for a given specificity, then transferred")
    print(fmt(transferred, ["n", "n_pos", "se", "sp", "mr_stdr", "referral_rate"], ["sp_target", "set", "level"]))
    print("\n   Sensitivity at a given specificity on the same set (no transfer, compares models at one operating point)")
    print(fmt(own, ["se_at_sp90", "se_at_sp95"], ["set", "level"]))

    cam, cams = by_camera(btest, a.boot, a.seed)
    if cam is not None:
        cam.to_csv(out / "camera.csv", index=False)
        print(f"\n2. BRSET test by camera, threshold from BRSET validation (difference = {cams[0]} minus {cams[1]})")
        print(fmt(cam, ["n", "n_pos", "se", "sp", "mr_stdr", "auc", "ece", "referral_rate"], ["level", "camera"]))
    else:
        print(f"\n2. BRSET test by camera skipped, cameras with at least 100 images: {cams}")

    diab = diabetes_subset(btest)
    rows = [ci_table(diab, evaluate, a.boot, a.seed).assign(set="BRSET test, patients with diabetes"),
            ci_table(mtest, evaluate, a.boot, a.seed).assign(set="mBRSET test")]
    diab_t = pd.concat(rows, ignore_index=True)
    diab_t.to_csv(out / "diabetes.csv", index=False)
    print(f"\n3. Patients with diabetes only ({diab['patient_id'].nunique()} BRSET test patients), threshold from BRSET validation")
    print(fmt(diab_t, ["n", "n_pos", "se", "sp", "mr_stdr", "auc", "ece"], ["set", "level"]))

    grades = by_grade(sets, a.boot, a.seed)
    grades.to_csv(out / "by_grade.csv", index=False)
    print("\n4. Share referred by ICDR grade (DME = any grade with macular edema), threshold from BRSET validation")
    g = grades.copy()
    g["text"] = [f"{v:.3f} ({lo:.3f}-{hi:.3f}) n={n:.0f}" for v, lo, hi, n in zip(g["referred_share"], g["ci_low"], g["ci_high"], g["n"])]
    print(g.pivot_table(index=["set", "level"], columns="group", values="text", aggfunc="first", sort=False).to_string())

    qual = by_quality(sets, a.boot, a.seed)
    if len(qual):
        qual.to_csv(out / "by_quality.csv", index=False)
        print("\n5. Graded images by quality label, threshold from BRSET validation (image level)")
        print(fmt(qual, ["n", "n_pos", "se", "sp", "mr_stdr"], ["set", "quality"]))

    if a.quality_run and len(a.runs) > 1:
        rt = er.load_table(a.runs, a.quality_run)
        test = rt[(rt["dataset"] == "mBRSET") & (rt["split"] == "test") & rt["graded"]].copy()
        test["decision"] = test["score"].to_numpy() >= source.t_logit
        test["margin"] = -np.abs(test["score"].to_numpy() - source.t_logit)
        rules = rejection_rules(test, ["q_score", "margin", "disagreement"], a.boot, a.seed)
        rules.to_csv(out / "rejection_patient_rule.csv", index=False)
        print("\n6. Patient level, post hoc rule: a patient with any rejected image is referred (retake or specialist)")
        print("   missed_share_all_rule = the planned rule, where a patient is rejected only if all images are rejected")
        print(rules.round(3).to_string(index=False))

    samples, burden = recalibration_in_patients(name, pool, a.sizes, a.repeats, a.seed)
    if samples is not None:
        samples.to_csv(out / "recalibration_samples.csv", index=False)
        burden.to_csv(out / "referral_burden.csv", index=False)
        print("\n7. Recalibration samples in patients (same draws as evaluate.py)")
        print(samples.round(1).to_string(index=False))
        print("\n   Referral burden on mBRSET test: images referred per 1000 (median over repeats)")
        print(burden.round(3).to_string(index=False))
    else:
        print(f"\n7. Skipped, run evaluate.py with --name {name} first")
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
