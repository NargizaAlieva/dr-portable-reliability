import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drrel import config, labels, splits

def pct(x, n):
    return f"{x} ({100 * x / n:.1f}%)" if n else f"{x}"

def describe(df, name):
    g = df[df["graded"]]
    print(f"{name}: images={len(df)}, patients={df['patient_id'].nunique()}, graded={len(g)}, "
          f"any DR={pct(int(g['any_dr'].sum()), len(g))}, "
          f"referable={pct(int(g['referable'].sum()), len(g))}, "
          f"STDR={pct(int(g['stdr'].sum()), len(g))}, "
          f"inadequate quality={pct(int((~df['quality_ok']).sum()), len(df))}")

def main():
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    b = labels.load_brset()
    describe(b, "BRSET")
    sub = b[["focus_ok", "illumination_ok", "field_ok", "artifacts_ok"]]
    any_bad = (sub == False).any(axis=1)  # noqa: E712
    print(f"  check: any of 4 quality criteria failed = {int(any_bad.sum())}, "
          f"quality 'Inadequate' = {int((~b['quality_ok']).sum())}, "
          f"both = {int((any_bad & ~b['quality_ok']).sum())}")
    print(f"  patients with diabetes (any image) = {b.loc[b['diabetes'] == True, 'patient_id'].nunique()}")

    bp = labels.patient_table(b)
    parts = splits.split_patients(bp, config.BRSET_FRACTIONS, config.SPLIT_SEED)
    b = splits.assign(b, parts)
    train_patients = bp[bp["patient_id"].isin(parts["train"])]
    subsets = splits.nested_subsets(train_patients, config.RQ2_SUBSET_FRACTIONS, config.SPLIT_SEED + 1)
    for f, ids in subsets.items():
        b[f"subset_{int(f * 100)}"] = b["patient_id"].isin(ids)

    print("  BRSET splits (patients / images / referable images):")
    for name in config.BRSET_FRACTIONS:
        d = b[b["split"] == name]
        print(f"    {name:5s}: {d['patient_id'].nunique():5d} / {len(d):5d} / "
              f"{pct(int(d['referable'].sum()), len(d))}")
    for f in config.RQ2_SUBSET_FRACTIONS:
        d = b[b[f"subset_{int(f * 100)}"]]
        print(f"    train subset {int(f * 100):2d}%: {d['patient_id'].nunique()} patients, {len(d)} images")
    assert b.groupby("patient_id")["split"].nunique().max() == 1, "patient in two splits"
    small = [f"subset_{int(f * 100)}" for f in config.RQ2_SUBSET_FRACTIONS]
    for a, c in zip(small, small[1:]):
        assert not (b[a] & ~b[c]).any(), f"{a} is not inside {c}"
    assert not (b[small[-1]] & (b["split"] != "train")).any(), "subset outside train"


    m = labels.load_mbrset()
    describe(m, "mBRSET")
    mp = labels.patient_table(m)
    print(f"  patients with referable DR = {int((mp['referable'] == 1).sum())}, "
          f"patients without any graded image = {int(mp['referable'].isna().sum())}")
    mparts = splits.split_patients(
        mp, {"pool": config.MBRSET_POOL_FRACTION, "test": 1 - config.MBRSET_POOL_FRACTION},
        config.SPLIT_SEED + 2)
    m = splits.assign(m, mparts)
    print("  mBRSET splits (patients / images / graded / referable among graded / referable patients):")
    for name in ("pool", "test"):
        d = m[m["split"] == name]
        g = d[d["graded"]]
        dp = mp[mp["patient_id"].isin(mparts[name])]
        print(f"    {name:4s}: {d['patient_id'].nunique():4d} / {len(d):4d} / {len(g):4d} / "
              f"{pct(int(g['referable'].sum()), len(g))} / {int((dp['referable'] == 1).sum())}")
    assert m.groupby("patient_id")["split"].nunique().max() == 1, "patient in two splits"


    b_cols = ["image_id", "patient_id", "split"] + small
    b[b_cols].to_csv(config.SPLITS_DIR / "brset_splits.csv", index=False)
    m[["image_id", "patient_id", "split"]].to_csv(config.SPLITS_DIR / "mbrset_splits.csv", index=False)
    print(f"Saved splits to {config.SPLITS_DIR} (ignored by git).")
    digest = hashlib.sha256()
    for f in ("brset_splits.csv", "mbrset_splits.csv"):
        digest.update((config.SPLITS_DIR / f).read_bytes().replace(b"\r\n", b"\n"))
    print(f"Splits fingerprint: {digest.hexdigest()[:12]}")

if __name__ == "__main__":
    main()
