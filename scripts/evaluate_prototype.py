import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from app.decision import Decision, Thresholds, decide
from app.inference import CAMERAS_FILE
from drrel import config
from drrel.metrics import bootstrap, ratio
from evaluate_rejection import load_table

SETTINGS = [("BRSET", "tabletop"), ("mBRSET", "tabletop"), ("mBRSET", "portable")]
URGENCY = [Decision.NO_REFERRAL, Decision.RETAKE, Decision.REFER]

def add_decisions(images, thresholds, attempt):
    answers = [decide(dr, q, thresholds, attempt).decision for dr, q in zip(images["score"], images["q_score"])]
    return images.assign(answer=[URGENCY.index(a) for a in answers])

def summary(df, level):
    if level == "patient":
        df = df.groupby("patient_id", sort=False)[["referable", "stdr", "answer"]].max()
    groups = {
        "all": df,
        "referable": df[df["referable"] == 1],
        "stdr": df[df["stdr"] == 1],
        "not_referable": df[df["referable"] == 0],
    }
    out = {"n": len(df), "n_pos": len(groups["referable"])}
    for group, rows in groups.items():
        for code, name in enumerate(URGENCY):
            out[f"{group}: {name}"] = ratio((rows["answer"] == code).sum(), len(rows))
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--boot", type=int, default=config.N_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cameras", type=Path, default=CAMERAS_FILE)
    p.add_argument("--name", default="prototype")
    a = p.parse_args()

    settings = json.loads(a.cameras.read_text())
    df = load_table(settings["runs"], settings["quality_run"])
    test = df[df["split"] == "test"]

    tables = []
    for dataset, camera in SETTINGS:
        c = settings["cameras"][camera]
        for attempt in (1, 2):
            images = add_decisions(test[test["dataset"] == dataset], Thresholds(c["dr"], c["quality"]), attempt)
            graded = images[images["graded"]]
            for level in ("image", "patient"):
                table = bootstrap(graded, summary, a.boot, a.seed, level)
                tables.append(table.assign(dataset=dataset, camera=camera, attempt=attempt, level=level))
            ungraded = images.loc[~images["graded"], "answer"]
            if len(ungraded):
                counts = {str(name): int((ungraded == code).sum()) for code, name in enumerate(URGENCY)}
                print(f"{dataset}, {camera}, attempt {attempt}: {len(ungraded)} ungraded images {counts}")

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = config.EVAL_DIR / f"{a.name}.csv"
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(out, index=False)
    for key, table in result.groupby(["dataset", "camera", "attempt", "level"], sort=False):
        print("\n" + ", ".join(map(str, key)))
        print(table[["metric", "value", "ci_low", "ci_high"]].round(3).to_string(index=False))
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
