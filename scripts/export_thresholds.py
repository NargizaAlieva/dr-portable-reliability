import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drrel import config
from drrel.metrics import threshold_for_sensitivity
from drrel.rejection import reject_top
from evaluate_rejection import load_table

PORTABLE_RETAKE_RATE = 0.10

def dr_threshold(images):
    graded = images[images["graded"]]
    return threshold_for_sensitivity(graded["referable"], graded["score"])

def tabletop_thresholds(val):
    return {"dr": dr_threshold(val), "quality": threshold_for_sensitivity(val["bad_quality"], val["q_score"])}

def portable_thresholds(pool):
    flagged = reject_top(pool["q_score"], PORTABLE_RETAKE_RATE)
    return {"dr": dr_threshold(pool), "quality": float(pool.loc[flagged, "q_score"].min())}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--quality-run", required=True)
    p.add_argument("--out", type=Path, default=ROOT / "app" / "cameras.json")
    a = p.parse_args()

    df = load_table(a.runs, a.quality_run)
    val = df[(df["dataset"] == "BRSET") & (df["split"] == "val")]
    pool = df[(df["dataset"] == "mBRSET") & (df["split"] == "pool")]
    run_info = json.loads((config.RUNS_DIR / a.runs[0] / "run.json").read_text())
    settings = {
        "model": run_info["model"],
        "runs": a.runs,
        "quality_run": a.quality_run,
        "target_sensitivity": config.TARGET_SENSITIVITY,
        "portable_retake_rate": PORTABLE_RETAKE_RATE,
        "cameras": {
            "tabletop": {"name": "Tabletop camera", **tabletop_thresholds(val)},
            "portable": {"name": "Portable camera", **portable_thresholds(pool)},
        },
    }
    a.out.write_text(json.dumps(settings, indent=2))
    print(f"BRSET validation images: {len(val)}, mBRSET pool images: {len(pool)}")
    print(json.dumps(settings["cameras"], indent=2))
    print(f"Saved to {a.out}")

if __name__ == "__main__":
    main()
