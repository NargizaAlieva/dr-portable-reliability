import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from app.inference import CAMERAS_FILE, Screener, prepare_image
from drrel.preprocess import raw_path
from evaluate_rejection import read_predictions

MAX_DIFFERENCE = 0.1
CAMERA_OF_DATASET = {"BRSET": "tabletop", "mBRSET": "portable"}

def saved_scores(settings):
    dr = pd.concat([read_predictions(run) for run in settings["runs"]], axis=1, join="inner").mean(axis=1)
    return pd.DataFrame({"dr": dr, "quality": read_predictions(settings["quality_run"])}).dropna()

def compare(screener, saved, dataset):
    thresholds = screener.thresholds[CAMERA_OF_DATASET[dataset]]
    rows = []
    for (_, image_id), old in saved.iterrows():
        new = screener.score(prepare_image(raw_path(dataset, image_id)))
        rows.append({
            "dr_difference": abs(new.dr - old["dr"]),
            "quality_difference": abs(new.quality - old["quality"]),
            "dr_side_changed": (new.dr >= thresholds.dr) != (old["dr"] >= thresholds.dr),
            "quality_side_changed": (new.quality >= thresholds.quality) != (old["quality"] >= thresholds.quality),
        })
    return pd.DataFrame(rows)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cameras", type=Path, default=CAMERAS_FILE)
    a = p.parse_args()

    saved = saved_scores(json.loads(a.cameras.read_text()))
    screener = Screener(a.cameras)
    ok = True
    for dataset in CAMERA_OF_DATASET:
        sample = saved.loc[[dataset]].sample(a.images, random_state=a.seed)
        result = compare(screener, sample, dataset)
        largest = result[["dr_difference", "quality_difference"]].max()
        ok = ok and largest.max() <= MAX_DIFFERENCE
        print(f"{dataset}: {len(result)} images, largest difference: DR {largest['dr_difference']:.4f}, "
              f"quality {largest['quality_difference']:.4f}; crossed a threshold: DR {result['dr_side_changed'].sum()}, "
              f"quality {result['quality_side_changed'].sum()}")
    print("Prototype matches saved results" if ok else f"Difference larger than {MAX_DIFFERENCE}")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
