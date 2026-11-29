import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drrel import config, labels
from drrel.preprocess import load_and_preprocess, processed_path, raw_path

def process_one(job):
    dataset, image_id, overwrite = job
    src = raw_path(dataset, image_id)
    dst = processed_path(dataset, image_id)
    if dst.exists() and not overwrite:
        return "skipped"
    if not src.exists():
        return "missing"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        load_and_preprocess(src).save(dst, quality=config.JPEG_QUALITY)
        return "done"
    except Exception:
        return "failed"

def load_labels(name):
    df = labels.load_brset() if name == "BRSET" else labels.load_mbrset()
    return df

def preview(name, k):
    df = load_labels(name)
    rng = np.random.default_rng(0)
    picks = []
    for _, grp in df.groupby("camera"):
        n = max(1, k // df["camera"].nunique())
        picks += grp["image_id"].iloc[rng.permutation(len(grp))[:n]].tolist()
    tiles = [load_and_preprocess(raw_path(name, i)) for i in picks if raw_path(name, i).exists()]
    if not tiles:
        print(f"{name}: no images on disk for preview")
        return
    s = config.IMAGE_SIZE
    cols = min(6, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * s, rows * s), (255, 255, 255))
    for n, tile in enumerate(tiles):
        sheet.paste(tile, ((n % cols) * s, (n // cols) * s))
    out = config.OUTPUT_DIR / "preview" / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print(f"{name}: preview of {len(tiles)} images saved to {out} (local only, do not share)")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["BRSET", "mBRSET", "all"], default="all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--preview", type=int, default=0)
    p.add_argument("--zip", action="store_true")
    a = p.parse_args()
    names = ["BRSET", "mBRSET"] if a.dataset == "all" else [a.dataset]

    if a.preview:
        for name in names:
            preview(name, a.preview)
        return

    for name in names:
        jobs = [(name, i, a.overwrite) for i in load_labels(name)["image_id"]]
        counts = {"done": 0, "skipped": 0, "missing": 0, "failed": 0}
        with ProcessPoolExecutor(a.workers) as ex:
            for n, status in enumerate(ex.map(process_one, jobs, chunksize=64), 1):
                counts[status] += 1
                if n % 2000 == 0:
                    print(f"  {name}: {n} / {len(jobs)}")
        print(f"{name}: {counts}")

    if a.zip:
        archive = shutil.make_archive(str(config.PROCESSED_DIR), "zip", config.PROCESSED_DIR)
        print(f"Archive: {archive}")

if __name__ == "__main__":
    main()
