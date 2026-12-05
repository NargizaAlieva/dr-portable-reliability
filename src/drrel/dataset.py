import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import config, labels
from .preprocess import processed_path

SUBSET_COLS = [f"subset_{int(f * 100)}" for f in config.RQ2_SUBSET_FRACTIONS]
QUALITY_TARGETS = ("bad_focus", "bad_illumination", "bad_field", "bad_artifacts")

def image_table(processed_root=None) -> pd.DataFrame:
    b = labels.load_brset()
    m = labels.load_mbrset()
    bs = pd.read_csv(config.SPLITS_DIR / "brset_splits.csv", dtype={"image_id": str, "patient_id": str})
    ms = pd.read_csv(config.SPLITS_DIR / "mbrset_splits.csv", dtype={"image_id": str, "patient_id": str})
    b = b.merge(bs.drop(columns="patient_id"), on="image_id", how="left", validate="one_to_one")
    m = m.merge(ms.drop(columns="patient_id"), on="image_id", how="left", validate="one_to_one")
    for col in SUBSET_COLS:
        m[col] = False
    df = pd.concat([b, m], ignore_index=True)
    if df["split"].isna().any():
        raise ValueError("Some images have no split. Run scripts/make_splits.py first.")
    for target, ok in zip(QUALITY_TARGETS, ("focus_ok", "illumination_ok", "field_ok", "artifacts_ok")):
        df[target] = 1.0 - df[ok].astype(float)
    df["bad_quality"] = 1.0 - df["quality_ok"].astype(float)
    df["path"] = [processed_path(d, i, processed_root) for d, i in zip(df["dataset"], df["image_id"])]
    return df

def training_images(df: pd.DataFrame, subset: int = 100) -> pd.DataFrame:
    d = df[(df["dataset"] == "BRSET") & (df["split"] == "train") & df["graded"]]
    if subset != 100:
        d = d[d[f"subset_{subset}"]]
    return d

def validation_images(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["dataset"] == "BRSET") & (df["split"] == "val") & df["graded"]]

def quality_images(df: pd.DataFrame, split: str) -> pd.DataFrame:
    d = df[(df["dataset"] == "BRSET") & (df["split"] == split)]
    return d[d[list(QUALITY_TARGETS)].notna().all(axis=1)]

def prediction_images(df: pd.DataFrame) -> pd.DataFrame:
    brset_eval = (df["dataset"] == "BRSET") & df["split"].isin(["val", "test"])
    return df[brset_eval | (df["dataset"] == "mBRSET")]

def build_transform(train: bool, color: bool = True, mean=config.MEAN, std=config.STD):
    steps = []
    if train:
        steps += [T.RandomHorizontalFlip(), T.RandomRotation(10)]
        if color:
            steps.append(T.ColorJitter(brightness=0.1, contrast=0.1))
    steps += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(steps)

class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool = False, targets=("referable",), color: bool = True,
                 mean=config.MEAN, std=config.STD):
        self.paths = [str(p) for p in df["path"]]
        self.targets = torch.tensor(df[list(targets)].fillna(-1).to_numpy(dtype="float32"))
        self.single = len(targets) == 1
        self.transform = build_transform(train, color, mean, std)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            x = self.transform(img.convert("RGB"))
        y = self.targets[i, 0] if self.single else self.targets[i]
        return x, y, i
