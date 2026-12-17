import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import config, labels
from .preprocess import processed_path

SUBSET_COLS = [f"subset_{int(f * 100)}" for f in config.RQ2_SUBSET_FRACTIONS]
QUALITY_TARGETS = ("bad_focus", "bad_illumination", "bad_field", "bad_artifacts")

def add_split(images: pd.DataFrame, file_name: str) -> pd.DataFrame:
    splits = pd.read_csv(config.SPLITS_DIR / file_name, dtype={"image_id": str}).drop(columns="patient_id")
    return images.merge(splits, on="image_id", how="left", validate="one_to_one")

def image_table() -> pd.DataFrame:
    brset = add_split(labels.load_brset(), "brset_splits.csv")
    mbrset = add_split(labels.load_mbrset(), "mbrset_splits.csv")
    mbrset[SUBSET_COLS] = False
    df = pd.concat([brset, mbrset], ignore_index=True)
    if df["split"].isna().any():
        raise ValueError("Some images have no split. Run scripts/make_splits.py.")
    for target, ok in zip(QUALITY_TARGETS, ("focus_ok", "illumination_ok", "field_ok", "artifacts_ok")):
        df[target] = 1.0 - df[ok].astype(float)
    df["bad_quality"] = 1.0 - df["quality_ok"].astype(float)
    df["path"] = [processed_path(d, i) for d, i in zip(df["dataset"], df["image_id"])]
    return df

def training_images(df: pd.DataFrame, subset: int = 100) -> pd.DataFrame:
    imgs = df[(df["dataset"] == "BRSET") & (df["split"] == "train") & df["graded"]]
    if subset != 100:
        imgs = imgs[imgs[f"subset_{subset}"]]
    return imgs

def validation_images(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["dataset"] == "BRSET") & (df["split"] == "val") & df["graded"]]

def quality_images(df: pd.DataFrame, split: str) -> pd.DataFrame:
    imgs = df[(df["dataset"] == "BRSET") & (df["split"] == split)]
    return imgs[imgs[list(QUALITY_TARGETS)].notna().all(axis=1)]

def prediction_images(df: pd.DataFrame) -> pd.DataFrame:
    brset_eval = (df["dataset"] == "BRSET") & df["split"].isin(["val", "test"])
    return df[brset_eval | (df["dataset"] == "mBRSET")]

def build_transform(train: bool, color: bool, mean, std):
    steps = []
    if train:
        steps += [T.RandomHorizontalFlip(), T.RandomRotation(10)]
        if color:
            steps.append(T.ColorJitter(brightness=0.1, contrast=0.1))
    steps += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(steps)

class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, targets, color: bool, mean, std):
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
        return x, y
