import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import config, labels
from .preprocess import processed_path

SUBSET_COLS = [f"subset_{int(f * 100)}" for f in config.RQ2_SUBSET_FRACTIONS]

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
    df["path"] = [processed_path(d, i, processed_root) for d, i in zip(df["dataset"], df["image_id"])]
    return df

def training_images(df: pd.DataFrame, subset: int = 100) -> pd.DataFrame:
    d = df[(df["dataset"] == "BRSET") & (df["split"] == "train") & df["graded"]]
    if subset != 100:
        d = d[d[f"subset_{subset}"]]
    return d

def validation_images(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["dataset"] == "BRSET") & (df["split"] == "val") & df["graded"]]

def prediction_images(df: pd.DataFrame) -> pd.DataFrame:
    brset_eval = (df["dataset"] == "BRSET") & df["split"].isin(["val", "test"])
    return df[brset_eval | (df["dataset"] == "mBRSET")]

def build_transform(train: bool):
    steps = []
    if train:
        steps += [
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps += [T.ToTensor(), T.Normalize(config.MEAN, config.STD)]
    return T.Compose(steps)

class FundusDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool = False):
        self.paths = [str(p) for p in df["path"]]
        self.targets = df["referable"].fillna(-1).astype("float32").tolist()
        self.transform = build_transform(train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            x = self.transform(img.convert("RGB"))
        return x, torch.tensor(self.targets[i]), i
