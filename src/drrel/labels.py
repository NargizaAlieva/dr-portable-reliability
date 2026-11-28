import numpy as np
import pandas as pd

from . import config

def _derive_dr(df: pd.DataFrame) -> pd.DataFrame:
    graded = df["icdr"].notna()
    edema = df["edema"].fillna(0)
    df["graded"] = graded
    df["any_dr"] = np.where(graded, (df["icdr"] >= 1).astype(float), np.nan)
    df["referable"] = np.where(graded, ((df["icdr"] >= 2) | (edema == 1)).astype(float), np.nan)
    df["stdr"] = np.where(graded, ((df["icdr"] >= 3) | (edema == 1)).astype(float), np.nan)
    return df

def _ok(series: pd.Series) -> pd.Series:
    return series.map({1: True, 2: False})

def load_brset(path=None) -> pd.DataFrame:
    c = config.BRSET_COLS
    raw = pd.read_csv(path or config.BRSET_LABELS, low_memory=False)
    df = pd.DataFrame({
        "dataset": "BRSET",
        "image_id": raw[c["image_id"]].astype(str),
        "patient_id": "B" + raw[c["patient_id"]].astype(str),
        "camera": raw[c["camera"]].astype(str),
        "icdr": raw[c["icdr"]].astype(float),
        "edema": raw[c["edema"]].astype(float),
        "quality_ok": raw[c["quality"]].str.strip().str.lower().eq("adequate"),
        "diabetes": raw[c["diabetes"]].str.strip().str.lower().map({"yes": True, "no": False}),
        "focus_ok": _ok(raw[c["focus"]]),
        "illumination_ok": _ok(raw[c["illumination"]]),
        "field_ok": _ok(raw[c["image_field"]]),
        "artifacts_ok": _ok(raw[c["artifacts"]]),
    })
    return _derive_dr(df)

def load_mbrset(path=None) -> pd.DataFrame:
    c = config.MBRSET_COLS
    raw = pd.read_csv(path or config.MBRSET_LABELS, low_memory=False)
    yes_no = {"yes": 1.0, "no": 0.0}
    df = pd.DataFrame({
        "dataset": "mBRSET",
        "image_id": raw[c["image_id"]].astype(str),
        "patient_id": "M" + raw[c["patient_id"]].astype(str),
        "camera": "Phelcom Eyer",
        "icdr": raw[c["icdr"]].astype(float),
        "edema": raw[c["edema"]].astype(str).str.strip().str.lower().map(yes_no),
        "quality_ok": raw[c["quality"]].astype(str).str.strip().str.lower().eq("yes"),
        "diabetes": np.nan,
    })
    return _derive_dr(df)

def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("patient_id")
    return pd.DataFrame({
        "n_images": g.size(),
        "n_graded": g["graded"].sum(),
        "referable": g["referable"].max(),
    }).reset_index()
