import numpy as np
import pandas as pd

from . import config

def _clean(text: pd.Series) -> pd.Series:
    return text.astype(str).str.strip().str.lower()

def _add_dr_labels(df: pd.DataFrame) -> pd.DataFrame:
    graded = df["icdr"].notna()
    edema = df["edema"] == 1
    df["graded"] = graded
    df["any_dr"] = (df["icdr"] >= 1).astype(float).where(graded)
    df["referable"] = ((df["icdr"] >= 2) | edema).astype(float).where(graded)
    df["stdr"] = ((df["icdr"] >= 3) | edema).astype(float).where(graded)
    return df

def _ok(series: pd.Series) -> pd.Series:
    return series.map({1: True, 2: False})

def load_brset() -> pd.DataFrame:
    c = config.BRSET_COLS
    raw = pd.read_csv(config.BRSET_LABELS, low_memory=False)
    df = pd.DataFrame({
        "dataset": "BRSET",
        "image_id": raw[c["image_id"]].astype(str),
        "patient_id": "B" + raw[c["patient_id"]].astype(str),
        "camera": raw[c["camera"]].astype(str),
        "icdr": raw[c["icdr"]].astype(float),
        "edema": raw[c["edema"]].astype(float),
        "quality_ok": _clean(raw[c["quality"]]) == "adequate",
        "diabetes": _clean(raw[c["diabetes"]]).map({"yes": True, "no": False}),
        "focus_ok": _ok(raw[c["focus"]]),
        "illumination_ok": _ok(raw[c["illumination"]]),
        "field_ok": _ok(raw[c["image_field"]]),
        "artifacts_ok": _ok(raw[c["artifacts"]])
    })
    return _add_dr_labels(df)

def load_mbrset() -> pd.DataFrame:
    c = config.MBRSET_COLS
    raw = pd.read_csv(config.MBRSET_LABELS, low_memory=False)
    df = pd.DataFrame({
        "dataset": "mBRSET",
        "image_id": raw[c["image_id"]].astype(str),
        "patient_id": "M" + raw[c["patient_id"]].astype(str),
        "camera": "Phelcom Eyer",
        "icdr": raw[c["icdr"]].astype(float),
        "edema": _clean(raw[c["edema"]]).map({"yes": 1.0, "no": 0.0}),
        "quality_ok": _clean(raw[c["quality"]]) == "yes",
        "diabetes": np.nan
    })
    return _add_dr_labels(df)

def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("patient_id")["referable"].max().reset_index()
