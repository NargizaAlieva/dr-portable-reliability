import numpy as np
import pandas as pd

def _strata(patients: pd.DataFrame) -> pd.Series:
    return patients["referable"].fillna(-1).astype(int)

def _shuffled_by_stratum(patients: pd.DataFrame, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for s, grp in patients.groupby(_strata(patients)):
        ids = grp["patient_id"].to_numpy().copy()
        rng.shuffle(ids)
        out[s] = ids
    return out

def split_patients(patients: pd.DataFrame, fractions: dict, seed: int) -> dict:
    names = list(fractions)
    total = sum(fractions.values())
    parts = {n: [] for n in names}
    for ids in _shuffled_by_stratum(patients, seed).values():
        start = 0
        for i, n in enumerate(names):
            if i == len(names) - 1:
                end = len(ids)
            else:
                end = start + int(round(len(ids) * fractions[n] / total))
            parts[n].extend(ids[start:end])
            start = end
    return {n: set(v) for n, v in parts.items()}

def nested_subsets(patients: pd.DataFrame, fractions, seed: int) -> dict:
    subsets = {f: set() for f in fractions}
    for ids in _shuffled_by_stratum(patients, seed).values():
        for f in fractions:
            subsets[f].update(ids[: int(round(len(ids) * f))])
    return subsets

def assign(df: pd.DataFrame, parts: dict, column: str = "split") -> pd.DataFrame:
    lookup = {pid: name for name, ids in parts.items() for pid in ids}
    out = df.copy()
    out[column] = out["patient_id"].map(lookup)
    if out[column].isna().any():
        raise ValueError("Some patients were not assigned to any split.")
    return out
