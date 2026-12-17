import numpy as np
import pandas as pd

def _shuffled_by_stratum(patients: pd.DataFrame, seed: int) -> list:
    rng = np.random.default_rng(seed)
    strata = patients["referable"].fillna(-1).astype(int)
    groups = []
    for _, group in patients.groupby(strata):
        ids = group["patient_id"].to_numpy().copy()
        rng.shuffle(ids)
        groups.append(ids)
    return groups

def split_patients(patients: pd.DataFrame, fractions: dict, seed: int) -> dict:
    names = list(fractions)
    total = sum(fractions.values())
    parts = {n: [] for n in names}
    for ids in _shuffled_by_stratum(patients, seed):
        start = 0
        for i, n in enumerate(names):
            if i == len(names) - 1:
                end = len(ids)
            else:
                end = start + int(round(len(ids) * fractions[n] / total))
            parts[n].extend(ids[start:end])
            start = end
    return {n: set(v) for n, v in parts.items()}

def assign(df: pd.DataFrame, parts: dict) -> pd.DataFrame:
    lookup = {pid: name for name, ids in parts.items() for pid in ids}
    split = df["patient_id"].map(lookup)
    if split.isna().any():
        raise ValueError("Some patients not assigned to any split.")
    return df.assign(split=split)

def nested_subsets(patients: pd.DataFrame, fractions, seed: int) -> dict:
    subsets = {f: set() for f in fractions}
    for ids in _shuffled_by_stratum(patients, seed):
        for f in fractions:
            subsets[f].update(ids[: int(round(len(ids) * f))])
    return subsets
