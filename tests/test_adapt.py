import numpy as np
import pandas as pd

from drrel.adapt import enough_positives, patient_folds

def make_sample(n_pos, n_neg, images=4):
    rows = []
    for i in range(n_pos + n_neg):
        for j in range(images):
            rows.append({"patient_id": f"p{i}", "image_id": f"p{i}_{j}", "referable": int(i < n_pos and j == 0)})
    return pd.DataFrame(rows)

def test_patient_stays_in_one_fold():
    sample = make_sample(5, 20)
    fold = patient_folds(sample, 4, seed=0)
    per_patient = pd.Series(fold).groupby(sample["patient_id"].to_numpy()).nunique()
    assert (per_patient == 1).all()

def test_positive_patients_are_spread_over_folds():
    sample = make_sample(8, 20)
    fold = patient_folds(sample, 4, seed=1)
    positive = sample.assign(fold=fold).groupby("patient_id").agg(ref=("referable", "max"), fold=("fold", "first"))
    assert positive[positive["ref"] == 1]["fold"].value_counts().tolist() == [2, 2, 2, 2]

def test_folds_do_not_depend_on_row_order():
    sample = make_sample(4, 10)
    shuffled = sample.sample(frac=1, random_state=3)
    a = pd.Series(patient_folds(sample, 4, seed=2), index=sample["image_id"])
    b = pd.Series(patient_folds(shuffled, 4, seed=2), index=shuffled["image_id"])
    assert a.sort_index().equals(b.sort_index())

def test_needs_two_patients_with_referable_dr():
    assert not enough_positives(make_sample(1, 10))
    assert enough_positives(make_sample(2, 10))
