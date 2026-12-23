import numpy as np
import pandas as pd
import pytest

from export_thresholds import portable_thresholds, tabletop_thresholds

@pytest.fixture
def images():
    rng = np.random.default_rng(0)
    sick = np.arange(400) < 100
    bad = np.arange(400) % 8 == 0
    return pd.DataFrame({
        "graded": True,
        "referable": sick.astype(float),
        "bad_quality": bad.astype(int),
        "score": rng.normal(size=400) + 2 * sick,
        "q_score": rng.normal(size=400) + 2 * bad,
    })

def share_found(images, label, score, threshold):
    return (images.loc[images[label] == 1, score] >= threshold).mean()

def test_tabletop_thresholds_find_90_percent(images):
    t = tabletop_thresholds(images)
    assert share_found(images, "referable", "score", t["dr"]) == pytest.approx(0.90)
    assert share_found(images, "bad_quality", "q_score", t["quality"]) == pytest.approx(0.90)

def test_portable_thresholds_find_90_percent_and_flag_10_percent(images):
    t = portable_thresholds(images)
    assert share_found(images, "referable", "score", t["dr"]) == pytest.approx(0.90)
    assert (images["q_score"] >= t["quality"]).mean() == pytest.approx(0.10)

def test_ungraded_images_do_not_change_dr_threshold(images):
    ungraded = images.head(50).assign(graded=False, referable=np.nan, score=100.0)
    together = pd.concat([images, ungraded], ignore_index=True)
    assert portable_thresholds(together)["dr"] == portable_thresholds(images)["dr"]
