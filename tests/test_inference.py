import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from app.decision import Decision
from app.inference import Screener, prepare_image
from drrel import config
from drrel.dataset import QUALITY_TARGETS
from drrel.models import build_model
from drrel.preprocess import load_and_preprocess

RUNS = ["dr_a", "dr_b"]
CAMERAS = {
    "always_refer": {"name": "A", "dr": -1000.0, "quality": 1000.0},
    "always_retake": {"name": "B", "dr": 1000.0, "quality": -1000.0},
    "never_refer": {"name": "C", "dr": 1000.0, "quality": 1000.0},
}

@pytest.fixture(params=["resnet50", "dinov3"])
def cameras_file(request, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    for run, name, outputs in [*((r, request.param, 1) for r in RUNS), ("quality", "resnet50", len(QUALITY_TARGETS))]:
        (tmp_path / run).mkdir()
        torch.save(build_model(name, pretrained=False, num_outputs=outputs).state_dict(), tmp_path / run / "model.pt")
    path = tmp_path / "cameras.json"
    path.write_text(json.dumps({"model": request.param, "runs": RUNS, "quality_run": "quality", "cameras": CAMERAS}))
    return path

@pytest.fixture
def photo():
    yy, xx = np.ogrid[:600, :800]
    arr = np.zeros((600, 800, 3), dtype="uint8")
    arr[(yy - 300) ** 2 + (xx - 400) ** 2 < 280 ** 2] = (180, 90, 40)
    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer

def test_dr_score_is_mean_of_models(cameras_file, photo):
    screener = Screener(cameras_file)
    image = prepare_image(photo)
    together = screener.score(image).dr
    models = screener.dr_models
    separate = []
    for model in models:
        screener.dr_models = [model]
        separate.append(screener.score(image).dr)
    assert together == pytest.approx(np.mean(separate))

def test_quality_score_is_worst_problem(cameras_file, photo):
    screener = Screener(cameras_file)
    with torch.no_grad():
        screener.quality_model.fc.weight.zero_()
        screener.quality_model.fc.bias.copy_(torch.tensor([0.0, 3.0, 1.0, 2.0]))
    scores = screener.score(prepare_image(photo))
    assert scores.quality == pytest.approx(3.0)
    assert scores.main_problem == "bad_illumination"

@pytest.mark.parametrize("camera, decision", [
    ("always_refer", Decision.REFER),
    ("always_retake", Decision.RETAKE),
    ("never_refer", Decision.NO_REFERRAL),
])
def test_screen_uses_thresholds_of_camera(cameras_file, photo, camera, decision):
    result, _ = Screener(cameras_file).screen(photo, camera)
    assert result.decision == decision

def test_missing_weights_stop_the_program(cameras_file):
    (config.RUNS_DIR / "dr_b" / "model.pt").unlink()
    with pytest.raises(FileNotFoundError, match="dr_b"):
        Screener(cameras_file)

def test_prepared_image_equals_processed_file(photo, tmp_path):
    path = tmp_path / "processed.jpg"
    load_and_preprocess(photo).save(path, quality=config.JPEG_QUALITY)
    photo.seek(0)
    with Image.open(path) as saved:
        assert np.array_equal(np.asarray(saved.convert("RGB")), np.asarray(prepare_image(photo)))
