import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import photo, server
from app.decision import Decision, Reason, Result
from app.inference import Scores
from drrel.dataset import QUALITY_TARGETS

class FakeScreener:
    camera_names = {"tabletop": "Tabletop camera", "portable": "Portable camera"}

    def screen(self, file, camera, attempt):
        if attempt == 1:
            result = Result(Decision.RETAKE, Reason.BAD_QUALITY)
        else:
            result = Result(Decision.REFER, Reason.SIGNS_FOUND)
        return result, Scores(dr=0.0, quality=0.0, main_problem="bad_focus")

    def explain(self, file):
        return {"outline": b"map"}

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "Screener", FakeScreener)
    with TestClient(server.app) as c:
        yield c

def to_bytes(pixels, file_format="JPEG"):
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype("uint8")).save(buffer, format=file_format)
    return buffer.getvalue()

def fundus_pixels(size=600):
    yy, xx = np.ogrid[:size, :size]
    pixels = np.zeros((size, size, 3))
    pixels[(yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (0.48 * size) ** 2] = (180, 90, 40)
    return pixels

def send(client, data, camera="portable", **fields):
    return client.post("/api/screen", files={"photo": ("photo.jpg", data)}, data={"camera": camera, **fields})

def test_cameras_are_listed(client):
    assert client.get("/api/cameras").json() == FakeScreener.camera_names

def test_bad_photo_returns_problem(client):
    r = send(client, to_bytes(fundus_pixels()))
    assert r.status_code == 200
    assert r.json() == {"decision": "retake", "reason": "bad_quality", "problem": "bad_focus", "maps": None}

def test_attempt_is_used_and_problem_is_hidden(client):
    r = send(client, to_bytes(fundus_pixels(), "PNG"), attempt=2)
    assert r.json() == {"decision": "refer", "reason": "signs_found", "problem": None, "maps": {"outline": base64.b64encode(b"map").decode()}}

def test_unknown_camera_is_refused(client):
    r = send(client, to_bytes(fundus_pixels()), camera="phone")
    assert (r.status_code, r.json()["detail"]) == (400, "unknown_camera")

@pytest.mark.parametrize("data, code", [
    (b"this is not a photo", "not_an_image"),
    (b"", "not_an_image"),
    (to_bytes(fundus_pixels())[:2000], "not_an_image"),
    (to_bytes(fundus_pixels(100)), "too_small"),
    (to_bytes(np.full((600, 600, 3), 255)), "not_fundus"),
    (to_bytes(np.full((600, 600, 3), (180, 90, 40))), "not_fundus"),
    (to_bytes(np.zeros((600, 600, 3))), "not_fundus"),
    (to_bytes(fundus_pixels()[:, :, ::-1]), "not_fundus"),
])
def test_wrong_files_are_refused(client, data, code):
    r = send(client, data)
    assert (r.status_code, r.json()["detail"]) == (400, code)

def test_too_large_file_is_refused(client, monkeypatch):
    monkeypatch.setattr(photo, "MAX_FILE_SIZE", 1000)
    assert send(client, to_bytes(fundus_pixels())).json()["detail"] == "too_large"

def test_too_many_pixels_are_refused(client, monkeypatch):
    monkeypatch.setattr(photo, "MAX_PIXELS", 1000)
    assert send(client, to_bytes(fundus_pixels())).json()["detail"] == "too_large"

@pytest.mark.parametrize("attempt", [0, "two"])
def test_wrong_attempt_is_refused(client, attempt):
    assert send(client, to_bytes(fundus_pixels()), attempt=attempt).status_code == 422

@pytest.mark.parametrize("path", ["/", "/app.js", "/style.css", "/icon.svg", "/manifest.webmanifest"])
def test_page_files_are_served(client, path):
    assert client.get(path).status_code == 200

def test_page_knows_every_answer():
    script = (server.STATIC_DIR / "app.js").read_text(encoding="utf8")
    errors = ["not_an_image", "not_fundus", "too_large", "too_small", "unknown_camera"]
    for key in [*Reason, *QUALITY_TARGETS, *errors]:
        assert f"{key}: " in script
