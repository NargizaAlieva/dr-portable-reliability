import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from app.decision import Result, Thresholds, decide
from app.gradcam import BLUR_RADIUS, blur_map, draw_maps, ensemble_cam
from drrel import config
from drrel.dataset import QUALITY_TARGETS, build_transform
from drrel.models import build_model
from drrel.preprocess import load_and_preprocess

QUALITY_MODEL = "resnet50"
GRAD_CAM_MODEL = "resnet50"
CAMERAS_FILE = ROOT / "app" / os.environ.get("DRREL_CAMERAS", "cameras.json")

@dataclass(frozen=True)
class Scores:
    dr: float
    quality: float
    main_problem: str

def load_model(name, run, num_outputs):
    path = config.RUNS_DIR / run / "model.pt"
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found: {path}")
    model = build_model(name, pretrained=False, num_outputs=num_outputs)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()

def model_transform(name):
    spec = config.MODELS[name]
    return build_transform(train=False, color=False, mean=spec["mean"], std=spec["std"])

def prepare_image(file):
    buffer = io.BytesIO()
    load_and_preprocess(file).save(buffer, format="JPEG", quality=config.JPEG_QUALITY)
    return Image.open(buffer).convert("RGB")

class Screener:
    def __init__(self, cameras_file=CAMERAS_FILE):
        settings = json.loads(Path(cameras_file).read_text())
        self.dr_model_name = settings["model"]
        self.camera_names = {key: c["name"] for key, c in settings["cameras"].items()}
        self.thresholds = {key: Thresholds(c["dr"], c["quality"]) for key, c in settings["cameras"].items()}
        self.dr_models = [load_model(settings["model"], run, 1) for run in settings["runs"]]
        self.quality_model = load_model(QUALITY_MODEL, settings["quality_run"], len(QUALITY_TARGETS))
        self.dr_transform = model_transform(settings["model"])
        self.quality_transform = model_transform(QUALITY_MODEL)

    @torch.inference_mode()
    def score(self, image) -> Scores:
        x = self.dr_transform(image).unsqueeze(0)
        dr_logits = [model(x).item() for model in self.dr_models]
        quality_logits = self.quality_model(self.quality_transform(image).unsqueeze(0))[0]
        worst = int(quality_logits.argmax())
        return Scores(
            dr=sum(dr_logits) / len(dr_logits),
            quality=quality_logits[worst].item(),
            main_problem=QUALITY_TARGETS[worst],
        )

    def screen(self, file, camera, attempt=1) -> tuple[Result, Scores]:
        scores = self.score(prepare_image(file))
        return decide(scores.dr, scores.quality, self.thresholds[camera], attempt), scores

    def explain(self, file):
        image = prepare_image(file)
        x = self.dr_transform(image).unsqueeze(0)
        if self.dr_model_name == GRAD_CAM_MODEL:
            cam = ensemble_cam(self.dr_models, x)
        else:
            blurred = self.dr_transform(image.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))).unsqueeze(0)
            cam = blur_map(self.dr_models, x, blurred)
        if cam is None:
            return None
        file.seek(0)
        return draw_maps(file, cam)
