import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from app.decision import Result, Thresholds, decide
from drrel import config
from drrel.dataset import QUALITY_TARGETS, build_transform
from drrel.models import build_model
from drrel.preprocess import load_and_preprocess

MODEL_NAME = "resnet50"
CAMERAS_FILE = ROOT / "app" / "cameras.json"

@dataclass(frozen=True)
class Scores:
    dr: float
    quality: float
    main_problem: str

def load_model(run, num_outputs):
    path = config.RUNS_DIR / run / "model.pt"
    if not path.exists():
        raise FileNotFoundError(f"Model weights not found: {path}")
    model = build_model(MODEL_NAME, pretrained=False, num_outputs=num_outputs)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()

def prepare_image(file):
    buffer = io.BytesIO()
    load_and_preprocess(file).save(buffer, format="JPEG", quality=config.JPEG_QUALITY)
    return Image.open(buffer).convert("RGB")

class Screener:
    def __init__(self, cameras_file=CAMERAS_FILE):
        settings = json.loads(Path(cameras_file).read_text())
        self.camera_names = {key: c["name"] for key, c in settings["cameras"].items()}
        self.thresholds = {key: Thresholds(c["dr"], c["quality"]) for key, c in settings["cameras"].items()}
        self.dr_models = [load_model(run, 1) for run in settings["runs"]]
        self.quality_model = load_model(settings["quality_run"], len(QUALITY_TARGETS))
        spec = config.MODELS[MODEL_NAME]
        self.transform = build_transform(train=False, color=False, mean=spec["mean"], std=spec["std"])

    @torch.inference_mode()
    def score(self, image) -> Scores:
        x = self.transform(image).unsqueeze(0)
        dr_logits = [model(x).item() for model in self.dr_models]
        quality_logits = self.quality_model(x)[0]
        worst = int(quality_logits.argmax())
        return Scores(
            dr=sum(dr_logits) / len(dr_logits),
            quality=quality_logits[worst].item(),
            main_problem=QUALITY_TARGETS[worst],
        )

    def screen(self, file, camera, attempt=1) -> tuple[Result, Scores]:
        scores = self.score(prepare_image(file))
        return decide(scores.dr, scores.quality, self.thresholds[camera], attempt), scores
