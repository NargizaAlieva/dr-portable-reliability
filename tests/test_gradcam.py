import io

import numpy as np
import pytest
import torch
from PIL import Image

from app.gradcam import blur_map, draw_maps, ensemble_cam, grad_cam, patch_map
from drrel import config
from drrel.models import build_model

SIZE = config.IMAGE_SIZE

@pytest.fixture(scope="module", params=["resnet50", "dinov3"])
def models(request):
    torch.manual_seed(0)
    return [build_model(request.param, pretrained=False).eval() for _ in range(2)]

@pytest.fixture
def x():
    return torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))

def test_map_adds_up_to_logit(models, x):
    for model in models:
        with torch.no_grad():
            logit = model(x).item()
        assert grad_cam(model, x).sum().item() + model.get_classifier().bias.item() == pytest.approx(logit, abs=1e-4)

def test_map_keeps_position_of_patches():
    model = build_model("dinov3", pretrained=False)
    values = torch.zeros(1, model.num_prefix_tokens + 14 * 14, 3)
    values[0, model.num_prefix_tokens + 2 * 14 + 5] = 1
    result = patch_map(model, values)
    assert result.shape == (1, 3, 14, 14)
    assert result[0, 0].nonzero().tolist() == [[2, 5]]

def test_ensemble_uses_mean_of_models(models, x):
    raw = torch.stack([grad_cam(m, x) for m in models]).mean(dim=0)
    cam = ensemble_cam(models, x)
    if raw.max() <= 0:
        assert cam is None
    else:
        assert cam.shape == (SIZE, SIZE)
        assert cam.min() == 0 and cam.max() == 1

class SquareModel(torch.nn.Module):
    def __init__(self, sign):
        super().__init__()
        self.sign = sign

    def forward(self, x):
        return self.sign * x[:, :, 64:96, 128:160].sum(dim=(1, 2, 3)).unsqueeze(1)

def test_blur_map_finds_the_area_the_model_uses():
    x, blurred = torch.ones(1, 3, SIZE, SIZE), torch.zeros(1, 3, SIZE, SIZE)
    cam = blur_map([SquareModel(1)], x, blurred)
    row, col = np.unravel_index(cam.argmax(), cam.shape)
    assert cam.shape == (SIZE, SIZE) and cam.max() == 1
    assert 64 <= row < 96 and 128 <= col < 160
    assert cam[150:, :100].max() == 0

def test_no_blur_map_without_positive_evidence():
    x, blurred = torch.ones(1, 3, SIZE, SIZE), torch.zeros(1, 3, SIZE, SIZE)
    assert blur_map([SquareModel(-1)], x, blurred) is None

def test_no_map_without_positive_evidence(x):
    model = build_model("resnet50", pretrained=False).eval()
    with torch.no_grad():
        model.fc.weight.fill_(-1.0)
    assert ensemble_cam([model], x) is None

@pytest.mark.parametrize("view", ["outline", "color"])
@pytest.mark.parametrize("width, height", [(800, 600), (600, 800), (2400, 1800)])
def test_map_is_drawn_at_right_place(width, height, view):
    yy, xx = np.ogrid[:height, :width]
    radius = 0.45 * min(width, height)
    pixels = np.zeros((height, width, 3), dtype="uint8")
    pixels[(yy - height / 2) ** 2 + (xx - width / 2) ** 2 < radius ** 2] = (180, 90, 40)
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, format="JPEG", quality=95)

    cam = np.zeros((SIZE, SIZE), dtype="float32")
    row, col = int(0.3 * SIZE), int(0.6 * SIZE)
    cam[row - 5:row + 5, col - 5:col + 5] = 1
    result = Image.open(io.BytesIO(draw_maps(file, cam)[view]))

    assert result.width / result.height == pytest.approx(width / height, abs=0.01)
    blue = np.asarray(result)[:, :, 2] > 120
    found_y, found_x = (np.mean(axis) for axis in np.where(blue))
    scale = result.width / width
    assert found_x == pytest.approx((width / 2 + 0.1 * 2 * radius) * scale, abs=6)
    assert found_y == pytest.approx((height / 2 - 0.2 * 2 * radius) * scale, abs=6)
