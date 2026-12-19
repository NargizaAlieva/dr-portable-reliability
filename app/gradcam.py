import io

import numpy as np
import torch
from PIL import Image, ImageChops, ImageFilter
from torchvision.transforms.functional import gaussian_blur

from drrel import config
from drrel.preprocess import common_mask, fov_box

MAP_SIDE = 900
BLUR_RADIUS = 12
SMOOTHING = 12
MAP_COLOR = (0, 205, 255)
MAX_OPACITY = 0.55
MIN_SHOWN = 0.4
OUTLINE_LEVEL = 0.7
OUTLINE_LAYERS = [("black", 9, 3, 0.45), ((150, 230, 255), 5, 1, 0.9)]

def patch_map(model, values):
    patches = values[0, model.num_prefix_tokens:]
    return patches.reshape(*model.patch_embed.grid_size, -1).permute(2, 0, 1).unsqueeze(0)

def grad_cam(model, x):
    with torch.no_grad():
        features = model.forward_features(x)
    features.requires_grad_()
    logit = model.forward_head(features).squeeze()
    gradient = torch.autograd.grad(logit, features)[0]
    if features.ndim == 3:
        features, gradient = patch_map(model, features), patch_map(model, gradient)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    return (weights * features).sum(dim=1)[0].detach()

def ensemble_cam(models, x):
    return finish_map(torch.stack([grad_cam(model, x) for model in models]).mean(dim=0))

def blur_map(models, x, blurred):
    middle = ((x + blurred) / 2).requires_grad_()
    logit = sum(model(middle).squeeze() for model in models) / len(models)
    gradient = torch.autograd.grad(logit, middle)[0]
    effect = (gradient * (x - blurred)).sum(dim=1, keepdim=True)
    return finish_map(gaussian_blur(effect, kernel_size=6 * SMOOTHING + 1, sigma=SMOOTHING)[0, 0])

def finish_map(cam):
    cam = cam.clamp(min=0).numpy()
    size = config.IMAGE_SIZE
    cam = np.array(Image.fromarray(cam).resize((size, size), Image.BICUBIC)).clip(min=0)
    cam[~common_mask(size)] = 0
    return cam / cam.max() if cam.max() > 0 else None

def open_photo(file):
    with Image.open(file) as photo:
        photo.draft("RGB", (MAP_SIDE, MAP_SIDE))
        exif = photo.getexif()
        image = photo.convert("RGB")
    image.thumbnail((MAP_SIDE, MAP_SIDE))
    return image, exif

def fit_to_photo(cam, image):
    left, top, right, bottom = (int(v) for v in fov_box(np.asarray(image)))
    width, height = right - left, bottom - top
    side = max(width, height)
    x, y = (side - width) // 2, (side - height) // 2
    cam = Image.fromarray(cam).resize((side, side), Image.BILINEAR).crop((x, y, x + width, y + height))
    layer = Image.new("F", image.size)
    layer.paste(cam, (left, top))
    return np.asarray(layer)

def draw_color(image, cam):
    strength = ((cam - MIN_SHOWN) / (1 - MIN_SHOWN)).clip(0, 1)
    result = image.copy()
    result.paste(MAP_COLOR, mask=Image.fromarray((strength * MAX_OPACITY * 255).astype("uint8")))
    return result

def draw_outline(image, cam):
    area = Image.fromarray(((cam >= OUTLINE_LEVEL) * 255).astype("uint8"))
    area = area.filter(ImageFilter.GaussianBlur(8)).point(lambda v: 255 if v >= 128 else 0)
    result = image.copy()
    for color, width, blur, opacity in OUTLINE_LAYERS:
        line = ImageChops.difference(area.filter(ImageFilter.MaxFilter(width)), area.filter(ImageFilter.MinFilter(width)))
        line = line.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * opacity))
        result.paste(color, mask=line)
    return result

def draw_maps(file, cam):
    image, exif = open_photo(file)
    cam = fit_to_photo(cam, image)
    maps = {}
    for name, draw in (("outline", draw_outline), ("color", draw_color)):
        buffer = io.BytesIO()
        draw(image, cam).save(buffer, format="JPEG", quality=90, exif=exif)
        maps[name] = buffer.getvalue()
    return maps
