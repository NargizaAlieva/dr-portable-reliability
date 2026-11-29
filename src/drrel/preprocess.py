from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import config

def file_name(image_id: str) -> str:
    return image_id if image_id.lower().endswith(".jpg") else f"{image_id}.jpg"

def raw_path(dataset: str, image_id: str) -> Path:
    folder = config.BRSET_IMAGES if dataset == "BRSET" else config.MBRSET_IMAGES
    return folder / file_name(image_id)

def processed_path(dataset: str, image_id: str, root=None) -> Path:
    return Path(root or config.PROCESSED_DIR) / dataset / file_name(image_id)

def fov_box(arr: np.ndarray) -> tuple:
    retina = arr.max(axis=2) > config.FOV_THRESHOLD
    rows = np.where(retina.mean(axis=1) > config.FOV_MIN_FRACTION)[0]
    cols = np.where(retina.mean(axis=0) > config.FOV_MIN_FRACTION)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, arr.shape[1], arr.shape[0]
    return cols[0], rows[0], cols[-1] + 1, rows[-1] + 1

def pad_to_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas

@lru_cache(maxsize=4)
def common_mask(size: int, radius: float, band: float) -> np.ndarray:
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2
    half = size / 2
    inside_circle = (yy - c) ** 2 + (xx - c) ** 2 <= (radius * half) ** 2
    inside_band = np.abs(yy - c) <= band * half
    return inside_circle & inside_band

def preprocess(img: Image.Image, size=None) -> Image.Image:
    size = size or config.IMAGE_SIZE
    img = img.convert("RGB")
    img = img.crop(fov_box(np.asarray(img)))
    img = pad_to_square(img).resize((size, size), Image.BICUBIC)
    arr = np.array(img)
    arr[~common_mask(size, config.MASK_RADIUS, config.MASK_BAND)] = 0
    return Image.fromarray(arr)

def load_and_preprocess(path) -> Image.Image:
    with Image.open(path) as img:
        img.draft("RGB", (config.IMAGE_SIZE * 4, config.IMAGE_SIZE * 4))
        return preprocess(img)
