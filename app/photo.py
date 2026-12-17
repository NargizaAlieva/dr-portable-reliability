import io

import numpy as np
from PIL import Image, UnidentifiedImageError

MAX_FILE_SIZE = 15 * 1024 * 1024
MAX_PIXELS = 50_000_000
MIN_SIDE = 224
FORMATS = ("JPEG", "PNG")

THUMBNAIL = 64
CORNER = 4
MAX_CORNER_BRIGHTNESS = 60
MIN_RED = 40
MIN_RED_RATIO = 1.1

class PhotoError(ValueError):
    pass

def looks_like_fundus(image) -> bool:
    pixels = np.asarray(image.convert("RGB").resize((THUMBNAIL, THUMBNAIL)), dtype=float)
    brightness = pixels.max(axis=2)
    left, right = brightness[:, :CORNER], brightness[:, -CORNER:]
    corners = [left[:CORNER].mean(), left[-CORNER:].mean(), right[:CORNER].mean(), right[-CORNER:].mean()]
    quarter = THUMBNAIL // 4
    red, green, blue = pixels[quarter:-quarter, quarter:-quarter].mean(axis=(0, 1))
    is_red = red >= MIN_RED and red >= MIN_RED_RATIO * max(green, blue)
    return bool(np.median(corners) <= MAX_CORNER_BRIGHTNESS and is_red)

def check_photo(data: bytes):
    if len(data) > MAX_FILE_SIZE:
        raise PhotoError("too_large")
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            if image.width * image.height > MAX_PIXELS:
                raise PhotoError("too_large")
            if min(image.size) < MIN_SIDE:
                raise PhotoError("too_small")
            fundus = looks_like_fundus(image)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise PhotoError("not_an_image") from None
    if not fundus:
        raise PhotoError("not_fundus")
