"""Safe local image conversion, preserving RGB channel order."""
from io import BytesIO
from PIL import Image, ImageOps
import numpy as np

MAX_PIXELS = 30_000_000
MAX_SIDE = 1600


def decode_image(data):
    with Image.open(BytesIO(data)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image exceeds the 30 megapixel input limit.")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            im = Image.alpha_composite(canvas, rgba)
        return np.array(im.convert("RGB"), dtype=np.uint8)


def resize_for_processing(image, max_side=MAX_SIDE):
    im = Image.fromarray(image)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.array(im)


def encode_image(image, fmt="PNG"):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return buffer.getvalue()
