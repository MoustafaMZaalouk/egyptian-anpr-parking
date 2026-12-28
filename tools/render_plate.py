"""Render an Egyptian licence plate (used by the demo video and the synthetic test set)."""
from __future__ import annotations

import random
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from anpr.platespec import (AR_TO_LAT, CATEGORY_COLOURS, LATIN_TO_AR_DIGIT)

AR_FONT = "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf"
LAT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def render_plate(digits_latin: str, letters_ar: str, category: str = "private",
                 size: Tuple[int, int] = (420, 204), international: bool = False,
                 seed: int = 0) -> np.ndarray:
    """digits_latin e.g. '3945', letters_ar e.g. 'طبج' (reading order)."""
    rng = random.Random(seed)
    W, H = size
    img = Image.new("RGB", (W, H), (244, 244, 242))
    d = ImageDraw.Draw(img)
    band_h = int(0.27 * H)
    colour = CATEGORY_COLOURS.get(category, CATEGORY_COLOURS["private"])
    d.rectangle([0, 0, W, band_h], fill=colour)
    d.rectangle([0, 0, W - 1, H - 1], outline=(120, 120, 120), width=2)
    d.rectangle([3, 3, W - 4, H - 4], outline=(200, 200, 200), width=1)
    lat_font = ImageFont.truetype(LAT_FONT, int(band_h * 0.62))
    ar_font = ImageFont.truetype(AR_FONT, int(band_h * 0.66))
    d.text((12, band_h * 0.10), "EGYPT", font=lat_font, fill=(20, 20, 20))
    d.text((W - 14, band_h * 0.02), "مصر", font=ar_font, fill=(20, 20, 20), anchor="ra")

    body_top = band_h + 6
    body_h = H - body_top - 8
    divider_x = int(0.47 * W)
    d.line([divider_x, body_top + 2, divider_x, H - 8], fill=(60, 60, 60), width=2)

    ar_digits = "".join(LATIN_TO_AR_DIGIT[c] for c in digits_latin)
    big = ImageFont.truetype(AR_FONT, int(body_h * (0.38 if not international else 0.32)))
    small = ImageFont.truetype(LAT_FONT, int(body_h * 0.22))

    # digits field (left), laid out left-to-right
    x = 16
    for i, ch in enumerate(ar_digits):
        d.text((x, body_top + (0 if not international else 2)), ch, font=big,
               fill=(20, 20, 20))
        x += int(body_h * 0.31)
    if international:
        x = 16
        for ch in digits_latin:
            d.text((x, H - int(body_h * 0.34)), ch, font=small, fill=(30, 30, 30))
            x += int(body_h * 0.30)

    # letters field (right), reading order right-to-left
    x = W - 20
    for ch in letters_ar:
        d.text((x, body_top + (0 if not international else 2)), ch, font=big,
               fill=(20, 20, 20), anchor="ra")
        x -= int(body_h * 0.40)
    if international:
        x = W - 20
        for ch in letters_ar:
            d.text((x, H - int(body_h * 0.34)), AR_TO_LAT.get(ch, ""), font=small,
                   fill=(30, 30, 30), anchor="ra")
            x -= int(body_h * 0.42)

    arr = np.array(img).astype(np.float32)
    arr += np.random.default_rng(seed).normal(0, 3.0, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[:, :, ::-1].copy()


if __name__ == "__main__":
    import sys
    out = render_plate(sys.argv[1] if len(sys.argv) > 1 else "3945",
                       sys.argv[2] if len(sys.argv) > 2 else "طبج",
                       sys.argv[3] if len(sys.argv) > 3 else "private")
    import cv2
    cv2.imwrite("docs/plate_sample.png", out)
    print("wrote docs/plate_sample.png")
