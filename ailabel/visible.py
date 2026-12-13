"""Optional visible label: a small badge in a corner, e.g. "AI-generated".

Visible labels are what people see; the EU rules ask deployers to disclose
deepfakes in a clear way. The Commission also offers its own set of EU icons
for labelling, which an app can use instead of this generic badge.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CORNERS = ("bottom-right", "bottom-left", "top-right", "top-left")


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def add_badge(rgb: np.ndarray, text: str = "AI-generated", corner: str = "bottom-right",
              scale: float = 1.0) -> np.ndarray:
    img = Image.fromarray(rgb).convert("RGBA")
    w, h = img.size
    size = max(12, int(min(w, h) * 0.028 * scale))
    font = _font(size)
    pad = size // 2
    tb = ImageDraw.Draw(img).textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    bw, bh = tw + pad * 2 + size, th + pad * 2
    margin = max(8, size)
    x = margin if "left" in corner else w - bw - margin
    y = margin if "top" in corner else h - bh - margin
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([x, y, x + bw, y + bh], radius=bh // 2, fill=(15, 15, 20, 175))
    # small sparkle dot as a generic "AI" sign
    cx, cy, r = x + pad + size // 3, y + bh // 2, max(3, size // 4)
    d.polygon([(cx, cy - r * 1.6), (cx + r * .45, cy - r * .45), (cx + r * 1.6, cy),
               (cx + r * .45, cy + r * .45), (cx, cy + r * 1.6), (cx - r * .45, cy + r * .45),
               (cx - r * 1.6, cy), (cx - r * .45, cy - r * .45)], fill=(255, 255, 255, 235))
    d.text((x + pad + size, y + pad - tb[1]), text, font=font, fill=(255, 255, 255, 240))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))
