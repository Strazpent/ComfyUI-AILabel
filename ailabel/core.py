"""The two main jobs: label an AI image, and check an image for labels."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import credentials, fingerprint, tilemark, visible, watermark

MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
WM_ALG = "ailabel.ss-dct.v1+tile.v1"


def load_rgb(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def encode(rgb: np.ndarray, fmt: str, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(rgb)
    if fmt == "JPEG":
        img.save(buf, "JPEG", quality=quality)
    elif fmt == "WEBP":
        img.save(buf, "WEBP", quality=quality)
    else:
        img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


@dataclass
class LabelOptions:
    model: str = "Unknown AI model"
    app: str | None = None
    visible_text: str | None = None      # e.g. "AI-generated"; None = no badge
    corner: str = "bottom-right"
    strength: float = watermark.DEFAULT_STRENGTH
    tile_strength: float = tilemark.DEFAULT_AMP  # 0 turns the crop-tolerant mark off
    key: str = watermark.DEFAULT_KEY
    out_format: str = "JPEG"             # JPEG, PNG or WEBP
    cert: str | None = None              # signing chain (PEM)
    private_key: str | None = None       # signing key (PEM)
    log_path: str | None = None          # fingerprint log (JSON Lines)


def label(data: bytes, title: str, opts: LabelOptions) -> tuple[bytes, dict]:
    rgb = load_rgb(data)
    if opts.visible_text:
        rgb = visible.add_badge(rgb, opts.visible_text, opts.corner)
    cid = watermark.new_content_id()
    if opts.tile_strength > 0:
        rgb = tilemark.embed(rgb, cid, opts.tile_strength, opts.key)
    rgb = watermark.embed(rgb, cid, opts.strength, opts.key)
    out = encode(rgb, opts.out_format)
    mime = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}[opts.out_format]
    signed = False
    if opts.cert and opts.private_key:
        signer = credentials.make_signer(opts.cert, opts.private_key)
        out = credentials.sign(out, mime, signer, title=title, model=opts.model, app=opts.app,
                               watermark_id=f"{cid:08x}", watermark_alg=WM_ALG,
                               visible_label=bool(opts.visible_text))
        signed = True
    row = None
    if opts.log_path:
        row = fingerprint.Log(opts.log_path).add(cid, rgb, out, model=opts.model, app=opts.app,
                                                 title=title)
    return out, {"content_id": f"{cid:08x}", "credentials": signed, "visible": bool(opts.visible_text),
                 "log": row}


@dataclass
class Report:
    credentials: dict
    watermark: watermark.WatermarkResult
    tile: watermark.WatermarkResult
    log_match: dict | None
    log_distance: int | None
    verdict: str
    reasons: list[str] = field(default_factory=list)

    def as_dict(self):
        def mk(w):
            return {"found": w.found, "content_id": f"{w.content_id:08x}" if w.content_id is not None else None,
                    "marker_match": w.marker_match, "confidence": round(w.confidence, 2)}
        return {"verdict": self.verdict, "reasons": self.reasons, "credentials": self.credentials,
                "watermark": mk(self.watermark), "repeating_mark": mk(self.tile),
                "log_match": self.log_match, "log_distance": self.log_distance}


def check(data: bytes, mime: str | None = None, key: str = watermark.DEFAULT_KEY,
          log_path: str | None = None) -> Report:
    mime = mime or Image.MIME.get(Image.open(io.BytesIO(data)).format, "image/jpeg")
    cred = credentials.read(data, mime)
    rgb = load_rgb(data)
    wm = watermark.read(rgb, key)
    tm = tilemark.read(rgb, key)
    reasons = []
    if cred.get("present") and cred.get("ai_generated"):
        reasons.append("Content Credentials say it was made by AI"
                       + (f" ({cred['model']})" if cred.get("model") else "")
                       + ("" if cred.get("intact") else ", but the record was changed or damaged"))
    if wm.found:
        reasons.append("whole-picture hidden mark " + wm.describe())
    if tm.found:
        reasons.append("repeating hidden mark " + tm.describe())
    hidden_id = wm.content_id if wm.content_id is not None else tm.content_id
    match, dist = None, None
    if log_path:
        log = fingerprint.Log(log_path)
        if hidden_id is not None:
            match = log.by_id(hidden_id)
            if match:
                reasons.append("watermark ID is in the log")
        if match is None:
            found = log.closest(rgb)
            if found:
                match, dist = found
                reasons.append(f"looks like logged image {match['id']} (fingerprint distance {dist})")
    if (cred.get("present") and cred.get("ai_generated")) or wm.found or tm.found:
        verdict = "AI label found"
    elif match:
        verdict = "no label left, but it matches a logged AI image"
    else:
        verdict = "no AI label found"
    return Report(cred, wm, tm, match, dist, verdict, reasons)
