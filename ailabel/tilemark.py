"""Crop-tolerant watermark (second invisible mark).

The first mark (watermark.py) is spread over the whole picture, so it survives
heavy shrinking but not cropping. This one repeats a small tile over and over,
like wallpaper, so any piece of the picture still holds whole copies of it.

How it works:
  - A 32x32 grid of cells carries the same 64-bit code (16-bit marker,
    32-bit content ID, 16-bit check value). Each bit owns 16 cells, each with
    a secret +/- sign.
  - The tile is scaled so each cell is a few pixels (about 1/256 of the short
    side), then repeated across the picture and added very faintly, more in
    busy areas and less in flat ones.
  - To read: take the fine texture of the picture, work out how big the tile
    is now (from how the texture repeats, plus the usual sizes), fold all the
    copies on top of each other, find where the tile starts (the marker cells
    act as a sync pattern), and read the bits.
That makes it survive crops anywhere in the picture, crop plus resize, and
mirroring. It does not survive shrinking below about 40% of the original
size (the first mark covers that) or rotation.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from . import watermark as gw

G = 32                  # tile is G x G cells
NB = gw.N_BITS          # 64 bits, same code as the first mark
DEFAULT_AMP = 2.5       # gray levels before masking
MIN_Z = 7.0             # sync peak needed to trust a read
_NOMINAL = [float(G * e) for e in range(3, 17)]


def _layout(key: str):
    seed = int.from_bytes(hashlib.sha256((key + "/tile").encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    owner = rng.permutation(np.repeat(np.arange(NB), G * G // NB)).reshape(G, G)
    sign = rng.choice([-1.0, 1.0], size=(G, G))
    return owner, sign


def cell_size(h: int, w: int) -> int:
    return max(3, int(round(min(h, w) / 256)))


def _luma(rgb):
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def embed(rgb: np.ndarray, content_id: int, amp: float = DEFAULT_AMP,
          key: str = gw.DEFAULT_KEY) -> np.ndarray:
    owner, sign = _layout(key)
    bits = gw._payload_bits(content_id) * 2 - 1
    tile = (sign * bits[owner]).astype(np.float32)
    h, w = rgb.shape[:2]
    e = cell_size(h, w)
    p = G * e
    big = cv2.resize(tile, (p, p), interpolation=cv2.INTER_NEAREST)
    big = cv2.GaussianBlur(big, (0, 0), e * 0.35)
    pattern = np.tile(big, (h // p + 2, w // p + 2))[:h, :w]
    y = _luma(rgb)
    busy = cv2.GaussianBlur(np.abs(y - cv2.GaussianBlur(y, (0, 0), 2)), (0, 0), 4)
    mask = np.clip(0.4 + busy / (busy.mean() + 1e-6) * 0.6, 0.4, 2.2)
    out = rgb.astype(np.float32) + (amp * pattern * mask)[..., None]
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _texture(rgb):
    """Fine texture of the picture, evened out so strong edges don't dominate."""
    y = _luma(rgb)
    n = y - cv2.GaussianBlur(y, (0, 0), 3)
    sd = np.sqrt(cv2.GaussianBlur(n * n, (0, 0), 6)) + 1.0
    return np.clip(n / sd, -3, 3)


def _period_candidates(n, k=5):
    h, w = n.shape
    f = np.fft.rfft2(n - n.mean())
    ac = np.fft.irfft2(np.abs(f) ** 2, s=n.shape)
    ac /= ac[0, 0] + 1e-9
    hi = min(700, min(h, w) // 2)
    prof = np.zeros(max(hi, 42))
    prof[40:hi] = ac[0, 40:hi] + ac[40:hi, 0]
    peaks = [i for i in range(41, hi - 1) if prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]]
    peaks = sorted(peaks, key=lambda i: -prof[i])[:k]
    out = {p for p in _NOMINAL}
    for p in peaks:
        for d in (1, 2, 3, 4):
            if p / d >= 40:
                out.add(round(p / d, 2))
    return sorted(out)


def _fold(n, period):
    f = G / period
    h, w = n.shape
    tw, th = max(G, int(round(w * f))), max(G, int(round(h * f)))
    r = cv2.resize(n, (tw, th), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    hh, ww = (r.shape[0] // G) * G, (r.shape[1] // G) * G
    if hh == 0 or ww == 0:
        return None
    return r[:hh, :ww].reshape(hh // G, G, ww // G, G).sum(axis=(0, 2))


def _decode(folded, owner, sign):
    magic = np.array([(gw.MAGIC >> (15 - i)) & 1 for i in range(16)])
    t = np.zeros((G, G))
    m = owner < 16
    t[m] = sign[m] * (magic * 2 - 1)[owner[m]]
    tf = np.conj(np.fft.fft2(t))
    best = None
    for flip in (False, True):
        fx = folded[:, ::-1] if flip else folded
        cc = np.real(np.fft.ifft2(np.fft.fft2(fx) * tf))
        dy, dx = np.unravel_index(np.argmax(cc), cc.shape)
        z = float((cc.max() - cc.mean()) / (cc.std() + 1e-9))
        if best is None or z > best[0]:
            best = (z, dy, dx, flip)
    z, dy, dx, flip = best
    fx = folded[:, ::-1] if flip else folded
    a = np.roll(fx, (-dy, -dx), axis=(0, 1))
    score = np.bincount(owner.ravel(), weights=(a * sign).ravel(), minlength=NB)
    bits = (score > 0).astype(int)
    match = float(np.mean(bits[:16] == magic))
    cid = gw._bits_to_int(bits[16:48])
    crc_ok = gw._bits_to_int(bits[48:64]) == gw._crc16(cid)
    return z, match, cid, crc_ok


def read(rgb: np.ndarray, key: str = gw.DEFAULT_KEY) -> gw.WatermarkResult:
    owner, sign = _layout(key)
    n = _texture(rgb)
    best = None
    for p0 in _period_candidates(n):
        steps = [0.0] if p0 in _NOMINAL else np.linspace(-0.012, 0.012, 7)
        for d in steps:
            p = p0 * (1 + d)
            if p > min(n.shape):
                continue
            cell = p / G  # a crop can start mid-cell, so also try half-cell offsets
            for oy, ox in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)):
                sy, sx = int(round(oy * cell)), int(round(ox * cell))
                folded = _fold(n[sy:, sx:], p)
                if folded is None:
                    continue
                r = _decode(folded, owner, sign)
                if best is None or r[0] > best[0]:
                    best = r
    if best is None:
        return gw.WatermarkResult(False, None, 0.0, 0.0)
    z, match, cid, crc_ok = best
    ok_id = crc_ok and match >= 13 / 16 and z >= MIN_Z
    found = z >= MIN_Z and (match == 1.0 or ok_id)
    return gw.WatermarkResult(found=found, content_id=cid if ok_id else None,
                              marker_match=match, confidence=z / MIN_Z)
