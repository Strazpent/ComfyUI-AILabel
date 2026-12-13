"""Invisible watermark layer.

Hides a short code (a 32-bit content ID plus a marker and a check value, 64
bits in all) in the picture itself. People can't see it, and it is built to
survive the things that strip ordinary metadata: re-saving, JPEG compression,
resizing, screenshots at a different size, and colour or brightness tweaks.

How it works (classic "spread-spectrum" watermarking, a well-known method):
  1. Shrink a copy of the brightness channel to a fixed 256x256 working size.
  2. Take its 2D DCT (the same maths JPEG uses) and pick the middle
     frequencies, which JPEG keeps and our eyes notice least.
  3. Each of the 64 bits gets its own share of those frequencies and a secret
     pseudo-random +/- pattern; the bit is written by nudging them along or
     against that pattern.
  4. Only the tiny change is turned back into pixels, scaled up to the real
     image size and added, a little more in busy areas and less in flat ones.
The reader shrinks any image to 256x256 again and checks which way each
share leans, so it doesn't matter what size the image ends up at.

Limits (it is a prototype): cropping more than a little, rotation, heavy
filters and deliberate removal attempts can defeat it. That is why the tool
also signs Content Credentials and keeps a fingerprint log.
"""
from __future__ import annotations

import binascii
import hashlib
import secrets
from dataclasses import dataclass

import cv2
import numpy as np

WORK = 256
MAGIC = 0xA1C0          # 16-bit marker meaning "AI label v1"
N_BITS = 64             # 16 marker + 32 content ID + 16 check value
BAND = (12, 100)        # u+v range of DCT frequencies used
DEFAULT_STRENGTH = 0.8  # 0.6 is fainter, 1.2 tougher
MARGIN = 3.0            # how far each bit is pushed past zero (DCT units)
DEFAULT_KEY = "ailabel-demo-key"


def new_content_id() -> int:
    return secrets.randbits(32)


def _crc16(value: int) -> int:
    return binascii.crc_hqx(value.to_bytes(4, "big"), 0xFFFF)


def _payload_bits(content_id: int) -> np.ndarray:
    word = (MAGIC << 48) | ((content_id & 0xFFFFFFFF) << 16) | _crc16(content_id)
    return np.array([(word >> (N_BITS - 1 - i)) & 1 for i in range(N_BITS)], dtype=np.int8)


def _bits_to_int(bits) -> int:
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _layout(key: str):
    """Secret assignment of mid-band frequencies to bits, plus +/- patterns."""
    if key in _cache:
        return _cache[key]
    u, v = np.meshgrid(np.arange(WORK), np.arange(WORK), indexing="ij")
    s = u + v
    idx = np.flatnonzero(((s >= BAND[0]) & (s <= BAND[1])).ravel())
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(idx)
    idx = idx[: (len(idx) // N_BITS) * N_BITS]
    owner = np.repeat(np.arange(N_BITS), len(idx) // N_BITS)
    sign = rng.choice([-1.0, 1.0], size=len(idx))
    _cache[key] = (idx, owner, sign)
    return _cache[key]


def _luma(rgb: np.ndarray) -> np.ndarray:
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _work_coeffs(rgb: np.ndarray) -> np.ndarray:
    y = _luma(rgb)
    small = cv2.resize(y, (WORK, WORK), interpolation=cv2.INTER_AREA)
    return cv2.dct(small.astype(np.float32)).ravel()


@dataclass
class WatermarkResult:
    found: bool             # our mark is present
    content_id: int | None  # set when the full code checks out
    marker_match: float     # share of the 16 marker bits that matched (0..1)
    confidence: float       # average strength of the bits read (0 = noise)

    def describe(self) -> str:
        if self.content_id is not None:
            return f"found, ID {self.content_id:08x}"
        if self.found:
            return "found, but the ID is damaged"
        return "not found"


def _bit_scores(rgb: np.ndarray, key: str) -> np.ndarray:
    """Average lean of each bit's share of frequencies (sign gives the bit)."""
    idx, owner, sign = _layout(key)
    c = _work_coeffs(rgb)[idx] * sign
    return np.bincount(owner, weights=c, minlength=N_BITS) / np.bincount(owner)


def embed(rgb: np.ndarray, content_id: int, strength: float = DEFAULT_STRENGTH,
          key: str = DEFAULT_KEY, rounds: int = 4) -> np.ndarray:
    """Return a copy of an RGB uint8 image with the invisible mark added.

    Uses "informed" embedding: it first reads how the picture already leans
    for each bit and only adds what is needed to reach a safe margin, then
    re-reads the result and tops up any bit that fell short.
    """
    h, w = rgb.shape[:2]
    if min(h, w) < 128:
        raise ValueError("image too small to watermark (min 128 px)")
    idx, owner, sign = _layout(key)
    bits = (_payload_bits(content_id) * 2 - 1).astype(np.float32)
    target = MARGIN * strength
    y = _luma(rgb)
    busy = cv2.GaussianBlur(np.abs(y - cv2.GaussianBlur(y, (0, 0), 2)), (0, 0), 4)
    mask = np.clip(0.6 + busy / (busy.mean() + 1e-6) * 0.4, 0.6, 1.3)  # capped to avoid halos at edges
    mask = mask / mask.mean()
    out = rgb.astype(np.float32)
    for _ in range(rounds):
        score = _bit_scores(np.clip(out, 0, 255).round().astype(np.uint8), key)
        need = np.maximum(target - bits * score, 0) * bits * 1.15
        if not need.any():
            break
        delta = np.zeros(WORK * WORK, np.float32)
        delta[idx] = sign * need[owner]
        residual = cv2.idct(delta.reshape(WORK, WORK))
        residual = cv2.resize(residual, (w, h), interpolation=cv2.INTER_CUBIC)
        out = out + (residual * mask)[..., None]
    return np.clip(out, 0, 255).round().astype(np.uint8)


def read(rgb: np.ndarray, key: str = DEFAULT_KEY) -> WatermarkResult:
    """Look for the mark in an RGB uint8 image of any size (also if mirrored)."""
    res = _read_once(rgb, key)
    if not res.found:
        flipped = _read_once(np.ascontiguousarray(rgb[:, ::-1]), key)
        if flipped.found:
            return flipped
    return res


def _read_once(rgb: np.ndarray, key: str) -> WatermarkResult:
    score = _bit_scores(rgb, key)
    bits = (score > 0).astype(int)
    magic_bits = np.array([(MAGIC >> (15 - i)) & 1 for i in range(16)])
    match = float(np.mean(bits[:16] == magic_bits))
    cid = _bits_to_int(bits[16:48])
    crc_ok = _bits_to_int(bits[48:64]) == _crc16(cid)
    # Chance odds on an unmarked image: 15+/16 marker bits ~0.03%;
    # 13+/16 plus a passing check value ~1 in 8 million.
    found = match >= 15 / 16 or (crc_ok and match >= 13 / 16)
    return WatermarkResult(found=found,
                           content_id=cid if (crc_ok and match >= 13 / 16) else None,
                           marker_match=match,
                           confidence=float(np.mean(np.abs(score)) / MARGIN))
