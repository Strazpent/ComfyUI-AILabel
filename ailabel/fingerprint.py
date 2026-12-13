"""Fingerprint + log layer.

Every labelled image gets a row in a simple log (JSON Lines): its content ID,
when it was made, by which app/model, an exact file hash and a "perceptual
hash" (a 64-bit summary of what the picture looks like). If both the metadata
and the watermark are lost, the checker can still match a picture to the log
by how it looks. The EU Code of Practice lists fingerprinting and logging as
supporting measures. In a hosted service this log would be a database.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import cv2
import numpy as np


def phash(rgb: np.ndarray) -> int:
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    small = cv2.resize(y, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(small)[:8, :8].ravel()
    med = np.median(d[1:])
    out = 0
    for v in d:
        out = (out << 1) | int(v > med)
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class Log:
    def __init__(self, path: str):
        self.path = path

    def add(self, content_id: int, rgb: np.ndarray, file_bytes: bytes | None, **info) -> dict:
        row = {"id": f"{content_id:08x}", "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "phash": f"{phash(rgb):016x}",
               "sha256": hashlib.sha256(file_bytes).hexdigest() if file_bytes else None, **info}
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def rows(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def by_id(self, content_id: int):
        key = f"{content_id:08x}"
        return next((r for r in self.rows() if r["id"] == key), None)

    def closest(self, rgb: np.ndarray, max_distance: int = 10):
        p = phash(rgb)
        best = None
        for r in self.rows():
            dist = hamming(p, int(r["phash"], 16))
            if dist <= max_distance and (best is None or dist < best[1]):
                best = (r, dist)
        return best
