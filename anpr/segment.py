"""Learned glyph segmentation for a plate crop.

A sliding window over the plate, scored by the trained 'one whole glyph'
classifier, then non-maximum suppression. This replaces the projection/valley
heuristics: the classifier knows what a complete Egyptian plate character looks
like, including the dots, so partial windows and frame fragments score low.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .ocr import CharModel, _prepare, featurize

_GLYPH = None


def glyph_model():
    global _GLYPH
    if _GLYPH is not None:
        return _GLYPH
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "models", "glyph.joblib")
    if os.path.exists(path):
        import joblib
        _GLYPH = joblib.load(path)["clf"]
    return _GLYPH


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def _row_band(bw: np.ndarray):
    H, W = bw.shape[:2]
    n, _lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if h < 0.18 * H or h > 0.60 * H or w < max(3, 0.015 * W) or w > 0.35 * W:
            continue
        if a < max(8, int(0.0006 * H * W)):
            continue
        comps.append((x, y, w, h))
    if not comps:
        return int(0.30 * H), int(0.95 * H)
    # the registration glyphs are the tallest text on the plate; the header
    # (EGYPT / مصر) is about half their height, so keep the tall ones only
    max_h = max(c[3] for c in comps)
    comps = [c for c in comps if c[3] >= 0.68 * max_h]
    if not comps:
        return int(0.30 * H), int(0.95 * H)
    med_h = float(np.median([c[3] for c in comps]))
    cy = np.array([c[1] + c[3] / 2.0 for c in comps])
    best_c, best_n = float(np.median(cy)), -1
    for c in cy:
        n_in = int((np.abs(cy - c) <= 0.40 * med_h).sum())
        if n_in > best_n:
            best_c, best_n = float(c), n_in
    row = [c for c in comps if abs((c[1] + c[3] / 2.0) - best_c) <= 0.40 * med_h]
    y1 = max(0, int(min(c[1] for c in row) - 0.10 * med_h))
    y2 = min(H, int(max(c[1] + c[3] for c in row) + 0.10 * med_h))
    return y1, y2


def segment_glyphs(img: np.ndarray, min_score: float = 0.62,
                   step: int = 2) -> Tuple[List[Tuple[int, int, int, int]], Tuple[int, int]]:
    """Return glyph boxes (x, y, w, h) sorted left-to-right."""
    gm = glyph_model()
    gray, bw = _prepare(img)
    H, W = gray.shape[:2]
    if gm is None or H < 20 or W < 30:
        return [], (W, H)

    y1, y2 = _row_band(bw)
    band_h = y2 - y1
    if band_h < 10:
        return [], (W, H)
    hs = [int(band_h * f) for f in (0.80, 1.0)]
    ws = sorted({max(5, int(band_h * f)) for f in (0.16, 0.20, 0.25, 0.30, 0.36, 0.44, 0.54)})
    ys = [y1, max(y1, y2 - int(band_h * 0.85))]
    wins = []
    for y in ys:
        for h in hs:
            if y + h > H:
                continue
            for x in range(0, W - 5, step):
                for w in ws:
                    if x + w > W:
                        continue
                    wins.append((x, y, w, h))
    if not wins:
        return [], (W, H)
    feats = np.stack([featurize(gray[y:y + h, x:x + w]) for (x, y, w, h) in wins])
    prob = gm.predict_proba(feats)[:, 1]
    order = np.argsort(-prob)
    med_w = float(np.median(ws))
    keep: List[Tuple[int, int, int, int]] = []
    for i in order:
        if prob[i] < min_score:
            break
        b = wins[i]
        cx, cy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        clash = False
        for k in keep:
            kx, ky = k[0] + k[2] / 2.0, k[1] + k[3] / 2.0
            if abs(cx - kx) < 0.70 * med_w and abs(cy - ky) < 0.45 * band_h:
                clash = True
                break
        if clash:
            continue
        keep.append(b)
    # second pass with the observed glyph width
    if len(keep) > 1:
        obs_w = float(np.median([b[2] for b in keep]))
        keep.sort(key=lambda b: b[0])
        dedup = []
        for b in keep:
            if dedup and (b[0] + b[2] / 2.0) - (dedup[-1][0] + dedup[-1][2] / 2.0) < 0.62 * obs_w:
                continue
            dedup.append(b)
        keep = dedup
    if not keep:
        return [], (W, H)
    keep.sort(key=lambda b: b[0])
    return keep, (W, H)
