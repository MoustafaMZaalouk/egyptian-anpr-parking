"""Format-constrained plate reading by dynamic programming over glyph windows.

Hard segmentation (cut at projection valleys, merge to a count) is fragile: one
bad cut shifts every character after it. This reader instead scores every
plausible glyph window on the row with the character classifier, then finds the
best sequence of non-overlapping windows whose field counts are legal Egyptian
layouts (3+3, 4+2, 4+3). The format constraint and the character scores are
optimised together instead of one after the other.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ocr import (AR_LABEL_SET, ARABIC_DIGITS, AR_LETTERS, LAT_LABEL_SET, LAT_LETTERS,
                  LATIN_DIGITS, CharModel, PlateReading, _prepare, _looks_like_header,
                  _decode)
from .platespec import PlateRead, normalise_arabic, reconcile

FORMATS = ((3, 3), (4, 2), (4, 3))
_GLYPH_MODEL = None
_GLYPH_TRIED = False


def _glyph_model():
    """Binary 'one whole glyph' classifier, if it has been trained."""
    global _GLYPH_MODEL, _GLYPH_TRIED
    if _GLYPH_TRIED:
        return _GLYPH_MODEL
    _GLYPH_TRIED = True
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "models", "glyph.joblib")
    if os.path.exists(path):
        import joblib
        _GLYPH_MODEL = joblib.load(path)["clf"]
    return _GLYPH_MODEL
WIDTH_FRACTIONS = (0.13, 0.16, 0.19, 0.23, 0.27, 0.32, 0.38, 0.45, 0.55, 0.66)


def _row_band(bw: np.ndarray) -> Optional[Tuple[int, int]]:
    """Vertical extent of the registration row (below the header band)."""
    H, W = bw.shape[:2]
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    glyphs = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if h < 0.20 * H or h > 0.62 * H or w < 2 or w > 0.35 * W:
            continue
        if a < max(8, int(0.0008 * H * W)):
            continue
        glyphs.append((x, y, w, h))
    if not glyphs:
        return None
    med_h = float(np.median([g[3] for g in glyphs]))
    centers = np.array([g[1] + g[3] / 2.0 for g in glyphs])
    best_c, best_n = float(np.median(centers)), -1
    for c in centers:
        cnt = int((np.abs(centers - c) <= 0.45 * med_h).sum())
        if cnt > best_n:
            best_c, best_n = float(c), cnt
    cluster = [g for g in glyphs if abs((g[1] + g[3] / 2.0) - best_c) <= 0.45 * med_h]
    y1 = max(0, min(g[1] for g in cluster) - 2)
    y2 = min(H, max(g[1] + g[3] for g in cluster) + 2)
    return y1, y2


@dataclass
class DPResult:
    read: PlateRead
    score: float
    boxes: List[Tuple[int, int, int, int]]


def read_plate_dp(img: np.ndarray, model: CharModel, step: int = 2,
                  top_formats: int = 3) -> PlateReading:
    gray, bw = _prepare(img)
    H, W = gray.shape[:2]
    band = _row_band(bw)
    if band is None:
        return PlateReading(reconcile(), [], (W, H))
    y1, y2 = band
    row = gray[y1:y2]
    rh = row.shape[0]
    if rh < 10:
        return PlateReading(reconcile(), [], (W, H))

    # ink extent of the row
    ink_cols = np.where((bw[y1:y2] > 0).sum(axis=0) > 0)[0]
    if len(ink_cols) < 10:
        return PlateReading(reconcile(), [], (W, H))
    # horizontal extent from the glyph components of the row cluster, so the
    # plate frame and stray ink at the edges do not enter the search
    n2, lbl2, stats2, _ = cv2.connectedComponentsWithStats(bw[y1:y2], 8)
    gx = [(int(stats2[i][0]), int(stats2[i][2]), int(stats2[i][3]))
          for i in range(1, n2)
          if stats2[i][3] >= 0.45 * rh and stats2[i][2] >= 0.02 * W
          and stats2[i][3] <= 0.92 * rh and stats2[i][4] > 10]
    if gx:
        x0 = max(0, min(g[0] for g in gx) - 2)
        x1 = min(W, max(g[0] + g[1] for g in gx) + 2)
    else:
        x0, x1 = int(ink_cols[0]), int(ink_cols[-1]) + 1

    # windows are defined on the sampling grid: start index i, length in steps
    widths_steps = sorted({max(2, int(round(rh * f / step))) for f in WIDTH_FRACTIONS})
    n_pos = len(range(x0, x1, step))
    if n_pos < 8:
        return PlateReading(reconcile(), [], (W, H))
    positions = [x0 + i * step for i in range(n_pos)]

    starts, wss = [], []
    for i in range(n_pos):
        for ws in widths_steps:
            if i + ws > n_pos - 1:
                continue
            starts.append(i)
            wss.append(ws)
    if not starts:
        return PlateReading(reconcile(), [], (W, H))
    crops = [row[:, positions[i]:positions[i] + ws * step] for i, ws in zip(starts, wss)]
    proba = model.proba(crops)
    # a glyph window should be tight around its ink: penalise empty margins
    row_bw = bw[y1:y2]
    margin_pen = np.zeros(len(starts), dtype=np.float32)
    for k_i, (i, ws) in enumerate(zip(starts, wss)):
        xa = positions[i]
        wpx = ws * step
        col = (row_bw[:, xa:xa + wpx] > 0).sum(axis=0)
        nz = np.nonzero(col)[0]
        if len(nz) == 0:
            margin_pen[k_i] = 12.0
            continue
        left = nz[0] / float(wpx)
        right = (wpx - 1 - nz[-1]) / float(wpx)
        margin_pen[k_i] = 6.0 * (left + right) + 1.5 * abs((nz[-1] - nz[0] + 1) / float(wpx) - 0.82)
    classes = model.classes
    d_idx = [i for i, c in enumerate(classes) if c in set(ARABIC_DIGITS)]
    l_idx = [i for i, c in enumerate(classes) if c in set(AR_LETTERS)]
    lat_d = [i for i, c in enumerate(classes) if c in set(LATIN_DIGITS)]
    lat_l = [i for i, c in enumerate(classes) if c in set(LAT_LETTERS)]
    logp = np.log(np.clip(proba, 1e-9, 1.0)) - margin_pen[:, None]
    gm = _glyph_model()
    if gm is not None:
        from .ocr import featurize
        feats = np.stack([featurize(c) for c in crops])
        p_glyph = gm.predict_proba(feats)[:, 1]
        logp = logp + np.log(np.clip(p_glyph, 1e-6, 1.0))[:, None] * 1.5
    score_d = logp[:, d_idx].max(axis=1)
    score_l = logp[:, l_idx].max(axis=1)
    score_lat_d = logp[:, lat_d].max(axis=1)
    score_lat_l = logp[:, lat_l].max(axis=1)

    ar_mean = float(np.mean(np.maximum(score_d, score_l)))
    lat_mean = float(np.mean(np.maximum(score_lat_d, score_lat_l)))
    if lat_mean > ar_mean + 0.35:
        score_d, score_l, script = score_lat_d, score_lat_l, "latin"
        allowed_d, allowed_l = set(LATIN_DIGITS), set(LAT_LETTERS)
    else:
        script = "arabic"
        allowed_d, allowed_l = set(ARABIC_DIGITS), set(AR_LETTERS)

    # score lookup: (start_index, width_steps) -> row in the proba matrix
    lookup = {}
    for row_i, (i, ws) in enumerate(zip(starts, wss)):
        lookup[(i, ws)] = row_i

    N = n_pos - 1
    best_result = None
    for nd, nl in FORMATS:
        k = nd + nl
        NEG = -1e9
        dp = np.full((k + 1, n_pos), NEG)
        back = np.full((k + 1, n_pos), -1, dtype=np.int32)
        dp[0, 0] = 0.0
        for seg in range(1, k + 1):
            s_arr = score_d if seg <= nd else score_l
            for j in range(1, n_pos):
                best, arg = NEG, -1
                for ws in widths_steps:
                    i = j - ws
                    if i < 0:
                        continue
                    row_i = lookup.get((i, ws))
                    if row_i is None or dp[seg - 1, i] <= NEG / 2:
                        continue
                    val = dp[seg - 1, i] + s_arr[row_i]
                    if val > best:
                        best, arg = val, i
                dp[seg, j] = best
                back[seg, j] = arg
        if dp[k, N] <= NEG / 2:
            continue
        total = dp[k, N]
        boxes = []
        j = N
        ok = True
        for seg in range(k, 0, -1):
            i = int(back[seg, j])
            if i < 0:
                ok = False
                break
            xa, xb = positions[i], positions[j]
            if xb - xa < 4:
                ok = False
                break
            boxes.append((xa, y1, xb - xa, y2 - y1))
            j = i
        if not ok:
            continue
        boxes.reverse()
        crops_g = [gray[b[1]:b[1] + b[3], b[0]:b[0] + b[2]] for b in boxes]
        p = model.proba(crops_g)
        idx_all = list(range(len(classes)))
        digits, letters, confs, detail = "", "", [], []
        for si, box in enumerate(boxes):
            allowed = allowed_d if si < nd else allowed_l
            cand = [i2 for i2, c in enumerate(classes) if c in allowed] or idx_all
            row_p = p[si]
            bi = max(cand, key=lambda i2: row_p[i2])
            label = classes[bi]
            confs.append(float(row_p[bi]))
            if si < nd:
                digits += label
            else:
                letters += label
            top3 = sorted(cand, key=lambda i2: -row_p[i2])[:3]
            detail.append({"box": list(box), "label": label,
                           "conf": round(float(row_p[bi]), 4),
                           "field": "digits" if si < nd else "letters",
                           "top3": [(classes[i2], round(float(row_p[i2]), 4)) for i2 in top3]})
        conf = float(np.mean(confs)) if confs else 0.0
        mean_logp = total / k
        if best_result is None or mean_logp > best_result[0]:
            best_result = (mean_logp, digits, letters, conf, boxes, detail, script, nd, nl)

    if best_result is None:
        return PlateReading(reconcile(), [], (W, H))
    _, digits, letters, conf, boxes, detail, script, nd, nl = best_result
    if script == "arabic" and letters:
        letters = normalise_arabic(letters[::-1])
    read = reconcile(ar_digits=digits if script == "arabic" else "",
                     ar_letters=letters if script == "arabic" else "",
                     lat_digits=digits if script == "latin" else "",
                     lat_letters=letters if script == "latin" else "",
                     conf_ar=conf if script == "arabic" else 0.0,
                     conf_lat=conf if script == "latin" else 0.0)
    band_info = [{"script": script, "digits": digits, "letters": letters, "k": nd + nl,
                  "y": int(y1), "height": int(y2 - y1),
                  "boxes": [list(b) for b in boxes], "chars": detail}]
    return PlateReading(read, band_info, (W, H))
