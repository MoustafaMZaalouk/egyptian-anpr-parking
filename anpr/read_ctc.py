"""Plate reading by CTC-style collapse over the registration row.

Instead of deciding where one glyph ends and the next begins, every column of the
row is classified inside a glyph-sized window; columns that do not contain a
whole glyph are blank. The label sequence is then the collapsed run of
non-blank labels, which is how sequence models decode plates and which does not
depend on getting the glyph count right up front.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .ocr import (ARABIC_DIGITS, AR_LETTERS, AR_LABEL_SET, LAT_LETTERS, LATIN_DIGITS,
                  LAT_LABEL_SET, CharModel, PlateReading, _prepare, normalise_arabic)
from .platespec import reconcile
from .segment import _row_band, glyph_model

FORMATS = ((3, 3), (4, 2), (4, 3))


def read_plate_ctc(img: np.ndarray, model: CharModel, blank_thr: float = 0.45) -> PlateReading:
    gm = glyph_model()
    gray, bw = _prepare(img)
    H, W = gray.shape[:2]
    if gm is None or H < 20 or W < 30:
        return PlateReading(reconcile(), [], (W, H))
    y1, y2 = _row_band(bw)
    band_h = y2 - y1
    if band_h < 10:
        return PlateReading(reconcile(), [], (W, H))
    cols = (bw[y1:y2] > 0).sum(axis=0)
    nz = np.nonzero(cols)[0]
    if len(nz) < 10:
        return PlateReading(reconcile(), [], (W, H))
    x0, x1 = int(nz[0]), int(nz[-1]) + 1

    widths = [max(5, int(band_h * f)) for f in (0.18, 0.24, 0.30, 0.38, 0.48)]
    wins, xs = [], []
    for x in range(x0, x1, 2):
        for w in widths:
            if x + w > W:
                continue
            wins.append((x, y1, w, band_h))
            xs.append(x)
    if not wins:
        return PlateReading(reconcile(), [], (W, H))
    crops = [gray[y:y + h, x:x + w] for (x, y, w, h) in wins]
    from .ocr import featurize
    feats = np.stack([featurize(c) for c in crops])
    p_glyph = gm.predict_proba(feats)[:, 1]
    proba = model.proba(crops)
    classes = model.classes
    ar_idx = [i for i, c in enumerate(classes) if c in AR_LABEL_SET]
    lat_idx = [i for i, c in enumerate(classes) if c in LAT_LABEL_SET]
    ar_best = proba[:, ar_idx].max(axis=1)
    lat_best = proba[:, lat_idx].max(axis=1)

    # per column: pick the best window width
    labels: List[Optional[str]] = []
    script_votes = {"arabic": 0.0, "latin": 0.0}
    for x in range(x0, x1, 2):
        idxs = [i for i, (wx, _y, _w, _h) in enumerate(wins) if wx == x]
        if not idxs:
            labels.append(None)
            continue
        best_i, best_score = None, -1e9
        for i in idxs:
            if p_glyph[i] < blank_thr:
                continue
            use_ar = ar_best[i] >= lat_best[i]
            s = np.log(max(p_glyph[i], 1e-6)) + np.log(max(ar_best[i] if use_ar else lat_best[i], 1e-6))
            if s > best_score:
                best_i, best_score = i, s
        if best_i is None:
            labels.append(None)
            continue
        use_ar = ar_best[best_i] >= lat_best[best_i]
        idx = ar_idx if use_ar else lat_idx
        row_p = proba[best_i]
        bi = max(idx, key=lambda j: row_p[j])
        labels.append(classes[bi])
        script_votes["arabic" if use_ar else "latin"] += float(row_p[bi])

    # collapse repeats
    seq = []
    for lab in labels:
        if lab is None:
            continue
        if seq and seq[-1] == lab:
            continue
        seq.append(lab)
    if len(seq) < 4:
        return PlateReading(reconcile(), [], (W, H))

    digits = "".join(c for c in seq if c in set(ARABIC_DIGITS) | set(LATIN_DIGITS))
    letters = "".join(c for c in seq if c not in set(ARABIC_DIGITS) | set(LATIN_DIGITS))
    script = "arabic" if script_votes["arabic"] >= script_votes["latin"] else "latin"
    if script == "arabic" and letters:
        letters = normalise_arabic(letters[::-1])
    read = reconcile(ar_digits=digits if script == "arabic" else "",
                     ar_letters=letters if script == "arabic" else "",
                     lat_digits=digits if script == "latin" else "",
                     lat_letters=letters if script == "latin" else "",
                     conf_ar=0.5, conf_lat=0.5)
    info = [{"script": script, "digits": digits, "letters": letters, "k": len(seq),
             "y": y1, "height": band_h, "boxes": [], "chars": []}]
    return PlateReading(read, info, (W, H))
