"""Plate reading built on the learned glyph segmenter."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .ocr import (ARABIC_DIGITS, AR_LETTERS, AR_LABEL_SET, LAT_LETTERS, LATIN_DIGITS,
                  LAT_LABEL_SET, CharModel, PlateReading, _decode, _decode_line,
                  _looks_like_header, _merge_to_count, normalise_arabic)
from .platespec import PlateRead, reconcile
from .segment import segment_glyphs


def read_plate_seg(img: np.ndarray, model: CharModel, min_score: float = 0.62) -> PlateReading:
    boxes, (W, H) = segment_glyphs(img, min_score=min_score)
    if len(boxes) < 3:
        return PlateReading(reconcile(), [], (W, H))
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sx = gray.shape[1] / float(W) if W else 1.0
    sy = gray.shape[0] / float(H) if H else 1.0
    boxes = [(int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)) for b in boxes]
    # drop weak segments (noise, frame fragments) before fitting the format
    crops_all = [gray[b[1]:b[1] + b[3], b[0]:b[0] + b[2]] for b in boxes]
    proba = model.proba(crops_all)
    keep_conf = proba.max(axis=1)
    widths = np.array([b[2] for b in boxes], dtype=float)
    med_w = float(np.median(widths)) if len(widths) else 0.0
    filtered = [b for b, c, w in zip(boxes, keep_conf, widths)
                if c >= 0.30 and w >= 0.55 * med_w]
    if len(filtered) < 3:
        filtered = boxes
    if len(filtered) > 7:
        ranked = sorted(zip(filtered, [proba[boxes.index(b)].max() for b in filtered]),
                        key=lambda t: -t[1])[:7]
        filtered = sorted([b for b, _ in ranked], key=lambda b: b[0])
    boxes = filtered
    # the field divider is the widest gap on the row: split there, then fit each
    # field to its legal count independently, so an extra digit cannot shift the
    # letters and vice versa
    gaps = [(boxes[i + 1][0] - (boxes[i][0] + boxes[i][2]), i + 1)
            for i in range(len(boxes) - 1)]
    split = max(gaps)[1] if gaps else len(boxes)
    best = None
    for nd, nl in ((4, 3), (3, 3), (4, 2)):
        if split < 1 or split > len(boxes) - 1:
            if len(boxes) < nd + nl:
                continue
            split_i = nd
        else:
            split_i = split
        left = _merge_to_count(list(boxes[:split_i]), nd)
        right = _merge_to_count(list(boxes[split_i:]), nl)
        if len(left) != nd or len(right) != nl:
            continue
        merged = left + right
        crops = [gray[b[1]:b[1] + b[3], b[0]:b[0] + b[2]] for b in merged]
        free_text, free_conf, _ = _decode(merged, crops, model, AR_LABEL_SET | LAT_LABEL_SET)
        lat_free = "".join(c for c in free_text if c in LAT_LABEL_SET)
        ar_free = "".join(c for c in free_text if c in AR_LABEL_SET)
        if _looks_like_header(ar_free, lat_free):
            continue
        script = "arabic" if sum(1 for c in free_text if c in AR_LABEL_SET) >= \
            sum(1 for c in free_text if c in LAT_LABEL_SET) else "latin"
        digits, letters, conf, detail, used = _decode_line(merged, crops, model, script, gray.shape[1])
        score = conf
        if best is None or score > best[0]:
            best = (score, digits, letters, conf, detail, used, script)
    if best is None:
        return PlateReading(reconcile(), [], (W, H))
    _, digits, letters, conf, detail, used, script = best
    if script == "arabic" and letters:
        letters = normalise_arabic(letters[::-1])
    read = reconcile(ar_digits=digits if script == "arabic" else "",
                     ar_letters=letters if script == "arabic" else "",
                     lat_digits=digits if script == "latin" else "",
                     lat_letters=letters if script == "latin" else "",
                     conf_ar=conf if script == "arabic" else 0.0,
                     conf_lat=conf if script == "latin" else 0.0)
    info = [{"script": script, "digits": digits, "letters": letters, "k": len(used),
             "y": used[0][1] if used else 0, "height": used[0][3] if used else 0,
             "boxes": [list(b) for b in used], "chars": detail}]
    return PlateReading(read, info, (W, H))
