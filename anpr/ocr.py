"""Egyptian plate reading: band/field segmentation, constrained decoding.

Pipeline for one plate crop:

1. upscale + binarise;
2. split into horizontal bands (header band + one or two text bands);
3. drop the header band by decoding it and matching the words EGYPT / مصر;
4. split each text band into its two fields at the widest gap;
5. decode each field with the character set restricted to that field type
   (digits on the left, letters on the right) - the format constraint is what
   removes the 8/B, 5/S, 6/G and 0/D confusions that plain OCR gets wrong;
6. reconcile the Arabic band with the Latin band when a plate carries both.

Every crop keeps its per-character candidates, so the caller can annotate the
image and vote across frames.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .platespec import (
    ARABIC_DIGITS, AR_LETTERS, LAT_LETTERS, LATIN_DIGITS, PlateRead,
    normalise_arabic, reconcile,
)

GLYPH = 24
ARABIC_CLASSES = list(ARABIC_DIGITS) + list(AR_LETTERS)
LATIN_CLASSES = list(LATIN_DIGITS) + list(LAT_LETTERS)
CLASSES = ARABIC_CLASSES + LATIN_CLASSES

DIGIT_LABELS = set(ARABIC_DIGITS) | set(LATIN_DIGITS)
LETTER_LABELS = set(AR_LETTERS) | set(LAT_LETTERS)
AR_LABEL_SET = set(ARABIC_DIGITS) | set(AR_LETTERS)
LAT_LABEL_SET = set(LATIN_DIGITS) | set(LAT_LETTERS)

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "models", "chars.joblib")


def featurize(gray: np.ndarray) -> np.ndarray:
    """Normalised GLYPH x GLYPH ink image -> flat float32 vector."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return np.zeros(GLYPH * GLYPH, np.float32)
    # tighten to the ink so the classifier sees the glyph at a constant scale,
    # however generously the detector boxed it
    ink = gray < (int(gray.min()) + 0.55 * (int(gray.max()) - int(gray.min())) + 1)
    if ink.sum() > 3:
        ys, xs = np.where(ink)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        if y1 - y0 >= 2 and x1 - x0 >= 2:
            gray = gray[y0:y1, x0:x1]
            h, w = gray.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s), 255, np.uint8)
    y0 = (s - h) // 2
    x0 = (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = gray
    canvas = cv2.resize(canvas, (GLYPH, GLYPH), interpolation=cv2.INTER_AREA)
    x = 1.0 - canvas.astype(np.float32) / 255.0
    x = (x - x.mean()) / (x.std() + 1e-6)
    return x.reshape(-1)


class CharModel:
    """PCA + multinomial logistic regression over normalised glyphs."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or DEFAULT_MODEL
        self.classes: List[str] = []
        self.pca = None
        self.clf = None
        self.encoder = None
        self.meta: dict = {}
        if os.path.exists(self.path):
            import joblib
            blob = joblib.load(self.path)
            self.classes = list(blob["classes"])
            self.pca = blob["pca"]
            self.clf = blob["clf"]
            self.encoder = blob.get("encoder")
            self.meta = blob.get("meta", {})

    @property
    def available(self) -> bool:
        return self.clf is not None

    def proba(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(self.classes)), np.float32)
        X = np.stack([featurize(c) for c in crops])
        if self.pca is not None:
            X = self.pca.transform(X)
        proba = self.clf.predict_proba(X).astype(np.float32)
        # classes are integer-encoded in label order, so proba columns already
        # line up with self.classes
        return proba


# --------------------------------------------------------------------------- #
# segmentation
# --------------------------------------------------------------------------- #
def _plate_surface(img: np.ndarray) -> np.ndarray:
    """Crop to the bright plate surface, dropping the frame and dark surroundings.

    The plate is the largest bright area in the crop. Cutting to it removes the
    aluminium frame and the car body around it, which otherwise binarise as ink
    and glue themselves to the end characters.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return img
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    lo, hi = np.percentile(blur, 20), np.percentile(blur, 95)
    if hi - lo < 12:
        return img
    mask = (blur > lo + 0.55 * (hi - lo)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return img
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, ww, hh = [int(v) for v in stats[idx, :4]]
    if ww < 0.5 * w or hh < 0.4 * h:
        return img
    ix, iy = max(1, int(0.02 * ww)), max(1, int(0.03 * hh))
    x1, y1 = x + ix, y + iy
    x2, y2 = x + ww - ix, y + hh - iy
    if x2 - x1 < 12 or y2 - y1 < 8:
        return img
    return img[y1:y2, x1:x2]


def _prepare(img: np.ndarray, target_h: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    """Grey + binary ink mask for a plate crop, scaled to a fixed height."""
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return gray, np.zeros_like(gray)
    scale = target_h / float(h)
    gray = cv2.resize(gray, (max(8, int(round(w * scale))), target_h), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = float((bw > 0).mean())
    if ink < 0.008 or ink > 0.42:                    # Otsu failed: low-contrast crop
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 10)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # the aluminium frame sits on the crop border; clear a proportional margin
    my = max(3, int(0.035 * bw.shape[0]))
    mx = max(3, int(0.020 * bw.shape[1]))
    bw[:my, :] = 0
    bw[-my:, :] = 0
    bw[:, :mx] = 0
    bw[:, -mx:] = 0
    # remove rules that run almost the whole way across (frame lines, the
    # coloured header band); no glyph stroke does that
    row_frac = (bw > 0).mean(axis=1)
    bw[row_frac > 0.55] = 0
    col_frac = (bw > 0).mean(axis=0)
    bw[:, col_frac > 0.55] = 0
    # the bright aluminium frame is one big component touching the crop border
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    H2, W2 = bw.shape[:2]
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if a < 0.02 * H2 * W2:
            continue
        borders = int(x <= 2) + int(y <= 2) + int(x + w >= W2 - 2) + int(y + h >= H2 - 2)
        if borders >= 2 and (h > 0.7 * H2 or w > 0.7 * W2):
            bw[lbl == i] = 0
    return gray, bw


def _char_candidates(bw: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Connected components that could be a character.

    Anything taller than half the crop (the frame, the colour band) or tiny
    (noise, dots) is dropped; dots are re-attached to their letter afterwards.
    """
    H, W = bw.shape[:2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    bodies, dots = [], []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if h < 0.06 * H or h > 0.52 * H:
            continue
        if w < 2 or w > 0.40 * W:
            continue
        if a < max(6, int(0.0004 * H * W)):
            continue
        touches = x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2
        if touches and (h > 0.55 * H or w > 0.55 * W):
            continue
        bodies.append((x, y, w, h, a))
    if not bodies:
        return []
    max_h = max(b[3] for b in bodies)
    keep = [b for b in bodies if b[3] >= 0.40 * max_h]
    small = [b for b in bodies if b[3] < 0.40 * max_h]
    boxes = [[b[0], b[1], b[2], b[3]] for b in keep]
    for s in small:                                   # dots, hamza, diacritics
        sx, sy, sw, sh = s[0], s[1], s[2], s[3]
        scx = sx + sw / 2.0
        best, bestd = None, 1e9
        for b in boxes:
            bx, by, bw_, bh = b
            if bx - bw_ <= scx <= bx + 2 * bw_:
                d = abs((by + bh) - sy) if sy > by else abs(by - (sy + sh))
                if d < bestd:
                    best, bestd = b, d
        if best is not None and bestd <= 0.45 * max_h:
            x1 = min(best[0], sx)
            y1 = min(best[1], sy)
            x2 = max(best[0] + best[2], sx + sw)
            y2 = max(best[1] + best[3], sy + sh)
            best[0], best[1], best[2], best[3] = x1, y1, x2 - x1, y2 - y1
    # split glyphs that touch each other
    widths = sorted(b[2] for b in boxes)
    med = widths[len(widths) // 2] if widths else 0
    out: List[Tuple[int, int, int, int]] = []
    for b in sorted(boxes, key=lambda t: t[0]):
        k = int(round(b[2] / med)) if med else 1
        if k >= 2 and b[2] > 1.6 * med:
            step = b[2] / float(k)
            for j in range(k):
                out.append((int(b[0] + j * step), b[1], int(step), b[3]))
        else:
            out.append((b[0], b[1], b[2], b[3]))
    return out


def segment_line(band_bw: np.ndarray, y_off: int = 0) -> List[Tuple[int, int, int, int]]:
    """Split one text row into glyph segments at the ink valleys.

    Column projection is used instead of connected components: on a worn plate
    the frame, the bolts and JPEG noise become components, while the glyphs of a
    registration row are always separated by clean vertical gaps.
    """
    H, W = band_bw.shape[:2]
    col = (band_bw > 0).sum(axis=0).astype(np.float32)
    col = np.convolve(col, np.ones(3) / 3.0, mode="same")
    ink = col > max(1.0, 0.05 * H)
    segs: List[List[int]] = []
    start = None
    for x, v in enumerate(ink):
        if v and start is None:
            start = x
        elif not v and start is not None:
            segs.append([start, x])
            start = None
    if start is not None:
        segs.append([start, W])
    merged: List[List[int]] = []
    for sg in segs:
        if merged and sg[0] - merged[-1][1] <= max(1, int(0.012 * H)):
            merged[-1][1] = sg[1]
        else:
            merged.append(list(sg))
    boxes = []
    for x1, x2 in merged:
        sub = band_bw[:, x1:x2]
        rows = np.where((sub > 0).sum(axis=1) > 0)[0]
        if len(rows) == 0:
            continue
        boxes.append((x1, y_off + int(rows[0]), x2 - x1, int(rows[-1] - rows[0] + 1)))
    return boxes


def _split_wide(boxes, bw_band: np.ndarray, y_off: int):
    """Split any final box that is clearly two glyphs wide."""
    if not boxes:
        return boxes
    widths = sorted(b[2] for b in boxes)
    med = widths[len(widths) // 2]
    out = []
    for (x, y, w, h) in boxes:
        k = int(round(w / med)) if med else 1
        if k >= 2 and w > 1.55 * med:
            col = (bw_band[:, x:x + w] > 0).sum(axis=0).astype(np.float32)
            step = w / float(k)
            cuts = [0]
            for j in range(1, k):
                lo = int(j * step - 0.25 * step)
                hi = int(j * step + 0.25 * step)
                lo = max(1, min(lo, w - 2))
                hi = max(lo + 1, min(hi, w - 1))
                cuts.append(lo + int(np.argmin(col[lo:hi])))
            cuts.append(w)
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a >= 2:
                    out.append((x + a, y, b - a, h))
        else:
            out.append((x, y, w, h))
    return out


def _merge_to_count(boxes: List[Tuple[int, int, int, int]], k: int) -> List[Tuple[int, int, int, int]]:
    """Merge neighbouring segments until exactly k remain, closest gaps first."""
    boxes = list(boxes)
    while len(boxes) > k:
        gaps = []
        for i in range(len(boxes) - 1):
            gaps.append((boxes[i + 1][0] - (boxes[i][0] + boxes[i][2]), i))
        if not gaps:
            break
        _, i = min(gaps)
        a, b = boxes[i], boxes[i + 1]
        x1 = min(a[0], b[0])
        y1 = min(a[1], b[1])
        x2 = max(a[0] + a[2], b[0] + b[2])
        y2 = max(a[1] + a[3], b[1] + b[3])
        boxes[i:i + 2] = [(x1, y1, x2 - x1, y2 - y1)]
    return boxes


def _group_lines(boxes: Sequence[Tuple[int, int, int, int]]) -> List[List[Tuple[int, int, int, int]]]:
    """Cluster character boxes into text lines by vertical overlap."""
    if not boxes:
        return []
    med_h = float(np.median([b[3] for b in boxes]))
    lines: List[List[Tuple[int, int, int, int]]] = []
    for b in sorted(boxes, key=lambda t: t[1] + t[3] / 2.0):
        cy = b[1] + b[3] / 2.0
        placed = False
        for line in lines:
            lcy = np.mean([c[1] + c[3] / 2.0 for c in line])
            if abs(cy - lcy) <= 0.45 * med_h:
                line.append(b)
                placed = True
                break
        if not placed:
            lines.append([b])
    return [sorted(l, key=lambda t: t[0]) for l in lines]


def _split_fields(boxes: Sequence[Tuple[int, int, int, int]], width: int) -> int:
    """Index of the first box of the right-hand field (digits | letters)."""
    if len(boxes) < 3:
        return len(boxes)
    gaps = []
    for i in range(len(boxes) - 1):
        gap = boxes[i + 1][0] - (boxes[i][0] + boxes[i][2])
        left = i + 1
        right = len(boxes) - left
        if left >= 1 and right >= 2:
            gaps.append((gap, i))
    if not gaps:
        return len(boxes)
    gap, idx = max(gaps)
    if gap < 0.03 * width:
        return len(boxes)
    return idx + 1


def _decode(boxes, crops, model: CharModel, allowed: set) -> Tuple[str, float, List[dict]]:
    if not boxes:
        return "", 0.0, []
    proba = model.proba(crops)
    text = []
    confs = []
    detail = []
    for (box, row) in zip(boxes, proba):
        idx = [i for i, c in enumerate(model.classes) if c in allowed]
        if not idx:
            idx = list(range(len(model.classes)))
        best = max(idx, key=lambda i: row[i])
        label = model.classes[best]
        text.append(label)
        confs.append(float(row[best]))
        order = sorted(idx, key=lambda i: -row[i])[:3]
        detail.append({
            "box": list(box),
            "label": label,
            "conf": round(float(row[best]), 4),
            "top3": [(model.classes[i], round(float(row[i]), 4)) for i in order],
        })
    conf = float(np.mean(confs)) if confs else 0.0
    return "".join(text), conf, detail


FORMAT_COUNTS = ((3, 3), (4, 2), (4, 3))


def _decode_line(boxes, crops, model: CharModel, script: str, width: int):
    """Decode one text line with the plate-format constraint.

    The number of digits and letters is fixed by the governorate layout, and the
    digits sit on the left of the letters, so every allowed (digits, letters)
    split is scored and the best one wins. Restricting each field to its own
    character set is what removes the 8/B, 5/S, 6/G and 0/D confusions.
    """
    n = len(boxes)
    if n == 0:
        return "", "", 0.0, [], []
    proba = model.proba(crops)
    classes = model.classes
    if script == "arabic":
        d_idx = [i for i, c in enumerate(classes) if c in set(ARABIC_DIGITS)]
        l_idx = [i for i, c in enumerate(classes) if c in set(AR_LETTERS)]
    else:
        d_idx = [i for i, c in enumerate(classes) if c in set(LATIN_DIGITS)]
        l_idx = [i for i, c in enumerate(classes) if c in set(LAT_LETTERS)]
    if not d_idx or not l_idx:
        return "", "", 0.0, [], []

    # drop the least confident boxes if segmentation over-produced
    order = list(range(n))
    if n > 7:
        conf = [float(proba[i, :].max()) for i in range(n)]
        keep = sorted(order, key=lambda i: -conf[i])[:7]
        keep.sort()
        boxes = [boxes[i] for i in keep]
        crops = [crops[i] for i in keep]
        proba = proba[keep]
        order = list(range(len(boxes)))
        n = len(boxes)

    med_w = float(np.median([b[2] for b in boxes])) or 1.0
    best = None
    for nd, nl in FORMAT_COUNTS:
        if nd + nl != n:
            continue
        score = 0.0
        for i in range(nd):
            score += float(np.log(proba[i, d_idx].max() + 1e-9))
        for i in range(nd, n):
            score += float(np.log(proba[i, l_idx].max() + 1e-9))
        # the field divider is the widest gap on the row: use it as evidence
        if 0 < nd < n:
            gap = boxes[nd][0] - (boxes[nd - 1][0] + boxes[nd - 1][2])
            score += 2.5 * min(2.0, gap / med_w)
        if best is None or score > best[0]:
            best = (score, nd)
    if best is None:
        nd = _split_fields(boxes, width)
    else:
        nd = best[1]

    detail, digits, letters, confs = [], [], [], []
    for i, box in enumerate(boxes):
        idx = d_idx if i < nd else l_idx
        row = proba[i]
        bi = max(idx, key=lambda j: row[j])
        label = classes[bi]
        confs.append(float(row[bi]))
        top3 = sorted(idx, key=lambda j: -row[j])[:3]
        detail.append({"box": list(box), "label": label,
                       "conf": round(float(row[bi]), 4),
                       "field": "digits" if i < nd else "letters",
                       "top3": [(classes[j], round(float(row[j]), 4)) for j in top3]})
        (digits if i < nd else letters).append(label)
    conf = float(np.mean(confs)) if confs else 0.0
    return "".join(digits), "".join(letters), conf, detail, boxes


def _looks_like_header(text_ar: str, text_lat: str) -> bool:
    if "EGYP" in text_lat.upper() or "EGYPT" in text_lat.upper():
        return True
    if "مصر" in text_ar:
        return True
    return False


@dataclass
class PlateReading:
    read: PlateRead
    bands: List[dict] = field(default_factory=list)
    plate_size: Tuple[int, int] = (0, 0)

    def to_dict(self) -> dict:
        d = self.read.to_dict()
        d["bands"] = self.bands
        return d


def read_plate(img: np.ndarray, model: CharModel) -> PlateReading:
    """Read one plate crop. Returns a reconciled PlateRead plus line detail."""
    if not model.available:
        raise RuntimeError(
            "no character model at %s - run tools/train_chars.py first" % model.path
        )
    gray, bw = _prepare(img)
    H, W = gray.shape[:2]
    # Locate the registration row from glyph-sized components: the header text
    # is roughly half the height of the registration characters, so a height
    # filter isolates the row without relying on projection clean-up.
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    glyphs = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if h < 0.22 * H or h > 0.62 * H or w < 2 or w > 0.35 * W:
            continue
        if a < max(8, int(0.0008 * H * W)):
            continue
        glyphs.append((x, y, w, h, a))
    if not glyphs:
        return PlateReading(reconcile(), [], (W, H))
    med_h = float(np.median([g[3] for g in glyphs]))
    centers = np.array([g[1] + g[3] / 2.0 for g in glyphs])
    # densest vertical cluster = the row
    best_c, best_n = float(np.median(centers)), -1
    for c in centers:
        cnt = int((np.abs(centers - c) <= 0.45 * med_h).sum())
        if cnt > best_n:
            best_c, best_n = float(c), cnt
    cluster = [g for g in glyphs if abs((g[1] + g[3] / 2.0) - best_c) <= 0.45 * med_h]
    y1 = max(0, min(g[1] for g in cluster) - 2)
    y2 = min(H, max(g[1] + g[3] for g in cluster) + 2)
    merged_bands = [(y1, y2)]
    tallest = max(b[1] - b[0] for b in merged_bands)

    ar_digits = ar_letters = lat_digits = lat_letters = ""
    conf_ar = conf_lat = 0.0
    line_info: List[dict] = []
    for (y1, y2) in merged_bands:
        if (y2 - y1) < 0.55 * tallest:
            continue
        segs = segment_line(bw[y1:y2], y1)
        if len(segs) < 3:
            continue
        best = None
        for k in (7, 6, 5, 8):
            if len(segs) < k:
                continue
            boxes = _merge_to_count(segs, k)
            boxes = _split_wide(boxes, bw[y1:y2], y1)
            crops = [gray[b[1]:b[1] + b[3], b[0]:b[0] + b[2]] for b in boxes]
            free_text, free_conf, _ = _decode(boxes, crops, model, AR_LABEL_SET | LAT_LABEL_SET)
            lat_free = "".join(c for c in free_text if c in LAT_LABEL_SET)
            ar_free = "".join(c for c in free_text if c in AR_LABEL_SET)
            if _looks_like_header(ar_free, lat_free):
                continue
            ar_score = sum(1 for c in free_text if c in AR_LABEL_SET)
            lat_score = sum(1 for c in free_text if c in LAT_LABEL_SET)
            script = "arabic" if ar_score >= lat_score else "latin"
            d_text, l_text, line_conf, detail, used = _decode_line(boxes, crops, model, script, W)
            score = line_conf - 0.02 * abs(k - 6)
            if best is None or score > best[0]:
                best = (score, k, script, d_text, l_text, line_conf, detail, used)
        if best is None:
            continue
        _, k, script, d_text, l_text, line_conf, detail, used = best
        if script == "arabic":
            if d_text and not ar_digits:
                ar_digits, conf_ar = d_text, max(conf_ar, line_conf)
            if l_text and not ar_letters:
                ar_letters, conf_ar = l_text, max(conf_ar, line_conf)
        else:
            if d_text and not lat_digits:
                lat_digits, conf_lat = d_text, max(conf_lat, line_conf)
            if l_text and not lat_letters:
                lat_letters, conf_lat = l_text, max(conf_lat, line_conf)
        line_info.append({
            "script": script, "digits": d_text, "letters": l_text, "k": k,
            "y": int(y1), "height": int(y2 - y1),
            "boxes": [list(x) for x in used],
            "chars": detail,
        })

    if ar_letters:
        ar_letters = normalise_arabic(ar_letters[::-1])
    read = reconcile(ar_digits=ar_digits, ar_letters=ar_letters,
                     lat_digits=lat_digits, lat_letters=lat_letters,
                     conf_ar=conf_ar, conf_lat=conf_lat)
    return PlateReading(read, line_info, (W, H))
