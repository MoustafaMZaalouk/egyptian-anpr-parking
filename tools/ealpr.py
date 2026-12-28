"""Helpers for the EALPR benchmark dataset (Youssef et al., ACIRS 2022).

The dataset ships: vehicle images + YOLO plate boxes, rectified plate crops,
and per-character crops whose file names carry the character and its index.
The zip mangles non-ASCII file names into ``#Uxxxx`` escapes, which is decoded
here.
"""
from __future__ import annotations

import glob
import os
import re
from collections import defaultdict

import cv2
import numpy as np

CHAR_RE = re.compile(r"(\d+)_license_plate_(\d+)-(.+)-(\d+)\.png$")
ESC_RE = re.compile(r"#U([0-9A-Fa-f]{4})")


def _decode_char(token: str) -> str:
    m = ESC_RE.search(token)
    if m:
        return chr(int(m.group(1), 16))
    return token


def _read_gray(path: str) -> np.ndarray | None:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        gray = (rgb * alpha + 255.0 * (1 - alpha)).mean(axis=2)
        return np.clip(gray, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def load_chars(root: str):
    """[(image_no, plate_no, index, label, gray)]"""
    out = []
    pattern = os.path.join(root, "EALPR- LP characters dataset", "Characters", "*.png")
    for p in sorted(glob.glob(pattern)):
        m = CHAR_RE.search(os.path.basename(p))
        if not m:
            continue
        gray = _read_gray(p)
        if gray is None:
            continue
        out.append((int(m.group(1)), int(m.group(2)), int(m.group(4)),
                    _decode_char(m.group(3)), gray))
    return out


def plate_strings(root: str, order: str = "index"):
    """Ground-truth plate string per (image, plate).

    ``order='index'`` uses the annotation index (reading order as annotated);
    ``order='rtl'`` is the same reversed.
    """
    grouped = defaultdict(list)
    for img_no, plate_no, idx, label, _ in load_chars(root):
        grouped[(img_no, plate_no)].append((idx, label))
    out = {}
    for key, items in grouped.items():
        items.sort(key=lambda t: t[0])
        s = "".join(c for _, c in items)
        out[key] = s[::-1] if order == "rtl" else s
    return out


def vehicle_boxes(root: str):
    """{image_no: [(cx, cy, w, h)]} normalised YOLO plate boxes."""
    lab_dir = os.path.join(root, "EALPR Vechicles dataset", "Vehicles Labeling")
    out = {}
    for p in sorted(glob.glob(os.path.join(lab_dir, "*.txt"))):
        key = os.path.splitext(os.path.basename(p))[0]
        try:
            img_no = int(key)
        except ValueError:
            continue
        rows = []
        for line in open(p, encoding="utf-8", errors="ignore"):
            parts = line.split()
            if len(parts) >= 5:
                rows.append(tuple(float(x) for x in parts[1:5]))
        out[img_no] = rows
    return out


def vehicle_images(root: str):
    img_dir = os.path.join(root, "EALPR Vechicles dataset", "Vehicles")
    out = {}
    for p in sorted(glob.glob(os.path.join(img_dir, "*"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            out[int(stem)] = p
        except ValueError:
            continue
    return out


def plate_crops(root: str):
    """{(image_no, plate_no): path}"""
    out = {}
    pattern = os.path.join(root, "EALPR- Plates dataset", "*.png")
    for p in sorted(glob.glob(pattern)):
        m = re.search(r"(\d+)_license_plate_(\d+)\.png$", os.path.basename(p))
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = p
    return out


def gt_plates(root: str):
    """Ground truth per (image, plate): LTR string, fields and character boxes.

    The per-character label files give class ids; the character crops give the
    character and its exact pixel size. Matching each label row to the crop with
    the same pixel size recovers the class-id -> character table, which then
    orders the plate left-to-right.
    """
    from collections import Counter
    from PIL import Image

    chars = load_chars(root)
    by_plate = defaultdict(list)
    for img_no, plate_no, idx, label, gray in chars:
        by_plate[(img_no, plate_no)].append((label, gray.shape[1], gray.shape[0]))

    lab_dir = os.path.join(root, "EALPR- LP characters dataset", "Characters Labeling")
    sizes = {}
    for p in sorted(glob.glob(os.path.join(lab_dir, "*.txt"))):
        m = re.search(r"(\d+)_license_plate_(\d+)\.txt$", os.path.basename(p))
        if not m:
            continue
        key = (int(m.group(1)), int(m.group(2)))
        rows = []
        for line in open(p, encoding="utf-8", errors="ignore"):
            parts = line.split()
            if len(parts) >= 5:
                rows.append((int(float(parts[0])), float(parts[1]), float(parts[2]),
                             float(parts[3]), float(parts[4])))
        sizes[key] = rows

    votes = defaultdict(Counter)
    for key, rows in sizes.items():
        crops = by_plate.get(key, [])
        if not crops:
            continue
        pw, ph = _plate_size(root, key)
        if not pw:
            continue
        pool = list(crops)
        for cls, cx, cy, w, h in rows:
            want = (round(w * pw), round(h * ph))
            hit = None
            for c in pool:
                if abs(c[1] - want[0]) <= 1 and abs(c[2] - want[1]) <= 1:
                    hit = c
                    break
            if hit:
                votes[cls][hit[0]] += 1
                pool.remove(hit)
    cls2char = {c: v.most_common(1)[0][0] for c, v in votes.items() if v}

    out = {}
    for key, rows in sizes.items():
        pw, ph = _plate_size(root, key)
        if not pw:
            continue
        items = []
        for cls, cx, cy, w, h in rows:
            ch = cls2char.get(cls)
            if not ch:
                continue
            items.append((cx, cy, w, h, ch))
        items.sort(key=lambda t: t[0])
        s = "".join(t[4] for t in items)
        digits = "".join(c for c in s if c in "٠١٢٣٤٥٦٧٨٩")
        letters = "".join(c for c in s if c not in "٠١٢٣٤٥٦٧٨٩")
        out[key] = {
            "ltr": s, "digits": digits, "letters": letters,
            "boxes": [(int((t[0] - t[2] / 2) * pw), int((t[1] - t[3] / 2) * ph),
                       int(t[2] * pw), int(t[3] * ph), t[4]) for t in items],
            "size": (pw, ph),
        }
    return out


def _plate_size(root: str, key):
    from PIL import Image
    p = os.path.join(root, "EALPR- Plates dataset", f"{key[0]:04d}_license_plate_{key[1]}.png")
    if not os.path.exists(p):
        p2 = glob.glob(os.path.join(root, "EALPR- Plates dataset", f"*{key[0]}*_license_plate_{key[1]}.png"))
        if not p2:
            return (0, 0)
        p = p2[0]
    try:
        return Image.open(p).size
    except Exception:
        return (0, 0)
