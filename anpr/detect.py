"""Plate and vehicle detection.

Two plate backends:

* ``classical`` (default) - morphological black-hat + vertical edges + contour
  filtering, verified by the number of glyph-sized components inside the
  candidate. No model files, runs anywhere;
* ``yolo`` - any Ultralytics plate model, if the package is installed.

Vehicles are tracked as moving blobs from a background model; on a still image
the plate box is grown to a nominal vehicle box.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_tuple(self):
        return (self.x1, self.y1, self.x2, self.y2)

    def expand(self, fx: float, fy: float) -> "Box":
        cx, cy = self.center
        w, h = self.w * fx, self.h * fy
        return Box(int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2), self.score)


def iou(a: Box, b: Box) -> float:
    x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = a.w * a.h + b.w * b.h - inter
    return inter / float(union) if union > 0 else 0.0


def nms(boxes: List[Box], thr: float = 0.35) -> List[Box]:
    boxes = sorted(boxes, key=lambda b: -b.score)
    keep: List[Box] = []
    for b in boxes:
        if all(iou(b, k) < thr for k in keep):
            keep.append(b)
    return keep


def _glyph_count(gray: np.ndarray) -> int:
    """Rough count of character-sized components in a candidate crop."""
    h, w = gray.shape[:2]
    if h < 8 or w < 12:
        return 0
    scale = 64.0 / h
    g = cv2.resize(gray, (max(12, int(w * scale)), 64), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _lbl, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    cnt = 0
    for i in range(1, n):
        x, y, ww, hh, a = [int(v) for v in stats[i]]
        if 0.16 * 64 <= hh <= 0.95 * 64 and 2 <= ww <= 0.4 * g.shape[1] and a > 8:
            cnt += 1
    return cnt


def _bright_candidates(gray: np.ndarray, min_width: int) -> List[Box]:
    """Bright rectangular regions: the plate is a light rectangle on a dark car."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Box] = []
    H, W = gray.shape[:2]
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < min_width or h < 12 or w > 0.95 * W or h > 0.6 * H:
            continue
        ar = w / float(h)
        if not 1.5 <= ar <= 6.8:
            continue
        fill = cv2.contourArea(c) / float(w * h)
        if fill < 0.5:
            continue
        n_glyph = _glyph_count(gray[y:y + h, x:x + w])
        if n_glyph < 3:
            continue
        out.append(Box(x, y, x + w, y + h, min(1.0, n_glyph / 7.0) * min(1.0, fill)))
    return out


def detect_plates_classical(frame: np.ndarray, min_width: int = 40,
                            max_candidates: int = 12) -> List[Box]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    H, W = gray.shape[:2]
    gray = cv2.bilateralFilter(gray, 5, 75, 75)
    rect = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect)
    sobel = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    sobel = cv2.convertScaleAbs(sobel)
    grad = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX)
    combined = cv2.addWeighted(blackhat, 0.6, grad, 0.4, 0)
    _, th = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    close = cv2.morphologyEx(th, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)), iterations=2)
    contours, _ = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands: List[Box] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < min_width or h < 12:
            continue
        ar = w / float(h)
        if not 1.6 <= ar <= 6.5:
            continue
        if w > 0.95 * W or h > 0.5 * H:
            continue
        fill = cv2.contourArea(c) / float(w * h)
        if fill < 0.35:
            continue
        crop = gray[y:y + h, x:x + w]
        n_glyph = _glyph_count(crop)
        if n_glyph < 4:
            continue
        score = min(1.0, n_glyph / 7.0) * min(1.0, fill) * (1.0 - abs(ar - 2.6) / 6.0)
        cands.append(Box(x, y, x + w, y + h, score))
    cands = cands + _bright_candidates(gray, min_width)
    cands = nms(cands, 0.3)[:max_candidates]
    return cands


class YoloPlateDetector:
    def __init__(self, weights: str, conf: float = 0.25):
        from ultralytics import YOLO  # imported lazily
        self.model = YOLO(weights)
        self.conf = conf

    def __call__(self, frame: np.ndarray) -> List[Box]:
        res = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            out.append(Box(x1, y1, x2, y2, float(b.conf[0])))
        return out


def make_plate_detector(backend: str = "classical", weights: Optional[str] = None):
    if backend == "yolo":
        if not weights or not os.path.exists(weights):
            raise FileNotFoundError("--weights is required for the yolo backend")
        return YoloPlateDetector(weights)
    return detect_plates_classical


class MotionVehicleDetector:
    """Moving-vehicle boxes from a background model (gate-camera view)."""

    def __init__(self, min_area_frac: float = 0.004, history: int = 200):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=24,
                                                     detectShadows=False)
        self.min_area_frac = min_area_frac
        self.warm = 0

    def __call__(self, frame: np.ndarray) -> List[Box]:
        mask = self.bg.apply(frame)
        self.warm += 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        H, W = frame.shape[:2]
        out = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < self.min_area_frac * W * H:
                continue
            if w < 40 or h < 30:
                continue
            out.append(Box(x, y, x + w, y + h, min(1.0, (w * h) / (0.1 * W * H))))
        return out
