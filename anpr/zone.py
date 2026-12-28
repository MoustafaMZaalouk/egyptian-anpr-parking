"""Monitoring zone and gate-crossing logic."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class Zone:
    """Polygon (pixel coordinates) plates are read and tickets are issued in."""

    points: Sequence[Tuple[int, int]]
    name: str = "lot"

    def contains(self, pt: Tuple[float, float]) -> bool:
        poly = np.array(self.points, dtype=np.int32)
        return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0

    def draw(self, frame: np.ndarray, colour=(0, 200, 255), alpha: float = 0.12) -> None:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.array(self.points, np.int32)], colour)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.polylines(frame, [np.array(self.points, np.int32)], True, colour, 2)
        x, y = self.points[0]
        cv2.putText(frame, self.name, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, colour, 2, cv2.LINE_AA)

    @classmethod
    def from_normalised(cls, pts: Sequence[Tuple[float, float]], w: int, h: int,
                        name: str = "lot") -> "Zone":
        return cls([(int(x * w), int(y * h)) for x, y in pts], name)

    @classmethod
    def from_camera_config(cls, path: str, camera: str, w: int, h: int) -> "Zone":
        """Load a named camera's zone from config/cameras.json."""
        import json
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        cams = cfg.get("cameras", cfg)
        if camera not in cams:
            raise KeyError(f"camera {camera!r} not in {path}")
        cam = cams[camera]
        return cls.from_normalised([tuple(p) for p in cam["zone"]], w, h,
                                   name=cam.get("gate", camera))

    @classmethod
    def default(cls, w: int, h: int) -> "Zone":
        """The whole lower-middle band of a gate-camera view."""
        return cls.from_normalised([(0.04, 0.30), (0.96, 0.30), (0.96, 0.98), (0.04, 0.98)], w, h)


class ZoneState:
    """Debounced inside/outside state per track."""

    def __init__(self, zone: Zone, confirm_frames: int = 3):
        self.zone = zone
        self.confirm = confirm_frames
        self._counts = {}

    def update(self, track_id: int, pt: Tuple[float, float]) -> str:
        inside = self.zone.contains(pt)
        cnt = self._counts.get(track_id, 0)
        cnt = cnt + 1 if inside else cnt - 1
        cnt = max(-self.confirm, min(self.confirm, cnt))
        self._counts[track_id] = cnt
        if cnt >= self.confirm:
            return "inside"
        if cnt <= -self.confirm:
            return "outside"
        return "unknown"

    def forget(self, track_id: int) -> None:
        self._counts.pop(track_id, None)
