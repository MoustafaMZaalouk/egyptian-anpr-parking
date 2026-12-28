"""Render the demo clip: a gate camera watching cars with Egyptian plates.

The scene is synthetic (asphalt, boom barrier, cars drawn in code) but the
plates are rendered from the real Egyptian layout and glyph set. Every car has
a scripted entry, a pause at the gate and an exit, so the pipeline can be scored
against known ground truth.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_plate import render_plate  # noqa: E402

W, H, FPS = 1280, 720, 25

CARS = [
    ("3945", "طبج", "private", 0.5),
    ("8432", "مسط", "taxi", 4.0),
    ("1287", "سمن", "private", 7.5),
    ("6743", "سص", "truck", 11.0),
    ("5120", "قفل", "private", 14.5),
    ("2056", "عدر", "bus", 18.0),
]


def background(seed=3):
    rng = np.random.default_rng(seed)
    base = np.full((H, W, 3), 58, np.uint8)
    noise = rng.normal(0, 16, (H, W, 1)).repeat(3, axis=2)
    base = np.clip(base + noise, 0, 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    # lane markings converging to a vanishing point
    vp = (W // 2, 250)
    for x0 in (-260, 200, 700, 1160, 1560):
        cv2.line(base, (x0, H), vp, (215, 215, 205), 6)
    cv2.line(base, (0, 300), (W, 300), (200, 200, 190), 4)
    # wall + sign at the top
    cv2.rectangle(base, (0, 0), (W, 250), (72, 70, 68), -1)
    for x in range(0, W, 90):
        cv2.line(base, (x, 0), (x, 250), (60, 58, 56), 2)
    cv2.rectangle(base, (560, 60), (720, 200), (35, 120, 200), -1)
    cv2.putText(base, "P", (600, 175), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (250, 250, 250), 12)
    # boom barrier
    cv2.rectangle(base, (980, 240), (1010, 560), (90, 90, 95), -1)
    for i in range(0, 300, 40):
        cv2.rectangle(base, (1000, 300 + i), (1270, 330 + i), (240, 240, 240) if i % 80 else (200, 60, 60), -1)
    return base


def draw_car(frame, cx, cy, scale, plate_img, seed=0):
    """Simple front view of a car with its plate on the bumper."""
    bw = int(430 * scale)
    bh = int(240 * scale)
    x1, y1 = int(cx - bw / 2), int(cy - bh)
    x2, y2 = x1 + bw, y1 + bh
    body = (40, 45, 55)
    cv2.rectangle(frame, (x1, y1 + int(0.35 * bh)), (x2, y2), body, -1)
    cv2.rectangle(frame, (x1 + int(0.10 * bw), y1), (x2 - int(0.10 * bw), y1 + int(0.42 * bh)),
                  body, -1)
    # windshield
    cv2.rectangle(frame, (x1 + int(0.14 * bw), y1 + int(0.06 * bh)),
                  (x2 - int(0.14 * bw), y1 + int(0.36 * bh)), (120, 140, 155), -1)
    # lights
    r = max(2, int(14 * scale))
    cv2.circle(frame, (x1 + int(0.12 * bw), y2 - int(0.22 * bh)), r, (200, 230, 250), -1)
    cv2.circle(frame, (x2 - int(0.12 * bw), y2 - int(0.22 * bh)), r, (200, 230, 250), -1)
    # plate on the bumper
    pw = int(230 * scale)
    ph = int(pw * plate_img.shape[0] / plate_img.shape[1])
    px = int(cx - pw / 2)
    py = int(y2 - ph - int(8 * scale))
    px = max(0, min(px, W - pw - 1))
    py = max(0, min(py, H - ph - 46))
    if pw > 12 and ph > 6:
        small = cv2.resize(plate_img, (pw, ph), interpolation=cv2.INTER_AREA)
        frame[py:py + ph, px:px + pw] = small
    return (px, py, pw, ph)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "demo"
    os.makedirs(out_dir, exist_ok=True)
    bg = background()
    vw = cv2.VideoWriter(os.path.join(out_dir, "gate_camera.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    truth = []
    total = int(26 * FPS)
    plates = {}
    for i, (digits, letters, cat, _t) in enumerate(CARS):
        plates[i] = render_plate(digits, letters, cat, international=(i == 2), seed=i + 1)
        truth.append({"car": i, "digits": digits, "letters": letters,
                      "latin": f"{digits}-{''.join(__import__('anpr.platespec', fromlist=['x']).AR_TO_LAT[c] for c in letters)}",
                      "category": cat})
    for f in range(total):
        t = f / FPS
        frame = bg.copy()
        rng = np.random.default_rng(f)
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
        active = []
        for i, (digits, letters, cat, t0) in enumerate(CARS):
            dt = t - t0
            if dt < 0 or dt > 8.5:
                continue
            if dt < 2.2:                       # approach
                p = dt / 2.2
                cy = int(760 - p * 300)
                cx = int(W * (0.30 + 0.10 * p)) if i % 2 == 0 else int(W * (0.55 - 0.06 * p))
            elif dt < 3.6:                     # pause at the gate
                cy = 460
                cx = int(W * 0.40) if i % 2 == 0 else int(W * 0.49)
            else:                              # drive into the lot
                p = (dt - 3.6) / 4.9
                cy = int(460 - p * 300)
                cx = int(W * 0.40) if i % 2 == 0 else int(W * 0.49)
            scale = 0.55 + 0.55 * min(1.0, (cy - 120) / 640.0)
            active.append((cy, cx, scale, i))
        for (cy, cx, scale, i) in sorted(active, key=lambda a: a[0]):
            draw_car(frame, cx, cy, scale, plates[i], seed=i)
        cv2.rectangle(frame, (0, H - 38), (W, H), (15, 15, 15), -1)
        cv2.putText(frame, f"CAM-01 GATE IN   {26 + f // FPS:02d}:{f % FPS:02d}   "
                    f"{__import__('datetime').datetime(2026, 12, 27, 17, 30, 0).strftime('%Y-%m-%d')}",
                    (12, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        vw.write(frame)
    vw.release()
    with open(os.path.join(out_dir, "truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth, fh, indent=2, ensure_ascii=False)
    print("wrote", os.path.join(out_dir, "gate_camera.mp4"), total, "frames")


if __name__ == "__main__":
    main()
