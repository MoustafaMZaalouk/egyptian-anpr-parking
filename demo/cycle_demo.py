"""Entry -> exit demo on the two real photos of one car.

    python demo/cycle_demo.py --photo data/own-photos/front.jpg

The camera view is cut from the front photo (the garage framing the plate was
photographed in). The car is fed in as "arriving", then driven up to the camera
(scaled about a point near the horizon) so its plate crosses the bottom edge of
the monitoring zone, with exit timestamps 160 minutes later so the tariff engine
has a real elapsed time to bill. Both stills come from one photo; the elapsed
time is simulated, the plate reads and the fee arithmetic are not.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from anpr.ocr import CharModel  # noqa: E402
from anpr.pipeline import ParkingPipeline  # noqa: E402
from anpr.store import Store  # noqa: E402
from anpr.tariff import Tariff  # noqa: E402
from anpr.zone import Zone  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", required=True)
    ap.add_argument("--out", default="demo/out/cycle")
    ap.add_argument("--camera-config", default=os.path.join(ROOT, "config", "cameras.json"))
    ap.add_argument("--camera", default="gate-1-front")
    ap.add_argument("--weights", default="")
    ap.add_argument("--stay-minutes", type=float, default=160.0)
    args = ap.parse_args()

    img = cv2.imread(args.photo)
    if img is None:
        raise SystemExit(f"cannot read {args.photo}")
    h0, w0 = img.shape[:2]
    frame = img[int(0.36 * h0):int(1.0 * h0), int(0.04 * w0):int(0.80 * w0)]
    h, w = frame.shape[:2]

    os.makedirs(args.out, exist_ok=True)
    db = os.path.join(args.out, "parking.db")
    if os.path.exists(db):
        os.remove(db)
    store = Store(db)
    tariff = Tariff.load(os.path.join(ROOT, "config", "tariff.json"))
    model = CharModel(os.path.join(ROOT, "models", "chars.joblib"))
    zone = Zone.from_camera_config(args.camera_config, args.camera, w, h)
    print("zone points", zone.points, "frame", w, "x", h)

    import json
    cam = json.load(open(args.camera_config, encoding="utf-8"))["cameras"][args.camera]
    pipe = ParkingPipeline(model, tariff, store, zone, min_reads=3, min_agreement=0.55,
                           detector_backend="yolo" if args.weights else "classical",
                           weights=args.weights or None, read_every=1,
                           exit_mode=cam.get("exit_mode", "second_read"))

    entry_ts = datetime.now().replace(microsecond=0) - timedelta(minutes=args.stay_minutes + 10)
    events = []
    for i in range(6):
        res = pipe.step(frame, entry_ts + timedelta(seconds=i))
        events += res.events
        cv2.imwrite(os.path.join(args.out, "entry.jpg"), res.frame)

    # snapshot of the database as it stands at entry, for the "before" screenshot
    import sqlite3
    _src = sqlite3.connect(db)
    _dst = sqlite3.connect(os.path.join(args.out, "parking_entry.db"))
    with _dst:
        _src.backup(_dst)
    _src.close()
    _dst.close()

    # the car drives off (frames translated up until the track leaves the zone),
    # then comes back to the same gate camera 160 minutes later. The gate camera
    # sees each car twice - in and out - so the second read closes the ticket,
    # and the plate is inside the box in both screenshots.
    exit_ts = entry_ts + timedelta(minutes=args.stay_minutes)
    shift = 0
    for i in range(1, 30):
        shift += 40
        M = np.float32([[1, 0, 0], [0, 1, -shift]])
        moved = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        res = pipe.step(moved, exit_ts - timedelta(minutes=2) + timedelta(seconds=i))
        events += res.events
        if any(e.get("kind") == "left_zone" for e in res.events):
            break
    for i in range(8):
        res = pipe.step(frame, exit_ts + timedelta(seconds=i))
        events += res.events
        cv2.imwrite(os.path.join(args.out, "exit_latest.jpg"), res.frame)
        if any(e.get("kind") == "exit" for e in res.events):
            cv2.imwrite(os.path.join(args.out, "exit.jpg"), res.frame)

    print("events:")
    for e in events:
        print("  ", {k: v for k, v in e.items() if k in ("kind", "plate", "ticket", "fee", "ts")})
    print("tickets:", store.recent_tickets(5))
    print("quote:", tariff.quote(entry_ts, exit_ts))


if __name__ == "__main__":
    main()
