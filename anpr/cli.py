"""Command line entry points."""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta

import cv2

from .dashboard import serve
from .ocr import CharModel
from .pipeline import ParkingPipeline
from .store import Store
from .tariff import Tariff
from .zone import Zone


def cmd_read(args):
    """Read one plate crop with the shipped reader (CTC), falling back to the
    older glyph model only when the CTC checkpoint is missing."""
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot open {args.image}")
    from .read_crnn import read_plate_crnn
    pr = read_plate_crnn(img)
    if pr is None:
        from .ocr import read_plate
        pr = read_plate(img, CharModel(args.model))
    print(pr.read.to_dict())
    if args.annotate:
        out = img.copy()
        for band in pr.bands:
            for ch in band["chars"]:
                x, y, w, h = ch["box"]
                cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 120), 1)
        cv2.imwrite(args.annotate, out)


def cmd_run(args):
    store = Store(args.db)
    tariff = Tariff.load(args.tariff) if os.path.exists(args.tariff) else Tariff()
    model = CharModel(args.model)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    exit_mode = args.exit_mode
    if args.camera_config and args.camera:
        zone = Zone.from_camera_config(args.camera_config, args.camera, w, h)
        import json
        cam = json.load(open(args.camera_config, encoding="utf-8"))["cameras"][args.camera]
        exit_mode = args.exit_mode or cam.get("exit_mode", "second_read")
    else:
        zone = Zone.default(w, h)
    exit_mode = exit_mode or "second_read"
    pipe = ParkingPipeline(model, tariff, store, zone, min_reads=args.min_reads,
                           min_agreement=args.min_agreement, vehicles=not args.no_vehicles,
                           read_every=args.read_every, detector_backend=args.detector,
                           weights=args.weights or None, exit_mode=exit_mode)
    os.makedirs(args.out, exist_ok=True)
    vw = None
    if args.write_video:
        vw = cv2.VideoWriter(os.path.join(args.out, "annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    t0 = datetime.fromisoformat(args.start) if args.start else datetime.now().replace(microsecond=0)
    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    n = 0
    all_events = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = t0 + timedelta(seconds=n / fps)
        res = pipe.step(frame, ts)
        all_events.extend(res.events)
        if vw is not None:
            vw.write(res.frame)
        if args.shot_every and n % args.shot_every == 0:
            cv2.imwrite(os.path.join(args.out, f"frame_{n:05d}.jpg"), res.frame)
        if n % 25 == 0:
            cv2.imwrite(os.path.join(args.out, "latest.jpg"), res.frame)
        n += 1
        if args.max_frames and n >= args.max_frames:
            break
    cap.release()
    if vw is not None:
        vw.release()
    print(f"processed {n} frames, {len(all_events)} events")
    for e in all_events:
        print(" ", e["kind"], e.get("plate", ""), e.get("ticket", ""), e.get("fee", ""))
    if args.serve:
        serve(store, tariff, os.path.join(args.out, "latest.jpg"), port=args.port)


def cmd_serve(args):
    store = Store(args.db)
    tariff = Tariff.load(args.tariff) if os.path.exists(args.tariff) else Tariff()
    serve(store, tariff, args.frame, port=args.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anpr", description="Egyptian-plate ANPR parking")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("read", help="read one plate image")
    r.add_argument("--image", required=True)
    r.add_argument("--model", default="models/chars.joblib")
    r.add_argument("--annotate", default="")
    r.set_defaults(func=cmd_read)

    run = sub.add_parser("run", help="process a video through the pipeline")
    run.add_argument("--video", required=True)
    run.add_argument("--out", default="demo/out")
    run.add_argument("--db", default="demo/out/parking.db")
    run.add_argument("--tariff", default="config/tariff.json")
    run.add_argument("--model", default="models/chars.joblib")
    run.add_argument("--min-reads", type=int, default=3)
    run.add_argument("--min-agreement", type=float, default=0.55)
    run.add_argument("--read-every", type=int, default=2)
    run.add_argument("--detector", choices=["classical", "yolo"], default="classical",
                     help="plate detector backend (yolo needs --weights)")
    run.add_argument("--weights", default="", help="plate-detector weights for the yolo backend")
    run.add_argument("--exit-mode", default="", choices=["", "second_read", "leave_zone"],
                     help="second_read: ticket closes on the car's next read at the gate "
                          "(default); leave_zone: closes when the plate leaves the zone")
    run.add_argument("--camera-config", default="",
                     help="JSON file of per-camera zones (config/cameras.json)")
    run.add_argument("--camera", default="", help="camera name inside --camera-config")
    run.add_argument("--no-vehicles", action="store_true")
    run.add_argument("--write-video", action="store_true")
    run.add_argument("--shot-every", type=int, default=0)
    run.add_argument("--max-frames", type=int, default=0)
    run.add_argument("--fps", type=float, default=25)
    run.add_argument("--start", default="")
    run.add_argument("--serve", action="store_true")
    run.add_argument("--port", type=int, default=8080)
    run.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="serve the dashboard for an existing database")
    s.add_argument("--db", default="demo/out/parking.db")
    s.add_argument("--tariff", default="config/tariff.json")
    s.add_argument("--frame", default="")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=cmd_serve)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
