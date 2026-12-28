"""Reproduce the cross-source number on real ContactCars listing photos.

The labelled set is not redistributed with this repo (the photos are third-party
listings). Unzip the verified set somewhere, then:

    python tools/bench_listings.py --set data/listing-set

--set must contain labels.json (hand labels: gt_digits in Latin numerals,
gt_letters in Arabic reading order) and crops/*.jpg. Metrics match
docs/metrics.json -> cross_source: plate-exact over crops, and over unique
plates (a plate counts if any photo of it was read exactly right).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from anpr.read_crnn import read_plate_crnn  # noqa: E402
from anpr.platespec import digits_to_latin  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="data/listing-set")
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    labels = json.load(open(os.path.join(args.set, "labels.json"), encoding="utf-8"))
    rows = []
    for item in labels:
        path = os.path.join(args.set, "crops", item["file"])
        img = cv2.imread(path)
        if img is None:
            rows.append({**item, "skip": "missing crop"})
            continue
        res = read_plate_crnn(img)
        if res is None:
            rows.append({**item, "pred_digits": "", "pred_letters": "", "hit": False})
            continue
        read = res.read
        p_d = digits_to_latin(read.digits)
        p_l = read.letters_ar
        hit = (p_d == item["gt_digits"]) and (p_l == item["gt_letters"])
        rows.append({"file": item["file"], "gt_digits": item["gt_digits"],
                     "gt_letters": item["gt_letters"], "pred_digits": p_d,
                     "pred_letters": p_l, "hit": hit,
                     "stored_hit": item.get("hit")})

    n = len(rows)
    ok = sum(1 for r in rows if r.get("hit"))
    chars_ok = chars_tot = 0
    diffs = {}
    for r in rows:
        if "pred_digits" not in r:
            continue
        pred = r["pred_digits"] + r["pred_letters"]
        truth = r["gt_digits"] + r["gt_letters"]
        m = min(len(pred), len(truth))
        chars_ok += sum(1 for i in range(m) if pred[i] == truth[i])
        chars_tot += len(truth)
        if not r["hit"]:
            d = len(pred) - len(truth)
            diffs[d] = diffs.get(d, 0) + 1
    by_plate = {}
    for r in rows:
        key = (r["gt_digits"], r["gt_letters"])
        by_plate.setdefault(key, []).append(r.get("hit", False))
    unique = len(by_plate)
    unique_ok = sum(1 for v in by_plate.values() if any(v))
    agree = sum(1 for r in rows if r.get("stored_hit") == r.get("hit"))
    out = {
        "set": args.set,
        "crops": n,
        "crops_exact": round(ok / n, 4),
        "unique_plates": unique,
        "unique_plates_right_in_any_photo": round(unique_ok / unique, 4),
        "char_accuracy_positionwise": round(chars_ok / chars_tot, 4),
        "failure_length_diff": dict(sorted(diffs.items())),
        "stored_prediction_agreement": f"{agree}/{n}",
    }
    print(json.dumps(out, indent=1))
    if args.dump:
        json.dump(rows, open(args.dump, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote", args.dump)


if __name__ == "__main__":
    main()
