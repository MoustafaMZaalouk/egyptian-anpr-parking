"""Measure plate reading on the real Egyptian plate crops (EALPR).

Ground truth is rebuilt from the dataset's per-character annotations, ordered
left-to-right, and compared with the OCR output in the same order. A plate
counts as correct only when the whole string matches (digits and letters).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ealpr  # noqa: E402
from anpr.ocr import CharModel, read_plate  # noqa: E402
from anpr.platespec import AR_DIGIT_TO_LATIN  # noqa: E402


def to_ltr(read) -> str:
    digits = "".join(AR_DIGIT_TO_LATIN.get(c, c) for c in read.digits)
    return digits + read.letters_ar[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--model", default="models/chars.joblib")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="docs/bench_read.json")
    ap.add_argument("--dump", default="", help="write per-plate results jsonl here")
    args = ap.parse_args()

    model = CharModel(args.model)
    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)
    keys = [k for k in sorted(gt) if k in crops and 3 <= len(gt[k]["digits"]) <= 4
            and 2 <= len(gt[k]["letters"]) <= 3]
    if args.limit:
        keys = keys[: args.limit]
    print(f"evaluating {len(keys)} plates")

    ok = ok_digits = ok_letters = 0
    chars_total = chars_ok = 0
    fails = []
    rows = []
    t0 = time.time()
    for key in keys:
        img = cv2.imread(crops[key])
        if img is None:
            continue
        res = read_plate(img, model).read
        pred = to_ltr(res)
        g = gt[key]
        truth = "".join(AR_DIGIT_TO_LATIN.get(c, c) for c in g["digits"]) + g["letters"]
        hit = pred == truth
        d_hit = "".join(AR_DIGIT_TO_LATIN.get(c, c) for c in res.digits) == \
            "".join(AR_DIGIT_TO_LATIN.get(c, c) for c in g["digits"])
        l_hit = res.letters_ar[::-1] == g["letters"]
        ok += hit
        ok_digits += d_hit
        ok_letters += l_hit
        n = min(len(pred), len(truth))
        chars_total += len(truth)
        chars_ok += sum(1 for i in range(n) if pred[i] == truth[i])
        rows.append({"key": list(key), "truth": truth, "pred": pred, "hit": hit,
                     "conf": round(res.confidence, 3)})
        if not hit and len(fails) < 12:
            fails.append((key, truth, pred))
    dt = time.time() - t0
    n = len(keys)
    metrics = {
        "dataset": "EALPR (Youssef et al., ACIRS 2022)",
        "plates": n,
        "plate_exact": round(ok / n, 4),
        "digits_exact": round(ok_digits / n, 4),
        "letters_exact": round(ok_letters / n, 4),
        "char_accuracy": round(chars_ok / max(1, chars_total), 4),
        "ms_per_plate": round(1000 * dt / n, 2),
        "order": "left-to-right over the whole plate string",
    }
    print(json.dumps(metrics, indent=2))
    for f in fails:
        print("MISS", f[0], "truth", f[1], "pred", f[2])
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(metrics, fh, indent=2, ensure_ascii=False)
    if args.dump:
        with open(args.dump, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
