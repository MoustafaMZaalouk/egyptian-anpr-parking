"""Reproduce the CTC plate-reader numbers on the held-out EALPR splits.

    python tools/bench_ctc.py --split test     # images >= 1800  (n=228, 70.18%)
    python tools/bench_ctc.py --split val      # 1600 <= img < 1800 (n=168, 72.62%)
    ANPR_CRNN_MODEL=crnn_aug_best.pt python tools/bench_ctc.py --split test   # 66.67%

Splits are by source image id, the same cut tools/train_crnn.py uses to train
(< 1600). Nothing in either split was ever trained on. The metric is the one in
docs/metrics.json: the whole plate string must match (digits and letters).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import ealpr  # noqa: E402
from anpr.read_crnn import _load, decode_ids, decode_plate, row_strip  # noqa: E402
from anpr.platespec import ARABIC_DIGITS, AR_LETTERS  # noqa: E402


def split_keys(gt, crops, split, train_max=1600, val_max=1800):
    keys = []
    for k in sorted(gt):
        if k not in crops:
            continue
        g = gt[k]
        if not (3 <= len(g["digits"]) <= 4 and 2 <= len(g["letters"]) <= 3):
            continue
        if split == "train" and k[0] < train_max:
            keys.append(k)
        elif split == "val" and train_max <= k[0] < val_max:
            keys.append(k)
        elif split == "test" and k[0] >= val_max:
            keys.append(k)
    return keys


def ned(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    model = _load()
    if model is None:
        sys.exit("models/crnn.pt or torch missing")
    import torch

    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)
    keys = split_keys(gt, crops, args.split)
    print(f"split={args.split} plates={len(keys)}")

    ok = ok_d = ok_l = 0
    chars_ok = chars_tot = 0
    ed_tot = len_tot = 0
    rows, t0 = [], time.time()
    for k in keys:
        img = cv2.imread(crops[k])
        if img is None:
            continue
        strip = row_strip(img)
        with torch.no_grad():
            logits = model(torch.tensor(strip, dtype=torch.float32))
        pred = decode_plate(logits)
        truth = gt[k]["ltr"]
        p_d = "".join(c for c in pred if c in ARABIC_DIGITS)
        p_l = "".join(c for c in pred if c in AR_LETTERS)
        hit = pred == truth
        d_hit = p_d == gt[k]["digits"]
        l_hit = p_l == gt[k]["letters"]
        ok += hit
        ok_d += d_hit
        ok_l += l_hit
        n = min(len(pred), len(truth))
        chars_ok += sum(1 for i in range(n) if pred[i] == truth[i])
        chars_tot += len(truth)
        ed_tot += ned(pred, truth)
        len_tot += len(truth)
        rows.append({"key": list(k), "truth": truth, "pred": pred, "hit": hit,
                     "digits_hit": d_hit, "letters_hit": l_hit})
    dt = time.time() - t0
    n = len(keys)
    out = {
        "split": args.split,
        "dataset": "EALPR (Youssef et al., ACIRS 2022), split by source image id",
        "n": n,
        "plate_exact": round(ok / n, 4),
        "digits_exact": round(ok_d / n, 4),
        "letters_exact": round(ok_l / n, 4),
        "char_accuracy_positionwise": round(chars_ok / chars_tot, 4),
        "char_accuracy_1_minus_ned": round(1 - ed_tot / len_tot, 4),
        "ms_per_plate": round(1000 * dt / n, 1),
    }
    print(json.dumps(out, indent=1))
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        print("wrote", args.dump)


if __name__ == "__main__":
    main()
