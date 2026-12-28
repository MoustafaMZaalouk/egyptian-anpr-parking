"""Train a 'this window is one whole plate glyph' classifier.

The plate reader slides a window along the registration row; this model tells it
which windows actually contain a complete character, which is what stops the
decoder from drifting onto halves of glyphs. Positives are the dataset's own
character boxes (jittered), negatives are random windows and deliberately
partial ones.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ealpr  # noqa: E402
from anpr.ocr import featurize  # noqa: E402


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--train-max", type=int, default=1600)
    ap.add_argument("--out", default="models/glyph.joblib")
    ap.add_argument("--neg-per-pos", type=int, default=3)
    args = ap.parse_args()

    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)
    rng = np.random.default_rng(4)
    X, y = [], []
    n_plates = 0
    for key in sorted(gt):
        if key[0] >= args.train_max or key not in crops:
            continue
        img = cv2.imread(crops[key])
        if img is None:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = g.shape
        boxes = [b for b in gt[key]["boxes"] if b[2] >= 3 and b[3] >= 4]
        if len(boxes) < 3:
            continue
        n_plates += 1
        for (x, yy, w, h, _ch) in boxes:
            for _ in range(2):
                jx = int(rng.integers(-1, 2))
                jy = int(rng.integers(-1, 2))
                jw = int(rng.integers(0, 3))
                jh = int(rng.integers(0, 3))
                x1, y1 = max(0, x - jx), max(0, yy - jy)
                x2, y2 = min(W, x + w + jw), min(H, yy + h + jh)
                if x2 - x1 < 3 or y2 - y1 < 4:
                    continue
                X.append(featurize(g[y1:y2, x1:x2]))
                y.append(1)
        med_h = int(np.median([b[3] for b in boxes]))
        for _ in range(args.neg_per_pos * len(boxes)):
            w = int(rng.integers(max(4, med_h // 3), max(6, int(med_h * 0.9))))
            h = int(rng.integers(max(4, int(med_h * 0.5)), max(6, int(med_h * 1.3))))
            x = int(rng.integers(0, max(1, W - w)))
            yy = int(rng.integers(0, max(1, H - h)))
            box = (x, yy, w, h)
            if max(iou(box, b[:4]) for b in boxes) > 0.25:
                continue
            X.append(featurize(g[yy:yy + h, x:x + w]))
            y.append(0)

    X = np.stack(X)
    y = np.array(y)
    print(f"plates={n_plates} samples={X.shape} positives={int(y.sum())}")
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(96,), alpha=1e-4, batch_size=256,
                        max_iter=40, early_stopping=True, n_iter_no_change=5,
                        random_state=0)
    clf.fit(X, y)
    acc = float((clf.predict(X) == y).mean())
    print("train accuracy", round(acc, 4))
    import joblib
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    joblib.dump({"clf": clf}, args.out)
    with open(os.path.join(os.path.dirname(args.out), "glyph_metrics.json"), "w") as fh:
        json.dump({"samples": int(X.shape[0]), "positives": int(y.sum()),
                   "train_accuracy": round(acc, 4)}, fh, indent=2)


if __name__ == "__main__":
    main()
