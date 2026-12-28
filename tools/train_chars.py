"""Train the character classifier used by the plate reader.

Three sources of glyphs, all mapped to the same 54-class label set
(10 Arabic-Indic digits, 17 Arabic plate letters, 10 Western digits, 17 Latin
plate letters):

* EALPR per-character crops (real Egyptian plates, tight boxes);
* the same characters cropped from the plate images with random box jitter,
  which is the distribution the segmenter actually produces;
* rendered Latin glyphs from system fonts, because the public Egyptian
  datasets carry the Arabic field only.

The split is by source image, so no plate contributes to both training and
test.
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
from anpr.ocr import GLYPH, LAT_LETTERS, LATIN_DIGITS, featurize  # noqa: E402
from anpr.platespec import AR_NORMALISE  # noqa: E402


def synth_latin(samples_per_class=100, seed=7):
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(seed)
    fonts = [p for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    ] if os.path.exists(p)]
    out = []
    for label in LATIN_DIGITS + LAT_LETTERS:
        for _ in range(samples_per_class):
            size = int(rng.integers(20, 44))
            font = ImageFont.truetype(str(rng.choice(fonts)), size)
            im = Image.new("L", (size * 2, size * 2), 255)
            ImageDraw.Draw(im).text((size * 0.5, size * 0.4), label, font=font, fill=0)
            arr = np.array(im)
            ys, xs = np.where(arr < 200)
            if len(xs) == 0:
                continue
            out.append((label, arr[max(0, ys.min() - 1):ys.max() + 2,
                                  max(0, xs.min() - 1):xs.max() + 2]))
    return out


def synth_arabic(samples_per_class=60, seed=13):
    """Rendered Arabic glyphs: covers plate lettering the photo set under-represents."""
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(seed)
    fonts = [p for p in [
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    ] if os.path.exists(p)]
    if not fonts:
        return []
    from anpr.platespec import ARABIC_DIGITS, AR_LETTERS
    out = []
    for label in ARABIC_DIGITS + AR_LETTERS:
        for _ in range(samples_per_class):
            size = int(rng.integers(22, 46))
            font = ImageFont.truetype(str(rng.choice(fonts)), size)
            im = Image.new("L", (size * 2, size * 2), 255)
            ImageDraw.Draw(im).text((size * 0.5, size * 0.4), label, font=font, fill=0,
                                    direction="rtl")
            arr = np.array(im)
            ys, xs = np.where(arr < 200)
            if len(xs) == 0:
                continue
            out.append((label, arr[max(0, ys.min() - 1):ys.max() + 2,
                                  max(0, xs.min() - 1):xs.max() + 2]))
    return out


def plate_jitter_crops(root, max_img, per_char=3, seed=5):
    """Characters cut from the plate photos with box jitter."""
    rng = np.random.default_rng(seed)
    gt = ealpr.gt_plates(root)
    crops = ealpr.plate_crops(root)
    out = []
    for key in sorted(gt):
        if key[0] >= max_img or key not in crops:
            continue
        img = cv2.imread(crops[key])
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        for (x, y, w, h, ch) in gt[key]["boxes"]:
            ch = AR_NORMALISE.get(ch, ch)
            for _ in range(per_char):
                dx = int(rng.integers(-2, 3))
                dy = int(rng.integers(-2, 3))
                dw = int(rng.integers(-1, 3))
                dh = int(rng.integers(-1, 3))
                x1, y1 = max(0, x + dx), max(0, y + dy)
                x2, y2 = min(W, x + w + dw), min(H, y + h + dh)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                out.append((ch, gray[y1:y2, x1:x2]))
    return out


def augment(gray, rng):
    h, w = gray.shape[:2]
    pad = max(2, int(0.15 * max(h, w)))
    canvas = np.full((h + 2 * pad, w + 2 * pad), 255, np.uint8)
    canvas[pad:pad + h, pad:pad + w] = gray
    ang = float(rng.uniform(-10, 10))
    scale = float(rng.uniform(0.8, 1.2))
    M = cv2.getRotationMatrix2D((canvas.shape[1] / 2, canvas.shape[0] / 2), ang, scale)
    M[0, 2] += rng.uniform(-2, 2)
    M[1, 2] += rng.uniform(-2, 2)
    out = cv2.warpAffine(canvas, M, (canvas.shape[1], canvas.shape[0]),
                         flags=cv2.INTER_LINEAR, borderValue=255)
    if rng.random() < 0.55:
        out = cv2.GaussianBlur(out, (int(rng.choice([3, 3, 5])),) * 2, 0)
    if rng.random() < 0.35:
        k = np.ones((int(rng.choice([2, 2, 3])), int(rng.choice([2, 2, 3]))), np.uint8)
        out = cv2.erode(out, k, 1) if rng.random() < 0.5 else cv2.dilate(out, k, 1)
    if rng.random() < 0.5:
        out = np.clip(out.astype(np.float32) + rng.normal(0, rng.uniform(3, 16), out.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        out = np.clip(out.astype(np.float32) * float(rng.uniform(0.6, 1.4)), 0, 255).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--out", default="models/chars.joblib")
    ap.add_argument("--train-max", type=int, default=1600)
    ap.add_argument("--val-max", type=int, default=1800)
    ap.add_argument("--augment", type=int, default=3)
    ap.add_argument("--hidden", default="256,128")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    rng = np.random.default_rng(11)
    X, y = [], []

    def add(label, img, n_aug):
        X.append(featurize(img))
        y.append(label)
        for _ in range(n_aug):
            X.append(featurize(augment(img, rng)))
            y.append(label)

    tight = ealpr.load_chars(args.data)
    n_tight = 0
    for img_no, _p, _i, label, gray in tight:
        if img_no < args.train_max:
            add(AR_NORMALISE.get(label, label), gray, 1)
            n_tight += 1
    jit = plate_jitter_crops(args.data, args.train_max)
    for label, gray in jit:
        add(label, gray, args.augment)
    lat = synth_latin()
    for label, gray in lat:
        add(label, gray, 1)
    ara = synth_arabic()
    for label, gray in ara:
        add(label, gray, 1)
    X = np.stack(X)
    y = np.array(y)
    print(f"tight={n_tight} jitter={len(jit)} latin={len(lat)} arabic={len(ara)} -> matrix {X.shape}")

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    yi = le.fit_transform(y)
    hidden = tuple(int(v) for v in args.hidden.split(",") if v)
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", alpha=1e-4,
                        batch_size=256, learning_rate_init=1e-3, max_iter=args.epochs,
                        early_stopping=True, n_iter_no_change=6, random_state=0,
                        verbose=False)
    clf.fit(X, yi)
    classes = [str(c) for c in le.classes_]

    def evaluate(items, name):
        if not items:
            return {}
        Xs = np.stack([featurize(img) for _, img in items])
        truth = np.array([lab for lab, _ in items])
        pred = np.array(classes)[clf.predict(Xs)]
        acc = float((pred == truth).mean())
        per = {}
        for lab in sorted(set(truth)):
            m = truth == lab
            per[lab] = round(float((pred[m] == truth[m]).mean()), 4)
        print(f"{name}: n={len(items)} top1={acc:.4f}")
        return {"n": int(len(items)), "top1": round(acc, 4), "per_class": per}

    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)

    def plate_crop_glyphs(min_img):
        out = []
        for key in sorted(gt):
            if key[0] < min_img or key not in crops:
                continue
            img = cv2.imread(crops[key])
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            H, W = gray.shape
            for (x, yy, w, h, ch) in gt[key]["boxes"]:
                x1, y1 = max(0, x), max(0, yy)
                x2, y2 = min(W, x + w), min(H, yy + h)
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    out.append((AR_NORMALISE.get(ch, ch), gray[y1:y2, x1:x2]))
        return out

    metrics = {
        "train_size": int(X.shape[0]),
        "classes": len(classes),
        "real_val_tight": evaluate(
            [(AR_NORMALISE.get(l, l), g) for i, _p, _i2, l, g in tight
             if args.train_max <= i < args.val_max], "val tight crops"),
        "real_test_tight": evaluate(
            [(AR_NORMALISE.get(l, l), g) for i, _p, _i2, l, g in tight
             if i >= args.val_max], "test tight crops"),
        "real_val_plate": evaluate(plate_crop_glyphs(args.train_max), "val plate-image glyphs"),
        "real_test_plate": evaluate(plate_crop_glyphs(args.val_max), "test plate-image glyphs"),
        "note": ("Arabic glyphs are real EALPR crops; Latin glyphs are rendered from "
                 "DejaVu fonts. 'plate-image' glyphs are cut from the plate photos with "
                 "the dataset's own character boxes, i.e. without any segmentation error."),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    import joblib
    joblib.dump({"clf": clf, "pca": None, "classes": classes, "encoder": le,
                 "meta": {"glyph": GLYPH, "hidden": list(hidden)}}, args.out)
    with open(os.path.join(os.path.dirname(args.out) or ".", "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
