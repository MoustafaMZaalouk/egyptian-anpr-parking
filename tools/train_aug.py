"""Retrain the shipped small CRNN with augmentation, validation-only reporting.

Same architecture and input size as models/crnn.pt (tools/train_crnn.py, 32x256),
but trained with the augmentation set from tools/train_crnn2.py and evaluated
only on EALPR ids 1600-1800 after every epoch. The test split (ids >= 1800) is
never loaded here.

    python tools/train_aug.py --epochs 40 --augment --out models/crnn_aug.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import ealpr  # noqa: E402
from anpr.read_crnn import grammar_repair, row_strip  # noqa: E402
from tools.train_crnn import ALPHABET, CRNN, encode  # noqa: E402
from tools.train_crnn2 import augment  # noqa: E402


def augment_strong(img, rng, k=1.0):
    """augment() with the ranges scaled by k (1.0 = the set that gave 76.2%)."""
    h, w = img.shape
    sx = rng.uniform(1.0 - 0.08 * k, 1.0)
    nw = max(16, int(w * sx))
    im = cv2.resize(img, (nw, h), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w), float(img.mean()), dtype=np.float32)
    off = int(rng.integers(0, w - nw + 1)) if nw < w else 0
    canvas[:, off:off + nw] = im
    im = canvas
    if rng.random() < 0.5:
        im = np.clip(im * rng.uniform(1 - 0.15 * k, 1 + 0.15 * k) + rng.uniform(-0.08 * k, 0.08 * k), 0, 1)
    if rng.random() < 0.3:
        kk = int(rng.choice([3, 5]))
        im = cv2.GaussianBlur(im, (kk, kk), 0)
    if rng.random() < 0.3:
        im = np.clip(im + rng.normal(0, 0.03 * k, im.shape).astype(np.float32), 0, 1)
    if rng.random() < 0.4:
        ang = rng.uniform(-2.5 * k, 2.5 * k)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return im


def decode_ids(ids):
    out, prev = [], None
    for i in ids:
        if i != prev and i != 0:
            out.append(ALPHABET[i])
        prev = i
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--out", default="models/crnn_aug.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--aug-strength", type=float, default=1.0)
    ap.add_argument("--extra-dir", default="", help="labelled crop set (labels.json + crops/) added to training only")
    args = ap.parse_args()

    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)

    def ok(k):
        return k in crops and 3 <= len(gt[k]["digits"]) <= 4 and 2 <= len(gt[k]["letters"]) <= 3

    tr = [k for k in sorted(gt) if ok(k) and k[0] < 1600]
    va = [k for k in sorted(gt) if ok(k) and 1600 <= k[0] < 1800]
    print(f"train {len(tr)} val {len(va)} augment={args.augment}", flush=True)

    def load(keys):
        X, Y, T = [], [], []
        for k in keys:
            img = cv2.imread(crops[k])
            enc = encode(gt[k]["ltr"])
            if img is None or not enc:
                continue
            X.append(row_strip(img)[0, 0])
            Y.extend(enc)
            T.append(len(enc))
        return np.stack(X), np.array(Y), np.array(T)

    Xtr, Ytr, Ttr = load(tr)
    if args.extra_dir:
        import json
        lab = json.load(open(os.path.join(args.extra_dir, "labels.json"), encoding="utf-8"))
        ex_X, ex_Y, ex_T = [], [], []
        for item in lab:
            img = cv2.imread(os.path.join(args.extra_dir, "crops", item["file"]))
            if img is None:
                continue
            enc = encode(item["gt_digits"] + item["gt_letters"])
            if not enc:
                continue
            ex_X.append(row_strip(img)[0, 0]); ex_Y.extend(enc); ex_T.append(len(enc))
        if ex_X:
            Xtr = np.concatenate([Xtr, np.stack(ex_X)])
            Ytr = np.concatenate([Ytr, np.array(ex_Y)])
            Ttr = np.concatenate([Ttr, np.array(ex_T)])
            print(f"added {len(ex_X)} extra training crops", flush=True)
    Xva, _, _ = load(va)
    print("tensors", Xtr.shape, Xva.shape, flush=True)

    model = CRNN(len(ALPHABET))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    start, best = 0, 0.0
    if args.resume and os.path.exists(args.out):
        blob = torch.load(args.out, map_location="cpu")
        model.load_state_dict(blob["state"])
        start = int(blob.get("epoch", 0))
        best = float(blob.get("best", 0.0))
        print("resumed at", start, "best", best, flush=True)

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    Yt = torch.tensor(Ytr, dtype=torch.long)
    slices, off = [], 0
    for L in Ttr:
        slices.append(Yt[off:off + int(L)])
        off += int(L)
    rng = np.random.default_rng(0)

    def evaluate():
        model.eval()
        okc = 0
        with torch.no_grad():
            for i in range(0, len(Xva), 32):
                xb = torch.tensor(Xva[i:i + 32][:, None], dtype=torch.float32)
                logits = model(xb)
                for j, lg in enumerate(logits):
                    g = decode_ids(lg.argmax(1).tolist())
                    logp = torch.log_softmax(lg, dim=1).tolist()
                    text = grammar_repair(logp, g) if g else g
                    okc += text == gt[va[i + j]]["ltr"]
        return okc / max(1, len(Xva))

    n = len(Xtr)
    for epoch in range(start, args.epochs):
        model.train()
        perm = rng.permutation(n)
        total, t0 = 0.0, time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            if args.augment:
                k = args.aug_strength
                xb = np.stack([augment_strong(Xtr[j], rng, k) for j in idx])
            else:
                xb = np.stack([Xtr[j] for j in idx])
            yb = torch.cat([slices[j] for j in idx])
            tb = torch.tensor([int(Ttr[j]) for j in idx], dtype=torch.long)
            logits = model(torch.tensor(xb[:, None], dtype=torch.float32))
            loss = ctc(logits.permute(1, 0, 2), yb,
                       torch.full((len(idx),), logits.shape[1]), tb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        sched.step()
        acc = evaluate() if ((epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs) else float("nan")
        if acc == acc and acc > best:
            best = acc
            torch.save({"state": model.state_dict(), "alphabet": ALPHABET,
                        "epoch": epoch + 1, "best": best, "augment": bool(args.augment)},
                       args.out.replace(".pt", "_best.pt"))
        print(f"epoch {epoch+1}/{args.epochs} loss={total/n:.3f} val_exact={acc:.4f} "
              f"best={best:.4f} {time.time()-t0:.0f}s", flush=True)
        torch.save({"state": model.state_dict(), "alphabet": ALPHABET,
                    "epoch": epoch + 1, "best": best, "augment": bool(args.augment)}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
