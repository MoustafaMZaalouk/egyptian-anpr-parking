"""Bigger CTC plate reader: 4 conv blocks + 2-layer BiLSTM at 48x320.

Trains on EALPR images with id < --train-max and reports validation (ids
1600-1800) after every epoch. The test split (ids >= 1800) is never read here.

    python tools/train_crnn2.py --epochs 40 --out models/crnn2.pt
"""
from __future__ import annotations

import argparse
import json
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
from anpr.ocr import _prepare  # noqa: E402
from anpr.read_crnn import ALPHABET, grammar_repair  # noqa: E402
from anpr.segment import _row_band  # noqa: E402
from tools.train_crnn import encode  # noqa: E402

H, W = 48, 320


def strip(img, h=None, w=None):
    h = h or H
    w = w or W
    gray, bw = _prepare(img, target_h=96)
    y1, y2 = _row_band(bw)
    if y2 - y1 < 8:
        y1, y2 = int(0.3 * gray.shape[0]), gray.shape[0]
    row = cv2.resize(gray[y1:y2], (w, h), interpolation=cv2.INTER_AREA)
    x = row.astype(np.float32) / 255.0
    return 1.0 - x


def augment(img, rng):
    h, w = img.shape
    # horizontal squeeze/shift (plate photographed at an angle)
    sx = rng.uniform(0.92, 1.0)
    nw = max(16, int(w * sx))
    im = cv2.resize(img, (nw, h), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w), float(img.mean()), dtype=np.float32)
    off = int(rng.integers(0, w - nw + 1)) if nw < w else 0
    canvas[:, off:off + nw] = im
    im = canvas
    if rng.random() < 0.5:
        im = np.clip(im * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08), 0, 1)
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        im = cv2.GaussianBlur(im, (k, k), 0)
    if rng.random() < 0.3:
        im = np.clip(im + rng.normal(0, 0.03, im.shape).astype(np.float32), 0, 1)
    if rng.random() < 0.3:
        ang = rng.uniform(-2.5, 2.5)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return im


class CRNN2(nn.Module):
    def __init__(self, nclass):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                nn.MaxPool2d(2, 2))
        self.cnn = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, batch_first=True,
                           dropout=0.1)
        self.fc = nn.Linear(512, nclass)

    def forward(self, x):
        f = self.pool(self.cnn(x))          # B,256,1,T
        f = f.squeeze(2).permute(0, 2, 1)   # B,T,256
        out, _ = self.rnn(f)
        return self.fc(out)                 # B,T,C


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
    ap.add_argument("--out", default="models/crnn2.pt")
    ap.add_argument("--train-max", type=int, default=1600)
    ap.add_argument("--val-max", type=int, default=1800)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--size", default="48x320")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--warmup", type=int, default=0)
    args = ap.parse_args()

    global H, W
    H, W = [int(v) for v in args.size.lower().split("x")]
    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)

    def ok(k):
        return k in crops and 3 <= len(gt[k]["digits"]) <= 4 and 2 <= len(gt[k]["letters"]) <= 3

    tr = [k for k in sorted(gt) if ok(k) and k[0] < args.train_max]
    va = [k for k in sorted(gt) if ok(k) and args.train_max <= k[0] < args.val_max]
    if args.limit:
        tr = tr[: args.limit]
    print(f"train {len(tr)} val {len(va)}", flush=True)

    def load(keys):
        X, Y, T = [], [], []
        for k in keys:
            img = cv2.imread(crops[k])
            if img is None:
                continue
            enc = encode(gt[k]["ltr"])
            if not enc:
                continue
            X.append(strip(img))
            Y.extend(enc)
            T.append(len(enc))
        return np.stack(X)[:, None], np.array(Y), np.array(T)

    Xtr, Ytr, Ttr = load(tr)
    Xva, _, _ = load(va)
    print("tensors", Xtr.shape, Xva.shape, flush=True)

    torch.set_num_threads(os.cpu_count() or 4)
    model = CRNN2(len(ALPHABET))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    start = 0
    best = 0.0
    if args.resume and os.path.exists(args.out):
        blob = torch.load(args.out, map_location="cpu")
        model.load_state_dict(blob["state"])
        start = int(blob.get("epoch", 0))
        best = float(blob.get("best", 0.0))
        print("resumed at epoch", start, "best", best, flush=True)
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
                xb = torch.tensor(Xva[i:i + 32], dtype=torch.float32)
                logits = model(xb)
                for j, lg in enumerate(logits):
                    greedy = decode_ids(lg.argmax(1).tolist())
                    logp = torch.log_softmax(lg, dim=1).tolist()
                    text = grammar_repair(logp, greedy) if greedy else greedy
                    if text == gt[va[i + j]]["ltr"]:
                        okc += 1
        return okc / max(1, len(Xva))

    n = len(Xtr)
    for epoch in range(start, args.epochs):
        model.train()
        perm = rng.permutation(n)
        total, t0 = 0.0, time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            xb = (np.stack([Xtr[j, 0] for j in idx])[:, None] if args.no_augment
                  else np.stack([augment(Xtr[j, 0], rng) for j in idx])[:, None])
            yb = torch.cat([slices[j] for j in idx])
            tb = torch.tensor([int(Ttr[j]) for j in idx], dtype=torch.long)
            logits = model(torch.tensor(xb, dtype=torch.float32))
            logp = logits.permute(1, 0, 2)
            loss = ctc(logp, yb, torch.full((len(idx),), logits.shape[1]), tb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        if epoch >= args.warmup:
            sched.step()
        acc = evaluate() if ((epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs) else float("nan")
        if acc == acc:  # not nan
            best = max(best, acc)
        print(f"epoch {epoch+1}/{args.epochs} loss={total/n:.3f} val_exact={acc:.4f} "
              f"best={best:.4f} {time.time()-t0:.0f}s", flush=True)
        torch.save({"state": model.state_dict(), "alphabet": ALPHABET,
                    "epoch": epoch + 1, "best": best, "size": [H, W]}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
