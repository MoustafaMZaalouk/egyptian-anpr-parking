"""Train a CTC plate reader on real Egyptian plates.

The row strip of the plate goes through a small convolutional stack that emits
one class distribution per column; CTC loss aligns the 6-7 character string to
the columns. This is the sequence model the earlier hand-built segmenter was
standing in for: it learns where characters are instead of being told.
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
from anpr.platespec import AR_LETTERS, ARABIC_DIGITS, AR_DIGIT_TO_LATIN  # noqa: E402
from anpr.segment import _row_band  # noqa: E402

BLANK = "_"
ALPHABET = [BLANK] + list(ARABIC_DIGITS) + list(AR_LETTERS)
STOI = {c: i for i, c in enumerate(ALPHABET)}
H, W = 32, 256


def row_strip(img, pad_frac=0.06):
    gray, bw = _prepare(img, target_h=64)
    y1, y2 = _row_band(bw)
    if y2 - y1 < 8:
        y1, y2 = int(0.3 * gray.shape[0]), gray.shape[0]
    row = gray[y1:y2]
    row = cv2.resize(row, (W, H), interpolation=cv2.INTER_AREA)
    x = row.astype(np.float32) / 255.0
    return (1.0 - x)[None, :, :]


def encode(text):
    return [STOI[c] for c in text if c in STOI]


class CRNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        def block(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(pool))
        self.features = nn.Sequential(
            block(1, 32, (2, 2)),      # 16 x 128
            block(32, 64, (2, 2)),     # 8 x 64
            block(64, 128, (2, 1)),    # 4 x 64
            block(128, 128, (2, 1)),   # 2 x 64
        )
        self.head = nn.Linear(128 * 2, n_classes)

    def forward(self, x):
        f = self.features(x)                  # B,128,2,64
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)   # B,T,features
        return self.head(f).log_softmax(2)               # B,T,C


def decode(logits):
    ids = logits.argmax(1).tolist()
    out = []
    prev = None
    for i in ids:
        if i != prev and i != 0:
            out.append(ALPHABET[i])
        prev = i
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--out", default="models/crnn.pt")
    ap.add_argument("--train-max", type=int, default=1600)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--augment", action="store_true")
    args = ap.parse_args()

    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)
    train_keys = [k for k in sorted(gt) if k in crops and k[0] < args.train_max
                  and 3 <= len(gt[k]["digits"]) <= 4 and 2 <= len(gt[k]["letters"]) <= 3]
    val_keys = [k for k in sorted(gt) if k in crops and k[0] >= args.train_max
                and 3 <= len(gt[k]["digits"]) <= 4 and 2 <= len(gt[k]["letters"]) <= 3]
    if args.limit:
        train_keys = train_keys[: args.limit]
    print(f"train {len(train_keys)} val {len(val_keys)}")

    def load(keys):
        X, Y, T = [], [], []
        for k in keys:
            img = cv2.imread(crops[k])
            if img is None:
                continue
            s = row_strip(img)
            txt = gt[k]["ltr"]
            enc = encode(txt)
            if not enc:
                continue
            X.append(s[0])
            Y.extend(enc)
            T.append(len(enc))
        return np.stack(X)[:, None, :, :], np.array(Y), np.array(T)

    Xtr, Ytr, Ttr = load(train_keys)
    Xva, Yva, Tva = load(val_keys)
    print("train tensor", Xtr.shape, "val", Xva.shape)

    model = CRNN(len(ALPHABET))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch = 0
    if args.resume and os.path.exists(args.out):
        blob = torch.load(args.out, map_location="cpu")
        model.load_state_dict(blob["state"])
        start_epoch = int(blob.get("epoch", 0))
        print("resumed from epoch", start_epoch)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Ytr_t = torch.tensor(Ytr, dtype=torch.long)
    # per-sample target slices, so a shuffled batch keeps its own labels
    Y_list, off = [], 0
    for L in Ttr:
        Y_list.append(Ytr_t[off:off + int(L)])
        off += int(L)
    n = len(Xtr)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        t0 = time.time()
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr_t[idx]
            if args.augment:
                xb = xb.clone()
                for b_i in range(xb.shape[0]):
                    sh = int(torch.randint(-3, 4, (1,)).item())
                    if sh:
                        xb[b_i, 0] = torch.roll(xb[b_i, 0], shifts=sh, dims=1)
                    gain = 1.0 + float(torch.empty(1).uniform_(-0.18, 0.18))
                    xb[b_i, 0] = (xb[b_i, 0] * gain).clamp(0, 1)
                    if float(torch.rand(1)) < 0.4:
                        xb[b_i, 0] = (xb[b_i, 0] + torch.randn_like(xb[b_i, 0]) * 0.03).clamp(0, 1)
            yb = torch.cat([Y_list[j] for j in idx.tolist()])
            tb = [int(Ttr[j]) for j in idx.tolist()]
            logits = model(xb)                       # B,T,C
            logp = logits.permute(1, 0, 2)           # T,B,C
            input_lengths = torch.full((len(idx),), logits.shape[1], dtype=torch.long)
            loss = ctc(logp, yb, input_lengths, torch.tensor(tb, dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(Xva), 32):
                logits = model(torch.tensor(Xva[i:i + 32], dtype=torch.float32))
                preds.extend(decode(l) for l in logits)
        exact = sum(1 for p, k in zip(preds, val_keys) if p == gt[k]["ltr"])
        char_ok = sum(sum(1 for a, b in zip(p, gt[k]["ltr"]) if a == b) for p, k in zip(preds, val_keys))
        char_tot = sum(len(gt[k]["ltr"]) for k in val_keys)
        print(f"epoch {epoch+1}/{args.epochs} loss={total/n:.3f} "
              f"val_exact={exact/max(1,len(preds)):.3f} char={char_ok/max(1,char_tot):.3f} "
              f"{time.time()-t0:.0f}s", flush=True)
        torch.save({"state": model.state_dict(), "alphabet": ALPHABET,
                    "epoch": epoch + 1}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
