"""Compare CTC decoders on the held-out EALPR splits, same model, same metric.

    python tools/bench_decoders.py --split val
    python tools/bench_decoders.py --split test

Variants:
  greedy      argmax + collapse
  repair1     greedy + one-edit legal repair scored by the CTC forward sum (shipped)
  beam        grammar-constrained CTC prefix beam search
  beam+repair beam, then the same one-edit repair
  union       repair1 and beam both proposed; the higher forward-sum score wins
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import ealpr  # noqa: E402
from anpr.platespec import ARABIC_DIGITS, AR_LETTERS  # noqa: E402
from anpr.read_crnn import (ALPHABET, _ctc_logprob, _layout, _load, _one_edit,  # noqa: E402
                            decode_ids, grammar_repair, row_strip)


def _one_edit_all(text):
    return _one_edit(text) if text else set()

NEG = -1e30
IDX = {c: i for i, c in enumerate(ALPHABET)}
DIGITS = set(ARABIC_DIGITS)


def _lse(a, b):
    if a == NEG:
        return b
    if b == NEG:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _can_extend(d, l, ch):
    """Can this character follow a prefix with d digits and l letters?"""
    is_d = ch in DIGITS
    if l == 0:
        if is_d:
            return d < 4
        return 3 <= d <= 4
    if is_d:
        return False
    return l < 3


def _legal(d, l):
    return 3 <= d <= 4 and 2 <= l <= 3


def beam_decode(logp, beam=24, alpha=0.0):
    """CTC prefix beam search restricted to legal Egyptian layouts.

    alpha > 0 divides the final score by length**alpha (length normalisation).
    """
    beams = {(): (0.0, NEG)}  # prefix -> (log p ending in blank, log p ending non-blank)
    for t in range(len(logp)):
        row = logp[t]
        p_blank = row[0]
        nxt = {}
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            # stay with a blank
            cb, cn = nxt.get(prefix, (NEG, NEG))
            nxt[prefix] = (_lse(cb, total + p_blank), cn)
            # repeat the last character (absorbed by CTC)
            if prefix:
                last = prefix[-1]
                cb, cn = nxt.get(prefix, (NEG, NEG))
                nxt[prefix] = (cb, _lse(cn, pnb + row[IDX[last]]))
            d = sum(1 for c in prefix if c in DIGITS)
            l = len(prefix) - d
            pool = ARABIC_DIGITS if l == 0 else AR_LETTERS
            for ch in pool:
                if not _can_extend(d, l, ch):
                    continue
                p = row[IDX[ch]]
                if p < -30.0:  # negligible
                    continue
                if prefix and ch == prefix[-1]:
                    src = pb
                else:
                    src = total
                if src == NEG:
                    continue
                np_ = prefix + (ch,)
                cb, cn = nxt.get(np_, (NEG, NEG))
                nxt[np_] = (cb, _lse(cn, src + p))
        if len(nxt) > beam:
            keep = sorted(nxt.items(), key=lambda kv: -_lse(kv[1][0], kv[1][1]))[:beam]
            nxt = dict(keep)
        beams = nxt
    best, best_score = "", NEG
    for prefix, (pb, pnb) in beams.items():
        d = sum(1 for c in prefix if c in DIGITS)
        l = len(prefix) - d
        if not _legal(d, l):
            continue
        s = _lse(pb, pnb)
        if alpha:
            s = s / (len(prefix) ** alpha)
        if s > best_score:
            best, best_score = "".join(prefix), s
    return best


def path_beam(logp, width=64, topk=3):
    """Beam over CTC *alignments* (frame paths), collapsed to strings.

    Prefix beam search loses here because the blank probability is high and the
    probability mass sits on short prefixes; a path beam keeps the alignments
    themselves, which is where a dropped character is decided.
    """
    import heapq
    T = len(logp)
    order = [sorted(range(len(row)), key=lambda i: -row[i])[:topk] for row in logp]
    # states: tuple of class indices (the frame path) -> log prob
    beams = {(): 0.0}
    for t in range(T):
        nxt = {}
        for path, lp in beams.items():
            for ci in order[t]:
                p = logp[t][ci]
                if p < -25.0:
                    continue
                np_ = path + (ci,)
                v = lp + p
                if nxt.get(np_, NEG) < v:
                    nxt[np_] = v
        if len(nxt) > width:
            keep = sorted(nxt.items(), key=lambda kv: -kv[1])[:width]
            nxt = dict(keep)
        beams = nxt
    strings = set()
    for path in beams:
        out, prev = [], None
        for i in path:
            if i != prev and i != 0:
                out.append(ALPHABET[i])
            prev = i
        if out:
            strings.add("".join(out))
    return strings


def best_legal(logp, candidates, fallback=""):
    """Highest CTC forward-sum among legal candidates."""
    best, best_score = fallback, NEG
    seen = set()
    for c in candidates:
        if not c or c in seen:
            continue
        seen.add(c)
        if _layout(c) is None:
            continue
        sc = _ctc_logprob(logp, c)
        if sc > best_score:
            best, best_score = c, sc
    return best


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--beam", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    import torch

    model = _load()
    gt = ealpr.gt_plates(args.data)
    crops = ealpr.plate_crops(args.data)
    keys = split_keys(gt, crops, args.split)
    if args.limit:
        keys = keys[: args.limit]
    print(f"split={args.split} plates={len(keys)} beam={args.beam}", flush=True)

    rows = []
    t0 = time.time()
    for n, k in enumerate(keys, 1):
        img = cv2.imread(crops[k])
        if img is None:
            continue
        strip = row_strip(img)
        with torch.no_grad():
            logits = model(torch.tensor(strip, dtype=torch.float32))
        logp = torch.log_softmax(logits[0], dim=1).tolist()
        greedy = decode_ids(logits.argmax(2)[0].tolist())
        rep = grammar_repair(logp, greedy) if greedy else ""
        bm = beam_decode(logp, beam=args.beam) if (greedy and args.beam > 0) else ""
        bmr = grammar_repair(logp, bm) if bm else ""
        pb = path_beam(logp, width=args.width, topk=args.topk) if greedy else set()
        cand = set(pb) | {greedy, rep} | _one_edit_all(greedy)
        pbest = best_legal(logp, cand) if cand else rep
        cand2 = set(cand) | _one_edit_all(pbest)
        pbest2 = best_legal(logp, cand2) if cand2 else pbest
        # union: whichever of rep / bmr / bm has the better forward-sum score
        cands = [c for c in {rep, bmr, bm, greedy} if c and _layout(c)]
        if cands:
            uni = max(cands, key=lambda c: _ctc_logprob(logp, c))
        else:
            uni = rep
        truth = gt[k]["ltr"]
        rows.append({"key": list(k), "truth": truth, "greedy": greedy, "repair": rep,
                     "beam": bm, "beam_repair": bmr, "union": uni,
                     "pathbeam": pbest, "pathbeam2": pbest2})
        if n % 25 == 0:
            print(f"  {n}/{len(keys)}  {time.time()-t0:.0f}s", flush=True)

    out = {}
    for name in ["greedy", "repair", "beam", "beam_repair", "union", "pathbeam", "pathbeam2"]:
        ok = sum(1 for r in rows if r[name] == r["truth"])
        out[name] = {"hits": ok, "n": len(rows), "plate_exact": round(ok / len(rows), 4)}
    print(json.dumps(out, indent=1))
    print(f"seconds {time.time()-t0:.0f}")
    if args.dump:
        json.dump(rows, open(args.dump, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
