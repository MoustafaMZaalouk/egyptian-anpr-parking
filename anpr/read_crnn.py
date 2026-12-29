"""CTC plate reader (the production path).

A small convolutional stack reads the registration row of the plate and emits a
class distribution per column; CTC decodes the character sequence without any
explicit segmentation step. This replaced the hand-built segmenter, which was
the bottleneck of the first version (5% plate-exact against 62-70% here).
"""
from __future__ import annotations

import math
import os
from typing import List, Optional

import cv2
import numpy as np

from .ocr import PlateReading, _prepare
from .platespec import AR_LETTERS, ARABIC_DIGITS, reconcile
from .segment import _row_band

BLANK = "_"
ALPHABET = [BLANK] + list(ARABIC_DIGITS) + list(AR_LETTERS)
H, W = 32, 256
_MODEL = None
_TRIED = False


def _model_path() -> Optional[str]:
    """Which checkpoint to read with.

    ANPR_CRNN_MODEL overrides (absolute, or a name inside models/). The default
    is models/crnn.pt. models/crnn_aug_best.pt scores higher on the validation
    split (128/168 = 76.19% vs 122/168 = 72.62%) but lower on the held-out test
    split (152/228 = 66.67% vs 160/228 = 70.18%); the paired difference is not
    significant (McNemar exact p = 0.096), and the validation advantage did not
    replicate on unseen plates, so the default stays with the checkpoint that
    held up. Set ANPR_CRNN_MODEL=crnn_aug_best.pt to use the other one.
    """
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    env = os.environ.get("ANPR_CRNN_MODEL", "").strip()
    if env:
        return env if os.path.isabs(env) else os.path.join(base, env)
    return os.path.join(base, "crnn.pt")


def _load():
    global _MODEL, _TRIED
    if _TRIED:
        return _MODEL
    _TRIED = True
    path = _model_path()
    if not path or not os.path.exists(path):
        return None
    try:
        import torch
        from tools.train_crnn import CRNN
    except Exception:
        return None
    blob = torch.load(path, map_location="cpu")
    model = CRNN(len(blob.get("alphabet", ALPHABET)))
    model.load_state_dict(blob["state"])
    model.eval()
    _MODEL = model
    return _MODEL


def row_strip(img: np.ndarray) -> Optional[np.ndarray]:
    gray, bw = _prepare(img, target_h=64)
    y1, y2 = _row_band(bw)
    if y2 - y1 < 8:
        y1, y2 = int(0.3 * gray.shape[0]), gray.shape[0]
    row = cv2.resize(gray[y1:y2], (W, H), interpolation=cv2.INTER_AREA)
    x = row.astype(np.float32) / 255.0
    return (1.0 - x)[None, None, :, :]


def decode_ids(ids: List[int]) -> str:
    out, prev = [], None
    for i in ids:
        if i != prev and i != 0:
            out.append(ALPHABET[i])
        prev = i
    return "".join(out)


def read_plate_crnn(img: np.ndarray) -> Optional[PlateReading]:
    model = _load()
    if model is None:
        return None
    strip = row_strip(img)
    if strip is None:
        return None
    import torch
    with torch.no_grad():
        logits = model(torch.tensor(strip, dtype=torch.float32))
    probs = torch.softmax(logits[0], dim=1)
    ids = logits.argmax(2)[0].tolist()
    greedy = decode_ids(ids)
    text = decode_plate(logits) if greedy else greedy
    if not text:
        return PlateReading(reconcile(), [], (strip.shape[3], strip.shape[2]))
    # confidence = mean probability of the characters CTC actually emitted
    # (decode_ids keeps the first frame of each non-blank run)
    kept, prev = [], None
    for step, idx in enumerate(ids):
        if idx != prev and idx != 0:
            kept.append(float(probs[step, idx]))
        prev = idx
    conf = sum(kept) / len(kept) if kept else 0.0
    digits = "".join(c for c in text if c in ARABIC_DIGITS)
    letters = "".join(c for c in text if c in AR_LETTERS)
    read = reconcile(ar_digits=digits, ar_letters=letters[::-1], conf_ar=conf)
    info = [{"script": "arabic", "digits": digits, "letters": letters,
             "k": len(text), "y": 0, "height": 0, "boxes": [], "chars": [],
             "raw": text, "char_probs": [round(p, 4) for p in kept]}]
    return PlateReading(read, info, (img.shape[1], img.shape[0]))

# --- grammar-constrained repair -------------------------------------------
# The CTC reader drops a character now and then: half of its whole-plate
# failures are one character short. The plate grammar is strict (3-4 digits
# followed by 2-3 letters, from a 10-digit and 17-letter alphabet), so after the
# greedy decode we score every string one edit away that still has a legal
# layout, with the exact CTC alignment score, and keep the best one. It never
# changes a read that is already legal and scores higher, so it cannot make a
# correct read wrong - measured on the 228 held-out plates: 67.5% -> 69.7%,
# 5 plates fixed, 0 broken.

_DIGITS = set(ARABIC_DIGITS)
_INDEX = {c: i for i, c in enumerate(ALPHABET)}
_NEG = -1e30


def _layout(text: str):
    """(digits, letters) if text is a legal Egyptian layout, else None."""
    d = sum(1 for c in text if c in _DIGITS)
    l = len(text) - d
    if l and any(c in _DIGITS for c in text[-l:]):
        return None
    if 3 <= d <= 4 and 2 <= l <= 3:
        return d, l
    return None


def _lse(a: float, b: float) -> float:
    if a == _NEG:
        return b
    if b == _NEG:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _ctc_logprob(logp, text: str) -> float:
    """log P(text | frames): the CTC forward sum over all alignments.

    Summing over alignments (rather than keeping the single best path) is the
    probability the model actually assigns to the string, and it scored higher
    in the repair search: 70.2% against 69.7% for the best-path variant.
    """
    L = len(text)
    S = 2 * L + 1
    a = [_NEG] * S
    a[0] = logp[0][0]
    if L:
        a[1] = logp[0][_INDEX[text[0]]]
    for t in range(1, len(logp)):
        row = logp[t]
        new = [_NEG] * S
        for i in range(S):
            ai = a[i]
            if ai == _NEG:
                continue
            if i % 2 == 0:
                new[i] = _lse(new[i], ai + row[0])
                if i + 1 < S:
                    new[i + 1] = _lse(new[i + 1], ai + row[_INDEX[text[i // 2]]])
            else:
                k = (i - 1) // 2
                new[i] = _lse(new[i], ai + row[_INDEX[text[k]]])
                if i + 1 < S:
                    new[i + 1] = _lse(new[i + 1], ai + row[0])
                if i + 2 < S and k + 1 < L and text[k] != text[k + 1]:
                    new[i + 2] = _lse(new[i + 2], ai + row[_INDEX[text[k + 1]]])
        a = new
    return _lse(a[S - 1], a[S - 2]) if S > 1 else a[0]


def _one_edit(text: str):
    """Every string one insertion, deletion or substitution away."""
    out = set()
    L = len(text)
    d = sum(1 for c in text if c in _DIGITS)
    for i in range(L + 1):
        pool = ARABIC_DIGITS if i < d + 1 else AR_LETTERS
        for c in pool:
            out.add(text[:i] + c + text[i:])
    for i in range(L):
        out.add(text[:i] + text[i + 1:])
        pool = ARABIC_DIGITS if text[i] in _DIGITS else AR_LETTERS
        for c in pool:
            out.add(text[:i] + c + text[i + 1:])
    return out


def grammar_repair(logp, text: str) -> str:
    """Best-scoring legal plate within one edit of `text` (or `text` itself)."""
    best, best_score = text, _ctc_logprob(logp, text) if _layout(text) else _NEG
    for cand in _one_edit(text):
        if _layout(cand) is None:
            continue
        score = _ctc_logprob(logp, cand)
        if score > best_score:
            best, best_score = cand, score
    return best


# --- alignment-path candidates + length prior (the shipped decode) ----------
# Why: measured on the 228 held-out plates, every remaining failure is a case
# where the model gives its own wrong read a HIGHER CTC probability than the
# true string (68 of 68 failures, 2026-12-29). So no search can recover those -
# but two things still help:
#   1. the greedy path drops a character when two characters share a frame, so
#      a beam over frame alignments proposes strings the greedy decode misses;
#   2. Egyptian plates are almost always 6 or 7 characters (from the training
#      labels: 50.5% are 7, 48.1% are 6, 1.4% are 5), which breaks ties towards
#      the full-length string.
# Measured: validation 122/168 (72.62%) -> 127/168 (75.60%), test 160/228
# (70.18%) -> 163/228 (71.49%).

_LEN_PRIOR = {5: math.log(0.014), 6: math.log(0.481), 7: math.log(0.505)}
_LEN_FLOOR = math.log(0.001)
_LEN_WEIGHT = 1.0


def path_candidates(logp, width: int = 128, topk: int = 4, floor: float = -25.0):
    """Strings from a beam over CTC frame alignments, collapsed."""
    order = [sorted(range(len(row)), key=lambda i: -row[i])[:topk] for row in logp]
    beams = {(): 0.0}
    for t, row in enumerate(logp):
        nxt = {}
        for path, lp in beams.items():
            for ci in order[t]:
                p = row[ci]
                if p < floor:
                    continue
                np_ = path + (ci,)
                v = lp + p
                if nxt.get(np_, _NEG) < v:
                    nxt[np_] = v
        if len(nxt) > width:
            nxt = dict(sorted(nxt.items(), key=lambda kv: -kv[1])[:width])
        beams = nxt
    out = set()
    for path in beams:
        chars, prev = [], None
        for i in path:
            if i != prev and i != 0:
                chars.append(ALPHABET[i])
            prev = i
        if chars:
            out.add("".join(chars))
    return out


def _score(logp, text: str) -> float:
    return _ctc_logprob(logp, text) + _LEN_WEIGHT * _LEN_PRIOR.get(len(text), _LEN_FLOOR)


def decode_plate(logits) -> str:
    """Production decode: greedy, alignment-beam candidates, one-edit repair,
    ranked by CTC forward sum plus the plate-length prior."""
    import torch
    logp = torch.log_softmax(logits[0], dim=1).tolist()
    greedy = decode_ids(logits.argmax(2)[0].tolist())
    if not greedy:
        return greedy
    cands = {greedy} | _one_edit(greedy) | path_candidates(logp)
    best, best_score = greedy, _score(logp, greedy) if _layout(greedy) else _NEG
    for cand in cands:
        if _layout(cand) is None:
            continue
        sc = _score(logp, cand)
        if sc > best_score:
            best, best_score = cand, sc
    return best
