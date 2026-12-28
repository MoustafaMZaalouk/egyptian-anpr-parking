"""Multi-object tracking and multi-frame plate voting."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .detect import Box, iou
from .platespec import PlateRead


@dataclass
class Track:
    id: int
    box: Box
    first_ts: float
    last_ts: float
    hits: int = 1
    missing: int = 0
    plate: Optional[PlateRead] = None
    reads: int = 0
    inside_since: Optional[float] = None
    ticket_id: Optional[str] = None
    history: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def center(self) -> Tuple[float, float]:
        return self.box.center


class IouTracker:
    """Greedy IoU tracker with persistent ids (Hungarian assignment)."""

    def __init__(self, max_missing: int = 12, min_iou: float = 0.25):
        self.max_missing = max_missing
        self.min_iou = min_iou
        self.tracks: Dict[int, Track] = {}
        self._next = 1

    def update(self, boxes: List[Box], ts: float) -> List[Track]:
        from scipy.optimize import linear_sum_assignment

        ids = list(self.tracks)
        matched = set()
        if ids and boxes:
            cost = np.zeros((len(ids), len(boxes)))
            for i, tid in enumerate(ids):
                for j, b in enumerate(boxes):
                    cost[i, j] = -iou(self.tracks[tid].box, b)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if -cost[i, j] >= self.min_iou:
                    tid = ids[i]
                    t = self.tracks[tid]
                    t.box = boxes[j]
                    t.last_ts = ts
                    t.hits += 1
                    t.missing = 0
                    t.history.append(boxes[j].center)
                    matched.add(j)
        for j, b in enumerate(boxes):
            if j in matched:
                continue
            t = Track(self._next, b, ts, ts)
            t.history.append(b.center)
            self.tracks[t.id] = t
            self._next += 1
        for tid in list(self.tracks):
            t = self.tracks[tid]
            if t.last_ts < ts:
                t.missing += 1
                if t.missing > self.max_missing:
                    del self.tracks[tid]
        return list(self.tracks.values())


class PlateVoter:
    """Multi-frame plate voting.

    Every read adds its characters to per-position vote buckets weighted by the
    read confidence. A plate is accepted when it has enough support and the
    winning characters agree across frames.
    """

    def __init__(self, min_reads: int = 3, min_agreement: float = 0.6):
        self.min_reads = min_reads
        self.min_agreement = min_agreement
        self._votes: Dict[int, List[Counter]] = defaultdict(list)
        self._conf: Dict[int, float] = defaultdict(float)
        self._n: Counter = Counter()

    def add(self, track_id: int, read: PlateRead) -> None:
        if not read.digits or not read.letters_ar:
            return
        seq = list(read.digits) + list(read.letters_ar)
        self._n[track_id] += 1
        self._conf[track_id] = max(self._conf[track_id], read.confidence)
        buckets = self._votes[track_id]
        while len(buckets) < len(seq):
            buckets.append(Counter())
        for i, ch in enumerate(seq):
            buckets[i][ch] += max(0.05, read.confidence)

    def result(self, track_id: int) -> Optional[PlateRead]:
        n = self._n[track_id]
        if n < self.min_reads:
            return None
        buckets = self._votes[track_id]
        if not buckets:
            return None
        text, agree = [], []
        for b in buckets:
            ch, v = b.most_common(1)[0]
            total = sum(b.values())
            text.append(ch)
            agree.append(v / total if total else 0.0)
        if min(agree) < self.min_agreement:
            return None
        s = "".join(text)
        digits = "".join(c for c in s if c in "0123456789")
        letters = "".join(c for c in s if c not in "0123456789")
        from .platespec import reconcile
        return reconcile(ar_digits=digits, ar_letters=letters,
                         conf_ar=self._conf[track_id])

    def reads(self, track_id: int) -> int:
        return self._n[track_id]
