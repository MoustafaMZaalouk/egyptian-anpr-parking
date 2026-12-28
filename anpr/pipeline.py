"""Frame-by-frame pipeline: detect -> track -> read in zone -> ticket -> fee."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import cv2
import numpy as np

from .detect import Box, MotionVehicleDetector, detect_plates_classical, make_plate_detector
from .ocr import CharModel, read_plate
from .read_crnn import read_plate_crnn
from .platespec import PlateRead
from .store import Store
from .tariff import Tariff
from .track import IouTracker, PlateVoter
from .zone import Zone, ZoneState

GREEN = (80, 220, 120)
AMBER = (60, 190, 250)
RED = (70, 70, 230)
WHITE = (245, 245, 245)

# Arabic needs a real text shaper: OpenCV's Hershey fonts render Arabic as empty
# boxes, so overlays are drawn with PIL (raqm) when it is available.
_AR_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
]
_LAT_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def render_label(lines, colour, size: int = 22, pad: int = 8):
    """Draw stacked label lines (text, rtl) as a BGR patch; None without PIL."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None
    ar_path = next((p for p in _AR_FONTS if os.path.exists(p)), None)
    lat_path = next((p for p in _LAT_FONTS if os.path.exists(p)), None)
    if ar_path is None or lat_path is None:
        return None
    try:
        ar_font = ImageFont.truetype(ar_path, size)
        lat_font = ImageFont.truetype(lat_path, max(11, int(size * 0.60)))
        probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        items = []
        for text, rtl in lines:
            fnt = ar_font if rtl else lat_font
            bb = probe.textbbox((0, 0), text, font=fnt, direction="rtl" if rtl else "ltr")
            items.append((text, rtl, fnt, bb, bb[2] - bb[0], bb[3] - bb[1]))
        w = max(i[4] for i in items) + 2 * pad
        h = sum(i[5] for i in items) + 2 * pad + 4 * (len(items) - 1)
        img = Image.new("RGB", (max(w, 1), max(h, 1)), (18, 18, 18))
        draw = ImageDraw.Draw(img)
        y = pad
        for text, rtl, fnt, bb, tw, th in items:
            x = w - pad - tw if rtl else pad
            draw.text((x - bb[0], y - bb[1]), text, font=fnt,
                      fill=(colour[2], colour[1], colour[0]),
                      direction="rtl" if rtl else "ltr")
            y += th + 4
        return np.ascontiguousarray(np.array(img)[:, :, ::-1])
    except Exception:
        return None


@dataclass
class FrameResult:
    frame: np.ndarray
    tracks: int = 0
    reads: int = 0
    events: List[dict] = field(default_factory=list)


class ParkingPipeline:
    def __init__(self, model: CharModel, tariff: Tariff, store: Store, zone: Zone,
                 gate: str = "GATE-1", min_reads: int = 3, min_agreement: float = 0.55,
                 detector_backend: str = "classical", weights: Optional[str] = None,
                 vehicles: bool = True, read_every: int = 2, exit_mode: str = "second_read"):
        self.model = model
        self.tariff = tariff
        self.store = store
        self.zone = zone
        self.gate = gate
        self.detector = make_plate_detector(detector_backend, weights)
        self.vehicle_detector = MotionVehicleDetector() if vehicles else None
        self.tracker = IouTracker()
        self.voter = PlateVoter(min_reads=min_reads, min_agreement=min_agreement)
        self.zstate = ZoneState(zone)
        self.read_every = read_every
        # "second_read": the gate camera sees the car twice, in and out, and the
        #   second read closes the ticket (a real barrier camera).
        # "leave_zone": the ticket closes as soon as the plate leaves the zone
        #   (fine for a pass-through clip where no car is seen twice).
        if exit_mode not in ("second_read", "leave_zone"):
            raise ValueError(f"unknown exit_mode {exit_mode!r}")
        self.exit_mode = exit_mode
        self._frame_no = 0
        self._left = {}   # plate -> ts it left the zone (its exit read is due)
        self._closed_at = {}   # plate -> ts its ticket was closed

    def _recently_closed(self, plate: str, ts: datetime, seconds: int = 60) -> bool:
        """A car that has just driven out does not re-enter in the same minute."""
        last = self._closed_at.get(plate)
        return last is not None and (ts - last).total_seconds() < seconds

    def step(self, frame: np.ndarray, ts: datetime) -> FrameResult:
        self._frame_no += 1
        t = (ts - datetime(1970, 1, 1)).total_seconds()
        out = frame.copy()
        events: List[dict] = []

        vehicles = self.vehicle_detector(frame) if self.vehicle_detector else []
        plates = self.detector(frame)
        tracks = self.tracker.update(plates, t)
        by_id = {tr.id: tr for tr in tracks}

        for tr in tracks:
            state = self.zstate.update(tr.id, tr.center)
            if state == "inside" and tr.inside_since is None:
                tr.inside_since = ts
                events.append({"kind": "entered_zone", "track": tr.id, "ts": ts.isoformat()})
            elif state == "outside" and tr.inside_since is not None:
                tr.inside_since = None
                if tr.plate is not None:
                    # the vehicle has driven off; the next read of this plate at
                    # the gate is its exit read
                    self._left[tr.plate.latin] = ts
                events.append({"kind": "left_zone", "track": tr.id, "ts": ts.isoformat()})

        # read plates inside the monitoring zone only
        for tr in tracks:
            if not self.zone.contains(tr.center):
                continue
            if self._frame_no % self.read_every:
                continue
            pad = 0.06
            crop = frame[max(0, int(tr.box.y1 - pad * tr.box.h)):int(tr.box.y2 + pad * tr.box.h),
                         max(0, int(tr.box.x1 - pad * tr.box.w)):int(tr.box.x2 + pad * tr.box.w)]
            if crop.size == 0 or crop.shape[1] < 24:
                continue
            # the CTC reader is the production path; the segmenter is the fallback
            reading = None
            try:
                pr = read_plate_crnn(crop)
                if pr is not None:
                    reading = pr.read
            except Exception:
                reading = None
            if reading is None:
                reading = read_plate(crop, self.model).read
            if reading.digits and reading.letters_ar:
                tr.reads += 1
                self.voter.add(tr.id, reading)
                self.store.add_read(ts, tr.id, reading.latin, reading.confidence, reading.arabic)
                confirmed = self.voter.result(tr.id)
                if confirmed and tr.plate is None:
                    tr.plate = confirmed
                    events.append({"kind": "plate_confirmed", "track": tr.id,
                                   "plate": confirmed.latin, "ts": ts.isoformat()})

        # ticket in / out: the gate camera sees a car twice - once on the way in,
        # once on the way out - so a ticket opens on the first confirmed read
        # inside the zone and closes on the next read of the same plate after the
        # vehicle has left the zone. This is how a barrier camera works: the car
        # is inside the box in both frames, because the plate is what is read.
        for tr in tracks:
            if tr.plate is None:
                continue
            inside = self.zone.contains(tr.center)
            if self.exit_mode == "leave_zone" and not inside:
                open_t = self.store.open_ticket_for_track(tr.id)
                if open_t is not None:
                    entry = datetime.fromisoformat(open_t["entry_ts"])
                    quote = self.tariff.quote(entry, ts)
                    self.store.close_ticket(open_t["id"], ts, quote)
                    self.store.add_event(ts, "exit", open_t["plate_latin"], tr.id,
                                         {"ticket": open_t["id"], "fee": quote["total"],
                                          "duration_min": quote["duration_minutes"]})
                    events.append({"kind": "exit", "track": tr.id,
                                   "plate": open_t["plate_latin"], "ticket": open_t["id"],
                                   "fee": quote["total"], "ts": ts.isoformat()})
                continue
            if not (inside and tr.inside_since is not None):
                continue
            same_plate = self.store.open_ticket_for_plate(tr.plate.latin)
            if same_plate is not None and tr.plate.latin in self._left:
                entry = datetime.fromisoformat(same_plate["entry_ts"])
                quote = self.tariff.quote(entry, ts)
                self.store.close_ticket(same_plate["id"], ts, quote)
                self.store.add_event(ts, "exit", same_plate["plate_latin"], tr.id,
                                     {"ticket": same_plate["id"], "fee": quote["total"],
                                      "duration_min": quote["duration_minutes"]})
                events.append({"kind": "exit", "track": tr.id, "plate": same_plate["plate_latin"],
                               "ticket": same_plate["id"], "fee": quote["total"],
                               "ts": ts.isoformat()})
                self._left.pop(tr.plate.latin, None)
                self._closed_at[tr.plate.latin] = ts
            elif (same_plate is None and self.store.open_ticket_for_track(tr.id) is None
                  and self._recently_closed(tr.plate.latin, ts) is False):
                tid = self.store.open_ticket(tr.plate.latin, tr.plate.arabic, ts, tr.id,
                                             self.gate, tr.plate.confidence,
                                             tr.plate.to_dict())
                tr.ticket_id = tid
                self.store.add_event(ts, "entry", tr.plate.latin, tr.id,
                                     {"ticket": tid, "arabic": tr.plate.arabic})
                events.append({"kind": "entry", "track": tr.id, "plate": tr.plate.latin,
                               "ticket": tid, "ts": ts.isoformat()})

        self._annotate(out, frame, tracks, vehicles, ts)
        return FrameResult(out, len(tracks), sum(tr.reads for tr in tracks), events)

    def _annotate(self, out, frame, tracks, vehicles, ts):
        self.zone.draw(out)
        for v in vehicles:
            cv2.rectangle(out, (v.x1, v.y1), (v.x2, v.y2), (120, 120, 120), 1)
        # only draw tracks seen in this frame; a track that is missing is a
        # memory of a car that has driven off, not something on screen
        tracks = [tr for tr in tracks if tr.missing == 0]
        for tr in tracks:
            b = tr.box
            colour = GREEN if tr.plate else AMBER
            cv2.rectangle(out, (b.x1, b.y1), (b.x2, b.y2), colour, 2)
            if tr.plate:
                # Arabic first and large: it is the plate as it is printed.
                # Latin second, small: a transliteration for non-Arabic readers.
                lines = [(tr.plate.arabic, True),
                         (f"{tr.plate.latin}  {tr.plate.confidence * 100:.0f}%", False)]
            else:
                lines = [(f"#{tr.id}  reading {tr.reads}", False)]
            patch = render_label(lines, colour, size=27)
            if patch is not None:
                lh, lw = patch.shape[:2]
                y0 = max(0, b.y1 - lh - 4)
                x0 = max(0, min(b.x1, out.shape[1] - lw))
                out[y0:y0 + lh, x0:x0 + lw] = patch
            else:
                # fallback: Latin only, since the Hershey fonts cannot shape Arabic
                sub = tr.plate.latin if tr.plate else f"reading {tr.reads}"
                cv2.rectangle(out, (b.x1, max(0, b.y1 - 26)), (b.x1 + 200, b.y1), (20, 20, 20), -1)
                cv2.putText(out, f"#{tr.id} {sub}", (b.x1 + 6, max(14, b.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        cv2.rectangle(out, (0, 0), (out.shape[1], 34), (18, 18, 18), -1)
        cv2.putText(out, f"ANPR  |  {ts:%Y-%m-%d %H:%M:%S}  |  tracks {len(tracks)}",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
