"""Parking tariff and fee quoting."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List


@dataclass
class Tariff:
    currency: str = "EGP"
    grace_minutes: int = 10
    first_hour: float = 15.0
    subsequent_hour: float = 10.0
    daily_cap: float = 120.0
    lost_ticket_fee: float = 200.0
    vat_pct: float = 0.0
    name: str = "default"

    @classmethod
    def load(cls, path: str) -> "Tariff":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def quote(self, entry: datetime, exit_: datetime) -> Dict[str, object]:
        minutes = max(0.0, (exit_ - entry).total_seconds() / 60.0)
        if minutes <= self.grace_minutes:
            hours = 0
            gross = 0.0
            lines = [{"label": f"within {self.grace_minutes} min grace", "amount": 0.0}]
        else:
            hours = max(1, math.ceil((minutes - self.grace_minutes) / 60.0))
            gross = self.first_hour + max(0, hours - 1) * self.subsequent_hour
            lines = [{"label": "first hour", "amount": self.first_hour}]
            if hours > 1:
                lines.append({"label": f"{hours - 1} x additional hour",
                              "amount": (hours - 1) * self.subsequent_hour})
        days = max(1, math.ceil(minutes / (24 * 60)))
        cap = self.daily_cap * days
        if gross > cap:
            lines.append({"label": "daily cap applied", "amount": cap - gross})
            gross = cap
        vat = round(gross * self.vat_pct / 100.0, 2)
        if vat:
            lines.append({"label": f"VAT {self.vat_pct}%", "amount": vat})
        total = round(gross + vat, 2)
        return {
            "duration_minutes": round(minutes, 1),
            "billable_hours": hours,
            "currency": self.currency,
            "lines": lines,
            "total": total,
        }


DEFAULT = Tariff()
