"""Egyptian licence-plate grammar.

Egyptian plates carry two scripts in separate fields:

    +------------------------------------------+
    | EGYPT                            مصر     |   <- colour-coded header band
    +------------------------------------------+
    |   ٤ ٥ ٦ ٧        |        ط  ب  ج        |   <- digits (left) | letters (right)
    +------------------------------------------+

* the numeric field is Arabic-Indic on every plate, and Western digits on the
  newer international series;
* the letter field is Arabic; the international series prints the Latin
  equivalent underneath;
* the number of digits/letters depends on the governorate (Cairo 3+3,
  Giza 4+2, every other governorate 4+3);
* the header colour encodes the vehicle category.

This module holds the grammar, the script mapping and the reconciliation used
to combine an Arabic read and a Latin read of the same plate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
LATIN_DIGITS = "0123456789"
AR_DIGIT_TO_LATIN: Dict[str, str] = {a: str(i) for i, a in enumerate(ARABIC_DIGITS)}
LATIN_TO_AR_DIGIT: Dict[str, str] = {v: k for k, v in AR_DIGIT_TO_LATIN.items()}

# Arabic letter <-> Latin letter used by the licensing authority (Wikipedia,
# "Vehicle registration plates of Egypt", and the 2024 interior-ministry decree
# for the international series).
LETTER_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("أ", "A"), ("ب", "B"), ("ج", "G"), ("د", "D"), ("ر", "R"), ("س", "S"),
    ("ص", "C"), ("ط", "T"), ("ع", "E"), ("ف", "F"), ("ق", "K"), ("ل", "L"),
    ("م", "M"), ("ن", "N"), ("ه", "H"), ("و", "W"), ("ى", "Y"),
)
AR_TO_LAT: Dict[str, str] = dict(LETTER_PAIRS)
LAT_TO_AR: Dict[str, str] = {v: k for k, v in LETTER_PAIRS}
AR_LETTERS = "".join(a for a, _ in LETTER_PAIRS)
LAT_LETTERS = "".join(l for _, l in LETTER_PAIRS)

# glyph variants seen on worn plates or produced by OCR
AR_NORMALISE: Dict[str, str] = {
    "ھ": "ه", "هـ": "ه", "ة": "ه", "ي": "ى", "ی": "ى", "إ": "أ", "آ": "أ", "ا": "أ",
}

# Documented plate-code suffixes (last letters read) -> governorate.
GOVERNORATE_2: Dict[str, str] = {
    "صأ": "Qena", "صق": "Luxor", "صو": "Aswan", "طد": "Damietta", "طم": "Damietta",
    "جم": "Matrouh", "جى": "Matrouh", "طع": "Port Said", "طب": "Port Said",
    "طص": "Ismailia", "طن": "Ismailia", "طس": "Suez", "طر": "Red Sea",
    "طأ": "North Sinai", "طج": "South Sinai", "جه": "Matrouh", "جب": "New Valley",
}
GOVERNORATE_1: Dict[str, str] = {
    "أ": "Cairo", "س": "Alexandria", "ق": "Qalyubia", "ر": "Sharqia", "م": "Monufia",
    "ب": "Beheira", "د": "Dakahlia", "ع": "Gharbia", "ل": "Kafr El Sheikh",
    "ف": "Faiyum", "و": "Beni Suef", "ن": "Minya", "ى": "Asyut", "ه": "Sohag",
}

# header colour -> vehicle category (RGB)
CATEGORY_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "private": (86, 180, 233),      # light blue
    "taxi": (243, 146, 32),         # orange
    "truck": (200, 40, 40),         # red
    "bus": (150, 150, 150),         # grey
    "tourist": (222, 205, 160),     # beige
    "diplomatic": (30, 130, 76),    # green
    "customs": (240, 210, 60),      # yellow
    "police": (20, 40, 90),         # dark blue
}

FORMATS = {
    "cairo": (3, 3),
    "giza": (4, 2),
    "governorate": (4, 3),
}


def normalise_arabic(text: str) -> str:
    out = []
    for ch in text:
        ch = AR_NORMALISE.get(ch, ch)
        if ch in AR_TO_LAT or ch in ARABIC_DIGITS:
            out.append(ch)
    return "".join(out)


def digits_to_latin(text: str) -> str:
    """Convert Arabic-Indic digits to Western digits, drop everything else."""
    return "".join(AR_DIGIT_TO_LATIN.get(c, c) for c in text if c in LATIN_DIGITS or c in ARABIC_DIGITS)


def digits_to_arabic(text: str) -> str:
    return "".join(LATIN_TO_AR_DIGIT.get(c, c) for c in text)


def governorate_hint(letters_reading_order: str) -> Optional[str]:
    """Best-effort governorate from the documented plate-code suffix."""
    s = normalise_arabic(letters_reading_order)
    if not s:
        return None
    if len(s) >= 2 and s[-2:] in GOVERNORATE_2:
        return GOVERNORATE_2[s[-2:]]
    if s[-1] in GOVERNORATE_1:
        return GOVERNORATE_1[s[-1]]
    return None


def classify_format(n_digits: int, n_letters: int) -> Optional[str]:
    for name, (d, l) in FORMATS.items():
        if (n_digits, n_letters) == (d, l):
            return name
    return None


@dataclass
class PlateRead:
    """One plate reading, script-resolved and format-checked."""

    digits: str = ""                 # Western digits, e.g. "3945"
    letters_ar: str = ""             # Arabic letters, reading order (right -> left)
    letters_lat: str = ""            # Latin letters, reading order
    confidence: float = 0.0
    scripts: str = "arabic"          # arabic | latin | both
    valid: bool = False
    format: str = ""
    governorate: str = ""
    issues: List[str] = field(default_factory=list)
    bands: List[dict] = field(default_factory=list)

    @property
    def arabic_digits(self) -> str:
        return digits_to_arabic(self.digits)

    @property
    def arabic(self) -> str:
        """Plate as it reads on the car: digits field then letters field."""
        parts = [p for p in (self.arabic_digits, self.letters_ar) if p]
        return " ".join(parts)

    @property
    def latin(self) -> str:
        """Stable ASCII key: digits + Latin letters (e.g. 3945-TBG)."""
        if self.digits and self.letters_lat:
            return f"{self.digits}-{self.letters_lat}"
        return self.digits or self.letters_lat

    def to_dict(self) -> dict:
        return {
            "digits": self.digits,
            "letters_ar": self.letters_ar,
            "letters_lat": self.letters_lat,
            "arabic": self.arabic,
            "latin": self.latin,
            "confidence": round(self.confidence, 4),
            "scripts": self.scripts,
            "valid": self.valid,
            "format": self.format,
            "governorate": self.governorate,
            "issues": list(self.issues),
        }


def reconcile(
    ar_digits: str = "",
    ar_letters: str = "",
    lat_digits: str = "",
    lat_letters: str = "",
    conf_ar: float = 0.0,
    conf_lat: float = 0.0,
) -> PlateRead:
    """Combine an Arabic read and a Latin read of the same plate.

    The Arabic field is authoritative when both are present and disagree: it is
    the field that is printed largest and is present on every plate series.
    Disagreement is recorded in ``issues`` instead of being hidden.
    """
    read = PlateRead()
    d_ar = digits_to_latin(ar_digits)
    d_lat = digits_to_latin(lat_digits)
    l_ar = normalise_arabic(ar_letters)
    l_lat = "".join(c for c in lat_letters.upper() if c in LAT_LETTERS)

    if d_ar and d_lat and d_ar != d_lat:
        read.issues.append(f"digit mismatch ar={d_ar} lat={d_lat}")
    if l_ar and l_lat:
        l_from_ar = "".join(AR_TO_LAT[c] for c in l_ar)
        if l_from_ar != l_lat:
            read.issues.append(f"letter mismatch ar={l_from_ar} lat={l_lat}")

    if d_ar:
        read.digits = d_ar
    elif d_lat:
        read.digits = d_lat
    if l_ar:
        read.letters_ar = l_ar
        read.letters_lat = "".join(AR_TO_LAT[c] for c in l_ar)
    elif l_lat:
        read.letters_lat = l_lat
        read.letters_ar = "".join(LAT_TO_AR[c] for c in l_lat)

    if l_ar and l_lat:
        read.scripts = "both"
    elif l_ar:
        read.scripts = "arabic"
    elif l_lat:
        read.scripts = "latin"

    read.confidence = max(conf_ar, conf_lat) if (conf_ar or conf_lat) else 0.0
    read.format = classify_format(len(read.digits), len(read.letters_ar)) or ""
    read.valid = bool(read.digits and read.letters_ar and read.format)
    if read.valid:
        read.governorate = governorate_hint(read.letters_ar) or ""
    else:
        read.issues.append(
            f"format {len(read.digits)} digits / {len(read.letters_ar)} letters "
            "is not a documented Egyptian layout"
        )
    return read
