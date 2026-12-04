import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from models import Conditions, ForecastGroup, Layer, Observation, Taf


class ParseError(Exception):
    """Text that cannot be turned into a Taf. main.py catches this."""


# --------------------------------------------------------------------------
# 1. Token patterns: one small regex per kind of token
# --------------------------------------------------------------------------
WIND_RE = re.compile(r"^(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT$")  # 09010KT, VRB03KT, 27015G25KT
VIS_RE = re.compile(r"^\d{4}$")  # 4000, 9999
CLOUD_RE = re.compile(r"^(FEW|SCT|BKN|OVC)(\d{3})(?:CB|TCU)?$")  # BKN040, FEW020CB
NO_CLOUD = {"SKC", "NSC", "CLR", "NCD"}

_DESCRIPTOR = "MI|PR|BC|DR|BL|SH|TS|FZ"
_PHENOMENON = "DZ|RA|SN|SG|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY|PO|SQ|FC|SS|DS"
WEATHER_RE = re.compile(
    rf"^(?:[+-]|VC)?(?:(?:{_DESCRIPTOR})(?:{_PHENOMENON})*|(?:{_PHENOMENON})+)$"
)  # RA, -RA, +TSRA, SHRA, FZFG, HZ, FU, TS

PERIOD_RE = re.compile(r"^(\d{2})(\d{2})/(\d{2})(\d{2})$")  # 1803/1806
FM_RE = re.compile(r"^FM(\d{2})(\d{2})(\d{2})$")  # FM181800
PROB_RE = re.compile(r"^PROB(30|40)$")
TXTN_RE = re.compile(r"^(TX|TN)(M?\d{2})/\d{4}Z$")  # TX22/1807Z
TIME_Z_RE = re.compile(r"^(\d{2})(\d{2})(\d{2})Z$")  # 172200Z
TEMP_RE = re.compile(r"^(M?\d{2})/(M?\d{2}|//)$")  # METAR temperature/dew point: 26/15, M01/M03

# METAR tokens we deliberately ignore (they are valid, just not verified):
# pressure, RVR, directional visibility, variable wind sector, AUTO/COR flags.
IGNORE_RE = re.compile(
    r"^(Q\d{4}|A\d{4}|R\d{2}[LCR]?/\S+|\d{4}(?:N|NE|E|SE|S|SW|W|NW)|\d{3}V\d{3}|AUTO|COR|NDV)$"
)

# Where a METAR stops being an observation and starts being a forecast.
METAR_STOP_WORDS = {"BECMG", "TEMPO", "NOSIG", "RMK", "TREND"}

# Finding reports inside a big block of text.
TAF_START_RE = re.compile(r"\bTAF(?=\s+(?:(?:AMD|COR|CCA|CCB|RTD)\s+)*[A-Z]{4}\s+\d{6}Z)")
REPORT_START_RE = re.compile(r"\b(?:METAR|SPECI)(?=\s+(?:(?:COR|AUTO)\s+)*[A-Z]{4}\b)")
# Ogimet's page has lines like "SA    02/12/2026 19:00->" above each report. Drop them.
HEADER_LINE_RE = re.compile(r"(?m)^[ \t]*(?:SA|SP|FC|FT)[ \t]+\d{2}/\d{2}/\d{4}.*$")


# --------------------------------------------------------------------------
# 2. Time helpers: day-of-month + hour -> a real datetime
# --------------------------------------------------------------------------
def _now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC, like everything else here


def _shift_month(year: int, month: int, delta: int) -> Tuple[int, int]:
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


def resolve_time(day: int, hour: int, minute: int, near: datetime) -> datetime:
    """TAFs and METARs only say 'day 03, hour 18'. Which month? The one that
    puts the result closest to `near`.

    This also handles:
      * month ends: '0124' seen from 30 Nov gives 2 Dec 00:00
      * hour 24: TAFs write 0324 for 'end of day 03' (= day 04, 00:00)
    Pass a `near` that is within about 15 days of the real time.
    """
    best: Optional[datetime] = None
    for delta in (-1, 0, 1):
        year, month = _shift_month(near.year, near.month, delta)
        try:
            candidate = datetime(year, month, day) + timedelta(hours=hour, minutes=minute)
        except ValueError:  # e.g. day 31 in a 30-day month
            continue
        if best is None or abs(candidate - near) < abs(best - near):
            best = candidate
    if best is None:
        raise ParseError(f"Day {day} does not exist near {near:%Y-%m}.")
    return best


def _minutes_between(start: datetime, moment: datetime) -> int:
    return int((moment - start).total_seconds() // 60)


def _signed(text: str) -> int:
    """'M01' -> -1, '22' -> 22 (METAR/TAF write minus as M)."""
    return -int(text[1:]) if text.startswith("M") else int(text)


# --------------------------------------------------------------------------
# 3. Reading tokens into Conditions (shared by TAF groups and METARs)
# --------------------------------------------------------------------------
def _read_conditions(tokens: List[str], skipped: List[str]) -> Conditions:
    """Fields the tokens do not mention stay None (= 'not mentioned')."""
    c = Conditions()
    for tok in tokens:
        m = WIND_RE.match(tok)
        if m:
            c.wind_variable = m.group(1) == "VRB"
            c.wind_dir = None if c.wind_variable else int(m.group(1))
            c.wind_speed = int(m.group(2))
            c.wind_gust = int(m.group(3)) if m.group(3) else None
            continue
        if tok == "CAVOK":
            c.visibility_m, c.clouds, c.precip = 9999, [], []
            continue
        if VIS_RE.match(tok):
            c.visibility_m = int(tok)
            continue
        m = CLOUD_RE.match(tok)
        if m:
            if c.clouds is None:
                c.clouds = []
            c.clouds.append(Layer(amount=m.group(1), base_ft=int(m.group(2)) * 100))
            continue
        if tok in NO_CLOUD:
            c.clouds = []
            continue
        if tok == "NSW":
            c.precip = []
            continue
        if WEATHER_RE.match(tok):
            if c.precip is None:
                c.precip = []
            c.precip.append(tok)
            continue
        m = TEMP_RE.match(tok)
        if m:
            c.temperature = _signed(m.group(1))
            continue
        if IGNORE_RE.match(tok):
            continue
        skipped.append(tok)
    return c


def _merge(prevailing: Conditions, change: Conditions) -> Conditions:
    """Prevailing conditions, with whatever the change group mentions replaced."""
    merged = prevailing.model_copy(deep=True)
    if change.wind_speed is not None:  # wind is one bundle: direction+speed+gust together
        merged.wind_dir = change.wind_dir
        merged.wind_variable = change.wind_variable
        merged.wind_speed = change.wind_speed
        merged.wind_gust = change.wind_gust
    if change.visibility_m is not None:
        merged.visibility_m = change.visibility_m
    if change.precip is not None:
        merged.precip = list(change.precip)
    if change.clouds is not None:
        merged.clouds = [layer.model_copy() for layer in change.clouds]
    return merged


# --------------------------------------------------------------------------
# 4. TAF parsing
# --------------------------------------------------------------------------
def split_tafs(text: str) -> List[str]:
    """One string per TAF, however many were pasted or downloaded."""
    text = HEADER_LINE_RE.sub("", text)
    starts = [m.start() for m in TAF_START_RE.finditer(text)]
    blocks = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
    return [block.split("=")[0].strip() + "=" for block in blocks]


def parse_taf(text: str, ref: Optional[datetime] = None) -> Taf:
    """Parse ONE TAF. `ref` is roughly when it was issued (UTC); it only decides
    which month the day numbers belong to. Defaults to now."""
    ref = ref or _now_utc()
    tokens = text.replace("=", " ").split()
    try:
        if tokens[0] != "TAF":
            raise ParseError("A TAF must start with the word TAF.")
        i = 1
        status = "NORMAL"
        while tokens[i] in {"AMD", "COR", "CCA", "CCB", "RTD"}:
            status = tokens[i]
            i += 1
        station = tokens[i]
        issue_m = TIME_Z_RE.match(tokens[i + 1])
        if not issue_m:
            raise ParseError(f"Bad issue time '{tokens[i + 1]}' (expected like 172200Z).")
        period_m = PERIOD_RE.match(tokens[i + 2])
        if not period_m:
            raise ParseError(f"TAF has no valid period (got '{tokens[i + 2]}'); NIL or cancelled?")
    except IndexError:
        raise ParseError("TAF is too short to read.") from None
    rest = tokens[i + 3:]

    d, h, mi = (int(x) for x in issue_m.groups())
    issue_time = resolve_time(d, h, mi, ref)
    sd, sh, ed, eh = (int(x) for x in period_m.groups())
    valid_start = resolve_time(sd, sh, 0, issue_time)
    valid_end = resolve_time(ed, eh, 0, valid_start)
    valid_minutes = _minutes_between(valid_start, valid_end)
    if valid_minutes <= 0:
        raise ParseError("TAF valid period ends before it starts.")

    # ---- walk the tokens, cutting them into groups ------------------------
    tx: Optional[int] = None
    tn: Optional[int] = None
    base_tokens: List[str] = []
    raw: List[Dict] = []  # one dict per change group
    current: Optional[Dict] = None  # None = still inside the BASE group
    k = 0
    while k < len(rest):
        tok = rest[k]

        m = TXTN_RE.match(tok)  # belongs to the whole TAF, not to a group
        if m:
            if m.group(1) == "TX":
                tx = _signed(m.group(2))
            else:
                tn = _signed(m.group(2))
            k += 1
            continue

        if tok in ("BECMG", "TEMPO", "INTER") or PROB_RE.match(tok):
            kind = "TEMPO" if tok == "INTER" else tok
            probability = None
            if PROB_RE.match(tok):  # PROB30 [TEMPO] 1803/1806 ...
                probability, kind = int(tok[4:]), "PROB"
                if k + 1 < len(rest) and rest[k + 1] == "TEMPO":
                    k += 1
            k += 1
            window = PERIOD_RE.match(rest[k]) if k < len(rest) else None
            if not window:
                raise ParseError(f"{tok} must be followed by a time window like 1803/1806.")
            current = {"kind": kind, "probability": probability,
                       "window": window.groups(), "tokens": []}
            raw.append(current)
            k += 1
            continue

        m = FM_RE.match(tok)
        if m:
            current = {"kind": "FM", "probability": None, "fm": m.groups(), "tokens": []}
            raw.append(current)
            k += 1
            continue

        (current["tokens"] if current else base_tokens).append(tok)
        k += 1

    # ---- turn the raw groups into ForecastGroups, with inheritance --------
    skipped: List[str] = []
    base = _read_conditions(base_tokens, skipped)
    groups = [ForecastGroup(kind="BASE", start_min=0, end_min=valid_minutes, conditions=base)]
    prevailing = base  # what holds "right now" as we walk through the TAF

    for item in raw:
        change = _read_conditions(item["tokens"], skipped)
        merged = _merge(prevailing, change)
        if item["kind"] == "FM" and change.precip is None:
            # FM supersedes everything before it, so a weather group left out means
            # "no significant weather". Rain from an earlier BECMG must NOT carry over.
            merged.precip = []

        if item["kind"] == "FM":
            fd, fh, fm = (int(x) for x in item["fm"])
            start_min = _minutes_between(valid_start, resolve_time(fd, fh, fm, valid_start))
            end_min = valid_minutes  # until the end, or until a later group takes over
        else:
            gsd, gsh, ged, geh = (int(x) for x in item["window"])
            start = resolve_time(gsd, gsh, 0, valid_start)
            end = resolve_time(ged, geh, 0, start)
            start_min, end_min = _minutes_between(valid_start, start), _minutes_between(valid_start, end)

        start_min, end_min = max(0, start_min), min(valid_minutes, end_min)  # stay inside the TAF
        groups.append(ForecastGroup(kind=item["kind"], start_min=start_min, end_min=end_min,
                                    conditions=merged, probability=item["probability"]))

        # BECMG and FM change what prevails from then on. TEMPO and PROB never do.
        if item["kind"] in ("BECMG", "FM"):
            prevailing = merged

    return Taf(station=station, status=status, issue_time=issue_time,
               valid_start=valid_start, valid_end=valid_end, valid_minutes=valid_minutes,
               groups=groups, tx=tx, tn=tn, skipped=skipped)


def parse_tafs(text: str, ref: Optional[datetime] = None) -> Tuple[List[Taf], List[str]]:
    """Parse every TAF in a block of text. Returns (tafs, problems). A NIL or
    broken TAF goes into `problems` instead of stopping the rest."""
    tafs: List[Taf] = []
    problems: List[str] = []
    for block in split_tafs(text):
        try:
            tafs.append(parse_taf(block, ref))
        except ParseError as error:
            problems.append(f"{block[:40]}... -> {error}")
    return tafs, problems


# --------------------------------------------------------------------------
# 5. METAR / SPECI parsing
# --------------------------------------------------------------------------
def _parse_one_metar(tokens: List[str], valid_start: datetime) -> Optional[Observation]:
    kind = tokens[0]
    i = 1
    while i < len(tokens) and tokens[i] in ("COR", "AUTO"):
        i += 1
    if i + 1 >= len(tokens):
        return None  # "METAR VABB=" with nothing else
    time_m = TIME_Z_RE.match(tokens[i + 1])
    if not time_m or (i + 2 < len(tokens) and tokens[i + 2] == "NIL"):
        return None  # "METAR VABB NIL=" and "METAR VABB 021800Z NIL=" carry no weather

    d, h, mi = (int(x) for x in time_m.groups())
    minute = _minutes_between(valid_start, resolve_time(d, h, mi, valid_start))

    body: List[str] = []
    for tok in tokens[i + 2:]:
        if tok in METAR_STOP_WORDS:  # everything after this is a forecast, not an observation
            break
        body.append(tok)

    skipped: List[str] = []
    conditions = _read_conditions(body, skipped)
    # An observation has no "not mentioned": no weather group means no weather.
    if conditions.precip is None:
        conditions.precip = []
    if conditions.clouds is None:
        conditions.clouds = []
    return Observation(kind=kind, minute=minute, conditions=conditions, skipped=skipped)


def parse_metars(text, valid_start: datetime) -> List[Observation]:
    """`text` is one big string or a list of report strings (what fetcher.py returns).
    `valid_start` is the TAF's start; minutes are counted from it."""
    if not isinstance(text, str):
        text = "\n".join(text)
    text = HEADER_LINE_RE.sub("", text)
    starts = [m.start() for m in REPORT_START_RE.finditer(text)]
    blocks = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]

    found: Dict[Tuple[str, int], Observation] = {}  # one per (kind, minute): drops duplicates
    for block in blocks:
        tokens = block.split("=")[0].split()
        obs = _parse_one_metar(tokens, valid_start)
        if obs:
            found[(obs.kind, obs.minute)] = obs
    return sorted(found.values(), key=lambda o: o.minute)