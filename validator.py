from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, List, Optional, Set, Tuple

from models import (
    Conditions,
    ElementResult,
    Layer,
    Observation,
    ProgressPoint,
    ProgressResponse,
    Taf,
    Verdict,
    VerifyResponse,
)

OBS_VALID_MINUTES = 30  # a METAR/SPECI speaks for 30 minutes, or until the next report
LIGHT_WIND_KT = 6
SIGNIFICANT_CLOUD_FT = 5000  # only cloud below this counts

Verifier = Callable[[Conditions, Conditions], Verdict]  # (forecast, observed) -> verdict


# ==========================================================================
# 1. Single-moment verifiers (step 7)
# ==========================================================================
def _angle_gap(a: int, b: int) -> int:
    """Smallest angle between two compass directions: 350 and 10 are 20 apart."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _thunderstorm(c: Conditions) -> bool:
    return any("TS" in code and not code.startswith("VC") for code in (c.precip or []))


def wind_direction_verdict(f: Conditions, o: Conditions) -> Verdict:
    if f.wind_speed is None or o.wind_speed is None:
        return Verdict.NOT_VERIFIED  # nothing to compare
    both_light = f.wind_speed <= LIGHT_WIND_KT and o.wind_speed <= LIGHT_WIND_KT
    if both_light and not (f.wind_variable or o.wind_variable):
        return Verdict.NOT_VERIFIED  # direction means nothing in light wind

    if f.wind_dir is not None and o.wind_dir is not None and _angle_gap(f.wind_dir, o.wind_dir) <= 60:
        return Verdict.ACCURATE
    if f.wind_variable and o.wind_variable:
        return Verdict.ACCURATE
    if f.wind_variable and _thunderstorm(o):
        return Verdict.ACCURATE
    if f.wind_variable and both_light:
        return Verdict.ACCURATE
    if f.wind_speed <= LIGHT_WIND_KT and o.wind_variable and o.wind_speed <= LIGHT_WIND_KT:
        return Verdict.ACCURATE
    return Verdict.INACCURATE


def wind_speed_verdict(f: Conditions, o: Conditions) -> Verdict:
    if f.wind_speed is None or o.wind_speed is None:
        return Verdict.NOT_VERIFIED
    return Verdict.ACCURATE if abs(f.wind_speed - o.wind_speed) <= 10 else Verdict.INACCURATE


# Visibility is reported in steps. The accurate range is pushed outward to the next step.
# (50 m steps below 800 m is ICAO's rule; the HKO text only lists 800 m and above.)
_VIS_MARKS = list(range(0, 800, 50)) + list(range(800, 5000, 100)) + list(range(5000, 10000, 1000)) + [10000]


def _vis(metres: int) -> int:
    return 10000 if metres >= 9999 else metres  # 9999 means "10 km or more"


def visibility_limits(forecast_m: int) -> Tuple[int, int]:
    """Lowest and highest observed visibility that still counts as accurate."""
    f = _vis(forecast_m)
    if f <= 800:
        return f - 200, f + 200
    # Integer maths (m*10 <= f*7) avoids float surprises like 0.7*5000 = 3499.99...
    low = max(m for m in _VIS_MARKS if m * 10 <= f * 7)
    high = min((m for m in _VIS_MARKS if m * 10 >= f * 13), default=10000)
    return low, high


def visibility_verdict(f: Conditions, o: Conditions) -> Verdict:
    if f.visibility_m is None or o.visibility_m is None:
        return Verdict.NOT_VERIFIED
    low, high = visibility_limits(f.visibility_m)
    return Verdict.ACCURATE if low <= _vis(o.visibility_m) <= high else Verdict.INACCURATE


_PRECIP_TYPES = {"DZ", "RA", "SN", "SG", "PL", "GR", "GS", "UP"}


def precip_categories(codes: Optional[List[str]]) -> Set[str]:
    """Reduce weather codes to the categories the scheme verifies:
    FZ (freezing drizzle/rain), DRIFTING_SNOW (low drifting/blowing), MOD_HVY (moderate or
    heavy precipitation incl. showers), TS (thunderstorm, whatever falls with it).
    Light precipitation (-RA), fog, haze, smoke and vicinity (VC) codes are ignored."""
    cats: Set[str] = set()
    for code in codes or []:
        if code.startswith("VC"):
            continue
        sign = code[0] if code[0] in "+-" else ""
        body = code[1:] if sign else code
        parts = [body[i:i + 2] for i in range(0, len(body), 2)]
        has_precip = any(p in _PRECIP_TYPES for p in parts)
        if "TS" in parts:
            cats.add("TS")
        elif "FZ" in parts and has_precip:
            cats.add("FZ")
        elif ("DR" in parts or "BL" in parts) and "SN" in parts:
            cats.add("DRIFTING_SNOW")
        elif has_precip and sign != "-":
            cats.add("MOD_HVY")
    return cats


def precipitation_verdict(f: Conditions, o: Conditions) -> Verdict:
    same = precip_categories(f.precip) == precip_categories(o.precip)
    return Verdict.ACCURATE if same else Verdict.INACCURATE


_RANK = {"SKC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4}


def _largest_layer(clouds: Optional[List[Layer]]) -> Optional[Layer]:
    """The biggest layer below 5,000 ft (lowest one wins a tie), or None for no cloud."""
    layers = [l for l in (clouds or []) if l.base_ft < SIGNIFICANT_CLOUD_FT]
    return max(layers, key=lambda l: (_RANK[l.amount], -l.base_ft)) if layers else None


def cloud_amount_verdict(f: Conditions, o: Conditions) -> Verdict:
    f_layer, o_layer = _largest_layer(f.clouds), _largest_layer(o.clouds)
    f_rank = _RANK[f_layer.amount] if f_layer else 0  # no cloud = SKC
    o_rank = _RANK[o_layer.amount] if o_layer else 0
    f_base = f_layer.base_ft if f_layer else 0
    if f_base < 1500:  # low cloud: within one step (e.g. SCT vs BKN is fine)
        return Verdict.ACCURATE if abs(f_rank - o_rank) <= 1 else Verdict.INACCURATE
    # 1,500 ft and above: only the class matters. Class 1 = SKC/FEW/SCT, class 2 = BKN/OVC
    return Verdict.ACCURATE if (f_rank >= 3) == (o_rank >= 3) else Verdict.INACCURATE


def _lowest_ceiling(clouds: Optional[List[Layer]]) -> Optional[int]:
    bases = [l.base_ft for l in (clouds or []) if l.amount in ("BKN", "OVC") and l.base_ft < SIGNIFICANT_CLOUD_FT]
    return min(bases) if bases else None


def cloud_height_verdict(f: Conditions, o: Conditions) -> Verdict:
    f_base, o_base = _lowest_ceiling(f.clouds), _lowest_ceiling(o.clouds)
    if f_base is None and o_base is None:
        return Verdict.ACCURATE  # no BKN/OVC forecast and none observed
    if f_base is None or o_base is None:
        return Verdict.INACCURATE
    gap = abs(f_base - o_base)
    if f_base <= 1000:
        return Verdict.ACCURATE if gap <= 100 else Verdict.INACCURATE
    return Verdict.ACCURATE if gap * 10 <= f_base * 3 else Verdict.INACCURATE  # within 30%


# name, verifier, ICAO target %. Adding an element later = adding one line here.
ELEMENTS: List[Tuple[str, Verifier, int]] = [
    ("wind_direction", wind_direction_verdict, 80),
    ("wind_speed", wind_speed_verdict, 80),
    ("visibility", visibility_verdict, 80),
    ("precipitation", precipitation_verdict, 80),
    ("cloud_amount", cloud_amount_verdict, 70),
    ("cloud_height", cloud_height_verdict, 70),
]
TEMPERATURE_TARGET = 70


# ==========================================================================
# 2. Timelines (step 6)
# ==========================================================================
@dataclass
class Overlay:
    """A window where a temporary forecast sits on top of the prevailing one."""
    kind: str  # TEMPO, PROB or BECMG (a BECMG is an overlay while its own window is open)
    start_min: int
    end_min: int
    conditions: Conditions


@dataclass
class ForecastTimeline:
    prevailing: List[Conditions]  # one entry per minute
    overlays: List[Overlay]
    overlay_of: List[Optional[int]]  # per minute: index of the overlay covering it, or None


def build_forecast_timeline(taf: Taf) -> ForecastTimeline:
    n = taf.valid_minutes
    base = next(g for g in taf.groups if g.kind == "BASE")
    prevailing = [base.conditions] * n

    # BECMG takes over when its window ENDS, FM the moment it STARTS.
    def takes_effect(g) -> int:
        return g.end_min if g.kind == "BECMG" else g.start_min

    changes = sorted((g for g in taf.groups if g.kind in ("BECMG", "FM")), key=takes_effect)
    for g in changes:
        for m in range(max(0, takes_effect(g)), n):
            prevailing[m] = g.conditions

    overlays = [
        Overlay(g.kind, g.start_min, g.end_min, g.conditions)
        for g in taf.groups
        if g.kind in ("TEMPO", "PROB", "BECMG") and g.end_min > g.start_min
    ]
    overlay_of: List[Optional[int]] = [None] * n
    for i, ov in enumerate(overlays):  # two overlays overlapping is rare: the first one wins
        for m in range(max(0, ov.start_min), min(n, ov.end_min)):
            if overlay_of[m] is None:
                overlay_of[m] = i
    return ForecastTimeline(prevailing, overlays, overlay_of)


def build_observed_timeline(observations: List[Observation], n: int) -> List[Optional[Conditions]]:
    """What was observed in each minute. None = no observation covers that minute.

    Each report is valid for 30 minutes, or until the next report if that comes sooner.
    (The scheme says a SPECI lasts until the next report; capping it at 30 minutes only
    matters when a METAR is missing, and then guessing further would be unsafe.)"""
    observed: List[Optional[Conditions]] = [None] * n
    ordered = sorted(observations, key=lambda o: (o.minute, o.kind == "SPECI"))
    for i, obs in enumerate(ordered):
        end = obs.minute + OBS_VALID_MINUTES
        if i + 1 < len(ordered):
            end = min(end, ordered[i + 1].minute)
        for m in range(max(obs.minute, 0), min(end, n)):
            observed[m] = obs.conditions
    return observed


# ==========================================================================
# 3. Scoring one element, with TEMPO / BECMG / PROB (step 8)
# ==========================================================================
def score_element(
    verifier: Verifier,
    timeline: ForecastTimeline,
    observed: List[Optional[Conditions]],
    upto: int,
) -> Tuple[float, int]:
    """(accurate minutes, verified minutes) for one element, using minutes [0, upto).

    Minutes with no observation, or NOT_VERIFIED, count toward neither number.
    Minutes outside any overlay are counted directly. Inside an overlay window, with
    N = window length, U(M) = minutes the prevailing forecast was right, U(T) = minutes
    the overlay was right, U(MT) = overlay right while prevailing wrong:
        overlay happened (U(T) > 0):  U(M) + min(N/2, U(MT))
        never happened  (U(T) = 0):   max(U(M) - N/3, 0)
    A window still open at `upto` gets no penalty yet: the fluctuation may still come."""
    accurate, verified = 0.0, 0
    stats = [{"u_m": 0, "u_t": 0, "u_mt": 0, "seen": 0} for _ in timeline.overlays]

    for m in range(upto):
        obs = observed[m]
        if obs is None:
            continue
        main_v = verifier(timeline.prevailing[m], obs)
        idx = timeline.overlay_of[m]
        if idx is None:
            if main_v != Verdict.NOT_VERIFIED:
                verified += 1
                accurate += main_v == Verdict.ACCURATE
            continue
        overlay_v = verifier(timeline.overlays[idx].conditions, obs)
        s = stats[idx]
        if overlay_v == Verdict.ACCURATE:
            s["u_t"] += 1
        if main_v == Verdict.NOT_VERIFIED:
            continue
        s["seen"] += 1
        if main_v == Verdict.ACCURATE:
            s["u_m"] += 1
        elif overlay_v == Verdict.ACCURATE:
            s["u_mt"] += 1

    for ov, s in zip(timeline.overlays, stats):
        n_window = ov.end_min - ov.start_min
        closed = ov.end_min <= upto
        if s["u_t"] > 0:
            contribution = s["u_m"] + min(n_window / 2, s["u_mt"])
        else:
            contribution = max(s["u_m"] - (n_window / 3 if closed else 0), 0)
        accurate += contribution
        verified += s["seen"]
    return accurate, verified


# ==========================================================================
# 4. Temperature and totals (step 9)
# ==========================================================================
def temperature_score(taf: Taf, observations: List[Observation], upto: int) -> Tuple[float, int]:
    """Judged once for the whole period: forecast TX vs observed highest, TN vs lowest.
    Both within 1 degree = full, one = half, neither = zero. Verified minutes = the whole
    period (here: the part covered so far). A TAF with no TX/TN, or no observed
    temperature yet, has nothing to verify."""
    temps = [
        o.conditions.temperature
        for o in observations
        if 0 <= o.minute < upto and o.conditions.temperature is not None
    ]
    pairs: List[Tuple[int, int]] = []
    if temps:
        if taf.tx is not None:
            pairs.append((taf.tx, max(temps)))
        if taf.tn is not None:
            pairs.append((taf.tn, min(temps)))
    if not pairs:
        return 0.0, 0
    hits = sum(1 for forecast, actual in pairs if abs(forecast - actual) <= 1)
    return upto * hits / len(pairs), upto


def _make_result(name: str, accurate: float, verified: int, target: int) -> ElementResult:
    percent = accurate / verified * 100 if verified else None
    return ElementResult(
        element=name,
        accurate_min=round(accurate, 2),
        verified_min=verified,
        percent=round(percent, 2) if percent is not None else None,
        icao_target=target,
        met=percent >= target if percent is not None else None,
    )


def _verify(
    taf: Taf,
    observations: List[Observation],
    timeline: ForecastTimeline,
    observed: List[Optional[Conditions]],
    upto: int,
) -> VerifyResponse:
    results: List[ElementResult] = []
    total_acc, total_ver = 0.0, 0
    for name, verifier, target in ELEMENTS:
        acc, ver = score_element(verifier, timeline, observed, upto)
        results.append(_make_result(name, acc, ver, target))
        total_acc, total_ver = total_acc + acc, total_ver + ver
    acc, ver = temperature_score(taf, observations, upto)
    results.append(_make_result("temperature", acc, ver, TEMPERATURE_TARGET))
    total_acc, total_ver = total_acc + acc, total_ver + ver
    return VerifyResponse(
        results=results,
        total_accurate_min=round(total_acc, 2),
        total_verified_min=total_ver,
        overall_percent=round(total_acc / total_ver * 100, 2) if total_ver else None,
    )


def verify_taf(taf: Taf, observations: List[Observation], upto_min: Optional[int] = None) -> VerifyResponse:
    """Score a TAF. With upto_min, only the first upto_min minutes are judged."""
    n = taf.valid_minutes
    upto = n if upto_min is None else max(0, min(upto_min, n))
    timeline = build_forecast_timeline(taf)
    observed = build_observed_timeline(observations, n)
    return _verify(taf, observations, timeline, observed, upto)


# ==========================================================================
# 5. Progress snapshots: score the TAF with whatever has been observed so far
# ==========================================================================
def verify_progress(taf: Taf, observations: List[Observation], step_min: int = 30) -> ProgressResponse:
    """A snapshot every `step_min` minutes up to the end of the observed data.

    Every point is a normal cumulative score using only data up to that moment, so the
    last point of a finished TAF equals verify_taf(). Each point also carries the score
    of just its own interval. While an overlay window is open, or temperature is
    unfinished, that point can still change when more METARs arrive."""
    n = taf.valid_minutes
    timeline = build_forecast_timeline(taf)
    observed = build_observed_timeline(observations, n)
    covered = max((m + 1 for m, c in enumerate(observed) if c is not None), default=0)

    cutoffs = (list(range(step_min, covered, step_min)) + [covered]) if covered else []
    points: List[ProgressPoint] = []
    prev_acc, prev_ver = 0.0, 0
    for cut in cutoffs:
        resp = _verify(taf, observations, timeline, observed, cut)
        timed = [r for r in resp.results if r.element != "temperature"]  # the time-based six
        cum_acc = sum(r.accurate_min for r in timed)
        cum_ver = sum(r.verified_min for r in timed)
        slice_acc, slice_ver = cum_acc - prev_acc, cum_ver - prev_ver
        points.append(ProgressPoint(
            up_to_min=cut,
            up_to_time=taf.valid_start + timedelta(minutes=cut),
            results=resp.results,
            total_accurate_min=resp.total_accurate_min,
            total_verified_min=resp.total_verified_min,
            overall_percent=resp.overall_percent,
            slice_accurate_min=round(slice_acc, 2),
            slice_verified_min=slice_ver,
            slice_percent=round(slice_acc / slice_ver * 100, 2) if slice_ver else None,
            open_overlays=sum(1 for ov in timeline.overlays if ov.start_min < cut < ov.end_min),
            is_final=cut == n,
        ))
        prev_acc, prev_ver = cum_acc, cum_ver
    return ProgressResponse(valid_minutes=n, covered_minutes=covered, points=points)
