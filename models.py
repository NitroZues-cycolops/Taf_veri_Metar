from datetime import datetime
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    ACCURATE = "ACCURATE"
    INACCURATE = "INACCURATE"
    NOT_VERIFIED = "NOT_VERIFIED"


class Layer(BaseModel):
    amount: Literal["FEW", "SCT", "BKN", "OVC"]
    base_ft: int


class Conditions(BaseModel):
    wind_dir: Optional[int] = None
    wind_variable: bool = False
    wind_speed: Optional[int] = None
    wind_gust: Optional[int] = None
    visibility_m: Optional[int] = None
    # Every present-weather code in the report, e.g. ["RA"], ["+TSRA"], ["HZ", "FU"].
    # None = not mentioned (inherit). [] = mentioned and there is none (NSW, CAVOK).
    precip: Optional[List[str]] = None
    # None = not mentioned (inherit). [] = no cloud (SKC, NSC, CAVOK).
    clouds: Optional[List[Layer]] = None
    temperature: Optional[int] = None


class ForecastGroup(BaseModel):
    kind: Literal["BASE", "BECMG", "TEMPO", "FM", "PROB"]
    start_min: int
    end_min: int
    # Always the FULL picture: anything the group did not mention has already
    # been filled in from the prevailing conditions (see taf_parser._merge).
    conditions: Conditions
    probability: Optional[int] = None  # 30 or 40 for PROB groups, else None


class Taf(BaseModel):
    station: str
    status: str = "NORMAL"  # NORMAL, AMD, COR ...
    issue_time: datetime
    valid_start: datetime
    valid_end: datetime
    valid_minutes: int  # 540 for a 9 h short TAF, 1800 for a 30 h long TAF
    groups: List[ForecastGroup]
    tx: Optional[int] = None
    tn: Optional[int] = None
    skipped: List[str] = Field(default_factory=list)  # tokens the parser did not understand


class Observation(BaseModel):
    kind: Literal["METAR", "SPECI"]
    minute: int  # minutes from the TAF start; negative = before the TAF began
    conditions: Conditions
    skipped: List[str] = Field(default_factory=list)


class ElementResult(BaseModel):
    element: str
    accurate_min: float  # float because TEMPO scoring can give halves and thirds
    verified_min: int
    percent: Optional[float] = None
    icao_target: int
    met: Optional[bool] = None


class VerifyRequest(BaseModel):
    taf_text: str
    metar_text: str = ""
    reference: Optional[datetime] = None
    taf_index: int = Field(default=0, ge=0)


class VerifyResponse(BaseModel):
    results: List[ElementResult]
    total_accurate_min: float
    total_verified_min: int
    overall_percent: Optional[float] = None


class ProgressPoint(BaseModel):
    """The TAF scored using only the observations up to one moment."""
    up_to_min: int  # minutes from the TAF start
    up_to_time: datetime  # the same moment as a UTC clock time
    # Cumulative: everything from the TAF start up to this moment.
    results: List[ElementResult]
    total_accurate_min: float
    total_verified_min: int
    overall_percent: Optional[float] = None
    # Just the interval since the previous point (the six time-based elements only;
    # temperature is judged once over the whole period, so it has no interval score).
    slice_accurate_min: float
    slice_verified_min: int
    slice_percent: Optional[float] = None
    open_overlays: int  # TEMPO/BECMG/PROB windows still running: their score can still change
    is_final: bool  # True only when the whole valid period is covered


class ProgressResponse(BaseModel):
    valid_minutes: int
    covered_minutes: int  # how much of the valid period the observations cover so far
    points: List[ProgressPoint]


class ParseResponse(BaseModel):
    tafs: List[Taf]
    observations: List[Observation]
    problems: List[str] = Field(default_factory=list)


class FetchResponse(BaseModel):
    station: str
    start: datetime
    end: datetime
    tafs: List[str]
    metars: List[str]
