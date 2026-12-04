import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import samples
from fetcher import (
    FetchError,
    FetchInputError,
    FetchNoDataError,
    fetch_metars,
    fetch_metars_for_taf,
    fetch_tafs,
)
from models import (
    FetchResponse,
    Observation,
    ParseResponse,
    ProgressResponse,
    Taf,
    VerifyRequest,
    VerifyResponse,
)
from parser import ParseError, parse_metars, parse_tafs
from validator import verify_progress, verify_taf

load_dotenv()

app = FastAPI(
    title="TAF Verifier",
    description="Scores a TAF against METAR/SPECI observations using the HKO (July 2013) scheme.",
)

# CORS: a browser refuses to let a page at one address call a server at another unless
# the server says so. React's dev server (Vite) runs at http://localhost:5173.
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def working() -> Dict[str, str]:
    return {"message": "TAF Verifier API is running."}


# --------------------------------------------------------------------------
# Small helpers (no calculations: only plumbing)
# --------------------------------------------------------------------------
def _naive_utc(moment: Optional[datetime]) -> Optional[datetime]:
    """The other files use plain UTC datetimes with no timezone label. A request such as
    2026-12-03T05:30:00+05:30 is converted to UTC and the label is dropped."""
    if moment is not None and moment.tzinfo is not None:
        return moment.astimezone(timezone.utc).replace(tzinfo=None)
    return moment


def _now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _bad_input(message: str) -> HTTPException:
    return HTTPException(status_code=422, detail=message)  # 4xx: the caller can fix it


def _read_tafs(request: VerifyRequest) -> Tuple[List[Taf], List[str]]:
    """Every readable TAF in taf_text, plus a note for each one that could not be read."""
    try:
        tafs, problems = parse_tafs(request.taf_text, _naive_utc(request.reference))
    except ParseError as error:
        raise _bad_input(str(error))
    if not tafs:
        detail = "No readable TAF found in taf_text."
        if problems:
            detail += " " + " | ".join(problems)
        raise _bad_input(detail)
    return tafs, problems


def _read_taf(request: VerifyRequest) -> Taf:
    """The one TAF the request asks for (taf_index picks it when several were pasted)."""
    tafs, _ = _read_tafs(request)
    if not 0 <= request.taf_index < len(tafs):
        raise _bad_input(f"taf_index {request.taf_index} is out of range: found {len(tafs)} TAF(s).")
    return tafs[request.taf_index]


def _read_observations(request: VerifyRequest, taf: Taf) -> List[Observation]:
    """METARs from the request, or, if none were given, from Ogimet for this TAF only."""
    metar_text: Any = request.metar_text.strip()
    if not metar_text:
        # A TAF that is still running has no observations after "now" yet.
        end = min(taf.valid_end, _now_utc())
        if end <= taf.valid_start:
            raise _bad_input("This TAF has not started yet, so there is nothing to verify.")
        try:
            metar_text = fetch_metars_for_taf(taf.station, taf.valid_start, end)
        except FetchInputError as error:
            raise _bad_input(str(error))
        except FetchNoDataError as error:
            raise _bad_input(str(error))
        except FetchError as error:
            raise HTTPException(status_code=502, detail=str(error))  # 5xx: the data source failed
    observations = parse_metars(metar_text, taf.valid_start)
    if not observations:
        raise _bad_input("No usable METAR/SPECI reports found for this TAF's period.")
    return observations


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/sample", summary="A ready-made Appendix B request body")
def sample() -> Dict[str, Any]:
    """Copy this JSON into POST /verify (on the /docs page) and precipitation comes back as
    1500 of 1800 minutes, 83.33%."""
    return samples.appendix_b_request()


@app.post("/parse", response_model=ParseResponse, summary="Show how the TAF and METARs were read")
def parse(request: VerifyRequest) -> ParseResponse:
    """For debugging: every TAF found in taf_text, and the METARs in metar_text (if given),
    exactly as the verifier will see them. Never fetches anything."""
    tafs, problems = _read_tafs(request)
    observations: List[Observation] = []
    if request.metar_text.strip():  # minutes are counted from the first TAF's start
        observations = parse_metars(request.metar_text, tafs[0].valid_start)
    return ParseResponse(tafs=tafs, observations=observations, problems=problems)


@app.post("/verify", response_model=VerifyResponse, summary="Score one TAF")
def verify(request: VerifyRequest) -> VerifyResponse:
    """Per-element and overall accuracy, in minutes and percent, against the ICAO targets.
    covered_minutes < valid_minutes means the TAF is still running: only the covered part
    is judged (use /progress to see it unfold)."""
    taf = _read_taf(request)
    return verify_taf(taf, _read_observations(request, taf))


@app.post("/progress", response_model=ProgressResponse, summary="Score a TAF as the METARs arrive")
def progress(request: VerifyRequest) -> ProgressResponse:
    """A snapshot every 30 minutes: how accurate the TAF was up to that moment, and in
    that half hour alone. Call it again whenever a new METAR is out."""
    taf = _read_taf(request)
    return verify_progress(taf, _read_observations(request, taf))


@app.get("/fetch", response_model=FetchResponse, summary="Download raw TAFs and METARs from Ogimet")
def fetch(
    station: str = Query(..., description="4-letter ICAO code, e.g. VABB"),
    start: datetime = Query(..., description="UTC, e.g. 2026-12-03T00:00:00"),
    end: datetime = Query(..., description="UTC, e.g. 2026-12-04T00:00:00"),
) -> FetchResponse:
    """Raw report text for a station and period, so the user can pick a TAF. Send the one
    they pick to /verify as taf_text, with reference set to this start date."""
    start, end = _naive_utc(start), _naive_utc(end)
    try:
        tafs = fetch_tafs(station, start, end)
        metars = fetch_metars(station, start, end)
    except FetchInputError as error:
        raise _bad_input(str(error))
    except FetchNoDataError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except FetchError as error:
        raise HTTPException(status_code=502, detail=str(error))
    return FetchResponse(station=station.strip().upper(), start=start, end=end, tafs=tafs, metars=metars)