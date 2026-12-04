import csv
import io
import os
import re
from datetime import datetime, timedelta
from typing import List

import requests
from dotenv import load_dotenv

load_dotenv()  # copies the lines of .env into os.environ

BASE_URL = os.getenv("OGIMET_BASE_URL", "https://www.ogimet.com/cgi-bin")

TIMEOUT_SECONDS = 30
MAX_DAYS_PER_REQUEST = 31  # Ogimet's limit for one request
HEADERS = {"User-Agent": "IMD_PJT TAF verifier (student project)"}
STATION_PATTERN = re.compile(r"^[A-Z]{4}$")


class FetchError(Exception):
    """Anything that goes wrong while getting data. main.py catches this."""


class FetchInputError(FetchError):
    """Invalid station or date range supplied by the caller."""


class FetchNoDataError(FetchError):
    """The source returned no reports for an otherwise valid request."""


def _clean_station(station: str) -> str:
    station = station.strip().upper()
    if not STATION_PATTERN.match(station):
        raise FetchInputError(f"'{station}' is not a 4-letter ICAO code (example: VABB).")
    return station


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y%m%d%H%M")


def _call_ogimet(endpoint: str, station: str, start: datetime, end: datetime) -> str:
    url = f"{BASE_URL}/{endpoint}"
    params = {
        "icao": station,
        "begin": _stamp(start),
        "end": _stamp(end),
        "lang": "eng",
    }
    try:
        response = requests.get(
            url, params=params, headers=HEADERS, timeout=TIMEOUT_SECONDS
        )
        response.raise_for_status()
    except requests.Timeout as exc:
        raise FetchError("Ogimet took too long to answer. Try again later.") from exc
    except requests.RequestException as exc:
        raise FetchError(f"Could not get data from Ogimet: {exc}") from exc
    return response.text


def _reports_from_csv(csv_text: str, station: str) -> List[str]:
    # Columns: ICAO, YEAR, MONTH, DAY, HOUR, MIN, REPORT
    reports = []
    for row in csv.reader(io.StringIO(csv_text)):
        if len(row) < 7 or row[0].strip().upper() != station:
            continue
        reports.append(",".join(row[6:]).strip())
    return reports


def _fetch(endpoint: str, station: str, start: datetime, end: datetime) -> List[str]:
    station = _clean_station(station)
    if end <= start:
        raise FetchInputError("The end date must be after the start date.")
    if end - start > timedelta(days=MAX_DAYS_PER_REQUEST):
        raise FetchInputError(f"Ask for at most {MAX_DAYS_PER_REQUEST} days at a time.")

    text = _call_ogimet(endpoint, station, start, end)
    reports = list(dict.fromkeys(_reports_from_csv(text, station)))  # no duplicates

    if not reports:
        raise FetchNoDataError(
            f"No reports found for {station} in that period. "
            "Check the station code and the dates."
        )
    return reports


def fetch_metars(station: str, start: datetime, end: datetime) -> List[str]:
    """METAR and SPECI reports, as raw text, one string per report."""
    return _fetch("getmetar", station, start, end)


def fetch_tafs(station: str, start: datetime, end: datetime) -> List[str]:
    """All TAFs (short and long), as raw text, one string per report."""
    return _fetch("gettafor", station, start, end)


def fetch_metars_for_taf(
    station: str, valid_start: datetime, valid_end: datetime
) -> List[str]:
    """METARs and SPECIs covering one TAF's valid period.

    Starts 30 minutes early, because a METAR is valid for 30 minutes, so one
    issued just before the TAF begins still covers its first minutes.
    """
    return fetch_metars(station, valid_start - timedelta(minutes=30), valid_end)


# if __name__ == "__main__":
#     start = datetime(2025, 1, 1)  # all times are UTC
#     end = datetime(2025, 1, 2)
#     metars = fetch_metars("VABB", start, end)
#     tafs = fetch_tafs("VABB", start, end)
#     print(len(metars), "METAR/SPECI reports. First:", metars[0])
#     print(len(tafs), "TAFs. First:", tafs[0])