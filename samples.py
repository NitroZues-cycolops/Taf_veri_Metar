from datetime import datetime
from typing import Dict


APPENDIX_B_TAF = (
    "TAF VHHH 172200Z 1800/1906 09010KT 8000 FEW010 SCT020 BKN040 "
    "TX22/1807Z TN16/1823Z TEMPO 1803/1806 4000 RA "
    "BECMG 1809/1811 4000 RA FM181800 36010KT 9999 FEW010="
)


def appendix_b_request() -> Dict[str, object]:
    """Return offline input for /verify, including Appendix B's rain intervals."""
    report_times = {(hour, minute) for hour in range(24) for minute in (0, 30)}
    report_times.update({(8, 45), (10, 30), (20, 15)})
    reports = []
    for day_offset in range(2):
        day = 18 + day_offset
        for hour, minute in sorted(report_times):
            if day_offset == 1 and (hour, minute) >= (6, 0):
                continue
            elapsed = day_offset * 1440 + hour * 60 + minute
            raining = 525 <= elapsed < 630 or 720 <= elapsed < 1215
            kind = "SPECI" if (hour, minute) in {(8, 45), (10, 30), (20, 15)} else "METAR"
            weather = " RA" if raining else ""
            reports.append(
                f"{kind} VHHH {day:02d}{hour:02d}{minute:02d}Z "
                f"09010KT 9999 FEW010 22/16 Q1013{weather}="
            )

    return {
        "taf_text": APPENDIX_B_TAF,
        "metar_text": "\n".join(reports),
        "reference": datetime(2026, 11, 17, 22).isoformat(),
        "taf_index": 0,
    }