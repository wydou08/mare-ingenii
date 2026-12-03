"""
Mare Ingenii — dual timestamps with fuzzy origins.

`date`        = WHEN YOU HAD THE IDEA (the axis you navigate / will scrub a timeline on)
`ingested_at` = when Mare Ingenii actually saw it (bookkeeping)

If the email body declared `origdate: ...`, that becomes `date`, and the email's
send-date drops to `ingested_at`. Otherwise `date` falls back to the email date.

Fuzziness is first-class: decades-old ideas rarely have exact days. We keep the
verbatim words in `date_raw` and record how precise the best-guess `date` really
is in `date_precision`, so the UI can render a haze instead of lying with a
false precise point.

Accepted origdate shapes (forgiving on purpose):
  2003-06-14   -> day
  1998-06      -> month
  1999         -> year
  "in 1999"    -> year   (raw kept: "in 1999")
  "summer 2003"-> approx (raw kept: "summer 2003")
  "circa 1990s"-> approx
"""

from __future__ import annotations

import re
from datetime import datetime

_SEASON = {
    "winter": "01", "spring": "04", "summer": "07", "fall": "10", "autumn": "10",
}


def _iso(y, m=1, d=1) -> str:
    try:
        return datetime(int(y), int(m), int(d)).date().isoformat()
    except ValueError:
        return f"{int(y):04d}-01-01"


def parse_origdate(raw: str) -> tuple[str, str, str]:
    """Return (iso_best_guess, precision, date_raw). Never raises."""
    if not raw:
        return "", "", ""
    # Mail clients use a narrow no-break space before AM/PM; it breaks \s matching.
    text = raw.replace("\u202f", " ").replace("\xa0", " ").strip()
    low = text.lower()

    # "Fri, Dec 26, 2025, 10:57 AM" — a pasted mail-client timestamp. Must be
    # tried BEFORE the bare-year rule, which would otherwise grab 2025 alone and
    # throw the month and day away.
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
                  r"(\d{1,2})\s*,?\s+(\d{4})", low)
    if m:
        mon = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"].index(m.group(1)) + 1
        return _iso(m.group(3), mon, m.group(2)), "day", text

    # "01/24/26 11:55PM" — US short form. Two-digit years: 70-99 -> 19xx, else 20xx.
    m = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{2})\b(?!\d)", text)
    if m:
        yy = int(m.group(3))
        year = 1900 + yy if yy >= 70 else 2000 + yy
        return _iso(year, m.group(1), m.group(2)), "day", text

    # exact day: 2003-06-14  or  2003/06/14
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        return _iso(*m.groups()), "day", text

    # month: 2003-06  or  06/2003  or  June 2003
    m = re.search(r"(\d{4})[-/](\d{1,2})\b", text)
    if m:
        return _iso(m.group(1), m.group(2), 1), "month", text
    m = re.search(r"\b(\d{1,2})[-/](\d{4})\b", text)
    if m:
        return _iso(m.group(2), m.group(1), 1), "month", text
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{4})", low)
    if m:
        mon = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"].index(m.group(1)) + 1
        return _iso(m.group(2), mon, 1), "month", text

    # season + year -> approx
    m = re.search(r"\b(winter|spring|summer|fall|autumn)\s+(\d{4})", low)
    if m:
        return _iso(m.group(2), _SEASON[m.group(1)], 1), "approx", text

    # decade: "1990s" -> approx, mid-decade
    m = re.search(r"\b(\d{3})0s\b", low)
    if m:
        return _iso(int(m.group(1)) * 10 + 5, 1, 1), "approx", text

    # bare / fuzzy year: "1999", "in 1999", "circa 2001", "~2005"
    m = re.search(r"\b(\d{4})\b", text)
    if m:
        hedged = bool(re.search(r"circa|around|about|~|early|mid|late", low))
        clean_year = re.fullmatch(r"(?:in\s+)?\d{4}", low.strip()) or \
            re.fullmatch(r"\D*\d{4}\D*", text)
        precision = "approx" if hedged else ("year" if clean_year else "approx")
        return _iso(m.group(1), 1, 1), precision, text

    return "", "approx", text          # unparseable but keep the raw words


def resolve_dates(email_iso: str, origdate_raw: str, now_iso: str):
    """Return (date, date_precision, date_raw, date_source, ingested_at)."""
    ingested_at = email_iso or now_iso

    if origdate_raw:
        iso, precision, raw = parse_origdate(origdate_raw)
        if iso:
            return iso, precision, raw, "origdate", ingested_at
        # couldn't parse but you clearly meant an origin -> keep raw, fall through date
        return (email_iso or now_iso), "approx", raw, "origdate", ingested_at

    if email_iso:
        return email_iso, "day", "", "email", ingested_at

    return now_iso, "approx", "", "manual", ingested_at
