"""Deterministic resolution of time expressions against episode.occurred_at (Plan.md 6.1,
"Explicit Date Anchoring": relative times are resolved in code, never against NOW()).

The extraction LLM copies the phrase that dates a fact verbatim ("last weekend",
"three weeks ago", "in March 2023"); `resolve` turns it into a concrete [start, end) window.
Unrecognized phrases return None and the caller falls back to the LLM's own ISO date.

Conventions (documented so results are reproducible):
  * weeks run Monday..Sunday
  * "last <weekday>" = the most recent such day strictly before the anchor date
  * "last week/weekend/month/year" = the previous calendar period
  * "in <Month>" without a year = the most recent such month that has started (this year if
    the month has begun, else last year)
  * windows are day-granular, in the anchor's timezone (UTC if none)
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

UNKNOWN_START = datetime(1900, 1, 1, tzinfo=timezone.utc)  # "until 2015": start unknown


@dataclass(frozen=True)
class Window:
    start: datetime
    end: datetime  # exclusive
    expression: str
    # Set when the phrase does not say past or future ("in December", "on Friday",
    # "March 15"); resolve() assumes the most recent past occurrence. fact_interval()
    # switches to the future occurrence when the LLM, which sees tense, dates it there.
    ambiguous: str | None = None  # "month" | "weekday" | "daymonth"


_WEEKDAYS = {d.lower(): i for i, d in enumerate(calendar.day_name)}
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTHS["sept"] = 9
_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "a couple of": 2, "couple of": 2, "a few": 3, "few": 3, "several": 3,
}
_NUM = r"(\d{1,3}|a couple of|couple of|a few|few|several|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_UNIT = r"(day|week|month|year)s?"


def _num(s: str) -> int:
    s = s.lower().strip()
    return int(s) if s.isdigit() else _NUM_WORDS[s]


def _at(d: date, tz) -> datetime:
    return datetime.combine(d, time.min, tzinfo=tz)


def _add_months(d: date, months: int) -> date:
    m = d.month - 1 + months
    y, m = d.year + m // 12, m % 12 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def _month_window(y: int, m: int, tz) -> tuple[datetime, datetime]:
    start = date(y, m, 1)
    return _at(start, tz), _at(_add_months(start, 1), tz)


def _days(d: date, n: int, tz) -> tuple[datetime, datetime]:
    return _at(d, tz), _at(d + timedelta(days=n), tz)


def resolve(expression: str | None, anchor: datetime) -> Window | None:
    if not expression or not expression.strip():
        return None
    tz = anchor.tzinfo or timezone.utc
    today = anchor.astimezone(tz).date()
    raw = expression
    e = re.sub(r"\s+", " ", expression.lower().strip().strip(".,;!?"))
    e = re.sub(r"^(on|at|for|during|around|about|since|from|starting|until|till|til|up to|up until|"
               r"through|before|by|back in|in the|in)\s+", "", e)
    e = re.sub(r"^the\s+", "", e)

    def win(pair: tuple[datetime, datetime], ambiguous: str | None = None) -> Window:
        return Window(pair[0], pair[1], raw, ambiguous)

    if e in ("today", "tonight", "this morning", "this afternoon", "this evening", "now",
             "right now", "currently", "these days", "nowadays"):
        return win(_days(today, 1, tz))
    if e in ("yesterday", "last night", "yesterday evening", "yesterday morning"):
        return win(_days(today - timedelta(days=1), 1, tz))
    if e in ("day before yesterday", "the day before yesterday"):
        return win(_days(today - timedelta(days=2), 1, tz))

    monday = today - timedelta(days=today.weekday())
    if e == "this week":
        return win(_days(monday, 7, tz))
    if e == "last week":
        return win(_days(monday - timedelta(days=7), 7, tz))
    if e in ("this weekend",):
        return win(_days(monday + timedelta(days=5), 2, tz))
    if e in ("last weekend", "over the weekend", "the weekend", "weekend"):
        sat = monday - timedelta(days=2)  # Saturday of the previous calendar week
        return win(_days(sat, 2, tz))

    # --- future ---
    if e == "tomorrow":
        return win(_days(today + timedelta(days=1), 1, tz))
    if e in ("day after tomorrow", "the day after tomorrow"):
        return win(_days(today + timedelta(days=2), 1, tz))
    if e == "next week":
        return win(_days(monday + timedelta(days=7), 7, tz))
    if e == "next weekend":
        return win(_days(monday + timedelta(days=12), 2, tz))
    if e == "next month":
        nxt = _add_months(today.replace(day=1), 1)
        return win(_month_window(nxt.year, nxt.month, tz))
    if e == "next year":
        return win((_at(date(today.year + 1, 1, 1), tz), _at(date(today.year + 2, 1, 1), tz)))
    m = re.fullmatch(r"next (" + "|".join(_WEEKDAYS) + r")", e)
    if m:
        delta = (_WEEKDAYS[m.group(1)] - today.weekday()) % 7 or 7  # strictly after
        return win(_days(today + timedelta(days=delta), 1, tz))
    m = re.fullmatch(r"(?:in )?" + _NUM + r" " + _UNIT + r" from now", e) or \
        re.fullmatch(r"in " + _NUM + r" " + _UNIT, expression.lower().strip().strip(".,;!?"))
    if m:
        n, unit = _num(m.group(1)), m.group(2)
        if unit == "day":
            return win(_days(today + timedelta(days=n), 1, tz))
        if unit == "week":
            return win(_days(today + timedelta(weeks=n), 1, tz))
        return win(_days(_add_months(today, n if unit == "month" else 12 * n), 1, tz))

    m = re.fullmatch(r"(last|this past|past|previous)?\s*(" + "|".join(_WEEKDAYS) + r")", e)
    if m:
        target = _WEEKDAYS[m.group(2)]
        delta = (today.weekday() - target) % 7 or 7  # strictly before the anchor date
        return win(_days(today - timedelta(days=delta), 1, tz),
                   None if m.group(1) else "weekday")

    if e == "this month":
        return win(_month_window(today.year, today.month, tz))
    if e == "last month":
        prev = _add_months(today.replace(day=1), -1)
        return win(_month_window(prev.year, prev.month, tz))
    if e == "this year":
        return win((_at(date(today.year, 1, 1), tz), _at(date(today.year + 1, 1, 1), tz)))
    if e == "last year":
        return win((_at(date(today.year - 1, 1, 1), tz), _at(date(today.year, 1, 1), tz)))

    m = re.fullmatch(_NUM + r" " + _UNIT + r" ago", e)
    if m:
        n, unit = _num(m.group(1)), m.group(2)
        if unit == "day":
            return win(_days(today - timedelta(days=n), 1, tz))
        if unit == "week":
            return win(_days(today - timedelta(weeks=n), 1, tz))
        if unit == "month":
            return win(_days(_add_months(today, -n), 1, tz))
        return win(_days(_add_months(today, -12 * n), 1, tz))

    m = re.fullmatch(r"(early |mid |mid-|late )?(" + "|".join(_MONTHS) + r")(?:,? (\d{4}))?", e)
    if m:
        month = _MONTHS[m.group(2)]
        if m.group(3):
            return win(_month_window(int(m.group(3)), month, tz))
        year = today.year if month <= today.month else today.year - 1
        return win(_month_window(year, month, tz), "month")

    m = re.fullmatch(r"(\d{1,2}) (" + "|".join(_MONTHS) + r")(?:,? (\d{4}))?", e) or \
        re.fullmatch(r"(" + "|".join(_MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)?(?:,? (\d{4}))?", e)
    if m:
        a, b, y = m.group(1), m.group(2), m.group(3)
        day, month = (int(a), _MONTHS[b]) if a.isdigit() else (int(b), _MONTHS[a])
        year = int(y) if y else (today.year if (month, day) <= (today.month, today.day)
                                 else today.year - 1)
        try:
            return win(_days(date(year, month, day), 1, tz), None if y else "daymonth")
        except ValueError:
            return None

    m = re.fullmatch(r"(\d{4})", e)
    if m and 1900 <= int(m.group(1)) <= 2200:
        y = int(m.group(1))
        return win((_at(date(y, 1, 1), tz), _at(date(y + 1, 1, 1), tz)))

    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", e)
    if m:
        try:
            return win(_days(date(*map(int, m.groups())), 1, tz))
        except ValueError:
            return None
    return None


ONE_DAY = timedelta(days=1)


def _prefer_llm_tense(w: Window | None, llm: datetime | None, anchor: datetime) -> Window | None:
    """Ambiguous phrase resolved to the past, but the LLM (which sees the tense: "I booked a
    trip for December") dates it in the future at the SAME month/weekday/day: use the future
    occurrence. Any other disagreement keeps the deterministic reading."""
    if w is None or w.ambiguous is None or llm is None or llm < anchor:
        return w
    if w.start <= llm < w.end:
        return w
    tz = anchor.tzinfo or timezone.utc
    d = llm.astimezone(tz).date()
    s = w.start.astimezone(tz).date()
    if w.ambiguous == "month" and d.month == s.month:
        start, end = _month_window(d.year, d.month, tz)
    elif w.ambiguous == "weekday" and d.weekday() == s.weekday():
        start, end = _days(d, 1, tz)
    elif w.ambiguous == "daymonth" and (d.month, d.day) == (s.month, s.day):
        start, end = _days(d, 1, tz)
    else:
        return w
    return Window(start, end, w.expression, None)


@dataclass(frozen=True)
class Interval:
    valid_from: datetime
    valid_to: datetime | None
    source: str  # how valid_from was decided: expression | llm | anchor | unknown_start
    note: str = ""


def _aware(dt: datetime | None, tz) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=tz)


def fact_interval(
    *,
    occurred_at: datetime,
    llm_valid_from: datetime | None,
    llm_valid_to: datetime | None,
    from_text: str | None,
    to_text: str | None,
    category: str,
) -> Interval:
    """Decide a fact's [valid_from, valid_to) deterministically.

    Precedence for each bound: verbatim phrase resolved here > LLM ISO date > default.
      * start unknown but already ended ("until 2015")  -> start = UNKNOWN_START (not the anchor)
      * start unknown otherwise                          -> start = occurred_at
      * events with no end                               -> occupy their window (>= 1 day)
      * end == start                                     -> 1-day interval (not empty)
      * end <  start (contradictory)                     -> end dropped
    """
    tz = occurred_at.tzinfo or timezone.utc
    w_from = _prefer_llm_tense(resolve(from_text, occurred_at), _aware(llm_valid_from, tz),
                               occurred_at)
    w_to = _prefer_llm_tense(resolve(to_text, occurred_at), _aware(llm_valid_to, tz),
                             occurred_at)
    vt = w_to.start if w_to else _aware(llm_valid_to, tz)

    if w_from:
        vf, source = w_from.start, "expression"
    elif llm_valid_from is not None:
        vf, source = _aware(llm_valid_from, tz), "llm"
    elif vt is not None and vt <= occurred_at:
        vf, source = UNKNOWN_START, "unknown_start"
    else:
        vf, source = occurred_at, "anchor"

    note = ""
    if category == "event" and vt is None:
        vt = w_from.end if w_from else vf + ONE_DAY
    if vt is not None:
        if vt == vf:
            vt = vf + ONE_DAY
        elif vt < vf:
            note = f"dropped valid_to {vt.isoformat()} < valid_from"
            vt = None
    return Interval(vf, vt, source, note)
