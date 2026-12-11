"""Deterministic date anchoring (core/temporal.py). Anchor: Monday 2025-01-20 12:00 UTC."""

from datetime import datetime, timedelta, timezone

import pytest

from chronos_mem.core.temporal import UNKNOWN_START, fact_interval, resolve

A = datetime(2025, 1, 20, 12, 0, tzinfo=timezone.utc)  # a Monday


def d(y, m, dd):
    return datetime(y, m, dd, tzinfo=timezone.utc)


@pytest.mark.parametrize("expr,start,end", [
    ("yesterday", d(2025, 1, 19), d(2025, 1, 20)),
    ("today", d(2025, 1, 20), d(2025, 1, 21)),
    ("the day before yesterday", d(2025, 1, 18), d(2025, 1, 19)),
    ("last weekend", d(2025, 1, 18), d(2025, 1, 20)),
    ("over the weekend", d(2025, 1, 18), d(2025, 1, 20)),
    ("last week", d(2025, 1, 13), d(2025, 1, 20)),
    ("this week", d(2025, 1, 20), d(2025, 1, 27)),
    ("last Friday", d(2025, 1, 17), d(2025, 1, 18)),
    ("on Friday", d(2025, 1, 17), d(2025, 1, 18)),
    ("last Monday", d(2025, 1, 13), d(2025, 1, 14)),  # strictly before the anchor date
    ("3 days ago", d(2025, 1, 17), d(2025, 1, 18)),
    ("a couple of days ago", d(2025, 1, 18), d(2025, 1, 19)),
    ("three weeks ago", d(2024, 12, 30), d(2024, 12, 31)),
    ("two months ago", d(2024, 11, 20), d(2024, 11, 21)),
    ("a year ago", d(2024, 1, 20), d(2024, 1, 21)),
    ("last month", d(2024, 12, 1), d(2025, 1, 1)),
    ("this month", d(2025, 1, 1), d(2025, 2, 1)),
    ("last year", d(2024, 1, 1), d(2025, 1, 1)),
    ("in March", d(2024, 3, 1), d(2024, 4, 1)),  # March hasn't started yet this year
    ("in January", d(2025, 1, 1), d(2025, 2, 1)),
    ("in March 2023", d(2023, 3, 1), d(2023, 4, 1)),
    ("Sept 2021", d(2021, 9, 1), d(2021, 10, 1)),
    ("since 2019", d(2019, 1, 1), d(2020, 1, 1)),
    ("until 2015", d(2015, 1, 1), d(2016, 1, 1)),
    ("15 March 2023", d(2023, 3, 15), d(2023, 3, 16)),
    ("March 15th", d(2024, 3, 15), d(2024, 3, 16)),
    ("2024-06-05", d(2024, 6, 5), d(2024, 6, 6)),
    ("tomorrow", d(2025, 1, 21), d(2025, 1, 22)),
    ("next week", d(2025, 1, 27), d(2025, 2, 3)),
    ("next weekend", d(2025, 2, 1), d(2025, 2, 3)),
    ("next month", d(2025, 2, 1), d(2025, 3, 1)),
    ("next year", d(2026, 1, 1), d(2027, 1, 1)),
    ("next Friday", d(2025, 1, 24), d(2025, 1, 25)),
    ("next Monday", d(2025, 1, 27), d(2025, 1, 28)),  # strictly after the anchor date
    ("in 3 weeks", d(2025, 2, 10), d(2025, 2, 11)),
    ("two months from now", d(2025, 3, 20), d(2025, 3, 21)),
])
def test_resolve(expr, start, end):
    w = resolve(expr, A)
    assert w is not None, expr
    assert (w.start, w.end) == (start, end)


def test_last_weekday_when_anchor_is_that_weekday():
    friday = datetime(2026, 6, 12, tzinfo=timezone.utc)
    assert resolve("last Friday", friday).start == d(2026, 6, 5)


def test_last_weekend_from_saturday_is_previous_weekend():
    saturday = datetime(2025, 1, 25, 10, tzinfo=timezone.utc)
    assert resolve("last weekend", saturday).start == d(2025, 1, 18)


def test_month_arithmetic_clamps_day():
    may31 = datetime(2025, 5, 31, tzinfo=timezone.utc)
    assert resolve("three months ago", may31).start == d(2025, 2, 28)


def test_keeps_anchor_timezone():
    ist = timezone(timedelta(hours=5, minutes=30))
    anchor = datetime(2025, 1, 20, 1, 0, tzinfo=ist)  # still Jan 19 in UTC
    w = resolve("yesterday", anchor)
    assert w.start == datetime(2025, 1, 19, tzinfo=ist)


@pytest.mark.parametrize("expr", [None, "", "when I was a kid", "a while back", "someday"])
def test_unrecognized_returns_none(expr):
    assert resolve(expr, A) is None


# ---- fact_interval ----

def iv(**kw):
    base = dict(occurred_at=A, llm_valid_from=None, llm_valid_to=None, from_text=None,
                to_text=None, category="factual")
    return fact_interval(**{**base, **kw})


def test_expression_beats_llm_date():
    r = iv(from_text="last weekend", llm_valid_from=d(2025, 1, 12))
    assert (r.valid_from, r.source) == (d(2025, 1, 18), "expression")


def test_llm_date_used_when_expression_unparseable():
    r = iv(from_text="when I was a kid", llm_valid_from=d(2001, 1, 1))
    assert (r.valid_from, r.source) == (d(2001, 1, 1), "llm")


def test_until_without_start_is_closed_past_fact_not_current():
    r = iv(to_text="until 2015")
    assert (r.valid_from, r.valid_to, r.source) == (UNKNOWN_START, d(2015, 1, 1), "unknown_start")


def test_llm_end_in_past_without_start_also_unknown_start():
    r = iv(llm_valid_to=d(2015, 1, 1))
    assert r.valid_from == UNKNOWN_START and r.valid_to == d(2015, 1, 1)


def test_no_dates_defaults_to_anchor():
    r = iv()
    assert (r.valid_from, r.valid_to, r.source) == (A, None, "anchor")


def test_future_end_keeps_anchor_start():
    r = iv(llm_valid_to=d(2025, 6, 1))
    assert (r.valid_from, r.valid_to) == (A, d(2025, 6, 1))


def test_event_occupies_its_window():
    r = iv(from_text="last weekend", category="event")
    assert (r.valid_from, r.valid_to) == (d(2025, 1, 18), d(2025, 1, 20))
    r = iv(llm_valid_from=d(2025, 1, 19), category="event")
    assert r.valid_to == d(2025, 1, 20)


def test_equal_bounds_become_one_day():
    r = iv(llm_valid_from=d(2024, 5, 4), llm_valid_to=d(2024, 5, 4))
    assert r.valid_to == d(2024, 5, 5)


def test_contradictory_end_dropped():
    r = iv(llm_valid_from=d(2024, 5, 4), llm_valid_to=d(2023, 1, 1))
    assert r.valid_to is None and "dropped" in r.note


def test_ambiguous_month_defaults_to_past_but_llm_future_wins():
    # Said in March 2025: "I booked a trip to Lisbon for December"
    march = datetime(2025, 3, 12, tzinfo=timezone.utc)
    assert resolve("December", march).start == d(2024, 12, 1)  # past by default
    r = fact_interval(occurred_at=march, llm_valid_from=d(2025, 12, 1), llm_valid_to=None,
                      from_text="for December", to_text=None,
                      category="event")
    assert (r.valid_from, r.valid_to) == (d(2025, 12, 1), d(2026, 1, 1))


def test_ambiguous_weekday_future_when_llm_says_so():
    r = fact_interval(occurred_at=A, llm_valid_from=d(2025, 1, 24), llm_valid_to=None,
                      from_text="on Friday", to_text=None, category="event")
    assert r.valid_from == d(2025, 1, 24)


def test_llm_cannot_move_unambiguous_or_mismatched_dates():
    # "last weekend" is not ambiguous: LLM's future date is ignored
    r = iv(from_text="last weekend", llm_valid_from=d(2025, 2, 1))
    assert r.valid_from == d(2025, 1, 18)
    # ambiguous month but LLM names a different month: keep the deterministic reading
    r = iv(from_text="in March", llm_valid_from=d(2025, 7, 1))
    assert r.valid_from == d(2024, 3, 1)
