package temporal

import (
	"strings"
	"testing"
	"time"
)

// Anchor: Monday 2025-01-20 12:00 UTC (ported from tests/unit/test_temporal.py).
var A = time.Date(2025, 1, 20, 12, 0, 0, 0, time.UTC)

func d(y int, m time.Month, dd int) time.Time { return time.Date(y, m, dd, 0, 0, 0, 0, time.UTC) }
func tp(t time.Time) *time.Time               { return &t }

func TestResolve(t *testing.T) {
	cases := []struct {
		expr       string
		start, end time.Time
	}{
		{"yesterday", d(2025, 1, 19), d(2025, 1, 20)},
		{"today", d(2025, 1, 20), d(2025, 1, 21)},
		{"the day before yesterday", d(2025, 1, 18), d(2025, 1, 19)},
		{"last weekend", d(2025, 1, 18), d(2025, 1, 20)},
		{"over the weekend", d(2025, 1, 18), d(2025, 1, 20)},
		{"last week", d(2025, 1, 13), d(2025, 1, 20)},
		{"this week", d(2025, 1, 20), d(2025, 1, 27)},
		{"last Friday", d(2025, 1, 17), d(2025, 1, 18)},
		{"on Friday", d(2025, 1, 17), d(2025, 1, 18)},
		{"last Monday", d(2025, 1, 13), d(2025, 1, 14)},
		{"3 days ago", d(2025, 1, 17), d(2025, 1, 18)},
		{"a couple of days ago", d(2025, 1, 18), d(2025, 1, 19)},
		{"three weeks ago", d(2024, 12, 30), d(2024, 12, 31)},
		{"two months ago", d(2024, 11, 20), d(2024, 11, 21)},
		{"a year ago", d(2024, 1, 20), d(2024, 1, 21)},
		{"last month", d(2024, 12, 1), d(2025, 1, 1)},
		{"this month", d(2025, 1, 1), d(2025, 2, 1)},
		{"last year", d(2024, 1, 1), d(2025, 1, 1)},
		{"in March", d(2024, 3, 1), d(2024, 4, 1)},
		{"in January", d(2025, 1, 1), d(2025, 2, 1)},
		{"in March 2023", d(2023, 3, 1), d(2023, 4, 1)},
		{"Sept 2021", d(2021, 9, 1), d(2021, 10, 1)},
		{"since 2019", d(2019, 1, 1), d(2020, 1, 1)},
		{"until 2015", d(2015, 1, 1), d(2016, 1, 1)},
		{"15 March 2023", d(2023, 3, 15), d(2023, 3, 16)},
		{"March 15th", d(2024, 3, 15), d(2024, 3, 16)},
		{"2024-06-05", d(2024, 6, 5), d(2024, 6, 6)},
		{"tomorrow", d(2025, 1, 21), d(2025, 1, 22)},
		{"next week", d(2025, 1, 27), d(2025, 2, 3)},
		{"next weekend", d(2025, 2, 1), d(2025, 2, 3)},
		{"next month", d(2025, 2, 1), d(2025, 3, 1)},
		{"next year", d(2026, 1, 1), d(2027, 1, 1)},
		{"next Friday", d(2025, 1, 24), d(2025, 1, 25)},
		{"next Monday", d(2025, 1, 27), d(2025, 1, 28)},
		{"in 3 weeks", d(2025, 2, 10), d(2025, 2, 11)},
		{"two months from now", d(2025, 3, 20), d(2025, 3, 21)},
	}
	for _, c := range cases {
		w := Resolve(c.expr, A)
		if w == nil {
			t.Errorf("%q: nil", c.expr)
			continue
		}
		if !w.Start.Equal(c.start) || !w.End.Equal(c.end) {
			t.Errorf("%q: got [%v, %v) want [%v, %v)", c.expr, w.Start, w.End, c.start, c.end)
		}
	}
}

func TestLastWeekdayWhenAnchorIsThatWeekday(t *testing.T) {
	if got := Resolve("last Friday", d(2026, 6, 12)).Start; !got.Equal(d(2026, 6, 5)) {
		t.Fatal(got)
	}
}

func TestLastWeekendFromSaturday(t *testing.T) {
	if got := Resolve("last weekend", time.Date(2025, 1, 25, 10, 0, 0, 0, time.UTC)).Start; !got.Equal(d(2025, 1, 18)) {
		t.Fatal(got)
	}
}

func TestMonthArithmeticClampsDay(t *testing.T) {
	if got := Resolve("three months ago", d(2025, 5, 31)).Start; !got.Equal(d(2025, 2, 28)) {
		t.Fatal(got)
	}
}

func TestKeepsAnchorTimezone(t *testing.T) {
	ist := time.FixedZone("IST", 5*3600+1800)
	anchor := time.Date(2025, 1, 20, 1, 0, 0, 0, ist) // still Jan 19 in UTC
	if got := Resolve("yesterday", anchor).Start; !got.Equal(time.Date(2025, 1, 19, 0, 0, 0, 0, ist)) {
		t.Fatal(got)
	}
}

func TestUnrecognizedReturnsNil(t *testing.T) {
	for _, e := range []string{"", "when I was a kid", "a while back", "someday"} {
		if Resolve(e, A) != nil {
			t.Errorf("%q resolved", e)
		}
	}
}

func iv(mod func(*IntervalInput)) Interval {
	in := IntervalInput{OccurredAt: A, Category: "factual"}
	mod(&in)
	return FactInterval(in)
}

func eqp(a *time.Time, b time.Time) bool { return a != nil && a.Equal(b) }

func TestFactInterval(t *testing.T) {
	r := iv(func(i *IntervalInput) { i.FromText = "last weekend"; i.LLMValidFrom = tp(d(2025, 1, 12)) })
	if !r.ValidFrom.Equal(d(2025, 1, 18)) || r.Source != "expression" {
		t.Error("expression beats llm", r)
	}
	r = iv(func(i *IntervalInput) { i.FromText = "when I was a kid"; i.LLMValidFrom = tp(d(2001, 1, 1)) })
	if !r.ValidFrom.Equal(d(2001, 1, 1)) || r.Source != "llm" {
		t.Error("llm fallback", r)
	}
	r = iv(func(i *IntervalInput) { i.ToText = "until 2015" })
	if !r.ValidFrom.Equal(UnknownStart) || !eqp(r.ValidTo, d(2015, 1, 1)) || r.Source != "unknown_start" {
		t.Error("until without start", r)
	}
	r = iv(func(i *IntervalInput) { i.LLMValidTo = tp(d(2015, 1, 1)) })
	if !r.ValidFrom.Equal(UnknownStart) || !eqp(r.ValidTo, d(2015, 1, 1)) {
		t.Error("llm end in past", r)
	}
	r = iv(func(i *IntervalInput) {})
	if !r.ValidFrom.Equal(A) || r.ValidTo != nil || r.Source != "anchor" {
		t.Error("defaults to anchor", r)
	}
	r = iv(func(i *IntervalInput) { i.LLMValidTo = tp(d(2025, 6, 1)) })
	if !r.ValidFrom.Equal(A) || !eqp(r.ValidTo, d(2025, 6, 1)) {
		t.Error("future end", r)
	}
	r = iv(func(i *IntervalInput) { i.FromText = "last weekend"; i.Category = "event" })
	if !r.ValidFrom.Equal(d(2025, 1, 18)) || !eqp(r.ValidTo, d(2025, 1, 20)) {
		t.Error("event window", r)
	}
	r = iv(func(i *IntervalInput) { i.LLMValidFrom = tp(d(2025, 1, 19)); i.Category = "event" })
	if !eqp(r.ValidTo, d(2025, 1, 20)) {
		t.Error("event one day", r)
	}
	r = iv(func(i *IntervalInput) { i.LLMValidFrom = tp(d(2024, 5, 4)); i.LLMValidTo = tp(d(2024, 5, 4)) })
	if !eqp(r.ValidTo, d(2024, 5, 5)) {
		t.Error("equal bounds", r)
	}
	r = iv(func(i *IntervalInput) { i.LLMValidFrom = tp(d(2024, 5, 4)); i.LLMValidTo = tp(d(2023, 1, 1)) })
	if r.ValidTo != nil || !strings.Contains(r.Note, "dropped") {
		t.Error("contradictory end", r)
	}
}

func TestAmbiguousTense(t *testing.T) {
	march := d(2025, 3, 12)
	if got := Resolve("December", march).Start; !got.Equal(d(2024, 12, 1)) {
		t.Fatal("past by default", got)
	}
	r := FactInterval(IntervalInput{OccurredAt: march, LLMValidFrom: tp(d(2025, 12, 1)), FromText: "for December", Category: "event"})
	if !r.ValidFrom.Equal(d(2025, 12, 1)) || !eqp(r.ValidTo, d(2026, 1, 1)) {
		t.Fatal("future month", r)
	}
	r = FactInterval(IntervalInput{OccurredAt: A, LLMValidFrom: tp(d(2025, 1, 24)), FromText: "on Friday", Category: "event"})
	if !r.ValidFrom.Equal(d(2025, 1, 24)) {
		t.Fatal("future weekday", r)
	}
	r = iv(func(i *IntervalInput) { i.FromText = "last weekend"; i.LLMValidFrom = tp(d(2025, 2, 1)) })
	if !r.ValidFrom.Equal(d(2025, 1, 18)) {
		t.Fatal("unambiguous stays", r)
	}
	r = iv(func(i *IntervalInput) { i.FromText = "in March"; i.LLMValidFrom = tp(d(2025, 7, 1)) })
	if !r.ValidFrom.Equal(d(2024, 3, 1)) {
		t.Fatal("mismatched month stays", r)
	}
}

func TestParseLenient(t *testing.T) {
	ist := time.FixedZone("IST", 19800)
	if p := ParseLenient("2023-00-18", ist); p != nil {
		t.Error("invalid date parsed", p)
	}
	if p := ParseLenient("2023-05-18", ist); p == nil || !p.Equal(time.Date(2023, 5, 18, 0, 0, 0, 0, ist)) {
		t.Error("naive date takes anchor zone", p)
	}
	if p := ParseLenient("2023-05-18T10:00:00Z", ist); p == nil || !p.Equal(time.Date(2023, 5, 18, 10, 0, 0, 0, time.UTC)) {
		t.Error("aware", p)
	}
}
