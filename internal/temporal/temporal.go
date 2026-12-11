// Package temporal resolves time expressions deterministically against episode.occurred_at
// (Plan.md 6.1, "Explicit Date Anchoring": relative times are resolved in code, never
// against NOW()).
//
// The extraction LLM copies the phrase that dates a fact verbatim ("last weekend",
// "three weeks ago", "in March 2023"); Resolve turns it into a concrete [start, end) window.
// Unrecognized phrases return nil and the caller falls back to the LLM's own ISO date.
//
// Conventions:
//   - weeks run Monday..Sunday
//   - "last <weekday>" = the most recent such day strictly before the anchor date
//   - "last week/weekend/month/year" = the previous calendar period
//   - "in <Month>" without a year = the most recent such month that has started
//   - windows are day-granular, in the anchor's timezone
package temporal

import (
	"regexp"
	"strconv"
	"strings"
	"time"
)

// UnknownStart marks "start unknown" ("until 2015").
var UnknownStart = time.Date(1900, 1, 1, 0, 0, 0, 0, time.UTC)

// OneDay is the minimum interval length.
const OneDay = 24 * time.Hour

// Window is a resolved [Start, End) interval.
type Window struct {
	Start, End time.Time
	Expression string
	// Set when the phrase does not say past or future ("in December", "on Friday",
	// "March 15"); Resolve assumes the most recent past occurrence. FactInterval switches
	// to the future occurrence when the LLM, which sees tense, dates it there.
	Ambiguous string // "" | "month" | "weekday" | "daymonth"
}

var weekdays = []string{"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}

var monthNames = []string{"january", "february", "march", "april", "may", "june", "july",
	"august", "september", "october", "november", "december"}

var months = func() map[string]int {
	m := map[string]int{}
	for i, n := range monthNames {
		m[n] = i + 1
		m[n[:3]] = i + 1
	}
	m["sept"] = 9
	return m
}()

var monthAlt = func() string {
	alts := append([]string{}, monthNames...)
	for _, n := range monthNames {
		if n != "may" {
			alts = append(alts, n[:3])
		}
	}
	return strings.Join(append(alts, "sept"), "|")
}()

var weekdayAlt = strings.Join(weekdays, "|")

var numWords = map[string]int{
	"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
	"seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
	"a couple of": 2, "couple of": 2, "a few": 3, "few": 3, "several": 3,
}

const (
	numRx  = `(\d{1,3}|a couple of|couple of|a few|few|several|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)`
	unitRx = `(day|week|month|year)s?`
)

func full(p string) *regexp.Regexp { return regexp.MustCompile(`^(?:` + p + `)$`) }

var (
	spaces       = regexp.MustCompile(`\s+`)
	leadPrep     = regexp.MustCompile(`^(on|at|for|during|around|about|since|from|starting|until|till|til|up to|up until|through|before|by|back in|in the|in)\s+`)
	leadThe      = regexp.MustCompile(`^the\s+`)
	rxNextDay    = full(`next (` + weekdayAlt + `)`)
	rxFromNow    = full(`(?:in )?` + numRx + ` ` + unitRx + ` from now`)
	rxInN        = full(`in ` + numRx + ` ` + unitRx)
	rxLastDay    = full(`(last|this past|past|previous)?\s*(` + weekdayAlt + `)`)
	rxAgo        = full(numRx + ` ` + unitRx + ` ago`)
	rxMonth      = full(`(early |mid |mid-|late )?(` + monthAlt + `)(?:,? (\d{4}))?`)
	rxDayMonth   = full(`(\d{1,2}) (` + monthAlt + `)(?:,? (\d{4}))?`)
	rxMonthDay   = full(`(` + monthAlt + `) (\d{1,2})(?:st|nd|rd|th)?(?:,? (\d{4}))?`)
	rxYear       = full(`(\d{4})`)
	rxISODate    = full(`(\d{4})-(\d{2})-(\d{2})`)
	punctCutset  = ".,;!?"
	weekdayIndex = func() map[string]int {
		m := map[string]int{}
		for i, d := range weekdays {
			m[d] = i
		}
		return m
	}()
)

func num(s string) int {
	s = strings.TrimSpace(strings.ToLower(s))
	if n, err := strconv.Atoi(s); err == nil {
		return n
	}
	return numWords[s]
}

// civil dates are represented as UTC midnights; at() moves them into the anchor zone.
func civil(y int, m time.Month, d int) time.Time { return time.Date(y, m, d, 0, 0, 0, 0, time.UTC) }

func at(d time.Time, loc *time.Location) time.Time {
	return time.Date(d.Year(), d.Month(), d.Day(), 0, 0, 0, 0, loc)
}

func addDays(d time.Time, n int) time.Time { return d.AddDate(0, 0, n) }

// mondayIndex: Monday=0 .. Sunday=6 (Python's date.weekday()).
func mondayIndex(d time.Time) int { return (int(d.Weekday()) + 6) % 7 }

func daysIn(y int, m time.Month) int { return civil(y, m+1, 0).Day() }

func addMonths(d time.Time, months int) time.Time {
	m := int(d.Month()) - 1 + months
	y := d.Year() + floorDiv(m, 12)
	mm := time.Month(floorMod(m, 12) + 1)
	return civil(y, mm, min(d.Day(), daysIn(y, mm)))
}

func floorDiv(a, b int) int {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

func floorMod(a, b int) int { return a - floorDiv(a, b)*b }

func monthWindow(y int, m time.Month, loc *time.Location) (time.Time, time.Time) {
	start := civil(y, m, 1)
	return at(start, loc), at(addMonths(start, 1), loc)
}

func days(d time.Time, n int, loc *time.Location) (time.Time, time.Time) {
	return at(d, loc), at(addDays(d, n), loc)
}

func validDate(y, m, d int) (time.Time, bool) {
	if m < 1 || m > 12 || d < 1 || d > daysIn(y, time.Month(m)) {
		return time.Time{}, false
	}
	return civil(y, time.Month(m), d), true
}

// Resolve turns a time phrase into a window anchored on anchor. Returns nil if unrecognized.
func Resolve(expression string, anchor time.Time) *Window {
	if strings.TrimSpace(expression) == "" {
		return nil
	}
	loc := anchor.Location()
	a := anchor.In(loc)
	today := civil(a.Year(), a.Month(), a.Day())
	raw := expression
	e := strings.Trim(strings.TrimSpace(strings.ToLower(expression)), punctCutset)
	e = spaces.ReplaceAllString(e, " ")
	e = leadPrep.ReplaceAllString(e, "")
	e = leadThe.ReplaceAllString(e, "")

	win := func(s, en time.Time, ambiguous string) *Window {
		return &Window{Start: s, End: en, Expression: raw, Ambiguous: ambiguous}
	}
	pair := func(s, en time.Time) *Window { return win(s, en, "") }

	switch e {
	case "today", "tonight", "this morning", "this afternoon", "this evening", "now",
		"right now", "currently", "these days", "nowadays":
		return pair(days(today, 1, loc))
	case "yesterday", "last night", "yesterday evening", "yesterday morning":
		return pair(days(addDays(today, -1), 1, loc))
	case "day before yesterday", "the day before yesterday":
		return pair(days(addDays(today, -2), 1, loc))
	}

	monday := addDays(today, -mondayIndex(today))
	switch e {
	case "this week":
		return pair(days(monday, 7, loc))
	case "last week":
		return pair(days(addDays(monday, -7), 7, loc))
	case "this weekend":
		return pair(days(addDays(monday, 5), 2, loc))
	case "last weekend", "over the weekend", "the weekend", "weekend":
		return pair(days(addDays(monday, -2), 2, loc)) // Saturday of the previous week
	// --- future ---
	case "tomorrow":
		return pair(days(addDays(today, 1), 1, loc))
	case "day after tomorrow", "the day after tomorrow":
		return pair(days(addDays(today, 2), 1, loc))
	case "next week":
		return pair(days(addDays(monday, 7), 7, loc))
	case "next weekend":
		return pair(days(addDays(monday, 12), 2, loc))
	case "next month":
		nxt := addMonths(civil(today.Year(), today.Month(), 1), 1)
		return pair(monthWindow(nxt.Year(), nxt.Month(), loc))
	case "next year":
		return pair(at(civil(today.Year()+1, 1, 1), loc), at(civil(today.Year()+2, 1, 1), loc))
	}
	if m := rxNextDay.FindStringSubmatch(e); m != nil {
		delta := floorMod(weekdayIndex[m[1]]-mondayIndex(today), 7)
		if delta == 0 {
			delta = 7 // strictly after
		}
		return pair(days(addDays(today, delta), 1, loc))
	}
	m := rxFromNow.FindStringSubmatch(e)
	if m == nil {
		m = rxInN.FindStringSubmatch(strings.Trim(strings.TrimSpace(strings.ToLower(expression)), punctCutset))
	}
	if m != nil {
		n, unit := num(m[1]), m[2]
		switch unit {
		case "day":
			return pair(days(addDays(today, n), 1, loc))
		case "week":
			return pair(days(addDays(today, 7*n), 1, loc))
		case "month":
			return pair(days(addMonths(today, n), 1, loc))
		default:
			return pair(days(addMonths(today, 12*n), 1, loc))
		}
	}

	if m := rxLastDay.FindStringSubmatch(e); m != nil {
		delta := floorMod(mondayIndex(today)-weekdayIndex[m[2]], 7)
		if delta == 0 {
			delta = 7 // strictly before the anchor date
		}
		amb := ""
		if m[1] == "" {
			amb = "weekday"
		}
		s, en := days(addDays(today, -delta), 1, loc)
		return win(s, en, amb)
	}

	switch e {
	case "this month":
		return pair(monthWindow(today.Year(), today.Month(), loc))
	case "last month":
		prev := addMonths(civil(today.Year(), today.Month(), 1), -1)
		return pair(monthWindow(prev.Year(), prev.Month(), loc))
	case "this year":
		return pair(at(civil(today.Year(), 1, 1), loc), at(civil(today.Year()+1, 1, 1), loc))
	case "last year":
		return pair(at(civil(today.Year()-1, 1, 1), loc), at(civil(today.Year(), 1, 1), loc))
	}

	if m := rxAgo.FindStringSubmatch(e); m != nil {
		n, unit := num(m[1]), m[2]
		switch unit {
		case "day":
			return pair(days(addDays(today, -n), 1, loc))
		case "week":
			return pair(days(addDays(today, -7*n), 1, loc))
		case "month":
			return pair(days(addMonths(today, -n), 1, loc))
		default:
			return pair(days(addMonths(today, -12*n), 1, loc))
		}
	}

	if m := rxMonth.FindStringSubmatch(e); m != nil {
		month := time.Month(months[m[2]])
		if m[3] != "" {
			y, _ := strconv.Atoi(m[3])
			return pair(monthWindow(y, month, loc))
		}
		year := today.Year()
		if month > today.Month() {
			year--
		}
		s, en := monthWindow(year, month, loc)
		return win(s, en, "month")
	}

	var dayS, monS, yearS string
	if m := rxDayMonth.FindStringSubmatch(e); m != nil {
		dayS, monS, yearS = m[1], m[2], m[3]
	} else if m := rxMonthDay.FindStringSubmatch(e); m != nil {
		monS, dayS, yearS = m[1], m[2], m[3]
	}
	if monS != "" {
		day, _ := strconv.Atoi(dayS)
		month := months[monS]
		var year int
		if yearS != "" {
			year, _ = strconv.Atoi(yearS)
		} else if month < int(today.Month()) || (month == int(today.Month()) && day <= today.Day()) {
			year = today.Year()
		} else {
			year = today.Year() - 1
		}
		d, ok := validDate(year, month, day)
		if !ok {
			return nil
		}
		amb := "daymonth"
		if yearS != "" {
			amb = ""
		}
		s, en := days(d, 1, loc)
		return win(s, en, amb)
	}

	if m := rxYear.FindStringSubmatch(e); m != nil {
		y, _ := strconv.Atoi(m[1])
		if y >= 1900 && y <= 2200 {
			return pair(at(civil(y, 1, 1), loc), at(civil(y+1, 1, 1), loc))
		}
	}
	if m := rxISODate.FindStringSubmatch(e); m != nil {
		y, _ := strconv.Atoi(m[1])
		mo, _ := strconv.Atoi(m[2])
		dd, _ := strconv.Atoi(m[3])
		d, ok := validDate(y, mo, dd)
		if !ok {
			return nil
		}
		return pair(days(d, 1, loc))
	}
	return nil
}

func dateIn(t time.Time, loc *time.Location) time.Time {
	t = t.In(loc)
	return civil(t.Year(), t.Month(), t.Day())
}

// preferLLMTense: an ambiguous phrase resolved to the past, but the LLM (which sees the
// tense: "I booked a trip for December") dates it in the future at the SAME
// month/weekday/day: use the future occurrence. Other disagreements keep the deterministic
// reading.
func preferLLMTense(w *Window, llm *time.Time, anchor time.Time) *Window {
	if w == nil || w.Ambiguous == "" || llm == nil || llm.Before(anchor) {
		return w
	}
	if !llm.Before(w.Start) && llm.Before(w.End) {
		return w
	}
	loc := anchor.Location()
	d, s := dateIn(*llm, loc), dateIn(w.Start, loc)
	var start, end time.Time
	switch {
	case w.Ambiguous == "month" && d.Month() == s.Month():
		start, end = monthWindow(d.Year(), d.Month(), loc)
	case w.Ambiguous == "weekday" && d.Weekday() == s.Weekday():
		start, end = days(d, 1, loc)
	case w.Ambiguous == "daymonth" && d.Month() == s.Month() && d.Day() == s.Day():
		start, end = days(d, 1, loc)
	default:
		return w
	}
	return &Window{Start: start, End: end, Expression: w.Expression}
}

// Interval is a fact's decided validity.
type Interval struct {
	ValidFrom time.Time
	ValidTo   *time.Time
	Source    string // how valid_from was decided: expression | llm | anchor | unknown_start
	Note      string
}

// IntervalInput are the raw ingredients for FactInterval.
type IntervalInput struct {
	OccurredAt   time.Time
	LLMValidFrom *time.Time
	LLMValidTo   *time.Time
	FromText     string
	ToText       string
	Category     string
}

// FactInterval decides a fact's [valid_from, valid_to) deterministically.
//
// Precedence for each bound: verbatim phrase resolved here > LLM ISO date > default.
//   - start unknown but already ended ("until 2015") -> start = UnknownStart
//   - start unknown otherwise                         -> start = occurred_at
//   - events with no end                              -> occupy their window (>= 1 day)
//   - end == start                                    -> 1-day interval (not empty)
//   - end <  start (contradictory)                    -> end dropped
func FactInterval(in IntervalInput) Interval {
	anchor := in.OccurredAt
	wFrom := preferLLMTense(Resolve(in.FromText, anchor), in.LLMValidFrom, anchor)
	wTo := preferLLMTense(Resolve(in.ToText, anchor), in.LLMValidTo, anchor)
	var vt *time.Time
	if wTo != nil {
		t := wTo.Start
		vt = &t
	} else if in.LLMValidTo != nil {
		t := *in.LLMValidTo
		vt = &t
	}

	var vf time.Time
	var source string
	switch {
	case wFrom != nil:
		vf, source = wFrom.Start, "expression"
	case in.LLMValidFrom != nil:
		vf, source = *in.LLMValidFrom, "llm"
	case vt != nil && !vt.After(anchor):
		vf, source = UnknownStart, "unknown_start"
	default:
		vf, source = anchor, "anchor"
	}

	note := ""
	if in.Category == "event" && vt == nil {
		var t time.Time
		if wFrom != nil {
			t = wFrom.End
		} else {
			t = vf.Add(OneDay)
		}
		vt = &t
	}
	if vt != nil {
		if vt.Equal(vf) {
			t := vf.Add(OneDay)
			vt = &t
		} else if vt.Before(vf) {
			note = "dropped valid_to " + IsoFormat(*vt) + " < valid_from"
			vt = nil
		}
	}
	return Interval{ValidFrom: vf, ValidTo: vt, Source: source, Note: note}
}

// IsoFormat renders a time like Python's datetime.isoformat() (+00:00, not Z).
func IsoFormat(t time.Time) string {
	if t.Nanosecond() != 0 {
		return t.Format("2006-01-02T15:04:05.000000-07:00")
	}
	return t.Format("2006-01-02T15:04:05-07:00")
}

// ParseLenient parses an LLM-produced date. Naive values take loc. Unparseable -> nil
// (temporal resolution then falls back to the verbatim phrase, anchored on occurred_at).
func ParseLenient(s string, loc *time.Location) *time.Time {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	for _, layout := range []string{time.RFC3339Nano, "2006-01-02T15:04:05Z0700", "2006-01-02 15:04:05Z07:00"} {
		if t, err := time.Parse(layout, s); err == nil {
			return &t
		}
	}
	for _, layout := range []string{"2006-01-02T15:04:05.999999999", "2006-01-02T15:04:05",
		"2006-01-02T15:04", "2006-01-02 15:04:05", "2006-01-02"} {
		if t, err := time.ParseInLocation(layout, s, loc); err == nil {
			return &t
		}
	}
	return nil
}
