// Package parity holds differential tests: testdata/parity.json was generated from the
// Python implementation (testdata/gen_parity.py); the Go port must reproduce it exactly.
package parity

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"testing"
	"time"

	"github.com/harshgupta84/chronosmem/internal/entities"
	"github.com/harshgupta84/chronosmem/internal/ingest"
	"github.com/harshgupta84/chronosmem/internal/predicates"
	"github.com/harshgupta84/chronosmem/internal/session"
	"github.com/harshgupta84/chronosmem/internal/temporal"
	"github.com/harshgupta84/chronosmem/internal/trust"
)

type fixture struct {
	Temporal []struct {
		Anchor, Expr string
		Window       *struct{ Start, End, Ambiguous *string }
	}
	Interval []struct {
		Anchor    string
		FromText  *string `json:"from_text"`
		ToTextX   *string `json:"to_text"`
		LLMFrom   *string `json:"llm_from"`
		LLMTo     *string `json:"llm_to"`
		Category  string
		ValidFrom string  `json:"valid_from"`
		ValidTo   *string `json:"valid_to"`
		Source    string
		Dropped   bool
	}
	Injection []struct {
		Text, Sanitized string
		Tier            int
		Flagged         []struct {
			Pattern, Text string
			Start, End    int
		}
	}
	Predicates []struct {
		Raw       string
		Canonical []string
	}
	SeedPrompt string `json:"seed_prompt"`
	Types      []struct{ Raw, Norm string }
	Tiers      []struct {
		Source    string
		Requested *int
		Cap       int
		Tier      *int
	}
	Sessions []struct {
		Turns  []struct{ Role, Content string }
		Chunks []string
		Tails  []string
	}
	SystemPrompt string `json:"system_prompt"`
	UserPrompt   string `json:"user_prompt"`
}

func load(t *testing.T) fixture {
	b, err := os.ReadFile("../../testdata/parity.json")
	if err != nil {
		t.Fatal(err)
	}
	var f fixture
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatal(err)
	}
	return f
}

func ts(t *testing.T, s string) time.Time {
	v, err := time.Parse(time.RFC3339Nano, s)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func tsp(t *testing.T, s *string) *time.Time {
	if s == nil {
		return nil
	}
	v := ts(t, *s)
	return &v
}

func str(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}

func TestTemporalParity(t *testing.T) {
	for _, c := range load(t).Temporal {
		w := temporal.Resolve(c.Expr, ts(t, c.Anchor))
		if (w == nil) != (c.Window == nil) {
			t.Errorf("%s @%s: got %v want %v", c.Expr, c.Anchor, w, c.Window)
			continue
		}
		if w == nil {
			continue
		}
		if !w.Start.Equal(ts(t, *c.Window.Start)) || !w.End.Equal(ts(t, *c.Window.End)) || w.Ambiguous != str(c.Window.Ambiguous) {
			t.Errorf("%q @%s: got [%s, %s) %q want [%s, %s) %q", c.Expr, c.Anchor, w.Start, w.End,
				w.Ambiguous, *c.Window.Start, *c.Window.End, str(c.Window.Ambiguous))
		}
		// Offsets must match too (windows are in the anchor's zone).
		_, gotOff := w.Start.Zone()
		_, wantOff := ts(t, *c.Window.Start).Zone()
		if gotOff != wantOff {
			t.Errorf("%q @%s: zone offset %d want %d", c.Expr, c.Anchor, gotOff, wantOff)
		}
	}
}

func TestIntervalParity(t *testing.T) {
	for _, c := range load(t).Interval {
		r := temporal.FactInterval(temporal.IntervalInput{OccurredAt: ts(t, c.Anchor),
			LLMValidFrom: tsp(t, c.LLMFrom), LLMValidTo: tsp(t, c.LLMTo), FromText: str(c.FromText),
			ToText: str(c.ToTextX), Category: c.Category})
		ok := r.ValidFrom.Equal(ts(t, c.ValidFrom)) && r.Source == c.Source && (r.Note != "") == c.Dropped
		if (r.ValidTo == nil) != (c.ValidTo == nil) || (r.ValidTo != nil && !r.ValidTo.Equal(ts(t, *c.ValidTo))) {
			ok = false
		}
		if !ok {
			t.Errorf("%+v: got %+v", c, r)
		}
	}
}

func TestInjectionParity(t *testing.T) {
	for _, c := range load(t).Injection {
		r := trust.ScanForInjection(c.Text, trust.Tier(c.Tier))
		if r.SanitizedText != c.Sanitized {
			t.Errorf("tier %d %q:\n got %q\nwant %q", c.Tier, c.Text, r.SanitizedText, c.Sanitized)
		}
		if len(r.Flagged) != len(c.Flagged) {
			t.Errorf("%q: %d spans want %d", c.Text, len(r.Flagged), len(c.Flagged))
			continue
		}
		for i, f := range c.Flagged {
			g := r.Flagged[i]
			if g.Pattern != f.Pattern || g.Start != f.Start || g.End != f.End || g.Text != f.Text {
				t.Errorf("%q span %d: got %+v want %+v", c.Text, i, g, f)
			}
		}
	}
}

func TestVocabularyParity(t *testing.T) {
	f := load(t)
	for _, c := range f.Predicates {
		n, how := predicates.CanonicalName(c.Raw)
		if n != c.Canonical[0] || how != c.Canonical[1] {
			t.Errorf("%q: %s/%s want %v", c.Raw, n, how, c.Canonical)
		}
	}
	if predicates.SeedPrompt() != f.SeedPrompt {
		t.Error("seed prompt differs")
	}
	for _, c := range f.Types {
		if got := entities.NormalizeType(c.Raw); got != c.Norm {
			t.Errorf("type %q: %q want %q", c.Raw, got, c.Norm)
		}
	}
	for _, c := range f.Tiers {
		got, err := trust.ResolveTier(c.Source, c.Requested, trust.Tier(c.Cap))
		if (err != nil) != (c.Tier == nil) || (err == nil && int(got) != *c.Tier) {
			t.Errorf("%+v: got %d %v", c, got, err)
		}
	}
}

func h(s string) string {
	x := sha256.Sum256([]byte(s))
	return hex.EncodeToString(x[:])
}

func TestSessionParity(t *testing.T) {
	for i, s := range load(t).Sessions {
		turns := make([]session.Turn, len(s.Turns))
		for j, x := range s.Turns {
			turns[j] = session.Turn{Role: x.Role, Content: x.Content}
		}
		chunks := session.ChunkTurns(turns, session.ChunkTokens)
		if len(chunks) != len(s.Chunks) {
			t.Errorf("session %d: %d chunks want %d", i, len(chunks), len(s.Chunks))
			continue
		}
		for j, c := range chunks {
			if h(session.Render(c)) != s.Chunks[j] {
				t.Errorf("session %d chunk %d differs", i, j)
			}
			if h(session.ContextTail(c, session.ContextTokens)) != s.Tails[j] {
				t.Errorf("session %d tail %d differs", i, j)
			}
		}
	}
}

func TestPromptParity(t *testing.T) {
	f := load(t)
	if ingest.SystemPrompt() != f.SystemPrompt {
		t.Error("system prompt differs")
	}
	got := ingest.TestUserPrompt()
	if got != f.UserPrompt {
		t.Errorf("user prompt differs:\n got %q\nwant %q", got, f.UserPrompt)
	}
}
