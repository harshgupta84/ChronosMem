package ingest

import (
	"time"

	"github.com/harshgupta84/chronosmem/internal/predicates"
)

// TestUserPrompt renders the fixed prompt used by the parity tests.
func TestUserPrompt() string {
	return BuildUserPrompt("I moved to Bangalore.", time.Date(2025, 1, 20, 12, 0, 0, 0, time.UTC), "Harsh",
		[]candidate{{ID: "11111111-1111-1111-1111-111111111111", Predicate: "LIVES_IN",
			ValidFrom: time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC), FactText: "Harsh lives in Pune \"PNQ\" \u2014 caf\u00e9 \U0001F600\tok"}},
		[]predicates.UserPredicate{{Name: "PLAYS_INSTRUMENT", Cardinality: "multi"}}, "[user]: earlier")
}
