package predicates

import (
	"strings"
	"testing"
)

func TestNormalizeName(t *testing.T) {
	for raw, want := range map[string]string{"lives in": "LIVES_IN", "Lives-In": "LIVES_IN",
		"  LIVES__IN ": "LIVES_IN", "works_at": "WORKS_AT", "": "RELATED_TO", "!!": "RELATED_TO"} {
		if got := NormalizeName(raw); got != want {
			t.Errorf("%q -> %q want %q", raw, got, want)
		}
	}
}

func TestAliases(t *testing.T) {
	for raw, canon := range map[string]string{"LIVED_IN": "LIVES_IN", "resides in": "LIVES_IN",
		"MOVED_TO": "LIVES_IN", "Works-For": "WORKS_AT", "EMPLOYED_BY": "WORKS_AT",
		"WORKED_AT": "WORKS_AT", "REPORTS_TO": "HAS_MANAGER", "LOVES": "LIKES", "TRAVELED_TO": "VISITED"} {
		if n, how := CanonicalName(raw); n != canon || how != "alias" {
			t.Errorf("%q -> %s/%s", raw, n, how)
		}
		if Resolve(raw, "multi", "").Name != canon {
			t.Errorf("resolve %q", raw)
		}
	}
}

func TestCardinality(t *testing.T) {
	if Resolve("LIVES_IN", "multi", "").Cardinality != "multi" || Resolve("LIKES", "single", "").Cardinality != "single" {
		t.Error("llm decides when unregistered")
	}
	if Resolve("RESIDES_IN", "multi", "single").Cardinality != "single" || Resolve("LIKES", "single", "multi").Cardinality != "multi" {
		t.Error("first registered label sticks")
	}
	r := Resolve("PLAYS_INSTRUMENT", "single", "multi")
	if r.Cardinality != "multi" || r.Source != "registered" {
		t.Error(r)
	}
	if Resolve("CURRENT_CAR", "single", "").Cardinality != "single" || Resolve("CURRENT_CAR", "bogus", "").Cardinality != "multi" {
		t.Error("custom predicate")
	}
}

func TestFavorite(t *testing.T) {
	if n, how := CanonicalName("favourite colour"); n != "FAVORITE_COLOR" || how != "favorite" {
		t.Error(n, how)
	}
	r := Resolve("favourite colour", "single", "")
	if r.Name != "FAVORITE_COLOR" || r.Cardinality != "single" || r.Source != "llm" {
		t.Error(r)
	}
	for raw, want := range map[string]string{"FAVORITE_COLOR": "FAVORITE_COLOR",
		"favourite theatre show": "FAVORITE_THEATER_SHOW", "HAS_FAVORITE_FOOD": "FAVORITE_FOOD"} {
		if got := Resolve(raw, "multi", "").Name; got != want {
			t.Errorf("%q -> %q", raw, got)
		}
	}
}

func TestAmbiguousVerbsNeverAlias(t *testing.T) {
	for _, v := range []string{"CALLED", "JOINED", "ATTENDED", "ATTENDS", "ROLE", "POSITION", "TITLE", "LOCATED_IN", "KNOWS"} {
		if _, how := CanonicalName(v); how == "alias" {
			t.Error(v)
		}
	}
}

func TestSeedNamesCanonicalAndUnique(t *testing.T) {
	seen := map[string]string{}
	for _, p := range SeedVocabulary {
		for _, a := range append([]string{p.Name}, p.Aliases...) {
			if NormalizeName(a) != a {
				t.Error("not canonical", a)
			}
			if prev, ok := seen[a]; ok && prev != p.Name {
				t.Error("dup", a)
			}
			seen[a] = p.Name
		}
	}
}

func TestUserVocabulary(t *testing.T) {
	if UserVocabulary(nil, 40) != "(none yet)" {
		t.Error("empty")
	}
	if got := UserVocabulary([]UserPredicate{{"LIVES_IN", "single"}, {"PLAYS_INSTRUMENT", "multi"}}, 40); got != "PLAYS_INSTRUMENT (multi)" {
		t.Error(got)
	}
}

func TestNoCardinalityHintOnNonObvious(t *testing.T) {
	lines := strings.Split(SeedPrompt(), "\n")
	for _, name := range []string{"LIVES_IN", "WORKS_AT", "JOB_TITLE", "HAS_MANAGER", "STUDIES_AT", "NATIONALITY", "MARRIED_TO", "DIET"} {
		for _, l := range lines {
			if strings.HasPrefix(l, name+":") {
				goto ok
			}
		}
		t.Error("hint on", name)
	ok:
	}
}
