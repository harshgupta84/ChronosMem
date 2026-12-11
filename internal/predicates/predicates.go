// Package predicates: canonical predicate names, and consistent (LLM-decided) cardinality.
//
//  1. NAME (code): normalize case/spacing/punctuation, map known aliases to one canonical
//     name (RESIDES_IN -> LIVES_IN), fold FAVOURITE_COLOUR -> FAVORITE_COLOR.
//  2. CARDINALITY (LLM decides, the system keeps it consistent): the first label stored for
//     a predicate for this user sticks. Seed cardinalities are prompt guidance only.
package predicates

import (
	"fmt"
	"regexp"
	"strings"
)

// Seed is one predicate of the static vocabulary.
type Seed struct {
	Name        string
	Cardinality string // prompt hint only; "" = no hint, the LLM judges
	Description string
	Aliases     []string
}

// SeedVocabulary is the static vocabulary shown to the extractor.
var SeedVocabulary = []Seed{
	// identity / personal
	{"NAMED", "single", "person's name", []string{"HAS_NAME", "IS_NAMED", "NAME"}},
	{"AGE", "single", "person's age", []string{"HAS_AGE", "IS_AGED", "AGED"}},
	{"BIRTHDAY", "single", "date of birth", []string{"BORN_ON", "HAS_BIRTHDAY", "DATE_OF_BIRTH", "BIRTH_DATE"}},
	{"NATIONALITY", "", "citizenship", []string{"CITIZEN_OF", "HAS_NATIONALITY"}},
	{"LIVES_IN", "", "current or former residence (city/country/place)",
		[]string{"LIVED_IN", "RESIDES_IN", "RESIDED_IN", "MOVED_TO", "BASED_IN", "LIVING_IN", "HOME_IS", "STAYS_IN"}},
	{"MARRIED_TO", "", "spouse", []string{"SPOUSE", "HAS_SPOUSE", "WIFE", "HUSBAND", "IS_MARRIED_TO", "WAS_MARRIED_TO"}},
	{"RELATIONSHIP_STATUS", "single", "single/married/engaged etc.", []string{"MARITAL_STATUS"}},
	{"DIET", "", "dietary regime (vegetarian, vegan, keto)", []string{"FOLLOWS_DIET", "HAS_DIET", "IS_VEGETARIAN", "IS_VEGAN"}},
	// work / study
	{"WORKS_AT", "", "current or former employer",
		[]string{"WORKED_AT", "WORKS_FOR", "WORKED_FOR", "EMPLOYED_BY", "EMPLOYED_AT", "EMPLOYER", "HAS_EMPLOYER", "JOB_AT"}},
	{"JOB_TITLE", "", "role or position", []string{"WORKS_AS", "WORKED_AS", "HAS_JOB_TITLE", "OCCUPATION"}},
	{"HAS_MANAGER", "", "direct manager", []string{"MANAGER", "MANAGED_BY", "REPORTS_TO", "HAS_BOSS", "BOSS"}},
	{"STUDIES_AT", "", "current or former school/university", []string{"STUDIED_AT", "ENROLLED_AT", "GRADUATED_FROM"}},
	// open-ended (multi)
	{"LIKES", "multi", "things the person likes or enjoys",
		[]string{"LOVES", "ENJOYS", "IS_FAN_OF", "FAN_OF", "INTERESTED_IN", "HAS_INTEREST"}},
	{"DISLIKES", "multi", "things the person dislikes", []string{"HATES", "DOES_NOT_LIKE", "AVOIDS"}},
	{"PREFERS", "multi", "stated preferences between options", []string{"PREFERENCE"}},
	{"HAS_PET", "multi", "pets", []string{"OWNS_PET", "PET"}},
	{"OWNS", "multi", "possessions (car, house, device)", []string{"HAS", "BOUGHT", "POSSESSES"}},
	{"VISITED", "multi", "places visited / trips", []string{"TRAVELED_TO", "TRAVELLED_TO", "WENT_TO", "TRIP_TO"}},
	{"SPEAKS", "multi", "languages spoken", []string{"SPEAKS_LANGUAGE", "KNOWS_LANGUAGE"}},
	{"HAS_SKILL", "multi", "skills", []string{"SKILLED_IN"}},
	{"HOBBY", "multi", "hobbies and regular activities", []string{"HAS_HOBBY", "PLAYS", "PRACTICES"}},
	{"ALLERGIC_TO", "multi", "allergies", []string{"HAS_ALLERGY", "ALLERGY"}},
	{"HAS_CHILD", "multi", "children", []string{"CHILD", "PARENT_OF", "HAS_SON", "HAS_DAUGHTER"}},
	{"HAS_SIBLING", "multi", "siblings", []string{"SIBLING", "HAS_BROTHER", "HAS_SISTER"}},
	{"FRIEND_OF", "multi", "friends", []string{"HAS_FRIEND", "FRIEND", "FRIENDS_WITH"}},
	{"WORKS_ON", "multi", "projects", []string{"WORKING_ON", "WORKED_ON", "CONTRIBUTES_TO"}},
	{"USES", "multi", "tools/technologies used", []string{"USED", "USES_TECH", "BUILT_WITH"}},
	{"GOAL", "multi", "goals and plans", []string{"WANTS_TO", "PLANS_TO", "AIMS_TO", "HAS_GOAL"}},
}

// Aliases of SINGLE predicates must be unambiguous: a wrong mapping into a single slot
// supersedes (hides) a true fact. Ambiguous verbs (CALLED, JOINED, ATTENDED, ROLE, ...) are
// deliberately not aliased; they stay custom predicates.

var (
	byName = map[string]Seed{}
	alias  = map[string]string{}
)

func init() {
	for _, p := range SeedVocabulary {
		byName[p.Name] = p
		for _, a := range append([]string{p.Name}, p.Aliases...) {
			if prev, ok := alias[a]; ok && prev != p.Name {
				panic(fmt.Sprintf("predicate alias %s maps to two seeds", a))
			}
			alias[a] = p.Name
		}
	}
}

var (
	favorite   = regexp.MustCompile(`^(HAS_)?FAVOU?RITE_([A-Z0-9_]+)$`)
	nonWord    = regexp.MustCompile(`[^A-Za-z0-9]+`)
	underscore = regexp.MustCompile(`_+`)
	ukUS       = map[string]string{"COLOUR": "COLOR", "FLAVOUR": "FLAVOR", "HUMOUR": "HUMOR",
		"THEATRE": "THEATER", "CENTRE": "CENTER", "JEWELLERY": "JEWELRY", "PYJAMAS": "PAJAMAS"}
)

// NormalizeName: 'lives in' / 'Lives-In' / ' LIVES__IN ' -> 'LIVES_IN'.
func NormalizeName(raw string) string {
	s := strings.ToUpper(strings.Trim(nonWord.ReplaceAllString(strings.TrimSpace(raw), "_"), "_"))
	s = underscore.ReplaceAllString(s, "_")
	if s == "" {
		return "RELATED_TO"
	}
	return s
}

func usSpelling(category string) string {
	parts := strings.Split(category, "_")
	for i, p := range parts {
		if us, ok := ukUS[p]; ok {
			parts[i] = us
		}
	}
	return strings.Join(parts, "_")
}

// CanonicalName returns the canonical predicate and how it was derived:
// alias | favorite | normalized.
func CanonicalName(raw string) (string, string) {
	name := NormalizeName(raw)
	if c, ok := alias[name]; ok {
		return c, "alias"
	}
	if m := favorite.FindStringSubmatch(name); m != nil {
		return "FAVORITE_" + usSpelling(m[2]), "favorite"
	}
	return name, "normalized"
}

// Resolved is a canonical predicate with its effective cardinality.
type Resolved struct {
	Name        string
	Cardinality string
	Source      string // registered (first stored label) | llm (this label becomes registered)
	Raw         string
}

// Resolve returns the canonical name and cardinality: the first label already registered
// for this name and user wins; otherwise this LLM label becomes the registered one.
func Resolve(raw, llmCardinality, registered string) Resolved {
	name, _ := CanonicalName(raw)
	if registered != "" {
		return Resolved{name, registered, "registered", raw}
	}
	card := llmCardinality
	if card != "single" && card != "multi" {
		card = "multi"
	}
	return Resolved{name, card, "llm", raw}
}

// SeedPrompt is the static prompt guidance (same every call, lives in the system prompt).
func SeedPrompt() string {
	lines := make([]string, 0, len(SeedVocabulary)+1)
	for _, p := range SeedVocabulary {
		hint := ""
		if p.Cardinality != "" {
			hint = " (" + p.Cardinality + ")"
		}
		lines = append(lines, p.Name+hint+": "+p.Description)
	}
	lines = append(lines, "FAVORITE_<CATEGORY> (single): the person's one favourite in a category, "+
		"e.g. FAVORITE_COLOR, FAVORITE_FOOD (a new favourite replaces the old one)")
	return strings.Join(lines, "\n")
}

// UserPredicate is a predicate already used for a user with its registered cardinality.
type UserPredicate struct{ Name, Cardinality string }

// UserVocabulary lists this user's custom (non-seed) predicates.
func UserVocabulary(preds []UserPredicate, limit int) string {
	var lines []string
	for _, p := range preds {
		if _, seed := byName[p.Name]; seed {
			continue
		}
		if len(lines) == limit {
			break
		}
		lines = append(lines, fmt.Sprintf("%s (%s)", p.Name, p.Cardinality))
	}
	if len(lines) == 0 {
		return "(none yet)"
	}
	return strings.Join(lines, "\n")
}
