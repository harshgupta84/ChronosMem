package ingest

import (
	"encoding/json"
	"strings"

	"github.com/harshgupta84/chronosmem/internal/llm"
)

// Structured-output schema (Plan.md 6.2 step 3). No trust_tier field on purpose: the LLM
// can never choose a tier.

// EntityOut is an entity named by the extractor.
type EntityOut struct {
	Name string `json:"name"`
	Type string `json:"type"`
}

// Operation is one memory operation proposed by the extractor.
type Operation struct {
	Op            string          `json:"op"`
	TargetFactID  string          `json:"target_fact_id"`
	Subject       *EntityOut      `json:"subject"`
	Predicate     string          `json:"predicate"`
	ObjectEntity  *EntityOut      `json:"object_entity"`
	ObjectLiteral string          `json:"object_literal"`
	FactText      string          `json:"fact_text"`
	FactCategory  string          `json:"fact_category"`
	Cardinality   string          `json:"cardinality"`
	ValidFrom     json.RawMessage `json:"valid_from"`
	ValidTo       json.RawMessage `json:"valid_to"`
	// Verbatim time phrases from the episode ("last weekend", "until 2015"); resolved in code.
	ValidFromText string   `json:"valid_from_text"`
	ValidToText   string   `json:"valid_to_text"`
	QuoteSnippet  string   `json:"quote_snippet"`
	Confidence    *float64 `json:"confidence"`
}

// ExtractionOutput is the extractor's whole answer.
type ExtractionOutput struct {
	Operations []Operation `json:"operations"`
}

// rawString returns the JSON string inside v ("" for null / non-strings).
func rawString(v json.RawMessage) string {
	var s string
	if len(v) == 0 || json.Unmarshal(v, &s) != nil {
		return ""
	}
	return strings.TrimSpace(s)
}

var (
	validOps        = map[string]bool{"ADD": true, "SUPERSEDE": true, "CORROBORATE": true, "NOOP": true}
	validCategories = map[string]bool{"factual": true, "preference": true, "event": true, "behavioral_rule": true}
)

// normalize applies the schema defaults leniently: one malformed field must not fail the
// whole episode's extraction.
func (o *Operation) normalize() {
	o.Op = strings.ToUpper(strings.TrimSpace(o.Op))
	if !validCategories[o.FactCategory] {
		o.FactCategory = "factual"
	}
	if o.Cardinality == "" {
		o.Cardinality = "single"
	}
	if o.Subject != nil && o.Subject.Type == "" {
		o.Subject.Type = "thing"
	}
	if o.ObjectEntity != nil {
		if strings.TrimSpace(o.ObjectEntity.Name) == "" {
			o.ObjectEntity = nil
		} else if o.ObjectEntity.Type == "" {
			o.ObjectEntity.Type = "thing"
		}
	}
	if o.Confidence == nil {
		one := 1.0
		o.Confidence = &one
	}
	c := min(max(*o.Confidence, 0), 1)
	o.Confidence = &c
}

func nullable(s map[string]any) map[string]any {
	return map[string]any{"anyOf": []any{s, map[string]any{"type": "null"}}}
}

func extractionSchema(strict bool) map[string]any {
	str := map[string]any{"type": "string"}
	entity := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": str,
			"type": map[string]any{"type": "string", "default": "thing"},
		},
		"required": []string{"name"},
	}
	if strict {
		entity["required"] = []string{"name", "type"}
	}
	dt := map[string]any{"type": "string", "format": "date-time"}
	props := map[string]any{
		"op":              map[string]any{"type": "string", "enum": []string{"ADD", "SUPERSEDE", "CORROBORATE", "NOOP"}},
		"target_fact_id":  nullable(str),
		"subject":         nullable(entity),
		"predicate":       nullable(str),
		"object_entity":   nullable(entity),
		"object_literal":  nullable(str),
		"fact_text": map[string]any{"anyOf": []any{str, map[string]any{"type": "null"}},
			"description": "Required for ADD and SUPERSEDE: the fact as one short, self-contained " +
				"sentence naming the subject, e.g. 'Harsh lives in Bangalore.'"},
		"fact_category":   map[string]any{"type": "string", "enum": []string{"factual", "preference", "event", "behavioral_rule"}, "default": "factual"},
		"cardinality":     map[string]any{"type": "string", "enum": []string{"single", "multi"}, "default": "single"},
		"valid_from":      nullable(dt),
		"valid_to":        nullable(dt),
		"valid_from_text": nullable(str),
		"valid_to_text":   nullable(str),
		"quote_snippet":   nullable(str),
		"confidence":      map[string]any{"type": "number", "minimum": 0, "maximum": 1, "default": 1.0},
	}
	op := map[string]any{"type": "object", "properties": props, "required": []string{"op"}}
	if strict {
		keys := make([]string, 0, len(props))
		for _, k := range []string{"op", "target_fact_id", "subject", "predicate", "object_entity",
			"object_literal", "fact_text", "fact_category", "cardinality", "valid_from", "valid_to",
			"valid_from_text", "valid_to_text", "quote_snippet", "confidence"} {
			keys = append(keys, k)
		}
		op["required"] = keys
	}
	return map[string]any{
		"type":       "object",
		"properties": map[string]any{"operations": map[string]any{"type": "array", "items": op}},
		"required":   []string{"operations"},
	}
}

// ExtractionSchema is passed natively to the provider (not in the prompt).
var ExtractionSchema = llm.Schema{
	Name:   "ExtractionOutput",
	JSON:   extractionSchema(false),
	Strict: extractionSchema(true),
}
