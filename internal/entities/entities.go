// Package entities holds the entity identity rules.
//
// The extraction LLM labels entity types inconsistently, so identity is the
// case-insensitive canonical name within (tenant, user); type is an attribute. The speaker
// is always the entity named after user_id. Types are normalized to a small vocabulary.
package entities

import (
	"regexp"
	"strings"
)

var typeMap = map[string][]string{
	"person": {"person", "people", "human", "individual", "user", "speaker", "man", "woman",
		"friend", "colleague", "manager", "boss", "family", "relative", "child", "partner"},
	"organization": {"organization", "organisation", "org", "company", "employer", "business",
		"startup", "firm", "corporation", "institution", "school", "university",
		"college", "team", "agency", "brand", "employer_company"},
	"location": {"location", "place", "city", "town", "village", "country", "state", "region",
		"area", "neighborhood", "neighbourhood", "address", "district", "province"},
	"event": {"event", "concert", "festival", "trip", "meeting", "conference", "party",
		"wedding", "game", "match", "show"},
}

var lookup = func() map[string]string {
	m := map[string]string{}
	for canon, aliases := range typeMap {
		for _, a := range aliases {
			m[a] = canon
		}
	}
	return m
}()

var nonAlnum = regexp.MustCompile(`[^a-z0-9]+`)

// NormalizeType maps a free-form type label onto the small vocabulary.
func NormalizeType(raw string) string {
	t := strings.Trim(nonAlnum.ReplaceAllString(strings.ToLower(strings.TrimSpace(raw)), "_"), "_")
	if c, ok := lookup[t]; ok {
		return c
	}
	if t == "" {
		return "thing"
	}
	return t
}

var speakerWords = map[string]bool{"i": true, "me": true, "myself": true, "user": true,
	"the user": true, "speaker": true}

// IsSpeaker reports whether name refers to the user themself.
func IsSpeaker(name, userID string) bool {
	n := strings.ToLower(strings.TrimSpace(name))
	return n == strings.ToLower(strings.TrimSpace(userID)) || speakerWords[n]
}
