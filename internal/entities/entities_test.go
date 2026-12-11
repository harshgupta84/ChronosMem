package entities

import "testing"

func TestNormalizeType(t *testing.T) {
	for raw, want := range map[string]string{"Company": "organization", "org": "organization",
		"Employer": "organization", "city": "location", "Country": "location", "PERSON": "person",
		"user": "person", "concert": "event", "": "thing", "Pet Dog": "pet_dog"} {
		if got := NormalizeType(raw); got != want {
			t.Errorf("%q -> %q want %q", raw, got, want)
		}
	}
}

func TestIsSpeaker(t *testing.T) {
	for name, want := range map[string]bool{"harsh": true, "Harsh": true, " HARSH ": true, "I": true,
		"me": true, "the user": true, "Harshita": false, "Meera": false} {
		if IsSpeaker(name, "harsh") != want {
			t.Errorf("%q", name)
		}
	}
}
