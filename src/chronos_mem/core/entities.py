"""Entity identity rules.

The extraction LLM labels entity types inconsistently ("harsh" as person in one call and
thing in the next; Google as organization / thing). If identity included the type, one real
entity would split into several, and every per-subject rule (single-cardinality slots,
supersession, same-value corroboration) would silently stop firing. So:

  * identity = case-insensitive canonical name within (tenant, user); type is an attribute
  * the speaker (first-person subject) is always the one entity named after user_id
  * types are normalized to a small vocabulary for consistency of new rows

Genuinely different things with the same name ("Apple" the company vs the fruit) would be
merged by this rule; that is accepted as far rarer than type drift. Merging different NAMES
for the same thing (NYC / New York City) is cold-path alias resolution (Plan.md 6.2).
"""

from __future__ import annotations

import re

_TYPE_MAP = {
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
_LOOKUP = {alias: canon for canon, aliases in _TYPE_MAP.items() for alias in aliases}


def normalize_type(raw: str | None) -> str:
    t = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
    return _LOOKUP.get(t, t or "thing")


def is_speaker(name: str, user_id: str) -> bool:
    n = name.strip().lower()
    return n == user_id.strip().lower() or n in {"i", "me", "myself", "user", "the user",
                                                  "speaker"}
