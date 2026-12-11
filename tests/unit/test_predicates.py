"""Predicate normalization + deterministic cardinality (core/predicates.py)."""

import pytest

from chronos_mem.core.predicates import (
    SEED,
    canonical_name,
    normalize_name,
    resolve,
    user_vocabulary,
)


@pytest.mark.parametrize("raw,expected", [
    ("lives in", "LIVES_IN"), ("Lives-In", "LIVES_IN"), ("  LIVES__IN ", "LIVES_IN"),
    ("works_at", "WORKS_AT"), ("", "RELATED_TO"), ("!!", "RELATED_TO"),
])
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


@pytest.mark.parametrize("raw,canonical", [
    ("LIVED_IN", "LIVES_IN"), ("resides in", "LIVES_IN"), ("MOVED_TO", "LIVES_IN"),
    ("Works-For", "WORKS_AT"), ("EMPLOYED_BY", "WORKS_AT"), ("WORKED_AT", "WORKS_AT"),
    ("REPORTS_TO", "HAS_MANAGER"), ("LOVES", "LIKES"), ("TRAVELED_TO", "VISITED"),
])
def test_aliases_map_to_seed(raw, canonical):
    assert canonical_name(raw) == (canonical, "alias")
    assert resolve(raw, "multi", None).name == canonical


def test_llm_decides_cardinality_of_seed_predicates_when_unregistered():
    # Seed cardinality is prompt guidance only; it is never forced.
    assert resolve("LIVES_IN", "multi", None).cardinality == "multi"
    assert resolve("LIKES", "single", None).cardinality == "single"


def test_first_registered_label_sticks_over_later_llm_labels():
    assert resolve("RESIDES_IN", "multi", "single").cardinality == "single"
    assert resolve("LIKES", "single", "multi").cardinality == "multi"


def test_favorite_category_name_is_canonical():
    assert canonical_name("favourite colour") == ("FAVORITE_COLOR", "favorite")
    r = resolve("favourite colour", "single", None)
    assert (r.name, r.cardinality, r.source) == ("FAVORITE_COLOR", "single", "llm")
    assert resolve("FAVORITE_COLOR", "multi", None).name == "FAVORITE_COLOR"  # same slot
    assert resolve("favourite theatre show", "multi", None).name == "FAVORITE_THEATER_SHOW"
    assert resolve("HAS_FAVORITE_FOOD", "multi", None).name == "FAVORITE_FOOD"


def test_registered_cardinality_wins_for_custom_predicates():
    r = resolve("PLAYS_INSTRUMENT", "single", "multi")
    assert (r.cardinality, r.source) == ("multi", "registered")


def test_new_custom_predicate_uses_llm_label():
    assert resolve("CURRENT_CAR", "single", None).cardinality == "single"
    assert resolve("CURRENT_CAR", "bogus", None).cardinality == "multi"


@pytest.mark.parametrize("ambiguous", ["CALLED", "JOINED", "ATTENDED", "ATTENDS", "ROLE",
                                       "POSITION", "TITLE", "LOCATED_IN", "KNOWS"])
def test_ambiguous_verbs_never_alias_into_seed(ambiguous):
    # A wrong mapping into a single slot would supersede (hide) a true fact.
    assert canonical_name(ambiguous)[1] != "alias"


def test_seed_names_and_aliases_are_canonical_and_unique():
    seen = {}
    for p in SEED:
        assert p.cardinality in ("single", "multi", None)
        for a in (p.name, *p.aliases):
            assert normalize_name(a) == a
            assert seen.setdefault(a, p.name) == p.name


def test_user_vocabulary_excludes_seed_and_handles_empty():
    assert user_vocabulary([]) == "(none yet)"
    out = user_vocabulary([("LIVES_IN", "single"), ("PLAYS_INSTRUMENT", "multi")])
    assert out == "PLAYS_INSTRUMENT (multi)"


def test_non_obvious_predicates_carry_no_cardinality_hint():
    from chronos_mem.core.predicates import seed_vocabulary
    vocab = seed_vocabulary().splitlines()
    for name in ("LIVES_IN", "WORKS_AT", "JOB_TITLE", "HAS_MANAGER", "STUDIES_AT",
                 "NATIONALITY", "MARRIED_TO", "DIET"):
        line = next(v for v in vocab if v.startswith(name + ":"))
        assert "single" not in line.split(":")[0] and "multi" not in line.split(":")[0]
