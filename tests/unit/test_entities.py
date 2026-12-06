"""Entity identity rules (core/entities.py)."""

import pytest

from chronos_mem.core.entities import is_speaker, normalize_type


@pytest.mark.parametrize("raw,expected", [
    ("Company", "organization"), ("org", "organization"), ("Employer", "organization"),
    ("city", "location"), ("Country", "location"), ("PERSON", "person"), ("user", "person"),
    ("concert", "event"), ("", "thing"), (None, "thing"), ("Pet Dog", "pet_dog"),
])
def test_normalize_type(raw, expected):
    assert normalize_type(raw) == expected


@pytest.mark.parametrize("name,expected", [
    ("harsh", True), ("Harsh", True), (" HARSH ", True), ("I", True), ("me", True),
    ("the user", True), ("Harshita", False), ("Meera", False),
])
def test_is_speaker(name, expected):
    assert is_speaker(name, "harsh") is expected
