"""Prompt templates live as plain .md files in this folder, separate from code.

`load(name)` returns the raw text; `render(name, **vars)` fills `{placeholders}`.
Templates that go through `render` must not contain other literal braces.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).parent


@lru_cache(maxsize=None)
def load(name: str) -> str:
    return (_DIR / f"{name}.md").read_text(encoding="utf-8")


def render(name: str, **variables: str) -> str:
    return load(name).format(**variables).rstrip("\n")
