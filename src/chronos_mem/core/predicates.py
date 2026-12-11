"""Predicate vocabulary: canonical names, and consistent (LLM-decided) cardinality.

Why: the extraction LLM names relations inconsistently ("LIVES_IN"/"RESIDES_IN"/"LIVED_IN")
and labels cardinality per fact, not always the same way ("single" one call, "multi" the
next). Inconsistency, more than any single wrong label, is what breaks the single-slot
supersession rules. So, before the trust gate:

  1. NAME (code): normalize case/spacing/punctuation, map known aliases to one canonical
     name (RESIDES_IN -> LIVES_IN), fold FAVOURITE_COLOUR -> FAVORITE_COLOR.
  2. CARDINALITY (LLM decides, system keeps it consistent): the first label stored for a
     predicate for this user sticks; later facts with that predicate use it. The SEED
     cardinalities below are only guidance shown to the LLM in the prompt; they are never
     forced. Trade-off: a wrong FIRST label persists for that user.

Merging near-duplicate *custom* predicates (not in the seed) needs semantic judgement and
belongs in the cold-path worker, like entity alias merging (Plan.md 6.2 cold path).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

Cardinality = str  # "single" | "multi"


@dataclass(frozen=True)
class SeedPredicate:
    name: str
    cardinality: Cardinality | None  # prompt hint only; None = no hint, the LLM judges
    description: str
    aliases: tuple[str, ...] = ()


SEED: tuple[SeedPredicate, ...] = (
    # --- identity / personal (single) ---
    SeedPredicate("NAMED", "single", "person's name", ("HAS_NAME", "IS_NAMED", "NAME")),
    SeedPredicate("AGE", "single", "person's age", ("HAS_AGE", "IS_AGED", "AGED")),
    SeedPredicate("BIRTHDAY", "single", "date of birth",
                  ("BORN_ON", "HAS_BIRTHDAY", "DATE_OF_BIRTH", "BIRTH_DATE")),
    SeedPredicate("NATIONALITY", None, "citizenship", ("CITIZEN_OF", "HAS_NATIONALITY")),
    SeedPredicate("LIVES_IN", None, "current or former residence (city/country/place)",
                  ("LIVED_IN", "RESIDES_IN", "RESIDED_IN", "MOVED_TO", "BASED_IN",
                   "LIVING_IN", "HOME_IS", "STAYS_IN")),
    SeedPredicate("MARRIED_TO", None, "spouse", ("SPOUSE", "HAS_SPOUSE", "WIFE", "HUSBAND",
                                                     "IS_MARRIED_TO", "WAS_MARRIED_TO")),
    SeedPredicate("RELATIONSHIP_STATUS", "single", "single/married/engaged etc.",
                  ("MARITAL_STATUS",)),
    SeedPredicate("DIET", None, "dietary regime (vegetarian, vegan, keto)",
                  ("FOLLOWS_DIET", "HAS_DIET", "IS_VEGETARIAN", "IS_VEGAN")),
    # --- work / study (single) ---
    SeedPredicate("WORKS_AT", None, "current or former employer",
                  ("WORKED_AT", "WORKS_FOR", "WORKED_FOR", "EMPLOYED_BY", "EMPLOYED_AT",
                   "EMPLOYER", "HAS_EMPLOYER", "JOB_AT")),
    SeedPredicate("JOB_TITLE", None, "role or position",
                  ("WORKS_AS", "WORKED_AS", "HAS_JOB_TITLE", "OCCUPATION")),
    SeedPredicate("HAS_MANAGER", None, "direct manager",
                  ("MANAGER", "MANAGED_BY", "REPORTS_TO", "HAS_BOSS", "BOSS")),
    SeedPredicate("STUDIES_AT", None, "current or former school/university",
                  ("STUDIED_AT", "ENROLLED_AT", "GRADUATED_FROM")),
    # --- open-ended (multi) ---
    SeedPredicate("LIKES", "multi", "things the person likes or enjoys",
                  ("LOVES", "ENJOYS", "IS_FAN_OF", "FAN_OF", "INTERESTED_IN", "HAS_INTEREST")),
    SeedPredicate("DISLIKES", "multi", "things the person dislikes",
                  ("HATES", "DOES_NOT_LIKE", "AVOIDS")),
    SeedPredicate("PREFERS", "multi", "stated preferences between options", ("PREFERENCE",)),
    SeedPredicate("HAS_PET", "multi", "pets", ("OWNS_PET", "PET")),
    SeedPredicate("OWNS", "multi", "possessions (car, house, device)", ("HAS", "BOUGHT", "POSSESSES")),
    SeedPredicate("VISITED", "multi", "places visited / trips", ("TRAVELED_TO", "TRAVELLED_TO",
                                                                "WENT_TO", "TRIP_TO")),
    SeedPredicate("SPEAKS", "multi", "languages spoken", ("SPEAKS_LANGUAGE", "KNOWS_LANGUAGE")),
    SeedPredicate("HAS_SKILL", "multi", "skills", ("SKILLED_IN",)),
    SeedPredicate("HOBBY", "multi", "hobbies and regular activities", ("HAS_HOBBY", "PLAYS",
                                                                      "PRACTICES")),
    SeedPredicate("ALLERGIC_TO", "multi", "allergies", ("HAS_ALLERGY", "ALLERGY")),
    SeedPredicate("HAS_CHILD", "multi", "children", ("CHILD", "PARENT_OF", "HAS_SON",
                                                    "HAS_DAUGHTER")),
    SeedPredicate("HAS_SIBLING", "multi", "siblings", ("SIBLING", "HAS_BROTHER", "HAS_SISTER")),
    SeedPredicate("FRIEND_OF", "multi", "friends", ("HAS_FRIEND", "FRIEND", "FRIENDS_WITH")),
    SeedPredicate("WORKS_ON", "multi", "projects", ("WORKING_ON", "WORKED_ON", "CONTRIBUTES_TO")),
    SeedPredicate("USES", "multi", "tools/technologies used", ("USED", "USES_TECH", "BUILT_WITH")),
    SeedPredicate("GOAL", "multi", "goals and plans", ("WANTS_TO", "PLANS_TO", "AIMS_TO",
                                                      "HAS_GOAL")),
)

# Rule for aliases of SINGLE predicates: they must be unambiguous. A wrong mapping into a
# single slot supersedes (hides) a true fact, e.g. "ATTENDED a concert" -> STUDIES_AT would
# replace the user's university. Ambiguous verbs (CALLED, JOINED, ATTENDED, ROLE, ...) are
# deliberately not aliased; they stay custom predicates.

_BY_NAME: dict[str, SeedPredicate] = {p.name: p for p in SEED}
_ALIAS: dict[str, str] = {}
for _p in SEED:
    for _a in (_p.name, *_p.aliases):
        if _a in _ALIAS and _ALIAS[_a] != _p.name:
            raise RuntimeError(f"predicate alias {_a} maps to two seeds")
        _ALIAS[_a] = _p.name

_FAVORITE = re.compile(r"^(HAS_)?FAVOU?RITE_(?P<cat>[A-Z0-9_]+)$")


def normalize_name(raw: str) -> str:
    """'lives in' / 'Lives-In' / ' LIVES__IN ' -> 'LIVES_IN'."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", raw.strip()).strip("_").upper()
    return re.sub(r"_+", "_", s) or "RELATED_TO"


_UK_US = {"COLOUR": "COLOR", "FLAVOUR": "FLAVOR", "HUMOUR": "HUMOR", "THEATRE": "THEATER",
          "CENTRE": "CENTER", "JEWELLERY": "JEWELRY", "PYJAMAS": "PAJAMAS"}


def _us_spelling(category: str) -> str:
    """FAVORITE_COLOUR and FAVORITE_COLOR must be one slot."""
    return "_".join(_UK_US.get(part, part) for part in category.split("_"))


@dataclass(frozen=True)
class Resolved:
    name: str
    cardinality: Cardinality
    source: str  # registered (first stored label) | llm (this label becomes registered)
    raw: str


def canonical_name(raw: str) -> tuple[str, str]:
    """(canonical predicate name, how it was derived: alias | favorite | normalized)."""
    name = normalize_name(raw)
    canonical = _ALIAS.get(name)
    if canonical is not None:
        return canonical, "alias"
    m = _FAVORITE.match(name)
    if m:
        return f"FAVORITE_{_us_spelling(m.group('cat'))}", "favorite"
    return name, "normalized"


def resolve(raw: str, llm_cardinality: Cardinality,
            registered_cardinality: Cardinality | None) -> Resolved:
    """Canonical name (deterministic) + cardinality: the first label already registered for
    this name and user wins; otherwise this LLM label becomes the registered one."""
    name, _ = canonical_name(raw)
    if registered_cardinality is not None:
        return Resolved(name, registered_cardinality, "registered", raw)
    card = llm_cardinality if llm_cardinality in ("single", "multi") else "multi"
    return Resolved(name, card, "llm", raw)


def seed_vocabulary() -> str:
    """Static prompt GUIDANCE (same every call, so it lives in the system prompt). The
    cardinalities here are suggestions to the LLM, not enforced."""
    lines = [f"{p.name}{f' ({p.cardinality})' if p.cardinality else ''}: {p.description}"
             for p in SEED]
    lines.append("FAVORITE_<CATEGORY> (single): the person's one favourite in a category, "
                 "e.g. FAVORITE_COLOR, FAVORITE_FOOD (a new favourite replaces the old one)")
    return "\n".join(lines)


def user_vocabulary(user_predicates: list[tuple[str, str]], limit: int = 40) -> str:
    """This user's custom (non-seed) predicates with their registered cardinality."""
    custom = [(n, c) for n, c in user_predicates if n not in _BY_NAME][:limit]
    return "\n".join(f"{n} ({c})" for n, c in custom) or "(none yet)"
