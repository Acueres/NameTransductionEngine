"""One preferred name per place and language (AM-L9).

A place's names in the target language come from several entities and
sources ("Comune di Pisa", "Pisa", "Pisa (Italia)"). The preferred name is
chosen in two steps:

1. Clean every name: drop a trailing bracket ("Sterling (Géorgie)"), unless
   the bracketed form is an official or native name of the place ("Frankfurt
   (Oder)"); then strip the generic terms of generic_terms.toml ("always"
   terms whenever they match, "attested" terms only when the remainder is also
   a cleaned name of the place, and never from a Wikidata label: GeoNames
   gives some capitals the country's short name, which would turn "Kuwait
   City" into "Kuwait").
2. Group the cleaned names by lookup key and pick a group: first one with a
   name from an entity of the place's own kind (the city entry before the
   province entry), then one holding a Wikidata label (the title of the
   language's Wikipedia article: current usage), then the one most entities
   agree on, then the first in lookup order.

Measured against More Cultural Names (analysis/mcn_benchmark_normalization,
2026-12-29): in Latin-script languages the first name in lookup order is MCN's
for 82.8%, the preferred name for 86.5%; over all compared languages, 70.7%
and 73.5%. Preferring exonyms over the local name (GeoNames' "Teschen"
over Wikidata's "Cieszyn") gains German and Portuguese but loses as much in
English and Finnish, so the label wins.

Raw names are kept as they are; only the choice is added. The function works
on plain candidates, so the MCN benchmark can call it on its own data.
"""

import re
import tomllib

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from name_transduction_engine.normalization.name_normalization import normalize_name

GENERIC_TERMS_PATH = Path(__file__).with_name("generic_terms.toml")

_PLACEHOLDER = "…"
# A trailing bracket, ASCII or full-width (Chinese), and the space before it
_TRAILING_BRACKET = re.compile(r"\s*[(（][^()（）]*[)）]\s*$")
# A cleaned name keeps at least this many characters ("津市" stays: "津" is
# too short to tell from an abbreviation)
_MIN_LENGTH = 2


@dataclass(frozen=True)
class NameCandidate:
    name: str
    # Votes count entities, not records: GeoNames repeats names
    entity_id: str
    # Coarse kind of the entity (place_kind.py)
    kind: str
    is_label: bool = False


@dataclass(frozen=True)
class Preferred:
    name: str
    # Index of the candidate the name was cleaned from (its language tag and
    # entity)
    candidate: int


@dataclass(frozen=True)
class _Terms:
    # One pattern per term; group "rest" is the name without it
    always: tuple[re.Pattern[str], ...]
    attested: tuple[re.Pattern[str], ...]


def preferred_name(
    candidates: Sequence[NameCandidate],
    lang: str,
    place_kind: str,
    keep: Iterable[str] = (),
) -> Preferred | None:
    """The preferred name among `candidates` (in lookup order), cleaned.
    `keep`: names whose brackets are part of the name (official and native
    names of the place, any language)"""
    if not candidates:
        return None
    terms = generic_terms().get(lang, _Terms((), ()))
    keep_keys = {normalize_name(k) for k in keep}

    first_pass = [
        _strip_always(_strip_bracket(c.name, keep_keys), terms) for c in candidates
    ]
    attested = {normalize_name(n) for n in first_pass}
    # A label is the language's Wikipedia title: its wording is deliberate
    # ("Kuwait City", "Ciudad de México", even where GeoNames gives the city
    # the country's short name too)
    cleaned = [
        n if c.is_label else _strip_attested(n, terms, attested)
        for c, n in zip(candidates, first_pass)
    ]

    groups: dict[str, list[int]] = {}
    for i, name in enumerate(cleaned):
        groups.setdefault(normalize_name(name) or name, []).append(i)

    def rank(members: list[int]) -> tuple:
        return (
            not any(candidates[i].kind == place_kind for i in members),
            not any(candidates[i].is_label for i in members),
            -len({candidates[i].entity_id for i in members}),
            members[0],
        )

    best = min(groups.values(), key=rank)
    labels = [i for i in best if candidates[i].is_label]
    chosen = labels[0] if labels else best[0]
    return Preferred(cleaned[chosen], chosen)


def clean_name(name: str, lang: str, keep: Iterable[str] = ()) -> str:
    """One name cleaned on its own: bracket and "always" terms ("attested"
    terms need the place's other names)"""
    terms = generic_terms().get(lang, _Terms((), ()))
    return _strip_always(_strip_bracket(name, {normalize_name(k) for k in keep}), terms)


@cache
def generic_terms(path: Path = GENERIC_TERMS_PATH) -> dict[str, _Terms]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return {
        lang: _Terms(
            always=tuple(_affix(t) for t in groups.get("always", ())),
            attested=tuple(_affix(t) for t in groups.get("attested", ())),
        )
        for lang, groups in raw.items()
    }


def _affix(term: str) -> re.Pattern[str]:
    # Case-insensitive through `re`, which also pairs Turkish İ with i
    # (casefolding would change the length of the name)
    if term.count(_PLACEHOLDER) != 1:
        raise ValueError(f"generic term {term!r}: expected one {_PLACEHOLDER!r}")
    prefix, suffix = term.split(_PLACEHOLDER)
    if bool(prefix) == bool(suffix):
        raise ValueError(f"generic term {term!r}: expected a prefix or a suffix")
    if prefix:
        return re.compile(re.escape(prefix) + r"(?P<rest>.+)$", re.IGNORECASE)
    return re.compile(r"^(?P<rest>.+?)" + re.escape(suffix) + "$", re.IGNORECASE)


def _strip_bracket(name: str, keep_keys: set[str | None]) -> str:
    if normalize_name(name) in keep_keys:
        return name
    stripped = _TRAILING_BRACKET.sub("", name)
    return stripped if len(stripped) >= _MIN_LENGTH else name


def _remainder(name: str, affix: re.Pattern[str]) -> str | None:
    """`name` without the affix, or None when it does not match or too little
    is left"""
    match = affix.match(name)
    if match is None:
        return None
    rest = match.group("rest").strip()
    return rest if len(rest) >= _MIN_LENGTH else None


def _strip_always(name: str, terms: _Terms) -> str:
    for affix in terms.always:
        rest = _remainder(name, affix)
        if rest is not None:
            return rest
    return name


def _strip_attested(name: str, terms: _Terms, attested: set[str | None]) -> str:
    for affix in terms.attested:
        rest = _remainder(name, affix)
        if rest is not None and normalize_name(rest) in attested:
            return rest
    return name
