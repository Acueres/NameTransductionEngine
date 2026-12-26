"""What NTE can be asked, shared by the CLI and the API.

Each function returns a frozen result from `results` and never prints.
Failures are raised:

- DataUnavailable: `nte update` is rebuilding the data (CLI exit 3, API 503)
- DataMissing: the database is missing, incomplete or unreadable
- UnknownLanguageError: the language did not resolve; carries suggestions
- InvalidInput: the request cannot be answered as given

Front ends import everything they need from this module.
"""

import math
import re
import sqlite3

from collections.abc import Callable, Iterable
from contextlib import closing
from functools import wraps
from typing import ParamSpec, TypeVar

from name_transduction_engine.datasets.availability import (
    DataUnavailable,
    check_data_available,
)
from name_transduction_engine.datasets.language_codes.info import (
    raw_tags_for,
    rows_for_tag,
    search_languages,
)
from name_transduction_engine.normalization.language_code_normalization import (
    RegistryError,
    UnknownLanguageError,
    resolve_user_language,
)
from name_transduction_engine.paths import DB_PATH
from name_transduction_engine.transduction.lookup.lookup_engine import lookup_place_name
from name_transduction_engine.transduction.lookup.lookup_entity import LookupOutcome
from name_transduction_engine.transduction.lookup.place_kind import PLACE_KINDS
from name_transduction_engine.transliteration.romanization import (
    IDENTITY,
    dominant_script,
    non_latin_scripts,
)

from .db import get_conn
from .resources import get_coverage, get_registry, get_romanizer
from .results import (
    LanguageListResult,
    LanguageMatch,
    LanguageResult,
    LanguageSearchResult,
    LanguageSummary,
    LookupResult,
    RelatedLanguage,
    RomanizationResult,
    RomanizeOutcome,
    TagCount,
)

__all__ = [
    # Operations
    "get_lookup_result",
    "get_romanization_result",
    "get_language_result",
    "get_language_list_result",
    "get_language_search_result",
    # Failures
    "DataMissing",
    "DataUnavailable",
    "InvalidInput",
    "UnknownLanguageError",
    # Lookup filters
    "DEFAULT_RADIUS_KM",
    "PLACE_KINDS",
    # Outcomes
    "LookupOutcome",
    "RomanizeOutcome",
    # Results
    "LanguageListResult",
    "LanguageMatch",
    "LanguageResult",
    "LanguageSearchResult",
    "LanguageSummary",
    "LookupResult",
    "RelatedLanguage",
    "RomanizationResult",
    "TagCount",
]


class DataMissing(Exception):
    """The database is missing, incomplete or unreadable: run `nte init`"""

    def __init__(self, what: str, cause: Exception):
        super().__init__(f"{what} data unavailable ({cause})")


class InvalidInput(ValueError):
    """The request cannot be answered as given (an empty name, a malformed ID,
    an unknown country code or kind, a point off the globe)"""


# The `near` filter's default radius
DEFAULT_RADIUS_KM = 50.0


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _operation(what: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Refuse while the data is being rebuilt; report database errors as
    DataMissing("<what> data unavailable (...)")"""

    def decorate(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            check_data_available()
            try:
                return func(*args, **kwargs)
            except (RegistryError, sqlite3.DatabaseError) as exc:
                raise DataMissing(what, exc) from exc

        return wrapper

    return decorate


@_operation("lookup")
def get_lookup_result(
    lang: str,
    name: str | None = None,
    *,
    entity_id: str | None = None,
    country: str | None = None,
    near: tuple[float, float] | None = None,
    radius_km: float | None = None,
    kinds: Iterable[str] | None = None,
) -> LookupResult:
    """Places for a name or an entity ID, ranked by notability. Filters keep
    that order: `country` (then places whose country is unknown), `near` a
    (lat, lon) point within `radius_km` (DEFAULT_RADIUS_KM), `kinds` (any of
    PLACE_KINDS)"""
    if (name is None) == (entity_id is None):
        raise InvalidInput("give either a name or an entity ID")
    if name is not None and not name.strip():
        raise InvalidInput("name is empty")
    if entity_id is not None:
        entity_id = _canonical_entity_id(entity_id)
    language = resolve_user_language(lang, get_registry(DB_PATH))
    if country is not None:
        country = _known_country(country)
    if radius_km is not None and near is None:
        raise InvalidInput("a radius needs a point to measure from (near)")
    if near is not None:
        near = _valid_point(near)
        radius_km = _valid_radius(radius_km)
    kind_set = _known_kinds(kinds) if kinds is not None else None

    places = tuple(
        lookup_place_name(
            name,
            language.tag,
            get_romanizer(),
            DB_PATH,
            entity_id=entity_id,
            country=country,
            near=near,
            radius_km=radius_km,
            kinds=kind_set,
        )
    )
    if not places:
        outcome = LookupOutcome.NO_MATCH
    elif any(e.outcome is LookupOutcome.FOUND for e in places):
        outcome = LookupOutcome.FOUND
    else:
        outcome = LookupOutcome.NO_TARGET_NAME
    return LookupResult(
        outcome=outcome,
        places=places,
        language=language,
        country=country,
        near=near,
        radius_km=radius_km,
        kinds=tuple(sorted(kind_set)) if kind_set is not None else None,
    )


def _canonical_entity_id(entity_id: str) -> str:
    canonical = entity_id.strip().upper()
    if not re.fullmatch(r"Q?[1-9][0-9]*", canonical):
        raise InvalidInput(
            f"entity ID {entity_id!r}: expected a Wikidata QID or a GeoNames ID"
        )
    return canonical


def _known_country(code: str) -> str:
    canonical = code.strip().upper()
    with closing(get_conn(DB_PATH)) as conn:
        known = conn.execute(
            "SELECT 1 FROM country_codes WHERE code = ?", (canonical,)
        ).fetchone()
    if not known:
        raise InvalidInput(
            f"country {code!r}: expected an ISO 3166-1 alpha-2 code, such as 'DE'"
        )
    return canonical


def _valid_point(point: tuple[float, float]) -> tuple[float, float]:
    try:
        lat, lon = (float(v) for v in point)
    except (TypeError, ValueError):
        raise InvalidInput(f"near {point!r}: expected (latitude, longitude)") from None
    if not (math.isfinite(lat) and -90 <= lat <= 90):
        raise InvalidInput(f"latitude {lat}: expected -90 to 90")
    if not (math.isfinite(lon) and -180 <= lon <= 180):
        raise InvalidInput(f"longitude {lon}: expected -180 to 180")
    return lat, lon


def _valid_radius(radius_km: float | None) -> float:
    if radius_km is None:
        return DEFAULT_RADIUS_KM
    radius = float(radius_km)
    if not (math.isfinite(radius) and radius > 0):
        raise InvalidInput(f"radius {radius_km}: expected a distance above 0 km")
    return radius


def _known_kinds(kinds: Iterable[str]) -> frozenset[str]:
    if isinstance(kinds, str):
        kinds = [kinds]
    canonical = frozenset(k.strip().lower() for k in kinds)
    if not canonical:
        raise InvalidInput("no kind given")
    unknown = sorted(canonical - PLACE_KINDS)
    if unknown:
        raise InvalidInput(
            f"kind {', '.join(map(repr, unknown))}: expected one of "
            f"{', '.join(sorted(PLACE_KINDS))}"
        )
    return canonical


@_operation("language")
def get_romanization_result(lang: str, text: str) -> RomanizationResult:
    language = resolve_user_language(lang, get_registry(DB_PATH))
    romanization = get_romanizer().romanize(text, str(language.tag))
    if dominant_script(text)[0] is None:
        outcome = RomanizeOutcome.UNTRANSDUCIBLE
    elif not non_latin_scripts(text):
        outcome = RomanizeOutcome.ALREADY_LATIN
    elif romanization.transform == IDENTITY:
        outcome = RomanizeOutcome.NATIVE_KEPT
    else:
        outcome = RomanizeOutcome.ROMANIZED
    return RomanizationResult(outcome, romanization, language)


@_operation("language")
def get_language_list_result() -> LanguageListResult:
    registry = get_registry(DB_PATH)
    coverage = get_coverage(DB_PATH)
    codes = sorted(coverage.by_lang, key=lambda code: (-coverage.total(code), code))
    languages = tuple(
        LanguageSummary(
            code=code,
            name=registry.record(code).name if code in registry else None,
            counts=coverage.per_source(code),
        )
        for code in codes
    )
    return LanguageListResult(sources=coverage.sources, languages=languages)


@_operation("language")
def get_language_search_result(text: str) -> LanguageSearchResult:
    registry = get_registry(DB_PATH)
    coverage = get_coverage(DB_PATH)

    hits = search_languages(registry, text)
    # Within each match quality, languages with more names first
    hits.sort(key=lambda h: (h.rank, -coverage.total(h.code), h.code))

    matches = []
    for hit in hits:
        name = registry.record(hit.code).name
        matched = None if hit.matched in (name, hit.code) else hit.matched
        matches.append(LanguageMatch(hit.code, name, matched, coverage.total(hit.code)))
    return LanguageSearchResult(matches=tuple(matches))


@_operation("language")
def get_language_result(query: str) -> LanguageResult:
    registry = get_registry(DB_PATH)
    coverage = get_coverage(DB_PATH)
    language = resolve_user_language(query, registry)
    tag = language.tag
    record = registry.record(tag.lang)

    # Coverage: what `nte lookup --to <query>` can actually return
    with closing(get_conn(DB_PATH)) as conn:
        raw_tags = raw_tags_for(conn, tag.lang)
    counts = rows_for_tag(raw_tags, tag)
    tags = tuple(TagCount(r, bool(rows_for_tag([r], tag))) for r in raw_tags)

    # Macrolanguage relations, so the caller can see where names are
    def related(code: str) -> RelatedLanguage:
        name = registry.record(code).name if code in registry else None
        return RelatedLanguage(code, name, coverage.total(code))

    macrolanguage = related(record.macrolanguage) if record.macrolanguage else None
    members = tuple(
        sorted(
            (related(m) for m in registry.members_of(tag.lang)),
            key=lambda m: (-m.names, m.code),
        )
    )

    # Nothing here, but a related language may have names
    suggestion = None
    if coverage.sources and not sum(counts.values()):
        candidates = [r for r in (macrolanguage, *members) if r and r.names]
        if candidates:
            suggestion = max(candidates, key=lambda r: (r.names, r.code))

    return LanguageResult(
        language=language,
        record=record,
        sources=coverage.sources,
        counts=counts,
        tags=tags,
        macrolanguage=macrolanguage,
        members=members,
        suggestion=suggestion,
    )
