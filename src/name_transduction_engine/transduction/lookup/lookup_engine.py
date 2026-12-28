import json
import pandas as pd

from dataclasses import replace
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from collections.abc import Callable

from ..db import run_query
from .lookup_entity import Country, LookupEntity
from .lookup_name import LookupName
from .lookup_candidate import LookupCandidate
from .lookup_place import LookupPlace
from .place_kind import KIND_RANK, entity_kind
from .preferred_name import NameCandidate, preferred_name
from name_transduction_engine.geo import distance_km
from name_transduction_engine.normalization.name_normalization import normalize_name
from name_transduction_engine.normalization.language_code_normalization import (
    LanguageTag,
)
from name_transduction_engine.transliteration.romanizer import (
    Romanizer,
)
from name_transduction_engine.paths import DB_PATH

# Resolve (step 1): every entity with any name, in any language, equal to
# the normalized input, or the one entity with the given ID (:geonameid or
# :qid; the parameters not given are NULL and match nothing). Complete the
# places: add each found entity's place owner and everything the owner owns,
# so a place has the same entities however it was found. Retrieve (step 2):
# those entities' names in the requested language. The optional
# script/region/variant filters narrow step 2 only.
#
# Place owner: a Wikidata item owns itself; a GeoNames entry belongs to its
# lowest linked QID (compared as numbers), or to itself when it has no link.
# `_group_places` keys places by the same rule; the two must agree. Owners are
# not followed further: a GeoNames entry claimed by two items (Istanbul ADM1,
# by the city and the province) stays with the lowest, and the other item's
# place does not pull it in.
#
# Wikidata: step 1 matches every name type (labels, aliases, official and
# historical names: "Tsargrad" finds Istanbul); step 2 returns labels only.
#
# Row order: GeoNames before Wikidata, then entity ID numerically, then names
# in record order. It fixes the entity order inside a place; places themselves
# are ranked after grouping (below).
#
# Each row also carries the entity's reference names: the GeoNames primary
# name and up to five English names ("|"-separated). The romanizer
# may use them to read scripts that leave vowels unwritten (Persian ونیز,
# guided by "Venice").
#
# Countries come from a second query over the grouped entities (COUNTRY_QUERY).
#
# Bracketed official and native names of the places' Wikidata items, in any
# language: their brackets are part of the name ("Frankfurt (Oder)") and stay
# in the preferred name (KEEP_BRACKETS_QUERY).
#
# Places are ranked by notability (AM-L8): Wikipedia sitelinks, then
# population, then kind (settlement, admin, natural feature, historical),
# then place ID. A place takes the highest values of its entities and the
# best-ranked kind, so Moscow, typed historical in Wikidata, ranks as the city
# its GeoNames entry is.

NAME_QUERY = """
WITH direct_geonames AS (
    SELECT geonameid
    FROM geoname
    WHERE normalized_name = :name_norm

    UNION

    SELECT geonameid
    FROM alternate_name
    WHERE normalized_name = :name_norm

    UNION

    SELECT geonameid
    FROM geoname
    WHERE geonameid = :geonameid
),

direct_wikidata AS (
    SELECT qid
    FROM wikidata_name
    WHERE normalized_name = :name_norm

    UNION

    SELECT qid
    FROM wikidata_entity
    WHERE qid = :qid
),

resolved_wikidata AS (
    SELECT qid
    FROM direct_wikidata

    UNION

    SELECT 'Q' || MIN(CAST(substr(link.qid, 2) AS INTEGER))
    FROM direct_geonames dg
    JOIN wikidata_geonames link ON link.geonames_id = dg.geonameid
    GROUP BY dg.geonameid
),

resolved_geonames AS (
    SELECT geonameid
    FROM direct_geonames

    UNION

    SELECT link.geonames_id
    FROM resolved_wikidata rw
    JOIN wikidata_geonames link ON link.qid = rw.qid
    WHERE NOT EXISTS (
        SELECT 1
        FROM wikidata_geonames other
        WHERE other.geonames_id = link.geonames_id
          AND CAST(substr(other.qid, 2) AS INTEGER)
            < CAST(substr(link.qid, 2) AS INTEGER)
    )
)

SELECT
    'geonames'                                  AS source,
    CAST(rg.geonameid AS TEXT)                  AS entity_id,
    rg.geonameid                                AS entity_order,
    gn.feature_class || ', ' || gn.feature_code AS entity_type,
    gn.latitude                                 AS latitude,
    gn.longitude                                AS longitude,
    0                                           AS sitelinks,
    gn.population                               AS population,
    alt.lang                                    AS lang,
    alt.lang_script                             AS lang_script,
    alt.lang_region                             AS lang_region,
    alt.lang_variant                            AS lang_variant,
    alt.alternate_name                          AS candidate_name,
    MIN(alt.alternate_name_id)                  AS name_order,
    gn.name || COALESCE('|' || (
        SELECT group_concat(en.alternate_name, '|')
        FROM (
            SELECT alternate_name
            FROM alternate_name
            WHERE geonameid = rg.geonameid AND lang = 'en'
            ORDER BY alternate_name_id
            LIMIT 5
        ) en
    ), '')                                      AS reference_names,
    NULL                                        AS linked_geonameids,
    (
        SELECT group_concat(qid, '|')
        FROM wikidata_geonames
        WHERE geonames_id = rg.geonameid
    )                                           AS linked_qids
FROM resolved_geonames rg
JOIN geoname gn ON gn.geonameid = rg.geonameid
LEFT JOIN alternate_name alt
    ON alt.geonameid = rg.geonameid
   AND alt.lang = :lang
   AND (:script  IS NULL OR alt.lang_script  = :script)
   AND (:region  IS NULL OR alt.lang_region  = :region)
   AND (:variant IS NULL OR alt.lang_variant = :variant)
GROUP BY
    rg.geonameid,
    alt.lang,
    alt.lang_script,
    alt.lang_region,
    alt.lang_variant,
    alt.alternate_name

UNION ALL

SELECT DISTINCT
    'wikidata'                                  AS source,
    rw.qid                                      AS entity_id,
    CAST(substr(rw.qid, 2) AS INTEGER)          AS entity_order,
    wd.entity_group || ', ' || wd.kind          AS entity_type,
    wd.lat                                      AS latitude,
    wd.lon                                      AS longitude,
    wd.sitelinks                                AS sitelinks,
    wd.population                               AS population,
    wd_name.lang                                AS lang,
    wd_name.lang_script                         AS lang_script,
    wd_name.lang_region                         AS lang_region,
    wd_name.lang_variant                        AS lang_variant,
    wd_name.name                                AS candidate_name,
    NULL                                        AS name_order,
    (
        SELECT group_concat(en.name, '|')
        FROM (
            SELECT name
            FROM wikidata_name
            WHERE qid = rw.qid AND lang = 'en' AND name_type = 'label'
            ORDER BY name
            LIMIT 5
        ) en
    )                                           AS reference_names,
    (
        SELECT group_concat(CAST(geonames_id AS TEXT), '|')
        FROM wikidata_geonames
        WHERE qid = rw.qid
    )                                           AS linked_geonameids,
    NULL                                        AS linked_qids
FROM resolved_wikidata rw
JOIN wikidata_entity wd ON wd.qid = rw.qid
LEFT JOIN wikidata_name wd_name
    ON wd_name.qid = rw.qid
   AND wd_name.lang = :lang
   AND wd_name.name_type = 'label'
   AND (:script  IS NULL OR wd_name.lang_script  = :script)
   AND (:region  IS NULL OR wd_name.lang_region  = :region)
   AND (:variant IS NULL OR wd_name.lang_variant = :variant)
ORDER BY
    source,
    entity_order,
    name_order,
    candidate_name,
    lang_script,
    lang_region,
    lang_variant;
"""

# Present-day countries of the given entities. Historical countries (PCLH)
# carry present-day codes in GeoNames (Imperium Romanum: IT), so they give none
COUNTRY_QUERY = """
WITH entity_country AS (
    -- GeoNames: the entity's own code
    SELECT 'geonames' AS source, CAST(g.geonameid AS TEXT) AS entity_id,
           g.country_code AS code
    FROM json_each(:geonames_ids) ids
    JOIN geoname g ON g.geonameid = ids.value
    WHERE g.feature_code IS NOT 'PCLH'

    UNION
    -- Wikidata: the country of its linked GeoNames place
    SELECT 'wikidata', wg.qid, g.country_code
    FROM json_each(:qids) ids
    JOIN wikidata_geonames wg ON wg.qid = ids.value
    JOIN geoname g ON g.geonameid = wg.geonames_id
    WHERE g.feature_code IS NOT 'PCLH'

    UNION
    -- Wikidata: open-ended `country` links to a present-day country
    SELECT 'wikidata', l.qid, g.country_code
    FROM json_each(:qids) ids
    JOIN wikidata_link l ON l.qid = ids.value AND l.rel = 'country'
    JOIN wikidata_geonames tg ON tg.qid = l.target_qid
    JOIN geoname g ON g.geonameid = tg.geonames_id
    WHERE l.end_year IS NULL
      AND g.feature_code IN ('PCLI', 'PCL', 'PCLD', 'PCLF', 'PCLS', 'TERR')
)
-- The inner join drops codes outside the list: empty, CS, AN, YU
SELECT ec.source, ec.entity_id, cc.code, cc.name
FROM entity_country ec
JOIN country_codes cc ON cc.code = ec.code
ORDER BY ec.source, ec.entity_id, cc.code
"""


KEEP_BRACKETS_QUERY = """
SELECT DISTINCT n.qid, n.name
FROM json_each(:qids) ids
JOIN wikidata_name n ON n.qid = ids.value
WHERE n.name_type IN ('official', 'native')
  AND (instr(n.name, '(') > 0 OR instr(n.name, '（') > 0)
"""


def lookup_place_name(
    name: str | None,
    language_tag: LanguageTag,
    romanizer: Romanizer,
    db_path: str | Path = DB_PATH,
    *,
    entity_id: str | None = None,
    country: str | None = None,
    near: tuple[float, float] | None = None,
    radius_km: float | None = None,
    kinds: frozenset[str] | None = None,
) -> list[LookupPlace]:
    candidates = _load_candidates(db_path, name, entity_id, language_tag)
    entities = _group_lookup_candidates(candidates)
    entities = _add_countries(db_path, entities)

    places = _rank_places(_group_places(entities))
    if country is not None:
        places = _filter_by_country(places, country)

    if near is not None:
        if radius_km is None:
            raise ValueError("near needs radius_km")
        places = _filter_near(places, near, radius_km)

    if kinds is not None:
        places = [p for p in places if p.kind in kinds]

    places = _add_preferred_names(db_path, places, language_tag.lang)
    return _romanize_lookup_names(places, romanizer, query_name=name)


def _load_candidates(
    db_path: str | Path,
    name: str | None,
    entity_id: str | None,
    language_tag: LanguageTag,
) -> list[LookupCandidate]:
    is_qid = entity_id is not None and entity_id.startswith("Q")
    df = run_query(
        db_path,
        NAME_QUERY,
        {
            "name_norm": normalize_name(name) if name is not None else None,
            "geonameid": int(entity_id) if entity_id and not is_qid else None,
            "qid": entity_id if is_qid else None,
            "lang": language_tag.lang,
            "script": language_tag.script,
            "region": language_tag.region,
            "variant": language_tag.variant,
        },
    )

    return [
        LookupCandidate(
            source=str(row.source),
            entity_id=str(row.entity_id),
            entity_type=_optional_str(row.entity_type),
            latitude=_optional_float(row.latitude),
            longitude=_optional_float(row.longitude),
            sitelinks=_int_or_zero(row.sitelinks),
            population=_int_or_zero(row.population),
            language_code=_language_code(row),
            candidate_name=_optional_str(row.candidate_name),
            reference_names=_split_values(row.reference_names),
            linked_geonameids=_split_values(row.linked_geonameids, sorting_key=int),
            linked_qids=_split_values(
                row.linked_qids, sorting_key=lambda q: int(q[1:])
            ),
        )
        for row in df.itertuples(index=False)
    ]


def _filter_by_country(places: list[LookupPlace], code: str) -> list[LookupPlace]:
    matches = [e for e in places if any(c.code == code for c in e.countries)]
    unknown = [e for e in places if not e.countries]
    return matches + unknown


def _filter_near(
    places: list[LookupPlace], point: tuple[float, float], radius_km: float
) -> list[LookupPlace]:
    lat, lon = point
    result = []
    for place in places:
        distances = [
            distance_km(lat, lon, e.latitude, e.longitude)
            for e in place.entities
            if e.latitude is not None and e.longitude is not None
        ]
        if distances and min(distances) <= radius_km:
            result.append(replace(place, distance_km=min(distances)))
    return result


def _add_countries(
    db_path: str | Path, entities: list[LookupEntity]
) -> list[LookupEntity]:
    if not entities:
        return entities
    geonames_ids = [int(e.entity_id) for e in entities if e.source == "geonames"]
    qids = [e.entity_id for e in entities if e.source == "wikidata"]
    df = run_query(
        db_path,
        COUNTRY_QUERY,
        {"geonames_ids": json.dumps(geonames_ids), "qids": json.dumps(qids)},
    )

    countries: dict[tuple[str, str], list[Country]] = {}
    for row in df.itertuples(index=False):
        key = (str(row.source), str(row.entity_id))
        countries.setdefault(key, []).append(Country(str(row.code), str(row.name)))

    return [
        replace(e, countries=tuple(countries.get((e.source, e.entity_id), ())))
        for e in entities
    ]


def _language_code(row) -> str | None:
    lang = _optional_str(row.lang)
    if lang is None:
        return None
    return str(
        LanguageTag(
            lang,
            _optional_str(row.lang_script),
            _optional_str(row.lang_region),
            _optional_str(row.lang_variant),
        )
    )


def _group_lookup_candidates(
    candidates: list[LookupCandidate],
) -> list[LookupEntity]:
    entities: list[LookupEntity] = []

    for _, group in groupby(
        candidates,
        key=attrgetter("source", "entity_id"),
    ):
        rows = list(group)
        first = rows[0]

        names = tuple(
            LookupName(
                name=row.candidate_name,
                romanization=None,
                language_code=row.language_code,
            )
            for row in rows
            if row.candidate_name is not None and row.language_code is not None
        )

        entities.append(
            LookupEntity(
                source=first.source,
                entity_id=first.entity_id,
                entity_type=first.entity_type,
                latitude=first.latitude,
                longitude=first.longitude,
                sitelinks=first.sitelinks,
                population=first.population,
                names=names,
                reference_names=first.reference_names,
                linked_geonameids=first.linked_geonameids,
                linked_qids=first.linked_qids,
            )
        )

    return entities


def _group_places(entities: list[LookupEntity]) -> list[LookupPlace]:
    places: dict[str, list[LookupEntity]] = {}

    for entity in entities:
        # The place owner, as NAME_QUERY completes places (linked_qids is
        # sorted numerically)
        if entity.source == "geonames" and entity.linked_qids:
            key = entity.linked_qids[0]
        else:
            key = entity.entity_id

        if key in places:
            places[key].append(entity)
        else:
            places[key] = [entity]

    return [
        LookupPlace(
            place_id=id,
            entities=tuple(entities),
            sitelinks=max([e.sitelinks for e in entities]),
            population=max([e.population for e in entities]),
            kind=_choose_best_kind(entities),
            countries=tuple(
                sorted(list({country for e in entities for country in e.countries}))
            ),
        )
        for id, entities in places.items()
    ]


def _romanize_lookup_names(
    places: list[LookupPlace],
    rm: Romanizer,
    query_name: str | None = None,
) -> list[LookupPlace]:
    result: list[LookupPlace] = []

    for place in places:
        entities: list[LookupEntity] = []

        for entity in place.entities:
            hints = (*entity.reference_names, *([query_name] if query_name else []))
            romanized_names = tuple(
                LookupName(
                    name=n.name,
                    romanization=(rm.romanize(n.name, n.language_code, hints)),
                    language_code=n.language_code,
                )
                for n in entity.names
            )

            entities.append(replace(entity, names=romanized_names))

        preferred = place.preferred_name
        if preferred is not None:
            hints = (
                *(r for e in place.entities for r in e.reference_names),
                *([query_name] if query_name else []),
            )
            romanization = rm.romanize(preferred.name, preferred.language_code, hints)
            preferred = replace(preferred, romanization=romanization)

        result.append(
            replace(place, entities=tuple(entities), preferred_name=preferred)
        )

    return result


def _add_preferred_names(
    db_path: str | Path, places: list[LookupPlace], lang: str
) -> list[LookupPlace]:
    qids = [e.entity_id for p in places for e in p.entities if e.source == "wikidata"]
    keep: dict[str, list[str]] = {}
    if qids:
        df = run_query(db_path, KEEP_BRACKETS_QUERY, {"qids": json.dumps(qids)})
        for row in df.itertuples(index=False):
            keep.setdefault(str(row.qid), []).append(str(row.name))

    result = []
    for place in places:
        names = [(e, n) for e in place.entities for n in e.names]
        candidates = [
            NameCandidate(
                name=n.name,
                entity_id=e.entity_id,
                kind=entity_kind(e.source, e.entity_type),
                is_label=e.source == "wikidata",
            )
            for e, n in names
        ]
        place_keep = [k for e in place.entities for k in keep.get(e.entity_id, ())]
        chosen = preferred_name(candidates, lang, place.kind, place_keep)
        if chosen is None:
            result.append(place)
            continue
        source = names[chosen.candidate][1]
        result.append(
            replace(
                place,
                preferred_name=LookupName(
                    name=chosen.name,
                    romanization=None,
                    language_code=source.language_code,
                ),
            )
        )
    return result


def _choose_best_kind(entities: list[LookupEntity]) -> str:
    # The best-ranked kind; on a tie, the first entity's (GeoNames before
    # Wikidata)
    kinds = [entity_kind(e.source, e.entity_type) for e in entities]
    return min(kinds, key=KIND_RANK.__getitem__)


def _rank_places(places: list[LookupPlace]) -> list[LookupPlace]:
    return sorted(
        places,
        key=lambda p: (-p.sitelinks, -p.population, KIND_RANK[p.kind], p.place_id),
    )


def _split_values(
    value, sorting_key: Callable[[str], int] | None = None
) -> tuple[str, ...]:
    text = _optional_str(value)
    if not text:
        return ()
    result = tuple(dict.fromkeys(n for n in text.split("|") if n))

    if sorting_key is not None:
        return tuple(sorted(result, key=sorting_key))

    return result


def _optional_float(value) -> float | None:
    return None if pd.isna(value) else float(value)


def _int_or_zero(value) -> int:
    return 0 if pd.isna(value) else int(value)


def _optional_str(value) -> str | None:
    return None if pd.isna(value) else str(value)
