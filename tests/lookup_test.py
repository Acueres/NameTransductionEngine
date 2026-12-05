"""Lookup through the service layer, as the CLI and the API call it"""

import shutil
import sqlite3

import pytest

from name_transduction_engine.datasets.availability import maintenance
from name_transduction_engine.transduction import service
from name_transduction_engine.transduction.service import (
    DataMissing,
    DataUnavailable,
    InvalidInput,
    LookupOutcome,
    UnknownLanguageError,
    get_lookup_result,
)


def by_id(result):
    return {(e.source, e.entity_id): e for e in result.entities}


def names(entity):
    return [(n.name, n.language_code) for n in entity.names]


def test_entity_hop_russian_to_ossetian():
    result = get_lookup_result("os", "Москва")
    entities = by_id(result)

    assert result.outcome is LookupOutcome.FOUND
    assert names(entities["geonames", "524901"]) == [("Мæскуы", "os")]
    assert names(entities["wikidata", "Q649"]) == [("Мæскуы", "os")]


def test_ambiguous_name_gives_one_group_per_entity_in_fixed_order():
    result = get_lookup_result("en", "Moscow")
    keys = [(e.source, e.entity_id) for e in result.entities]

    assert len(keys) == len(set(keys)) > 20  # never merged
    assert {("geonames", "524901"), ("geonames", "5601538")} <= set(keys)
    # GeoNames before Wikidata, then IDs numerically
    assert keys == sorted(keys, key=lambda k: (k[0], int(k[1].lstrip("Q"))))


def test_resolves_on_any_wikidata_name_type():
    # A Russian alias of Moscow; retrieval returns labels only
    result = get_lookup_result("en", "Первопрестольная")
    assert [names(e) for e in result.entities] == [[("Moscow", "en")]]


def test_resolves_on_historic_geonames_names():
    result = get_lookup_result("en", "Constantinopolis")
    assert ("geonames", "745044") in by_id(result)


def test_subtags_narrow_the_names():
    serbian = by_id(get_lookup_result("sr", "Belgrade"))["wikidata", "Q3711"]
    latin = by_id(get_lookup_result("sr-Latn", "Belgrade"))["wikidata", "Q3711"]

    assert {code for _, code in names(serbian)} == {"sr", "sr-Latn", "sr-Cyrl"}
    assert names(latin) == [("Beograd", "sr-Latn")]


def test_names_are_attested_and_romanized():
    entity = by_id(get_lookup_result("ru", "Munich"))["geonames", "2867714"]
    (name,) = entity.names

    assert name.name == "Мюнхен"
    assert name.origin == "attested"
    assert name.romanization.text == "Myunkhen"


def test_region_subtag_picks_the_convention():
    entity = by_id(get_lookup_result("ko-KP", "Pyongyang"))["wikidata", "Q18808"]
    assert [n.romanization.text for n in entity.names] == ["P’yŏngyangsi"]


def test_no_target_name():
    result = get_lookup_result("kk", "Munich")

    assert result.outcome is LookupOutcome.NO_TARGET_NAME
    assert len(result.entities) == 2
    assert all(e.outcome is LookupOutcome.NO_TARGET_NAME for e in result.entities)
    assert all(e.names == () for e in result.entities)


def test_mixed_entity_outcomes():
    entities = by_id(get_lookup_result("sr-Latn", "Belgrade"))

    assert entities["wikidata", "Q3711"].outcome is LookupOutcome.FOUND
    assert entities["geonames", "792680"].outcome is LookupOutcome.NO_TARGET_NAME


def codes(entity):
    return [c.code for c in entity.countries]


def test_countries_from_geonames_and_wikidata():
    entities = by_id(get_lookup_result("en", "Moscow"))

    assert entities["geonames", "524901"].countries == (("RU", "Russia"),)
    assert codes(entities["geonames", "5601538"]) == ["US"]
    # Its GeoNames place and its open `country` link agree; the ended links
    # (Soviet Union, Russian Empire) give nothing
    assert codes(entities["wikidata", "Q649"]) == ["RU"]
    # No GeoNames link: the `country` link alone
    assert codes(entities["wikidata", "Q15360598"]) == ["RU"]
    assert codes(entities["wikidata", "Q6915435"]) == ["IN"]
    # Its country (Kazakhstan) has no GeoNames country feature in the fixture
    assert codes(entities["wikidata", "Q12555706"]) == []


def test_place_with_two_countries():
    (entity,) = get_lookup_result("en", "Sevastopol").entities
    assert codes(entity) == ["RU", "UA"]


def test_historical_country_gives_no_country():
    # GeoNames gives the Roman Empire a present-day code (IT)
    entities = by_id(get_lookup_result("en", "Imperium Romanum"))

    assert entities["geonames", "8354456"].countries == ()
    assert entities["wikidata", "Q2277"].countries == ()


def test_entity_id_skips_the_resolve_step():
    (entity,) = get_lookup_result("os", entity_id="q649").entities

    assert (entity.source, entity.entity_id) == ("wikidata", "Q649")
    assert names(entity) == [("Мæскуы", "os")]
    assert codes(entity) == ["RU"]

    (entity,) = get_lookup_result("os", entity_id="524901").entities
    assert (entity.source, names(entity)) == ("geonames", [("Мæскуы", "os")])


def test_unknown_entity_id_is_no_match():
    for entity_id in ("Q999999999", "999999999"):
        result = get_lookup_result("en", entity_id=entity_id)
        assert result.outcome is LookupOutcome.NO_MATCH


@pytest.mark.parametrize(
    "name, entity_id",
    [(None, None), ("Moscow", "Q649"), (None, "X649"), (None, "Q"), (None, "Q0649")],
)
def test_name_or_valid_entity_id_required(name, entity_id):
    with pytest.raises(InvalidInput):
        get_lookup_result("en", name, entity_id=entity_id)


def test_country_filter():
    result = get_lookup_result("en", "Moscow", country="us")
    found = [codes(e) for e in result.entities]
    in_us = found.count(["US"])

    assert result.country == "US"
    # Entities in the US first, then those whose country is unknown; the
    # Russian Moscows are dropped
    assert in_us >= 2
    assert found[in_us:] == [[]] * (len(found) - in_us)
    assert ("geonames", "524901") not in by_id(result)


def test_two_countries_match_either():
    for code in ("RU", "UA"):
        (entity,) = get_lookup_result("en", "Sevastopol", country=code).entities
        assert entity.entity_id == "Q7525"


def test_country_filter_can_drop_everything():
    result = get_lookup_result("en", "Munich", country="JP")
    assert (result.outcome, result.entities) == (LookupOutcome.NO_MATCH, ())


@pytest.mark.parametrize("country", ["XX", "EU", "DEU", ""])
def test_unknown_country_is_invalid(country):
    with pytest.raises(InvalidInput):
        get_lookup_result("en", "Moscow", country=country)


def test_no_match():
    result = get_lookup_result("en", "Atlantis")
    assert result.outcome is LookupOutcome.NO_MATCH
    assert result.entities == ()


def test_language_resolves_by_name():
    result = get_lookup_result("ossetian", "Москва")
    assert str(result.language.tag) == "os"
    assert result.language.notes


@pytest.mark.parametrize("name", ["", "   "])
def test_empty_name_is_invalid(name):
    with pytest.raises(InvalidInput):
        get_lookup_result("en", name)


def test_unknown_language_carries_suggestions():
    with pytest.raises(UnknownLanguageError) as error:
        get_lookup_result("jp", "Tokyo")
    assert "ojp (Old Japanese)" in error.value.suggestions


def test_refused_during_maintenance():
    with maintenance("test"):
        with pytest.raises(DataUnavailable):
            get_lookup_result("en", "Moscow")
    assert get_lookup_result("en", "Moscow").outcome is LookupOutcome.FOUND


def test_missing_database(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "DB_PATH", tmp_path / "names.sqlite")
    with pytest.raises(DataMissing):
        get_lookup_result("en", "Moscow")


def test_database_without_name_tables(monkeypatch, tmp_path, nte_data):
    # The registry loads, the names query fails: still DataMissing, not a
    # pandas error
    path = tmp_path / "names.sqlite"
    shutil.copy(nte_data / "names.sqlite", path)
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE wikidata_name")
    monkeypatch.setattr(service, "DB_PATH", path)

    with pytest.raises(DataMissing, match="no such table: wikidata_name"):
        get_lookup_result("en", "Moscow")
