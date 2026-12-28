"""Lookup through the service layer, as the CLI and the API call it"""

import shutil
import sqlite3

import pytest

from name_transduction_engine.datasets.availability import maintenance
from name_transduction_engine.datasets.wikidata import classes
from name_transduction_engine.transduction import service
from name_transduction_engine.transduction.lookup import lookup_engine
from name_transduction_engine.transduction.lookup.lookup_entity import LookupEntity
from name_transduction_engine.transduction.lookup.lookup_place import LookupPlace
from name_transduction_engine.transduction.lookup.place_kind import (
    KIND_RANK,
    entity_kind,
)
from name_transduction_engine.transduction.service import (
    DataMissing,
    DataUnavailable,
    InvalidInput,
    LookupOutcome,
    UnknownLanguageError,
    get_lookup_result,
)


def by_id(result):
    return {(e.source, e.entity_id): e for p in result.places for e in p.entities}


def by_place(result):
    return {p.place_id: [e.entity_id for e in p.entities] for p in result.places}


def names(entity):
    return [(n.name, n.language_code) for n in entity.names]


def test_entity_hop_russian_to_ossetian():
    result = get_lookup_result("os", "Москва")
    entities = by_id(result)

    assert result.outcome is LookupOutcome.FOUND
    assert names(entities["geonames", "524901"]) == [("Мæскуы", "os")]
    assert names(entities["wikidata", "Q649"]) == [("Мæскуы", "os")]


def test_ambiguous_name_gives_separate_places_in_fixed_order():
    result = get_lookup_result("en", "Moscow")
    ids = [p.place_id for p in result.places]

    assert len(ids) == len(set(ids)) > 20  # different places are never merged
    assert by_place(result)["Q649"] == ["524901", "Q649"]
    assert by_place(result)["Q499927"] == ["5601538", "Q499927"]
    # Inside each place: GeoNames before Wikidata, then IDs numerically
    for place in result.places:
        keys = [(e.source, e.entity_id) for e in place.entities]
        assert keys == sorted(keys, key=lambda k: (k[0], int(k[1].lstrip("Q"))))


def test_places_are_ranked_by_notability():
    places = get_lookup_result("en", "Moscow").places

    # Russia's capital, then Moscow, Idaho
    assert [p.place_id for p in places[:2]] == ["Q649", "Q499927"]
    assert (places[0].kind, places[0].sitelinks) == ("settlement", 278)
    ranks = [(-p.sitelinks, -p.population, KIND_RANK[p.kind]) for p in places]
    assert ranks == sorted(ranks)


def test_ranking_ties_fall_back_to_kind_then_place_id():
    def place(place_id, kind, sitelinks=0, population=0):
        return LookupPlace(place_id, (), (), sitelinks, population, kind)

    places = [
        place("Q7", "historical"),
        place("Q5", "water"),
        place("3", "water"),
        place("Q9", "settlement"),
        place("Q1", "admin", population=10),
        place("Q2", "historical", sitelinks=1),
    ]
    ranked = [p.place_id for p in lookup_engine._rank_places(places)]
    assert ranked == ["Q2", "Q1", "Q9", "3", "Q5", "Q7"]


def test_place_takes_the_best_kind_of_its_entities():
    # Istanbul's first entity is the province (ADM1), but its city entry makes
    # the place a settlement
    places = {p.place_id: p for p in get_lookup_result("en", "Istanbul").places}
    assert places["Q406"].entities[0].entity_type == "A, ADM1"
    assert places["Q406"].kind == "settlement"
    assert places["Q534799"].kind == "admin"

    (shuntian,) = get_lookup_result("en", entity_id="Q7334692").places
    assert shuntian.kind == "historical"


@pytest.mark.parametrize(
    "source, entity_type, kind",
    [
        ("geonames", "P, PPLA", "settlement"),
        ("geonames", "P, PPLQ", "historical"),  # abandoned
        ("geonames", "A, ADM1H", "historical"),
        ("geonames", "A, PCLH", "historical"),
        ("geonames", "A, PCLI", "admin"),
        ("geonames", "H, MRSH", "water"),  # marsh, not historical
        ("geonames", "S, SCH", "other"),  # school, not historical
        ("geonames", "T, ISL", "landform"),
        ("geonames", "L, RGN", "region"),
        ("geonames", None, "other"),
        ("wikidata", "place, city", "settlement"),
        ("wikidata", "place, admin1", "admin"),
        ("wikidata", "place, river", "water"),
        ("wikidata", "place, peninsula", "landform"),
        ("wikidata", "place, continent", "region"),
        ("wikidata", "historical_place, city", "historical"),
        ("wikidata", "place, unknown_kind", "other"),
    ],
)
def test_entity_kind(source, entity_type, kind):
    assert entity_kind(source, entity_type) == kind


def test_every_wikidata_place_kind_has_a_coarse_kind():
    kinds = {s.kind for s in classes.KIND_SPECS if s.group == classes.PLACE}
    unmapped = {k for k in kinds if entity_kind("wikidata", f"place, {k}") == "other"}
    assert kinds and not unmapped


def test_linked_entities_form_one_place():
    # Q1726 also links to 6559171, which is not in the database
    (place,) = get_lookup_result("de", "Munich").places

    assert place.place_id == "Q1726"
    assert [e.entity_id for e in place.entities] == ["2867714", "Q1726"]
    assert all(("München", "de") in names(e) for e in place.entities)
    assert place.countries == (("DE", "Germany"),)  # both entities give it


def test_geonames_entry_with_two_qids_joins_the_lowest():
    # Both the city (Q406) and the province (Q534799) claim 745042; they stay
    # two places
    places = by_place(get_lookup_result("tr", "Istanbul"))
    assert places == {"Q406": ["745042", "745044", "Q406"], "Q534799": ["Q534799"]}


def test_place_id_does_not_depend_on_the_query():
    # A GeoNames entry is keyed by its linked item however it was found
    for query in ({"name": "Munich"}, {"entity_id": "2867714"}, {"entity_id": "Q1726"}):
        assert list(by_place(get_lookup_result("de", **query))) == ["Q1726"]


def test_unlinked_geonames_entry_is_keyed_by_its_own_id():
    assert by_place(get_lookup_result("en", "Pisa")) == {"3170647": ["3170647"]}


def test_resolves_on_any_wikidata_name_type():
    # A Russian alias of Moscow, on Q649 only; retrieval returns labels only,
    # and the place brings in its GeoNames entry
    result = get_lookup_result("en", "Первопрестольная")

    assert by_place(result) == {"Q649": ["524901", "Q649"]}
    assert names(by_id(result)["wikidata", "Q649"]) == [("Moscow", "en")]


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
    (place,) = result.places
    assert place.outcome is LookupOutcome.NO_TARGET_NAME
    assert len(place.entities) == 2
    assert all(e.outcome is LookupOutcome.NO_TARGET_NAME for e in place.entities)
    assert all(e.names == () for e in place.entities)


def test_mixed_entity_outcomes():
    result = get_lookup_result("sr-Latn", "Belgrade")
    entities = by_id(result)

    assert entities["wikidata", "Q3711"].outcome is LookupOutcome.FOUND
    assert entities["geonames", "792680"].outcome is LookupOutcome.NO_TARGET_NAME
    # One named entity is enough for the place
    assert [p.outcome for p in result.places] == [LookupOutcome.FOUND]


def codes(entity_or_place):
    return [c.code for c in entity_or_place.countries]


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
    result = get_lookup_result("en", "Sevastopol")
    (place,) = result.places

    assert codes(by_id(result)["geonames", "694423"]) == ["UA"]
    assert codes(by_id(result)["wikidata", "Q7525"]) == ["RU", "UA"]
    assert codes(place) == ["RU", "UA"]  # the union, sorted, each once


def test_historical_country_gives_no_country():
    # GeoNames gives the Roman Empire a present-day code (IT)
    (place,) = get_lookup_result("en", "Imperium Romanum").places

    assert [e.entity_id for e in place.entities] == ["8354456", "Q2277"]
    assert [e.countries for e in place.entities] == [(), ()]
    assert place.countries == ()


def test_entity_id_skips_the_resolve_step():
    # Either ID gives the whole place
    for entity_id in ("q649", "524901"):
        result = get_lookup_result("os", entity_id=entity_id)
        (place,) = result.places

        assert by_place(result) == {"Q649": ["524901", "Q649"]}
        assert [names(e) for e in place.entities] == [[("Мæскуы", "os")]] * 2
        assert codes(place) == ["RU"]


def test_entity_id_gives_the_same_place_as_the_name():
    by_name = by_place(get_lookup_result("de", "Munich"))
    for entity_id in ("Q1726", "2867714"):
        assert by_place(get_lookup_result("de", entity_id=entity_id)) == by_name


def test_geonames_entry_claimed_twice_completes_only_its_owner():
    # 745042 belongs to the city (Q406), not the province (Q534799)
    city = {"Q406": ["745042", "745044", "Q406"]}
    for entity_id in ("745042", "745044", "Q406"):
        assert by_place(get_lookup_result("tr", entity_id=entity_id)) == city

    province = get_lookup_result("tr", entity_id="Q534799")
    assert by_place(province) == {"Q534799": ["Q534799"]}


def test_owner_is_the_lowest_qid_as_a_number():
    # 1816670 is claimed by Q956 (Beijing) and Q7334692 (Shuntian Fu), which
    # sorts first as text
    for entity_id in ("1816670", "Q956"):
        result = get_lookup_result("en", entity_id=entity_id)
        assert by_place(result) == {"Q956": ["1816670", "Q956"]}

    result = get_lookup_result("en", entity_id="Q7334692")
    assert by_place(result) == {"Q7334692": ["Q7334692"]}


def test_distant_settlement_link_is_dropped():
    # Wikidata links Cluj-Napoca to Kuan District, Laos, 7,673 km away
    result = get_lookup_result("ro", entity_id="Q100188")
    (place,) = result.places

    assert by_place(result) == {"Q100188": ["681290", "Q100188"]}
    assert codes(place) == ["RO"]

    kuan = get_lookup_result("ro", entity_id="11550487")
    assert by_place(kuan) == {"11550487": ["11550487"]}


def test_name_on_one_entity_finds_the_whole_place():
    # Only the GeoNames entry has this name (Wikidata: 평양시); the place
    # brings in its owner
    result = get_lookup_result("ko", "평양")
    assert by_place(result) == {"Q18808": ["1871856", "Q18808"]}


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
    found = [codes(p) for p in result.places]
    in_us = found.count(["US"])

    assert result.country == "US"
    # Places in the US first, then those whose country is unknown; the
    # Russian Moscows are dropped
    assert in_us >= 2
    assert found[in_us:] == [[]] * (len(found) - in_us)
    assert ("geonames", "524901") not in by_id(result)


def test_two_countries_match_either():
    for code in ("RU", "UA"):
        # GeoNames gives only UA: the filter keeps or drops whole places
        result = get_lookup_result("en", "Sevastopol", country=code)
        assert by_place(result) == {"Q7525": ["694423", "Q7525"]}


def test_country_filter_can_drop_everything():
    result = get_lookup_result("en", "Munich", country="JP")
    assert (result.outcome, result.places) == (LookupOutcome.NO_MATCH, ())


@pytest.mark.parametrize("country", ["XX", "EU", "DEU", ""])
def test_unknown_country_is_invalid(country):
    with pytest.raises(InvalidInput):
        get_lookup_result("en", "Moscow", country=country)


def test_near_filter():
    # Moscow, Idaho; within the default 50 km, nothing else is called Moscow
    result = get_lookup_result("en", "Moscow", near=(46.73, -117.0))
    (place,) = result.places

    assert place.place_id == "Q499927"
    assert place.distance_km < 1
    assert (result.near, result.radius_km) == ((46.73, -117.0), 50.0)


def test_near_filter_keeps_the_ranked_order():
    # Two Moscows in Wisconsin, 6 km apart; the point is on the second, which
    # still comes after the better-known first
    point = (42.8333, -89.855)
    near = get_lookup_result("en", "Moscow", near=point, radius_km=10).places
    assert [p.place_id for p in near] == ["Q1885744", "Q14714552"]
    assert near[0].distance_km > near[1].distance_km

    close = get_lookup_result("en", "Moscow", near=point, radius_km=1).places
    assert [p.place_id for p in close] == ["Q14714552"]


def test_place_is_as_near_as_its_nearest_entity():
    # On Q406's second entity (745044, the city); its first (745042) is 4 km
    # away, and the province item 2 km
    (city,) = get_lookup_result(
        "en", "Istanbul", near=(41.01384, 28.94966), radius_km=1
    ).places

    assert [e.entity_id for e in city.entities] == ["745042", "745044", "Q406"]
    assert city.distance_km < 0.01


def test_near_filter_drops_places_without_coordinates():
    def place(place_id, *coords):
        entities = tuple(
            LookupEntity("wikidata", place_id, None, lat, lon, 0, 0, ())
            for lat, lon in coords
        )
        return LookupPlace(place_id, entities, (), 0, 0, "settlement")

    places = [place("Q1", (None, None)), place("Q2", (None, None), (0.0, 0.1))]
    kept = lookup_engine._filter_near(places, (0.0, 0.0), 50)
    assert [(p.place_id, round(p.distance_km)) for p in kept] == [("Q2", 11)]


def test_kind_filter():
    def ids(*kinds):
        result = get_lookup_result("en", "Istanbul", kinds=kinds)
        return result.kinds, [p.place_id for p in result.places]

    # The city place holds the province's GeoNames entry (ADM1) but is a
    # settlement; the province is its own place
    assert ids("admin") == (("admin",), ["Q534799"])
    assert ids("settlement") == (("settlement",), ["Q406"])
    assert ids(" Admin", "settlement") == (("admin", "settlement"), ["Q406", "Q534799"])
    assert ids("water") == (("water",), [])


def test_filters_combine():
    result = get_lookup_result(
        "en",
        "Moscow",
        country="US",
        kinds=["admin"],
        near=(41.3, -75.5),
        radius_km=20,
    )
    assert [p.place_id for p in result.places] == ["Q1186607"]
    assert (result.country, result.kinds) == ("US", ("admin",))


@pytest.mark.parametrize(
    "options",
    [
        {"radius_km": 10},  # no point
        {"near": (91, 0)},
        {"near": (0, -181)},
        {"near": (float("nan"), 0)},
        {"near": (0, 0, 0)},
        {"near": (0, 0), "radius_km": 0},
        {"near": (0, 0), "radius_km": float("inf")},
        {"kinds": ["town"]},
        {"kinds": []},
    ],
)
def test_invalid_filters(options):
    with pytest.raises(InvalidInput):
        get_lookup_result("en", "Moscow", **options)


def test_preferred_name():
    def preferred(lang, entity_id):
        (place,) = get_lookup_result(lang, entity_id=entity_id).places
        return place.preferred_name

    # Generic term stripped; the entities keep their names
    province = preferred("en", "Q534799")
    assert (province.name, province.language_code) == ("Istanbul", "en")
    (entity,) = get_lookup_result("en", entity_id="Q534799").places[0].entities
    assert names(entity) == [("Istanbul Province", "en")]

    # Disambiguating bracket dropped
    assert preferred("sr", "Q3887555").name == "Москоу"
    # The Wikidata label, kept as written although GeoNames attests 东京
    assert preferred("zh", "Q1490").name == "东京都"
    # Romanized like the other names
    assert preferred("ru", "Q649").romanization.text == "Moskva"


def test_preferred_name_keeps_the_bracket_of_an_official_name():
    # Frankfurt (Oder): the bracket is in its native name; GeoNames' English
    # "Frankfurt" loses to the label
    for lang in ("de", "en"):
        (place,) = get_lookup_result(lang, entity_id="Q4024").places
        assert place.preferred_name.name == "Frankfurt (Oder)"


def test_no_preferred_name_without_names():
    result = get_lookup_result("kk", "Munich")
    assert [p.preferred_name for p in result.places] == [None]


def test_no_match():
    result = get_lookup_result("en", "Atlantis")
    assert result.outcome is LookupOutcome.NO_MATCH
    assert result.places == ()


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
