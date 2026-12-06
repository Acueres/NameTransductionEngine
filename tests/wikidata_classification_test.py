"""How the Wikidata build classifies entities and makes its class file.

Run: uv run pytest tests/wikidata_classification_test.py
"""

import json

import pytest

from name_transduction_engine.datasets.wikidata import build as B
from name_transduction_engine.datasets.wikidata import classes as C
from name_transduction_engine.datasets.wikidata.extract import Extractor

KINDS = {
    "Q515": "city",
    "Q6256": "country",
    "Q27554677": "settlement",  # former capital
    "Q19953632": "historical_admin",
    "Q3024240": "historical_country",
    "Q57318": "historical_country",  # free imperial city
    "Q15661340": "ancient_city",
}


@pytest.fixture
def extractor() -> Extractor:
    return Extractor(C.ClassMap(kinds=KINDS, rules=""))


def statement(prop, value, vtype, qualifiers=None):
    snak = {"snaktype": "value", "property": prop}
    snak["datavalue"] = {"value": value, "type": vtype}
    out = {"mainsnak": snak, "rank": "normal"}
    if qualifiers:
        out["qualifiers"] = qualifiers
    return out


def item(prop, qid, qualifiers=None):
    value = {"entity-type": "item", "numeric-id": int(qid[1:]), "id": qid}
    return statement(prop, value, "wikibase-entityid", qualifiers)


def time_value(year):
    return {"time": f"+{year:04d}-00-00T00:00:00Z", "precision": 9}


def ended(snaktype="value"):
    snak = {"snaktype": snaktype, "property": "P582"}
    if snaktype == "value":
        snak["datavalue"] = {"value": time_value(1991), "type": "time"}
    return {"P582": [snak]}


def place(*p31, population=None, dissolved=None, coord=True, extra=None):
    claims = {"P31": list(p31)}
    if coord:
        claims["P625"] = [
            statement("P625", {"latitude": 1.0, "longitude": 2.0}, "globecoordinate")
        ]
    if population is not None:
        claims["P1082"] = [statement("P1082", {"amount": f"+{population}"}, "quantity")]
    if dissolved is not None:
        claims["P576"] = [statement("P576", time_value(dissolved), "time")]
    claims.update(extra or {})
    labels = {"en": "Name", "ru": "Имя"}
    return {
        "id": "Q1",
        "type": "item",
        "labels": {k: {"language": k, "value": v} for k, v in labels.items()},
        "claims": claims,
    }


def classify(extractor, entity):
    record = extractor.extract(entity)
    return record and (record["group"], record["kind"])


# Classification


def test_former_class_of_a_living_city_does_not_make_it_historical(extractor):
    hamburg = place(item("P31", "Q515"), item("P31", "Q57318"), population=1_869_473)
    assert classify(extractor, hamburg) == ("place", "city")


@pytest.mark.parametrize("population", [None, 0])
def test_uninhabited_ruin_stays_historical(extractor, population):
    petra = place(item("P31", "Q515"), item("P31", "Q15661340"), population=population)
    assert classify(extractor, petra) == ("historical_place", "ancient_city")


def test_dissolved_place_stays_historical_despite_its_population(extractor):
    empire = place(
        item("P31", "Q6256"),
        item("P31", "Q3024240"),
        population=24_000_000,
        dissolved=1922,
    )
    assert classify(extractor, empire) == ("historical_place", "historical_country")


@pytest.mark.parametrize("snaktype", ["value", "somevalue"])
def test_ended_class_is_ignored(extractor, snaktype):
    # No population: only the end date tells the historical class is over
    georgia = place(item("P31", "Q6256"), item("P31", "Q19953632", ended(snaktype)))
    assert classify(extractor, georgia) == ("place", "country")


def test_class_with_no_end_is_current(extractor):
    entity = place(item("P31", "Q6256"), item("P31", "Q19953632", ended("novalue")))
    assert classify(extractor, entity) == ("historical_place", "historical_admin")


def test_ended_class_counts_when_there_is_no_other(extractor):
    entity = place(item("P31", "Q515", ended()))
    assert classify(extractor, entity) == ("place", "city")


def test_records_keep_every_class(extractor):
    record = extractor.extract(
        place(item("P31", "Q6256"), item("P31", "Q19953632", ended()))
    )
    assert record["classes"] == ["Q6256", "Q19953632"]


def test_capital_locates_a_historical_state(extractor):
    state = place(item("P31", "Q3024240"), coord=False)
    assert classify(extractor, state) is None
    state["claims"]["P36"] = [item("P36", "Q203038")]
    assert classify(extractor, state) == ("historical_place", "historical_country")


# Prefilter


def test_prefilter_finds_a_class_far_into_the_line(extractor):
    """As in Canada's item: P31 as a qualifier long before the real claim"""
    qualifier = {"P31": [item("P31", "Q27145860")["mainsnak"]]}
    far = {"P2924": [item("P2924", "Q16", qualifier)], "P1": [{"x": "x" * 100_000}]}
    entity = place(item("P31", "Q6256"))
    entity["claims"] = {**far, **entity["claims"]}
    assert extractor.prefilter(json.dumps(entity).encode())


# Class file


@pytest.fixture
def class_file(tmp_path, monkeypatch):
    path = tmp_path / "classes.tsv"
    monkeypatch.setattr(C, "CLASSES_PATH", path)
    return path


def good_kinds() -> dict[str, str]:
    kind = {C.PLACE: "city", C.HISTORICAL_PLACE: "historical_country"}
    return {qid: kind[group] for qid, _, group in C.CHECKED_CLASSES}


@pytest.fixture
def wikidata(monkeypatch):
    """Subtrees the fake endpoint returns, by root"""
    trees: dict[str, set[str]] = {}
    monkeypatch.setattr(C, "_check_labels", lambda session, endpoint: set())
    monkeypatch.setattr(
        C, "_closure", lambda session, endpoint, root, sub: {root} | trees.get(root, set())
    )
    return trees


@pytest.fixture
def unchecked(monkeypatch):
    """Accept the small trees of these tests"""
    monkeypatch.setattr(C, "_check_classes", lambda kinds: None)


def test_electoral_exclusion_spares_real_divisions(wikidata, unchecked, class_file):
    constituency, state = "Q27971968", "Q35657"
    wikidata["Q192611"] = {constituency, state}
    wikidata["Q10864048"] = {state}
    wikidata["Q56061"] = {constituency, state}
    C.refresh_class_map()
    kinds = C.load_class_map().kinds
    assert kinds[state] == "admin1"
    assert constituency not in kinds


def test_former_capitals_are_not_historical(wikidata, unchecked, class_file):
    former, russia = "Q27554677", "Q4442912"
    wikidata["Q27554677"] = {former, russia}
    wikidata["Q19953632"] = {former, russia}
    wikidata["Q486972"] = {former, russia}
    wikidata["Q515"] = {russia}
    C.refresh_class_map()
    kinds = C.load_class_map().kinds
    assert (kinds[former], kinds[russia]) == ("settlement", "city")


def test_bad_class_tree_does_not_replace_the_file(wikidata, class_file):
    C.write_class_map(good_kinds(), "test", class_file)
    before = class_file.read_bytes()
    # As in October 2026: provinces of China under a historical root
    wikidata["Q19953632"] = {"Q1615742"}
    with pytest.raises(C.ClassFileError, match="province of China"):
        C.refresh_class_map()
    assert class_file.read_bytes() == before


def test_class_hash_depends_on_the_classes_only(class_file):
    C.write_class_map(good_kinds(), "one endpoint", class_file)
    first = C.load_class_map()
    class_file.write_text(
        class_file.read_text().replace(first.generated_at, "2000-01-01T00:00:00Z")
    )
    assert C.load_class_map().sha256 == first.sha256
    C.write_class_map({**good_kinds(), "Q1": "city"}, "one endpoint", class_file)
    assert C.load_class_map().sha256 != first.sha256


# Refreshing the class file for a build


def test_refresh_failure_keeps_a_usable_file(class_file, monkeypatch, capsys):
    def fail():
        raise RuntimeError("endpoint down")

    monkeypatch.setattr(C, "refresh_class_map", fail)
    C.write_class_map(good_kinds(), "test", class_file)
    current = C.load_class_map()
    assert B._refresh_classes(current) is current
    assert "could not refresh" in capsys.readouterr().out
    with pytest.raises(B.BuildError, match="endpoint down"):
        B._refresh_classes(None)
