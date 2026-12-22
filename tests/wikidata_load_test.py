import sqlite3

from name_transduction_engine import paths
from name_transduction_engine.datasets.geonames import schema as geonames_schema
from name_transduction_engine.datasets.wikidata import schema as wikidata_schema
from name_transduction_engine.datasets.wikidata.load import (
    LINK_RULES_KEY,
    drop_distant_geonames_links,
    is_wikidata_ready,
)


def test_only_distant_settlement_links_are_dropped():
    conn = sqlite3.connect(":memory:")
    geonames_schema.create_schema(conn)
    wikidata_schema.create_schema(conn)
    # Along the equator, 0.5 degrees is 56 km and 2 degrees 222 km
    conn.executemany(
        "INSERT INTO geoname (geonameid, name, latitude, longitude, normalized_name)"
        " VALUES (?, '', ?, ?, '')",
        [(1, 0, 0), (2, 0, 2), (3, 0, 0.5), (4, None, None)],
    )
    conn.executemany(
        "INSERT INTO wikidata_entity (qid, entity_group, kind, lat, lon)"
        " VALUES (?, 'place', ?, ?, ?)",
        [("Q1", "city", 0, 0), ("Q2", "river", 0, 0), ("Q3", "village", None, None)],
    )
    conn.executemany(
        "INSERT INTO wikidata_geonames VALUES (?, ?)",
        [("Q1", 1), ("Q1", 2), ("Q1", 3), ("Q1", 4), ("Q2", 2), ("Q3", 2)],
    )

    drop_distant_geonames_links(conn)

    # Only the city's link 222 km away goes; the river is large, and links
    # with no coordinates on one side are kept
    kept = conn.execute("SELECT * FROM wikidata_geonames ORDER BY 1, 2").fetchall()
    assert kept == [("Q1", 1), ("Q1", 3), ("Q1", 4), ("Q2", 2), ("Q3", 2)]


def test_other_link_rules_need_a_reload(tmp_path):
    assert is_wikidata_ready(paths.DB_PATH, "fixture")

    db = tmp_path / "names.sqlite"
    source, copy = sqlite3.connect(paths.DB_PATH), sqlite3.connect(db)
    try:
        source.backup(copy)
        copy.execute(
            "UPDATE build_metadata SET value = '0' WHERE key = ?", (LINK_RULES_KEY,)
        )
        copy.commit()
    finally:
        source.close()
        copy.close()

    assert not is_wikidata_ready(db, "fixture")
