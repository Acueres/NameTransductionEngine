import math
import sqlite3

from pathlib import Path
from name_transduction_engine.normalization.name_normalization import normalize_name
from name_transduction_engine.normalization.language_code_normalization import (
    LanguageRegistry,
    SourceTagCanonicalizer,
)
from name_transduction_engine.datasets.language_codes.data_provision import (
    print_language_tag_summary,
    stored_registry_fingerprint,
    write_language_tag_report,
)
from . import classes as C
from .compact import CompactDataset
from .schema import LANGUAGE_TAG_TABLE, TABLES

# build_metadata keys: the registry fingerprint the `lang` columns were built
# with, and the compact dataset that was loaded
REGISTRY_FINGERPRINT_KEY = "wikidata_language_registry_fingerprint"
DATASET_ID_KEY = "wikidata_dataset_id"

# The rules that drop wrong GeoNames links after loading (see
# drop_distant_geonames_links). Raise the version when they change: a database
# loaded with other rules is then reloaded
LINK_RULES_VERSION = "1"
LINK_RULES_KEY = "wikidata_link_rules_version"

# A settlement linked to a GeoNames entry farther than this is a wrong link
# (Cluj-Napoca to Kuan District, Laos). Other kinds keep their links: a river
# or a region is large, and its two points can lie far apart
SETTLEMENT_KINDS = ("city", "town", "village", "hamlet", "settlement")
MAX_SETTLEMENT_LINK_KM = 100

REQUIRED_TABLES = {*TABLES, LANGUAGE_TAG_TABLE, "build_metadata"}

# Link relations stored in wikidata_link (the people/name relations stay in
# the compact dataset until those groups are loaded)
LOADED_RELATIONS = frozenset(
    {
        "replaces",
        "replaced_by",
        "follows",
        "followed_by",
        "country",
        "located_in",
        "located_on",
        "part_of",
        "capital",
        "capital_of",
        "same_as",
    }
)

_INSERT_ENTITY = """
    INSERT OR IGNORE INTO wikidata_entity (
        qid, entity_group, kind, lat, lon, start_year, end_year, sitelinks, population
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_INSERT_CLASS = (
    "INSERT OR IGNORE INTO wikidata_entity_class (qid, class_qid) VALUES (?, ?)"
)
_INSERT_NAME = """
    INSERT INTO wikidata_name (
        qid, wd_lang, lang, lang_script, lang_region, lang_variant, tag_status,
        name, normalized_name, name_type, start_year, end_year
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_INSERT_LINK = """
    INSERT INTO wikidata_link (qid, rel, target_qid, start_year, end_year)
    VALUES (?, ?, ?, ?, ?)
"""
_INSERT_GEONAMES = (
    "INSERT OR IGNORE INTO wikidata_geonames (qid, geonames_id) VALUES (?, ?)"
)
_INSERT_EXTERNAL = (
    "INSERT OR IGNORE INTO wikidata_external_id (qid, source, ext_id) VALUES (?, ?, ?)"
)


def load_compact_dataset(
    conn: sqlite3.Connection,
    dataset: CompactDataset,
    registry: LanguageRegistry,
    batch_size: int = 50_000,
) -> None:
    rows: dict[str, list[tuple]] = {
        "entity": [],
        "class": [],
        "name": [],
        "link": [],
        "geonames": [],
        "external": [],
    }
    canon = SourceTagCanonicalizer(registry, "wikidata")
    invalid_geonames_ids: list[tuple[str, str]] = []
    seen: set[str] = set()
    entities = 0

    print(f"Loading Wikidata ({dataset.dataset_id})...")
    if dataset.partial:
        print(
            "  note: this compact dataset is partial "
            f"({dataset.manifest.get('progress', 0):.1%} of the dump)"
        )

    for record in dataset.iter_records(C.LOADED_GROUPS):
        qid = record["qid"]
        if qid in seen:
            continue
        seen.add(qid)
        entities += 1

        coord = record.get("coord") or (None, None)
        rows["entity"].append(
            (
                qid,
                record["group"],
                record["kind"],
                coord[0],
                coord[1],
                record.get("start"),
                record.get("end"),
                record.get("sitelinks", 0),
                record.get("population"),
            )
        )
        rows["class"].extend((qid, c) for c in record.get("classes", ()))

        for name in record.get("names", ()):
            text = name["text"]
            normalized = normalize_name(text)
            if normalized is None:
                continue
            for wd_lang in name["langs"]:
                source_tag = canon(wd_lang)
                if source_tag.status == "non_name":
                    continue
                tag = source_tag.tag
                rows["name"].append(
                    (
                        qid,
                        wd_lang,
                        tag.lang if tag else None,
                        tag.script if tag else None,
                        tag.region if tag else None,
                        tag.variant if tag else None,
                        source_tag.status,
                        text,
                        normalized,
                        name["type"],
                        name.get("start"),
                        name.get("end"),
                    )
                )

        for link in record.get("links", ()):
            if link["rel"] in LOADED_RELATIONS:
                rows["link"].append(
                    (qid, link["rel"], link["qid"], link.get("start"), link.get("end"))
                )

        for source_name, values in (record.get("ids") or {}).items():
            for value in values:
                if source_name == "geonames":
                    geonames_id = _to_geonames_id(value)
                    if geonames_id is None:
                        invalid_geonames_ids.append((qid, str(value)))
                    else:
                        rows["geonames"].append((qid, geonames_id))
                else:
                    rows["external"].append((qid, source_name, str(value)))

        if len(rows["entity"]) >= batch_size or len(rows["name"]) >= batch_size:
            _flush(conn, rows)

    _flush(conn, rows)
    drop_distant_geonames_links(conn)

    report = canon.report()
    write_language_tag_report(conn, LANGUAGE_TAG_TABLE, report)
    conn.commit()
    print(f"Loaded {entities:,} Wikidata entities.")
    print_language_tag_summary(report)

    if invalid_geonames_ids:
        examples = ", ".join(f"{q}={v!r}" for q, v in invalid_geonames_ids[:5])
        print(
            f"Skipped {len(invalid_geonames_ids):,} non-numeric GeoNames IDs "
            f"(P1566), e.g. {examples}"
        )


def drop_distant_geonames_links(conn: sqlite3.Connection) -> None:
    """Drop the GeoNames links of settlements whose GeoNames entry lies over
    MAX_SETTLEMENT_LINK_KM away."""
    has_geonames = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'geoname'"
    ).fetchone()
    if has_geonames is None:
        print("GeoNames is not loaded: GeoNames links not checked for distance.")
        return

    conn.create_function("distance_km", 4, _distance_km, deterministic=True)
    kinds = ", ".join("?" * len(SETTLEMENT_KINDS))
    distant = conn.execute(
        f"""
        SELECT qid, geonames_id, km
        FROM (
            SELECT link.qid, link.geonames_id,
                   distance_km(e.lat, e.lon, g.latitude, g.longitude) AS km
            FROM wikidata_geonames link
            JOIN wikidata_entity e ON e.qid = link.qid
            JOIN geoname g ON g.geonameid = link.geonames_id
            WHERE e.kind IN ({kinds})
              AND e.lat IS NOT NULL AND e.lon IS NOT NULL
              AND g.latitude IS NOT NULL AND g.longitude IS NOT NULL
        )
        WHERE km > ?
        ORDER BY km DESC
        """,
        (*SETTLEMENT_KINDS, MAX_SETTLEMENT_LINK_KM),
    ).fetchall()
    conn.executemany(
        "DELETE FROM wikidata_geonames WHERE qid = ? AND geonames_id = ?",
        [(qid, geonames_id) for qid, geonames_id, _ in distant],
    )
    conn.commit()

    if distant:
        examples = ", ".join(
            f"{qid}-{geonames_id} ({km:,.0f} km)"
            for qid, geonames_id, km in distant[:5]
        )
        print(
            f"Dropped {len(distant):,} GeoNames links of settlements over "
            f"{MAX_SETTLEMENT_LINK_KM} km away, e.g. {examples}"
        )


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (haversine, mean Earth radius)"""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    h = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(h)))


def _to_geonames_id(value) -> int | None:
    text = str(value).strip()
    return int(text) if text.isascii() and text.isdigit() else None


def _flush(conn: sqlite3.Connection, rows: dict[str, list[tuple]]) -> None:
    for key, sql in (
        ("entity", _INSERT_ENTITY),
        ("class", _INSERT_CLASS),
        ("name", _INSERT_NAME),
        ("link", _INSERT_LINK),
        ("geonames", _INSERT_GEONAMES),
        ("external", _INSERT_EXTERNAL),
    ):
        if rows[key]:
            conn.executemany(sql, rows[key])
            rows[key].clear()
    conn.commit()


def write_build_metadata(
    conn: sqlite3.Connection, registry: LanguageRegistry, dataset: CompactDataset
) -> None:
    def count(table: str) -> str:
        return str(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    metadata = {
        REGISTRY_FINGERPRINT_KEY: registry.fingerprint,
        DATASET_ID_KEY: dataset.dataset_id,
        LINK_RULES_KEY: LINK_RULES_VERSION,
        "wikidata_entity_count": count("wikidata_entity"),
        "wikidata_name_count": count("wikidata_name"),
    }
    if dataset.manifest is not None:
        metadata["wikidata_snapshot"] = dataset.manifest["snapshot"]

    # Keys of the replaced schema
    conn.execute(
        "DELETE FROM build_metadata WHERE key IN "
        "('wikidata_location_count', 'wikidata_location_name_count')"
    )
    conn.executemany(
        "INSERT OR REPLACE INTO build_metadata (key, value) VALUES (?, ?)",
        metadata.items(),
    )
    conn.commit()


def loaded_dataset_id(db_path: Path) -> str | None:
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.DatabaseError:
        return None
    try:
        row = conn.execute(
            "SELECT value FROM build_metadata WHERE key = ?", (DATASET_ID_KEY,)
        ).fetchone()
        return row[0] if row else None
    except sqlite3.DatabaseError:
        return None
    finally:
        conn.close()


def is_wikidata_ready(db_path: Path, expected_dataset_id: str | None = None) -> bool:
    """The tables exist, are filled, match the current language registry and
    link rules and, when `expected_dataset_id` is given, were loaded from that
    dataset"""
    if not db_path.exists():
        return False

    try:
        conn = sqlite3.connect(db_path)
        try:
            existing_tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table';"
                )
            }
            if not REQUIRED_TABLES <= existing_tables:
                return False

            for table in ("wikidata_entity", "wikidata_name", LANGUAGE_TAG_TABLE):
                if conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0] == 0:
                    return False

            metadata = dict(
                conn.execute(
                    "SELECT key, value FROM build_metadata WHERE key IN (?, ?, ?)",
                    (REGISTRY_FINGERPRINT_KEY, DATASET_ID_KEY, LINK_RULES_KEY),
                )
            )
            # The `lang` columns were built with the current language registry
            current = stored_registry_fingerprint(conn)
            built_with = metadata.get(REGISTRY_FINGERPRINT_KEY)
            if built_with is None or current is None or built_with != current:
                return False

            # The GeoNames links were checked with the current rules
            if metadata.get(LINK_RULES_KEY) != LINK_RULES_VERSION:
                return False

            if (
                expected_dataset_id is not None
                and metadata.get(DATASET_ID_KEY) != expected_dataset_id
            ):
                return False

            return True
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return False
