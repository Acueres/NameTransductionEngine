"""The streaming Wikidata build on a small synthetic dump: bzip2 resume at
every block, extraction, and interrupted builds giving the same result as an
uninterrupted one.

Run: uv run pytest tests/wikidata_build_test.py   (under a minute)
"""

import bz2
import gzip
import json
import random

from pathlib import Path

import pytest

from name_transduction_engine.datasets.wikidata import classes as C
from name_transduction_engine.datasets.wikidata.build import (
    BuildOptions,
    build_wikidata_compact,
)
from name_transduction_engine.datasets.wikidata.bz2_resume import (
    decode,
    find_block_starts,
)

rng = random.Random(1)
SYLLABLES = ["ka", "lo", "mi", "ra", "ta", "ne", "so", "vi", "ber", "gal", "dun"]
CYRILLIC = "абвгдежзиклмнопрстуфхцчш"


def word(n: int = 3) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(n)).capitalize()


def snak(prop, datavalue, datatype):
    return {
        "snaktype": "value",
        "property": prop,
        "hash": "%040x" % rng.getrandbits(160),
        "datavalue": datavalue,
        "datatype": datatype,
    }


def item(qid):
    n = int(qid[1:])
    return {
        "value": {"entity-type": "item", "numeric-id": n, "id": qid},
        "type": "wikibase-entityid",
    }


def year(y):
    return {
        "value": {
            "time": f"{'-' if y < 0 else '+'}{abs(y):04d}-00-00T00:00:00Z",
            "precision": 9,
            "timezone": 0,
            "before": 0,
            "after": 0,
            "calendarmodel": "http://www.wikidata.org/entity/Q1985727",
        },
        "type": "time",
    }


def entity(qid, p31, labels, *, coord=None, extra=None, sitelinks=0, rank="normal"):
    claims = {
        "P31": [
            {
                "mainsnak": snak("P31", item(p31), "wikibase-item"),
                "type": "statement",
                "id": f"{qid}$1",
                "rank": rank,
            }
        ]
    }
    if coord:
        claims["P625"] = [
            {
                "mainsnak": snak(
                    "P625",
                    {
                        "value": {
                            "latitude": coord[0],
                            "longitude": coord[1],
                            "globe": f"http://www.wikidata.org/entity/{coord[2] if len(coord) > 2 else 'Q2'}",
                        },
                        "type": "globecoordinate",
                    },
                    "globe-coordinate",
                ),
                "type": "statement",
                "id": f"{qid}$2",
                "rank": "normal",
            }
        ]
    for prop, value, dtype, qualifiers in extra or ():
        stmt = {
            "mainsnak": snak(prop, value, dtype),
            "type": "statement",
            "id": f"{qid}${prop}",
            "rank": "normal",
        }
        if qualifiers:
            stmt["qualifiers"] = qualifiers
        claims.setdefault(prop, []).append(stmt)
    sites = ["enwiki", "dewiki", "frwiki", "ruwiki", "commonswiki", "plwiki", "lawiki"]
    return {
        "type": "item",
        "id": qid,
        "labels": {lang: {"language": lang, "value": v} for lang, v in labels.items()},
        "aliases": {
            "en": [
                {"language": "en", "value": "FR-75"},
                {"language": "en", "value": "Old " + word(2)},
            ]
        },
        "claims": claims,
        "sitelinks": {
            s: {"site": s, "title": "t", "badges": []} for s in sites[:sitelinks]
        },
    }


def make_dump(path: Path) -> None:
    entities = []
    qid = 100
    for i in range(6000):
        qid += 1
        kind = rng.random()
        base = word()
        if kind < 0.3:
            labels = {
                "en": base,
                "de": base,
                "ru": "".join(rng.choice(CYRILLIC) for _ in range(6)),
            }
            official = (
                "P1448",
                {
                    "value": {"text": word(), "language": "ru"},
                    "type": "monolingualtext",
                },
                "monolingualtext",
                {"P580": [snak("P580", year(1914), "time")]},
            )
            entities.append(
                entity(
                    f"Q{qid}",
                    "Q515",
                    labels,
                    coord=(50.0, 10.0),
                    extra=[official],
                    sitelinks=rng.randint(0, 5),
                )
            )
        elif kind < 0.5:
            entities.append(
                entity(
                    f"Q{qid}",
                    "Q532",
                    {"en": base, "nl": base},
                    coord=(51.0, 11.0),
                    sitelinks=rng.randint(0, 3),
                )
            )
        elif kind < 0.55:
            dissolved = ("P576", year(rng.randint(-300, 1800)), "time", None)
            entities.append(
                entity(
                    f"Q{qid}",
                    "Q3024240",
                    {"en": base, "la": base + "ia"},
                    coord=(40.0, 20.0),
                    extra=[dissolved],
                )
            )
        elif kind < 0.57:
            entities.append(
                entity(
                    f"Q{qid}",
                    "Q8502",
                    {"en": base, "ru": base + "а"},
                    coord=(1.0, 1.0, "Q111"),
                    sitelinks=5,
                )
            )
        elif kind < 0.6:
            pleiades = (
                "P1584",
                {"value": str(qid), "type": "string"},
                "external-id",
                None,
            )
            entities.append(
                entity(
                    f"Q{qid}",
                    "Q109607",
                    {"en": base, "grc": base},
                    coord=(37.0, 23.0),
                    extra=[pleiades],
                )
            )
        else:
            cites = [
                ("P2860", item(f"Q{rng.randint(1, 10**7)}"), "wikibase-item", None)
                for _ in range(rng.randint(5, 60))
            ]
            entities.append(
                entity(f"Q{qid}", "Q13442814", {"en": "On " + word(5)}, extra=cites)
            )
    raw = (
        "[\n"
        + ",\n".join(json.dumps(e, ensure_ascii=False) for e in entities)
        + "\n]\n"
    )
    path.write_bytes(bz2.compress(raw.encode("utf-8"), compresslevel=1))


@pytest.fixture(scope="module")
def dump(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("dump") / "wikidata-20990101-all.json.bz2"
    make_dump(path)
    return path


def test_bz2_resume_at_any_block(dump):
    data = dump.read_bytes()
    original = bz2.decompress(data)

    def chunks(start, size=50_000):
        for i in range(start, len(data), size):
            yield i, data[i : i + size]

    whole = b"".join(out for out, _ in decode(chunks(0)))
    assert whole == original, "plain decode differs"
    blocks = find_block_starts(data)
    assert len(blocks) > 3, "test dump too small"
    sample = sorted(set(blocks[::20] + blocks[-3:]))
    for bit in sample:
        out = b"".join(o for o, _ in decode(chunks(bit // 8), bit, spliced=True))
        assert out and original.endswith(out), f"resume at bit {bit} failed"


def compact_lines(directory: Path) -> list[bytes]:
    lines = []
    for part in sorted(directory.glob("*.jsonl.gz")):
        lines += gzip.open(part, "rb").read().splitlines()
    return sorted(lines)


CLASSES = {
    "Q515": "city",
    "Q532": "village",
    "Q3024240": "historical_country",
    "Q8502": "mountain",
}


@pytest.fixture
def classes(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "classes.tsv"
    C.write_class_map(CLASSES, "test", path)
    monkeypatch.setattr(C, "CLASSES_PATH", path)
    return path


def test_interrupted_build_gives_the_same_dataset(dump, tmp_path, classes):

    def run(name, **kw):
        options = BuildOptions(
            source=str(dump),
            work_dir=tmp_path / name / "work",
            compact_dir=tmp_path / name / "compact",
            **kw,
        )
        return build_wikidata_compact(options)

    assert run("clean") == 0
    expected = compact_lines(tmp_path / "clean" / "compact")
    manifest = json.loads((tmp_path / "clean" / "compact" / "manifest.json").read_text())
    stats = manifest["extraction"]
    assert stats.get("skip:offworld", 0) > 0, stats
    kinds = manifest["groups"]["historical_place"]["kinds"]
    assert kinds.get("ancient_place", 0) > 0 and kinds.get("historical_country", 0) > 0
    record = json.loads(expected[0])
    assert all(n["text"] != "FR-75" for n in record["names"]), "junk alias kept"

    steps = 0
    while True:
        steps += 1
        assert run("resumed", stop_after_gb=0.0002) == 0
        state = json.loads((tmp_path / "resumed" / "work" / "state.json").read_text())
        if state["status"] == "finished":
            break
        assert steps < 200
    assert compact_lines(tmp_path / "resumed" / "compact") == expected


def test_class_file_is_refreshed_once_per_run(dump, tmp_path, classes, monkeypatch):
    """A resumed run must keep the class file it started with, or it would
    start over every time"""
    refreshes = []

    def refresh():
        # A different file each time, as if Wikidata kept changing
        refreshes.append(1)
        extra = {f"Q{900_000 + len(refreshes)}": "city"}
        C.write_class_map({**CLASSES, **extra}, "test", classes)

    monkeypatch.setattr(C, "refresh_class_map", refresh)
    classes.unlink()  # unusable to begin with, as after a change of the rules

    def run(**kw):
        options = BuildOptions(
            source=str(dump),
            work_dir=tmp_path / "work",
            compact_dir=tmp_path / "compact",
            refresh_classes=True,
            **kw,
        )
        assert build_wikidata_compact(options) == 0
        return json.loads((tmp_path / "work" / "state.json").read_text())

    assert run(stop_after_gb=0.0002)["status"] == "running"
    assert run(stop_after_gb=0.0002)["status"] == "running"
    assert run()["status"] == "finished"
    run()  # nothing left to do
    assert len(refreshes) == 1


def test_refinalize_keeps_the_provenance_of_the_shards(dump, tmp_path, classes):
    options = dict(
        source=str(dump),
        work_dir=tmp_path / "work",
        compact_dir=tmp_path / "compact",
    )

    def manifest():
        return json.loads((tmp_path / "compact" / "manifest.json").read_text())

    assert build_wikidata_compact(BuildOptions(**options)) == 0
    built = manifest()
    # The class file changes, but the shards were classified with the old one
    C.write_class_map({**CLASSES, "Q1": "city"}, "test", classes)
    assert build_wikidata_compact(BuildOptions(**options, refinalize=True)) == 0
    assert manifest()["dataset_id"] == built["dataset_id"]
    assert manifest()["classes"] == built["classes"]
    # It does not need the class file at all
    classes.unlink()
    assert build_wikidata_compact(BuildOptions(**options, refinalize=True)) == 0
    assert manifest()["dataset_id"] == built["dataset_id"]
