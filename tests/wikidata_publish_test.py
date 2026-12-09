"""The release notes of a published Wikidata dataset.

Run: uv run pytest tests/wikidata_publish_test.py
"""

from pathlib import Path

from name_transduction_engine.datasets.wikidata.publish import _File, _release_body

MANIFEST = {
    "dataset_id": "20261026-x3-c3de1986-g0ea89a0",
    "snapshot": "20261026",
    "built_at": "2026-11-02T12:22:28Z",
    "extractor_version": 3,
    "dump": {
        "url": "https://dumps.wikimedia.org/wikidatawiki/entities/20261026/"
        "wikidata-20261026-all.json.bz2"
    },
    "groups": {
        "place": {"records": 1_230_745, "files": [{"name": "place-1.jsonl.gz"}]},
        "dynasty": {"records": 22_533, "files": [{"name": "dynasty-1.jsonl.gz"}]},
    },
}


def file(name: str, size: int) -> _File:
    return _File(name, Path(name), size, "0" * 64, "application/gzip")


def test_release_body():
    files = [file("place-1.jsonl.gz", 165_022_104), file("dynasty-1.jsonl.gz", 1_410_958)]
    assert _release_body(MANIFEST, files) == "\n".join(
        [
            "Compact Wikidata dataset built from the dump of 2026-10-26.",
            "",
            "| Group | Records | Size |",
            "|---|---:|---:|",
            "| place | 1,230,745 | 157.4 MiB |",
            "| dynasty | 22,533 | 1.3 MiB |",
            "",
            "Dataset `20261026-x3-c3de1986-g0ea89a0`, extractor version 3, built "
            "2026-11-02 from [wikidata-20261026-all.json.bz2]"
            "(https://dumps.wikimedia.org/wikidatawiki/entities/20261026/"
            "wikidata-20261026-all.json.bz2). manifest.json lists every file "
            "with its SHA-256.",
            "",
            "Wikidata content is [CC0](https://www.wikidata.org/wiki/Wikidata:Licensing); "
            "this dataset is released under "
            "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) too.",
        ]
    )


def test_release_body_without_dump_url():
    """The dataset ID must be there: an unfinished draft is recognized by it"""
    manifest = {**MANIFEST, "dump": {}}
    body = _release_body(manifest, [])
    assert MANIFEST["dataset_id"] in body
    assert "built 2026-11-02. manifest.json" in body
