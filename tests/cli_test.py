"""The CLI on top of the service: output lines and exit codes"""

import pytest

from name_transduction_engine.datasets.availability import maintenance
from name_transduction_engine.main import main


def run(capsys, *argv):
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_lookup(capsys):
    code, out, _ = run(capsys, "lookup", "Москва", "--to", "os")
    assert code == 0
    assert (
        "[place] id=Q649 countries=Russia (RU) kind=settlement sitelinks=278 "
        "population=13274285 preferred=Мæскуы (Mæskuy)\n"
    ) in out
    assert "\t[entity] source=geonames id=524901 type=P, PPLC coords=(" in out
    assert "\t\t[name] Мæскуы (Mæskuy) lang=os\n" in out


def test_lookup_no_match(capsys):
    code, out, _ = run(capsys, "lookup", "Atlantis", "--to", "en")
    assert code == 0
    assert out.endswith("[result] no match\n")


def test_lookup_all_shows_entities_without_names(capsys):
    _, out, _ = run(capsys, "lookup", "Munich", "--to", "kk")
    assert "[place]" not in out

    _, out, _ = run(capsys, "lookup", "Munich", "--to", "kk", "--all")
    assert out.count("[place]") == 1
    assert out.count("\t[entity]") == 2
    assert out.count("\t\t[name] no name for language=kk\n") == 2


def test_lookup_hides_nameless_entities_of_a_found_place(capsys):
    # Only Wikidata has Belgrade in sr-Latn
    _, out, _ = run(capsys, "lookup", "Belgrade", "--to", "sr-Latn")
    assert "source=wikidata id=Q3711" in out
    assert "source=geonames" not in out

    _, out, _ = run(capsys, "lookup", "Belgrade", "--to", "sr-Latn", "--all")
    assert "source=geonames id=792680" in out


def test_lookup_by_entity_id(capsys):
    code, out, _ = run(capsys, "lookup", "--entity-id", "Q649", "--to", "os")
    assert code == 0
    assert out.startswith("[lookup] id=Q649 to=os places=1\n")


def test_lookup_country_marks_unverified(capsys):
    _, out, _ = run(capsys, "lookup", "Moscow", "--to", "en", "--country", "us")
    assert out.startswith("[lookup] name='Moscow' to=en country=US places=")
    assert "countries=United States (US)" in out
    assert "countries=unknown, unverified" in out
    assert "Russia" not in out


def test_lookup_near_and_kind(capsys):
    _, out, _ = run(capsys, "lookup", "Moscow", "--to", "en", "--near", "46.73,-117")
    assert out.startswith(
        "[lookup] name='Moscow' to=en near=(46.73000, -117.00000) radius=50km "
        "places=1\n"
    )
    assert " distance=0.3km preferred=Moscow\n" in out

    _, out, _ = run(capsys, "lookup", "Istanbul", "--to", "en", "--kind", "admin,water")
    assert out.startswith("[lookup] name='Istanbul' to=en kind=admin,water places=1\n")

    # Repeated, and a negative latitude written with "="
    _, out, _ = run(
        capsys,
        *("lookup", "Istanbul", "--to", "en"),
        *("--kind", "admin", "--kind", "settlement"),
        *("--near=-41,29", "--radius", "100"),
    )
    assert out.startswith(
        "[lookup] name='Istanbul' to=en near=(-41.00000, 29.00000) radius=100km "
        "kind=admin,settlement places=0\n"
    )


def test_lookup_filter_errors(capsys):
    code, _, err = run(capsys, "lookup", "Moscow", "--to", "en", "--radius", "5")
    assert (code, err) == (1, "error: a radius needs a point to measure from (near)\n")

    code, _, err = run(capsys, "lookup", "Moscow", "--to", "en", "--kind", "town")
    assert code == 1
    assert err.startswith("error: kind 'town': expected one of admin, historical")

    with pytest.raises(SystemExit):  # argparse: not LAT,LON
        run(capsys, "lookup", "Moscow", "--to", "en", "--near", "46.73")


def test_errors_exit_1(capsys):
    code, _, err = run(capsys, "lookup", "Tokyo", "--to", "jp")
    assert code == 1
    assert err.startswith("error: unknown language code: 'jp'; did you mean")

    code, _, err = run(capsys, "lookup", "  ", "--to", "en")
    assert (code, err) == (1, "error: name is empty\n")

    code, _, err = run(capsys, "lookup", "Moscow", "--entity-id", "Q649", "--to", "en")
    assert (code, err) == (1, "error: give either a name or an entity ID\n")

    code, _, err = run(capsys, "lookup", "Moscow", "--to", "en", "--country", "XX")
    assert code == 1
    assert err.startswith("error: country 'XX': expected an ISO 3166-1 alpha-2 code")


def test_maintenance_exits_3(capsys):
    with maintenance("test"):
        code, _, err = run(capsys, "romanize", "Москва", "--lang", "ru")
    assert code == 3
    assert err.startswith("error: ")


def test_romanize(capsys):
    code, out, _ = run(capsys, "romanize", "평양", "--lang", "ko-KP")
    assert code == 0
    assert out.endswith("[result] P’yŏngyang confidence=high\n")


def test_romanize_untransducible(capsys):
    code, out, _ = run(capsys, "romanize", "😀", "--lang", "ru")
    assert code == 0
    assert out.endswith("[result] untransducible: nothing to romanize\n")


def test_lang(capsys):
    code, out, _ = run(capsys, "lang", "persian")
    assert code == 0
    assert out.startswith("[language] 'persian' -> fa  Persian\n")
