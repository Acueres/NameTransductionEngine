"""Preferred name selection (AM-L9) on plain candidates, and the term file"""

import pytest

from name_transduction_engine.transduction.lookup.preferred_name import (
    NameCandidate,
    clean_name,
    generic_terms,
    preferred_name,
)

S, A = "settlement", "admin"


def pick(lang, place_kind, *candidates, keep=()):
    candidates = [NameCandidate(*c) for c in candidates]
    chosen = preferred_name(candidates, lang, place_kind, keep)
    return chosen.name if chosen else None


@pytest.mark.parametrize(
    "name, lang, cleaned",
    [
        ("Comune di Anagni", "it", "Anagni"),  # always
        ("COMUNE DI Anagni", "it", "Anagni"),  # any case
        ("Gmina Kórnik", "pl", "Kórnik"),
        ("Kadıköy İlçesi", "tr", "Kadıköy"),  # Turkish İ
        ("Kadıköy ilçesi", "tr", "Kadıköy"),
        ("Sterling (Géorgie)", "fr", "Sterling"),  # disambiguating bracket
        ("莫斯科（馬里蘭州）", "zh", "莫斯科"),  # full-width bracket
        ("Gmina Kórnik (gmina)", "pl", "Kórnik"),  # bracket, then term
        ("Bad Homburg", "de", "Bad Homburg"),  # not a generic term
        ("Kansas City", "en", "Kansas City"),  # attested only: no other name
        ("Comune di", "it", "Comune di"),  # nothing would be left
        ("Gmina Ż", "pl", "Gmina Ż"),  # one letter would be left
        ("(Oder)", "de", "(Oder)"),
        ("Pisa", "xx", "Pisa"),  # language without terms
    ],
)
def test_clean_name(name, lang, cleaned):
    assert clean_name(name, lang) == cleaned


def test_bracket_of_an_official_name_stays():
    assert clean_name("Frankfurt (Oder)", "en", keep=["Frankfurt (Oder)"]) == (
        "Frankfurt (Oder)"
    )


def test_attested_term_needs_the_bare_name_in_the_place():
    assert pick("ja", S, ("大阪市", "1", S), ("大阪", "2", S), ("大阪市", "3", S)) == "大阪"
    assert pick("ja", S, ("津市", "Q1", S, True)) == "津市"
    assert pick("en", S, ("Kansas City", "g1", S), ("KCMO", "g1", S)) == "Kansas City"
    assert pick("ja", S, ("津市", "Q1", S, True), ("津", "1", S)) == "津市"  # too short
    assert pick("zh", S, ("广州", "Q16572", S, True)) == "广州"  # not "广"
    assert pick("en", A, ("Kent County", "Q1", A, True)) == "Kent County"
    # Never from a label: GeoNames gives the capital the country's short name
    names = [("Kuwait City", "Q35178", S, True), ("Kuwait", "g", S)]
    assert pick("en", S, *names) == "Kuwait City"
    names = [("Ciudad de México", "Q1489", S, True), ("México", "g", S)]
    assert pick("es", S, *names) == "Ciudad de México"


def test_own_kind_comes_first():
    # The province entry's name loses to the city entry's, label or not
    candidates = [("Provincia di Pisa X", "1", A, True), ("Pisa", "2", S)]
    assert pick("it", S, *candidates) == "Pisa"


def test_label_then_agreement_then_order():
    names = [("Klausenburg", "g", S), ("Cluj-Napoca", "Q100188", S, True)]
    assert pick("de", S, *names) == "Cluj-Napoca"
    # The label wins even against more entities
    names = [("Klausenburg", "g1", S), ("Klausenburg", "g2", S), names[1]]
    assert pick("de", S, *names) == "Cluj-Napoca"
    # Without a label: the name more entities give, not more records
    names = [("Brunei Town", "g1", S), ("Brunei Town", "g1", S), ("BSB", "g1", S)]
    names += [("Bandar Seri Begawan", "g1", S), ("Bandar Seri Begawan", "g2", S)]
    assert pick("en", S, *names) == "Bandar Seri Begawan"
    assert pick("en", S, ("Alma-Ata", "g", S), ("Almaty", "g", S)) == "Alma-Ata"


def test_cleaned_names_vote_together():
    names = [("Comune di Anagni", "g1", S), ("Anagni", "g2", S), ("Anagnia", "g1", S)]
    assert pick("it", S, *names) == "Anagni"


def test_label_spelling_is_kept_within_a_group():
    # One group by lookup key; the label's spelling is the one returned
    names = [("ISTANBUL", "g", S), ("Istanbul", "Q406", S, True)]
    assert pick("en", S, *names) == "Istanbul"


def test_no_candidates():
    assert preferred_name([], "en", S) is None


def test_term_file_parses():
    terms = generic_terms()
    assert {"en", "de", "it", "tr", "ja", "zh"} <= set(terms)
    assert all(t.always or t.attested for t in terms.values())
