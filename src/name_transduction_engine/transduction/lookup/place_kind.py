"""Coarse place kinds (AM-L4b), mapped from Wikidata `kind` and GeoNames
feature codes, and their rank when places are ordered (AM-L8)"""

from typing import Final

SETTLEMENT: Final = "settlement"
ADMIN: Final = "admin"
REGION: Final = "region"
WATER: Final = "water"
LANDFORM: Final = "landform"
HISTORICAL: Final = "historical"
# GeoNames spots and roads (buildings, farms, airports, bridges) and kinds
# this mapping does not know
OTHER: Final = "other"

# Lower ranks first. Natural features share a rank: none is more likely to be
# meant than another
KIND_RANK: Final[dict[str, int]] = {
    SETTLEMENT: 0,
    ADMIN: 1,
    REGION: 2,
    WATER: 2,
    LANDFORM: 2,
    OTHER: 2,
    HISTORICAL: 3,
}

# What the `kind` filter accepts
PLACE_KINDS: Final[frozenset[str]] = frozenset(KIND_RANK)

# Wikidata `kind` of the place group; every kind of the historical group is
# HISTORICAL
_WIKIDATA_KINDS: Final[dict[str, str]] = {
    **dict.fromkeys(("city", "town", "village", "hamlet", "settlement"), SETTLEMENT),
    **dict.fromkeys(("admin", "admin1", "admin2", "admin3", "country"), ADMIN),
    **dict.fromkeys(("region", "continent"), REGION),
    **dict.fromkeys(("river", "lake", "bay", "gulf", "strait", "sea", "ocean"), WATER),
    **dict.fromkeys(
        (
            "mountain",
            "mountain_range",
            "volcano",
            "valley",
            "plain",
            "plateau",
            "desert",
            "island",
            "archipelago",
            "peninsula",
            "cape",
        ),
        LANDFORM,
    ),
}

# GeoNames feature classes; S (spots) and R (roads) are OTHER
_GEONAMES_CLASSES: Final[dict[str, str]] = {
    "P": SETTLEMENT,
    "A": ADMIN,
    "L": REGION,
    "V": REGION,  # forests, grasslands
    "H": WATER,
    "T": LANDFORM,
    "U": LANDFORM,  # undersea features
}

# GeoNames codes of places that no longer exist, whatever their class. Listed
# one by one: a trailing H often means something else (SCH school, MRSH marsh)
_GEONAMES_HISTORICAL: Final[frozenset[str]] = frozenset(
    {
        "PPLH",  # historical populated place
        "PPLQ",  # abandoned populated place
        "PPLW",  # destroyed populated place
        "PPLCH",  # historical capital
        "ADM1H",
        "ADM2H",
        "ADM3H",
        "ADM4H",
        "ADM5H",
        "ADMDH",
        "PCLH",  # historical political entity
        "RGNH",  # historical region
        "HSTS",  # historical site
        "RUIN",
        "ANS",  # ancient site
    }
)


def entity_kind(source: str, entity_type: str | None) -> str:
    """The coarse kind of one entity, from its `entity_type` ("P, PPLA" for
    GeoNames, "place, city" for Wikidata)"""
    group, _, code = (entity_type or "").partition(", ")
    if source == "wikidata":
        if group == "historical_place":
            return HISTORICAL
        return _WIKIDATA_KINDS.get(code, OTHER)

    if code in _GEONAMES_HISTORICAL:
        return HISTORICAL
    return _GEONAMES_CLASSES.get(group, OTHER)
