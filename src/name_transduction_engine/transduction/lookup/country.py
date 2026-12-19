from typing import NamedTuple


class Country(NamedTuple):
    code: str  # ISO 3166-1 alpha-2, or XK
    name: str  # English, from CLDR
