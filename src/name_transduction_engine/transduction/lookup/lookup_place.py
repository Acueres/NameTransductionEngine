from dataclasses import dataclass, field

from .lookup_entity import LookupEntity
from .lookup_name import LookupName
from .lookup_outcome import LookupOutcome
from .country import Country


@dataclass(frozen=True)
class LookupPlace:
    place_id: str

    entities: tuple[LookupEntity, ...]

    # Present-day countries, sorted by code; empty when unknown. Several for
    # disputed places and border features
    countries: tuple[Country, ...]

    # Ranking values (AM-L8): the highest of the entities' Wikipedia
    # sitelinks (0 for GeoNames) and population (0 when unknown), and the
    # best-ranked coarse kind (place_kind.py)
    sitelinks: int
    population: int
    kind: str

    # Under the `near` filter: km from the point to the nearest of the
    # entities' coordinates; None without it
    distance_km: float | None = None

    # One name in the target language, cleaned of generic terms and
    # disambiguating brackets
    preferred_name: LookupName | None = None

    # Follows from `names`
    outcome: LookupOutcome = field(init=False)

    def __post_init__(self) -> None:
        outcome = (
            LookupOutcome.FOUND
            if any(e for e in self.entities if e.names)
            else LookupOutcome.NO_TARGET_NAME
        )
        object.__setattr__(self, "outcome", outcome)
