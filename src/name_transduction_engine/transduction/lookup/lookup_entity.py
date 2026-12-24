from dataclasses import dataclass, field

from .lookup_name import LookupName
from .lookup_outcome import LookupOutcome
from .country import Country


@dataclass(frozen=True)
class LookupEntity:
    source: str
    entity_id: str

    entity_type: str | None

    latitude: float | None
    longitude: float | None

    sitelinks: int
    population: int

    names: tuple[LookupName, ...]

    # Present-day countries, sorted by code; empty when unknown. Several for
    # disputed places and border features
    countries: tuple[Country, ...] = ()

    # Latin-script names of the entity (GeoNames primary name, English
    # names), used as reading hints by the romanizer
    reference_names: tuple[str, ...] = ()

    linked_geonameids: tuple[str, ...] = ()
    linked_qids: tuple[str, ...] = ()

    # Follows from `names`
    outcome: LookupOutcome = field(init=False)

    def __post_init__(self) -> None:
        outcome = LookupOutcome.FOUND if self.names else LookupOutcome.NO_TARGET_NAME
        object.__setattr__(self, "outcome", outcome)
