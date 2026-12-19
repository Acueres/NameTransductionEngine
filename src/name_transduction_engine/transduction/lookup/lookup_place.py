from dataclasses import dataclass, field

from .lookup_entity import LookupEntity
from .lookup_outcome import LookupOutcome
from .country import Country


@dataclass(frozen=True)
class LookupPlace:
    place_id: str

    entities: tuple[LookupEntity, ...]

    # Present-day countries, sorted by code; empty when unknown. Several for
    # disputed places and border features
    countries: tuple[Country, ...]

    # Follows from `names`
    outcome: LookupOutcome = field(init=False)

    def __post_init__(self) -> None:
        outcome = (
            LookupOutcome.FOUND
            if any(e for e in self.entities if e.names)
            else LookupOutcome.NO_TARGET_NAME
        )
        object.__setattr__(self, "outcome", outcome)
