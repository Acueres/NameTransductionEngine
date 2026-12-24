from dataclasses import dataclass


@dataclass(frozen=True)
class LookupCandidate:
    source: str
    entity_id: str

    entity_type: str | None

    latitude: float | None
    longitude: float | None

    sitelinks: int
    population: int

    language_code: str | None
    candidate_name: str | None

    # The entity's GeoNames primary name and English names
    reference_names: tuple[str, ...] = ()

    linked_geonameids: tuple[str, ...] = ()
    linked_qids: tuple[str, ...] = ()
