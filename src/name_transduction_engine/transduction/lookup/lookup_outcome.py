from enum import StrEnum


class LookupOutcome(StrEnum):
    FOUND = "found"  # a name in the target language
    NO_TARGET_NAME = "no_target_name"  # found, but no name in that language
    NO_MATCH = "no_match"  # no entity has a name equal to the input
