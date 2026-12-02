"""The value that says "the archive has no such product".

An absent product is a normal answer, not an error: not every source has
every product.  The store records it and returns an ``Absent`` instead of a
table.
"""

from dataclasses import dataclass

ABSENT_REASONS = ("empty_table", "no_file", "not_in_catalogue")


@dataclass(frozen=True)
class Absent:
    """The archive has no such product for this identifier. A value, not an error."""

    product: str
    reason: str

    def __post_init__(self) -> None:
        if self.reason not in ABSENT_REASONS:
            raise ValueError("unknown absence reason")

    def __bool__(self) -> bool:
        return False
