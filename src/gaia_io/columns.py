"""The columns of each product, as facts read from stored files.

This module reads the column specification files under
``gaia_io/specs/columns_<release>/<product>.toml`` and gives them out.  It
never touches the network, and it reads nothing at import time.

Column record (one ``[[column]]`` table per column)
---------------------------------------------------
Facts, written by ``tools/snapshot_schema.py`` from stored FITS files:

    name          column name
    position      1-based position in the file
    unit_in_file  the TUNITn text of the FITS header, "" if none
    element_type  numpy dtype name of one element, byte order removed
    cell          "scalar" | "array" | "text"
    length_min    cell = "array": smallest number of elements in one cell
    length_max    cell = "array": largest number of elements in one cell
                  (both 0 for any other cell)

Hand keys, written empty by the tool and filled by a person:

    kind          "" | "per_transit" | "per_ccd" | "per_sample" | "other"
    unit          the unit the documentation gives (astropy unit string)
    meaning, page, tidy_name, tidy_unit, erratum

Contract
--------
columns(product_name, release_name) -> tuple[ColumnRecord, ...]   (file order)
has_columns(product_name, release_name) -> bool

A missing file, or a malformed one, raises SpecificationError.
"""

import importlib.resources
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from gaia_io import products
from gaia_io.errors import SpecificationError

_ALLOWED_CELL = ("scalar", "array", "text")
_ALLOWED_KIND = ("", "per_transit", "per_ccd", "per_sample", "other")
_INTEGER_KEYS = ("position", "length_min", "length_max")
_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class ColumnRecord:
    """One column of one product: the facts of the file and the hand notes."""

    name: str
    position: int
    unit_in_file: str
    element_type: str
    cell: str
    length_min: int
    length_max: int
    kind: str
    unit: str
    meaning: str
    page: str
    tidy_name: str
    tidy_unit: str
    erratum: str


def _field_names() -> list[str]:
    """Return the ColumnRecord field names, in order."""
    return [field.name for field in fields(ColumnRecord)]


def _check_plain_name(name) -> None:
    """Raise SpecificationError unless name is a plain file-name word."""
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise SpecificationError("not a plain name")


def _check_value_types(table: dict) -> None:
    """Raise SpecificationError if an integer key is not an int or a text key not a str."""
    for key, value in table.items():
        if key in _INTEGER_KEYS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise SpecificationError("column has a value of the wrong type")
        else:
            if not isinstance(value, str):
                raise SpecificationError("column has a value of the wrong type")


def _records_from_parsed(parsed: dict, product_name, release_name) -> tuple[ColumnRecord, ...]:
    """Validate a parsed column file and build its records.

    Inputs: the parsed TOML dict; the product and release the file must
    belong to (None skips that check).
    Returns: tuple of ColumnRecord in file order.
    """
    if product_name is not None:
        if parsed.get("product") != product_name:
            raise SpecificationError("column file is for another product")
    if release_name is not None:
        if parsed.get("release") != release_name:
            raise SpecificationError("column file is for another release")

    expected_keys = set(_field_names())
    records = []
    seen_names = set()
    for table in parsed.get("column", []):
        if set(table.keys()) != expected_keys:
            raise SpecificationError("column record has wrong keys")
        _check_value_types(table)
        if table["name"] in seen_names:
            raise SpecificationError(f"duplicate column name: {table['name']}")
        seen_names.add(table["name"])
        if table["cell"] not in _ALLOWED_CELL:
            raise SpecificationError(f"column cell is not allowed: {table['name']}")
        if table["kind"] not in _ALLOWED_KIND:
            raise SpecificationError(f"column kind is not allowed: {table['name']}")
        records.append(ColumnRecord(**table))

    positions = [record.position for record in records]
    if positions != list(range(1, len(records) + 1)):
        raise SpecificationError("column positions are not 1..N in order")
    return tuple(records)


def _load_column_file(path: Path, product_name=None, release_name=None) -> tuple[ColumnRecord, ...]:
    """Parse and validate one column file from disk.

    Inputs: path of a TOML file; optionally the product and release the
    file must belong to.
    Returns: tuple of ColumnRecord in file order.
    """
    with open(path, "rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("column file is not valid TOML") from None
    return _records_from_parsed(parsed, product_name, release_name)


def _packaged_file(product_name: str, release_name: str):
    """Return the packaged column file (a Traversable; it may not exist)."""
    _check_plain_name(product_name)
    _check_plain_name(release_name)
    set_name = products.specification_set(release_name)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    return specs_directory / f"columns_{set_name}" / f"{product_name}.toml"


def has_columns(product_name: str, release_name: str) -> bool:
    """Say whether a packaged column file exists for a product and release.

    Inputs: product name, release name (plain names).
    Returns: True if the file exists.
    """
    return _packaged_file(product_name, release_name).is_file()


def columns(product_name: str, release_name: str) -> tuple[ColumnRecord, ...]:
    """Return the columns of one product, in file order.

    Inputs: product name such as "epoch_astrometry", release name such as
    "DR4".
    Returns: tuple of ColumnRecord.
    Raises SpecificationError for a missing file or a malformed one.
    """
    packaged = _packaged_file(product_name, release_name)
    if not packaged.is_file():
        raise SpecificationError(f"no column specification: {product_name}")
    with packaged.open("rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("column file is not valid TOML") from None
    return _records_from_parsed(parsed, product_name, products.specification_set(release_name))
