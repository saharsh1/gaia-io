"""The transit identifier: decode it into its named parts.

A transit identifier (``transit_id``, a 64-bit integer) packs several facts
about one transit: the on-board time, the field of view, the CCD row and the
across-scan reference pixel in AF1.  Which bits hold which part, and in which
unit, is read from a stored file, ``gaia_io/specs/transit_id_<release>.toml``.
This module holds no shift, no mask and no unit.  It never touches the
network and reads nothing at import time.

Contract
--------
transit_id_spec(release_name) -> TransitIdSpec
decode(values, spec) -> dict[str, numpy.ndarray]   added_column -> int64 values
not_allowed(values, spec) -> dict[str, numpy.ndarray]   added_column -> bool

Each part is ``offset + scale * ((transit_id >> shift) & mask)``, computed on
the unsigned 64-bit value.  A masked identifier gives a masked value in every
part.  A part can have a list of allowed values: a value outside the list is
masked in that part only, and ``not_allowed`` says on which lines.  Nothing
is raised for such a value, so one line never stops the others.
"""

import importlib.resources
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy

from gaia_io import products
from gaia_io.errors import SpecificationError

_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
_SNAKE_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_FILE_KEYS = {"release", "column", "page", "erratum", "products", "part"}
_PART_KEYS = {"added_column", "shift", "mask", "scale", "offset", "unit", "allowed", "meaning"}
_LARGEST_INT64 = numpy.iinfo(numpy.int64).max


@dataclass(frozen=True)
class TransitPart:
    """One part of the transit identifier.

    added_column  name of the column that tidy adds
    shift, mask   the part is (transit_id >> shift) & mask
    scale, offset the value is offset + scale * part
    unit          astropy unit text of the value, "" if none
    allowed       tuple of the values the documentation allows; () = any
    meaning       what the part is
    """

    added_column: str
    shift: int
    mask: int
    scale: int
    offset: int
    unit: str
    allowed: tuple
    meaning: str


@dataclass(frozen=True)
class TransitIdSpec:
    """How the transit identifier of a release is decoded.

    release   specification set
    column    name of the identifier column
    page      documentation page
    erratum   id of the entry in docs/errata.md, "" if none
    products  names of the products whose tidy table gets the parts
    parts     tuple of TransitPart, in file order
    """

    release: str
    column: str
    page: str
    erratum: str
    products: tuple
    parts: tuple


def _is_plain_int(value) -> bool:
    """Say whether value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_plain_name(name) -> None:
    """Raise SpecificationError unless name is a plain file-name word."""
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise SpecificationError("not a plain name")


def _build_part(part_table) -> TransitPart:
    """Validate one [[part]] table and return its TransitPart."""
    if not isinstance(part_table, dict) or set(part_table.keys()) != _PART_KEYS:
        raise SpecificationError("transit_id part has wrong keys")
    added_column = part_table["added_column"]
    for key in ("added_column", "unit", "meaning"):
        if not isinstance(part_table[key], str):
            raise SpecificationError(f"transit_id part has a value of the wrong type: {added_column}")
    for key in ("shift", "mask", "scale", "offset"):
        if not _is_plain_int(part_table[key]):
            raise SpecificationError(f"transit_id part has a value of the wrong type: {added_column}")
    if not isinstance(part_table["allowed"], list):
        raise SpecificationError(f"transit_id part has a value of the wrong type: {added_column}")
    for allowed_value in part_table["allowed"]:
        if not _is_plain_int(allowed_value):
            raise SpecificationError(f"transit_id part has a value of the wrong type: {added_column}")
    if _SNAKE_PATTERN.fullmatch(added_column) is None:
        raise SpecificationError(f"transit_id part name is not snake_case: {added_column}")
    if not 0 <= part_table["shift"] <= 63:
        raise SpecificationError(f"transit_id part has a shift outside 0..63: {added_column}")
    if part_table["mask"] <= 0:
        raise SpecificationError(f"transit_id part has a mask that is not positive: {added_column}")
    if part_table["scale"] <= 0:
        raise SpecificationError(f"transit_id part has a scale that is not positive: {added_column}")

    # The largest value must fit in int64, the type of the added column.
    largest_value = part_table["offset"] + part_table["scale"] * part_table["mask"]
    if largest_value > _LARGEST_INT64:
        raise SpecificationError(f"transit_id part does not fit in 64 bits: {added_column}")

    return TransitPart(
        added_column=added_column,
        shift=part_table["shift"],
        mask=part_table["mask"],
        scale=part_table["scale"],
        offset=part_table["offset"],
        unit=part_table["unit"],
        allowed=tuple(part_table["allowed"]),
        meaning=part_table["meaning"],
    )


def _spec_from_parsed(parsed: dict, release_name) -> TransitIdSpec:
    """Validate a parsed transit_id file and build its TransitIdSpec (None skips the release check)."""
    if set(parsed.keys()) != _FILE_KEYS:
        raise SpecificationError("transit_id file has wrong keys")
    for key in ("release", "column", "page", "erratum"):
        if not isinstance(parsed[key], str):
            raise SpecificationError(f"transit_id file has a value of the wrong type: {key}")
    if release_name is not None and parsed["release"] != release_name:
        raise SpecificationError("transit_id file is for another release")
    if not isinstance(parsed["products"], list) or not isinstance(parsed["part"], list):
        raise SpecificationError("transit_id file has wrong keys")
    for product_name in parsed["products"]:
        _check_plain_name(product_name)

    parts = []
    seen_names = set()
    for part_table in parsed["part"]:
        part = _build_part(part_table)
        if part.added_column in seen_names:
            raise SpecificationError(f"duplicate transit_id part: {part.added_column}")
        seen_names.add(part.added_column)
        parts.append(part)

    return TransitIdSpec(
        release=parsed["release"],
        column=parsed["column"],
        page=parsed["page"],
        erratum=parsed["erratum"],
        products=tuple(parsed["products"]),
        parts=tuple(parts),
    )


def _load_transit_id_file(path: Path, release_name=None) -> TransitIdSpec:
    """Parse and validate one transit_id file from disk.

    Inputs: path of a TOML file; optionally the release it must belong to.
    Returns: a TransitIdSpec.
    """
    with open(path, "rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("transit_id file is not valid TOML") from None
    return _spec_from_parsed(parsed, release_name)


def transit_id_spec(release_name: str):
    """Return how the transit identifier of a release is decoded.

    Inputs: release name such as "DR4" (a plain name).
    Returns: a TransitIdSpec, or None if the release has no transit_id file.
    """
    _check_plain_name(release_name)
    set_name = products.specification_set(release_name)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    packaged = specs_directory / f"transit_id_{set_name}.toml"
    if not packaged.is_file():
        return None
    with packaged.open("rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("transit_id file is not valid TOML") from None
    return _spec_from_parsed(parsed, set_name)


def _unsigned_and_masked(values, spec):
    """Return (unsigned values, masked) for a transit-identifier column.

    Inputs: an integer array of shape (n,), plain or masked; the TransitIdSpec.
    Returns: uint64 array of shape (n,) (masked entries are 0) and a bool
    array of shape (n,), True where the identifier is masked.
    Raises SpecificationError if values is not an integer array.
    """
    raw_values = numpy.asarray(numpy.ma.getdata(values))
    if raw_values.dtype.kind not in "iu":
        raise SpecificationError(f"the transit identifier is not an integer column: {spec.column}")
    masked = numpy.ma.getmaskarray(values)

    # Shift and mask on the unsigned value, so that a set top bit does not
    # spread into the part (a right shift of a negative int64 fills with 1s).
    unsigned_values = raw_values.astype(numpy.uint64)
    unsigned_values = numpy.where(masked, numpy.uint64(0), unsigned_values)
    return unsigned_values, masked


def _part_values(unsigned_values, part) -> numpy.ndarray:
    """Return the int64 values of one part, shape (n,), from the unsigned identifiers."""
    # The parentheses are explicit: offset + scale * ((value >> shift) & mask).
    # The data model writes one part without the inner pair
    # (docs/errata.md, E003).
    shifted = unsigned_values >> numpy.uint64(part.shift)
    part_values = (shifted & numpy.uint64(part.mask)).astype(numpy.int64)
    return part.offset + part.scale * part_values


def not_allowed(values, spec) -> dict:
    """Say, per part that has a list of allowed values, where the value is outside the list.

    Inputs: values, an integer array of shape (n,), plain or masked; spec, a
    TransitIdSpec.
    Returns: dict added_column -> bool array of shape (n,), in file order,
    one entry per part with a list of allowed values; True where the
    identifier is not masked and the part is outside the list.  ``decode``
    masks the part on those lines.
    Raises SpecificationError if values is not an integer array.
    """
    unsigned_values, masked = _unsigned_and_masked(values, spec)
    outside = {}
    for part in spec.parts:
        if len(part.allowed) == 0:
            continue
        is_allowed = numpy.isin(_part_values(unsigned_values, part), part.allowed)
        outside[part.added_column] = numpy.logical_and(~is_allowed, ~masked)
    return outside


def decode(values, spec) -> dict:
    """Decode a transit-identifier column into one integer array per part.

    Inputs: values, an integer array of shape (n,), plain or masked; spec, a
    TransitIdSpec.
    Returns: dict added_column -> int64 array of shape (n,), in file order.
    A part is a masked numpy array if any of its lines is masked.  A line is
    masked in every part if the identifier is masked, and in one part if that
    part has a list of allowed values and the value is outside it (see
    ``not_allowed``).
    Raises SpecificationError if values is not an integer array.
    """
    unsigned_values, masked = _unsigned_and_masked(values, spec)

    decoded = {}
    for part in spec.parts:
        part_values = _part_values(unsigned_values, part)

        # A value outside the allowed list is not a value that the
        # documentation defines: it is masked, not returned as a number.
        part_masked = masked
        if len(part.allowed) > 0:
            is_allowed = numpy.isin(part_values, part.allowed)
            part_masked = numpy.logical_or(masked, ~is_allowed)

        if part_masked.any():
            decoded[part.added_column] = numpy.ma.MaskedArray(part_values, mask=part_masked)
        else:
            decoded[part.added_column] = part_values
    return decoded
