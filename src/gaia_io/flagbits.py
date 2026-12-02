"""Bit-mask columns: decode them into named boolean columns.

The meaning of each bit is read from a stored file,
``gaia_io/specs/flags_<release>/<product>.toml``.  This module holds no bit
number and no bit meaning.  It never touches the network and reads nothing at
import time.

Contract
--------
flag_specs(product_name, release_name) -> tuple[FlagSpec, ...]   () if no file
decode(values, flag_spec) -> dict[str, numpy.ndarray]   "<prefix>_<name>" -> bool
decode_fields(values, flag_spec) -> dict[str, numpy.ndarray]   "<prefix>_<name>" -> int64
unknown_bits(values, flag_spec) -> numpy.ndarray        bool: an unlisted bit is set

A bit that the file calls ``bit`` has the value ``1 << (bit - bit_offset)``.
A field is a group of bits read as one unsigned number: ``bit_count`` bits
from ``lowest_bit`` up.
A masked value decodes as all False (and as a masked number in a field) and
counts as having no unknown bit.
A missing file, or a malformed one, raises SpecificationError.

Width of the stored value
-------------------------
``value_bits`` (optional, default 64) is the width of the value in the data
model, for example 8 for a byte.  A narrow value is often stored in a wider
integer, and a signed byte with its top bit set is then stored as a negative
number (byte 0xD0 as -48).  The value is read as its lowest ``value_bits``
bits (the two's complement reading).  A stored number that no value of that
width gives (below -2**(value_bits-1) or above 2**value_bits - 1) counts as
having an unknown bit.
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
_FILE_KEYS = {"product", "release", "flag"}
_FLAG_KEYS = {"column", "prefix", "bit_offset", "page", "bit"}
_FLAG_OPTIONAL_KEYS = {"value_bits", "field"}
_BIT_KEYS = {"bit", "name", "meaning"}
_FIELD_KEYS = {"name", "lowest_bit", "bit_count", "meaning"}
_WIDEST_VALUE_BITS = 64


@dataclass(frozen=True)
class FlagBit:
    """One bit: its number in the documentation, its short name, its meaning."""

    bit: int
    name: str
    meaning: str


@dataclass(frozen=True)
class FlagField:
    """A group of bits read as one unsigned number.

    name        short name; tidy adds the integer column <prefix>_<name>
    lowest_bit  value of the lowest bit is 2**lowest_bit (bit_offset does not apply)
    bit_count   number of bits in the group
    meaning     what the number is
    """

    name: str
    lowest_bit: int
    bit_count: int
    meaning: str


@dataclass(frozen=True)
class FlagSpec:
    """One bit-mask column.

    column      name of the bit-mask column
    prefix      tidy adds one boolean column per bit, named <prefix>_<name>
    page        documentation page
    bit_offset  0 if bit n has the value 2**n, 1 if it has the value 2**(n-1)
    bits        the listed bits, in file order
    value_bits  width of the value in the data model (64 if not stated)
    fields      the listed fields, in file order
    """

    column: str
    prefix: str
    page: str
    bit_offset: int
    bits: tuple
    value_bits: int = _WIDEST_VALUE_BITS
    fields: tuple = ()


def _is_plain_int(value) -> bool:
    """Say whether value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_plain_name(name) -> None:
    """Raise SpecificationError unless name is a plain file-name word."""
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise SpecificationError("not a plain name")


def _build_bit(bit_table) -> FlagBit:
    """Validate one [[flag.bit]] table and return its FlagBit."""
    if not isinstance(bit_table, dict) or set(bit_table.keys()) != _BIT_KEYS:
        raise SpecificationError("flag bit has wrong keys")
    if not _is_plain_int(bit_table["bit"]):
        raise SpecificationError("flag bit has a value of the wrong type")
    if not isinstance(bit_table["name"], str) or not isinstance(bit_table["meaning"], str):
        raise SpecificationError("flag bit has a value of the wrong type")
    if _SNAKE_PATTERN.fullmatch(bit_table["name"]) is None:
        raise SpecificationError(f"flag bit name is not snake_case: {bit_table['name']}")
    return FlagBit(bit=bit_table["bit"], name=bit_table["name"], meaning=bit_table["meaning"])


def _build_field(field_table, value_bits) -> FlagField:
    """Validate one [[flag.field]] table and return its FlagField."""
    if not isinstance(field_table, dict) or set(field_table.keys()) != _FIELD_KEYS:
        raise SpecificationError("flag field has wrong keys")
    if not _is_plain_int(field_table["lowest_bit"]) or not _is_plain_int(field_table["bit_count"]):
        raise SpecificationError("flag field has a value of the wrong type")
    if not isinstance(field_table["name"], str) or not isinstance(field_table["meaning"], str):
        raise SpecificationError("flag field has a value of the wrong type")
    if _SNAKE_PATTERN.fullmatch(field_table["name"]) is None:
        raise SpecificationError(f"flag field name is not snake_case: {field_table['name']}")
    lowest_bit = field_table["lowest_bit"]
    bit_count = field_table["bit_count"]
    if lowest_bit < 0 or bit_count < 1 or lowest_bit + bit_count > value_bits:
        raise SpecificationError(f"flag field lies outside the value: {field_table['name']}")
    return FlagField(
        name=field_table["name"],
        lowest_bit=lowest_bit,
        bit_count=bit_count,
        meaning=field_table["meaning"],
    )


def _field_bit_mask(flag_field) -> int:
    """Return the bits of a field as one integer (a Python int)."""
    return ((1 << flag_field.bit_count) - 1) << flag_field.lowest_bit


def _build_flag_spec(flag_table) -> FlagSpec:
    """Validate one [[flag]] table and return its FlagSpec."""
    if not isinstance(flag_table, dict):
        raise SpecificationError("flag has wrong keys")
    table_keys = set(flag_table.keys())
    if not _FLAG_KEYS <= table_keys or not table_keys <= _FLAG_KEYS | _FLAG_OPTIONAL_KEYS:
        raise SpecificationError("flag has wrong keys")
    for key in ("column", "prefix", "page"):
        if not isinstance(flag_table[key], str):
            raise SpecificationError("flag has a value of the wrong type")
    if not _is_plain_int(flag_table["bit_offset"]):
        raise SpecificationError("flag has a value of the wrong type")
    if not isinstance(flag_table["bit"], list):
        raise SpecificationError("flag has a value of the wrong type")

    column = flag_table["column"]
    if _SNAKE_PATTERN.fullmatch(flag_table["prefix"]) is None:
        raise SpecificationError(f"flag prefix is not snake_case: {column}")
    bit_offset = flag_table["bit_offset"]
    value_bits = flag_table.get("value_bits", _WIDEST_VALUE_BITS)
    if not _is_plain_int(value_bits) or not 1 <= value_bits <= _WIDEST_VALUE_BITS:
        raise SpecificationError(f"flag value_bits is not a width of 1 to 64: {column}")
    field_tables = flag_table.get("field", [])
    if not isinstance(field_tables, list):
        raise SpecificationError("flag has a value of the wrong type")

    bits = []
    seen_numbers = set()
    seen_names = set()
    for bit_table in flag_table["bit"]:
        flag_bit = _build_bit(bit_table)
        if flag_bit.bit in seen_numbers:
            raise SpecificationError(f"duplicate bit number in flag: {column}")
        if flag_bit.name in seen_names:
            raise SpecificationError(f"duplicate bit name in flag: {flag_bit.name}")
        if not 0 <= flag_bit.bit - bit_offset < value_bits:
            raise SpecificationError(
                f"bit number outside 0..{value_bits - 1} in flag: {flag_bit.name}"
            )
        seen_numbers.add(flag_bit.bit)
        seen_names.add(flag_bit.name)
        bits.append(flag_bit)

    # Bits already taken by a listed bit or field; a field may not share one.
    used_bit_mask = 0
    for flag_bit in bits:
        used_bit_mask = used_bit_mask | (1 << (flag_bit.bit - bit_offset))
    fields = []
    for field_table in field_tables:
        flag_field = _build_field(field_table, value_bits)
        if flag_field.name in seen_names:
            raise SpecificationError(f"duplicate bit name in flag: {flag_field.name}")
        if used_bit_mask & _field_bit_mask(flag_field) != 0:
            raise SpecificationError(f"a flag field shares a bit with another entry: {flag_field.name}")
        seen_names.add(flag_field.name)
        used_bit_mask = used_bit_mask | _field_bit_mask(flag_field)
        fields.append(flag_field)

    return FlagSpec(
        column=column,
        prefix=flag_table["prefix"],
        page=flag_table["page"],
        bit_offset=bit_offset,
        bits=tuple(bits),
        value_bits=value_bits,
        fields=tuple(fields),
    )


def _flag_specs_from_parsed(parsed: dict, product_name, release_name) -> tuple:
    """Validate a parsed flag file and build its FlagSpecs (None skips the product/release check)."""
    if set(parsed.keys()) != _FILE_KEYS:
        raise SpecificationError("flag file has wrong keys")
    if product_name is not None and parsed["product"] != product_name:
        raise SpecificationError("flag file is for another product")
    if release_name is not None and parsed["release"] != release_name:
        raise SpecificationError("flag file is for another release")
    if not isinstance(parsed["flag"], list):
        raise SpecificationError("flag file has wrong keys")
    return tuple(_build_flag_spec(flag_table) for flag_table in parsed["flag"])


def _load_flag_file(path: Path, product_name=None, release_name=None) -> tuple:
    """Parse and validate one flag file from disk.

    Inputs: path of a TOML file; optionally the product and release it must
    belong to.
    Returns: tuple of FlagSpec in file order.
    """
    with open(path, "rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("flag file is not valid TOML") from None
    return _flag_specs_from_parsed(parsed, product_name, release_name)


def flag_specs(product_name: str, release_name: str) -> tuple:
    """Return the bit-mask specifications of one product.

    Inputs: product name, release name (plain names).
    Returns: tuple of FlagSpec; the empty tuple if the product has no flag file.
    """
    _check_plain_name(product_name)
    _check_plain_name(release_name)
    set_name = products.specification_set(release_name)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    packaged = specs_directory / f"flags_{set_name}" / f"{product_name}.toml"
    if not packaged.is_file():
        return ()
    with packaged.open("rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("flag file is not valid TOML") from None
    return _flag_specs_from_parsed(parsed, product_name, set_name)


def _as_unsigned(values, flag_spec):
    """Return (unsigned values, masked, out_of_range) for an integer column.

    Inputs: an integer array, plain or masked, shape (n,); the FlagSpec.
    Returns: uint64 array of shape (n,), the lowest value_bits bits of each
    value (masked entries are 0); a bool array of shape (n,), True where the
    value is masked; a bool array of shape (n,), True where the stored number
    is outside what a value of value_bits bits can give (False if masked).
    """
    raw_values = numpy.asarray(numpy.ma.getdata(values))
    if raw_values.dtype.kind not in "iu":
        raise SpecificationError(f"a flag column is not an integer column: {flag_spec.column}")
    masked = numpy.ma.getmaskarray(values)
    # A negative int64 becomes its two's complement in uint64; the lowest
    # value_bits bits are then the same as those of the stored narrow value.
    unsigned_values = raw_values.astype(numpy.uint64)
    unsigned_values = numpy.where(masked, numpy.uint64(0), unsigned_values)

    out_of_range = numpy.zeros(raw_values.shape, dtype=bool)
    if flag_spec.value_bits < _WIDEST_VALUE_BITS:
        lowest_allowed = -(1 << (flag_spec.value_bits - 1))
        highest_allowed = (1 << flag_spec.value_bits) - 1
        # An unsigned column is never below the lowest bound.
        if raw_values.dtype.kind == "u":
            too_high = raw_values > numpy.uint64(highest_allowed)
            too_low = numpy.zeros(raw_values.shape, dtype=bool)
        else:
            too_high = raw_values > highest_allowed
            too_low = raw_values < lowest_allowed
        out_of_range = numpy.logical_and(numpy.logical_or(too_high, too_low), ~masked)
        value_mask = numpy.uint64(highest_allowed)
        unsigned_values = unsigned_values & value_mask
    return unsigned_values, masked, out_of_range


def _bit_value(flag_bit, flag_spec) -> numpy.uint64:
    """Return the integer value of one bit, as uint64."""
    return numpy.uint64(1) << numpy.uint64(flag_bit.bit - flag_spec.bit_offset)


def decode(values, flag_spec) -> dict:
    """Decode a bit-mask column into one boolean array per listed bit.

    Inputs: values, an integer array of shape (n,) (signed or unsigned, up to
    64 bits; a masked value is allowed); flag_spec, a FlagSpec.
    Returns: dict "<prefix>_<name>" -> bool array of shape (n,), in
    specification order.  A masked value is False everywhere.
    Raises SpecificationError if values is not an integer array.
    """
    unsigned_values, masked, _ = _as_unsigned(values, flag_spec)
    decoded = {}
    for flag_bit in flag_spec.bits:
        bit_is_set = (unsigned_values & _bit_value(flag_bit, flag_spec)) != 0
        decoded[f"{flag_spec.prefix}_{flag_bit.name}"] = bit_is_set & ~masked
    return decoded


def decode_fields(values, flag_spec) -> dict:
    """Decode the fields of a bit-mask column into one integer array per field.

    Inputs: values, an integer array of shape (n,) (a masked value is
    allowed); flag_spec, a FlagSpec.
    Returns: dict "<prefix>_<name>" -> int64 array of shape (n,), in
    specification order; a masked array, masked where the value is masked,
    if any value is masked.  An empty dict if the spec lists no field.
    Raises SpecificationError if values is not an integer array.
    """
    unsigned_values, masked, _ = _as_unsigned(values, flag_spec)
    decoded = {}
    for flag_field in flag_spec.fields:
        shifted = unsigned_values >> numpy.uint64(flag_field.lowest_bit)
        field_values = (shifted & numpy.uint64((1 << flag_field.bit_count) - 1)).astype(numpy.int64)
        name = f"{flag_spec.prefix}_{flag_field.name}"
        if masked.any():
            decoded[name] = numpy.ma.MaskedArray(field_values, mask=masked)
        else:
            decoded[name] = field_values
    return decoded


def unknown_bits(values, flag_spec) -> numpy.ndarray:
    """Say, per value, whether a bit outside the specification is set.

    Inputs: values, an integer array of shape (n,); flag_spec, a FlagSpec.
    Returns: bool array of shape (n,); True where a bit that is neither a
    listed bit nor in a listed field is set, or where the stored number does
    not fit in value_bits bits; False for a masked value.
    Raises SpecificationError if values is not an integer array.
    """
    unsigned_values, masked, out_of_range = _as_unsigned(values, flag_spec)
    listed_mask = numpy.uint64(0)
    for flag_bit in flag_spec.bits:
        listed_mask = listed_mask | _bit_value(flag_bit, flag_spec)
    for flag_field in flag_spec.fields:
        listed_mask = listed_mask | numpy.uint64(_field_bit_mask(flag_field))
    has_unlisted_bit = (unsigned_values & ~listed_mask) != 0
    return numpy.logical_or(has_unlisted_bit & ~masked, out_of_range)
