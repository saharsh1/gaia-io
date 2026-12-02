"""Coded columns: turn a small integer code into its name.

Some archive columns hold a code, for example 0, 2, 3 or 4, whose meaning is
given by the documentation.  The meaning of each code is read from a stored
file, ``gaia_io/specs/codes_<release>/<product>.toml``.  This module holds no
code value, no name and no column name.  It never touches the network and
reads nothing at import time.

Contract
--------
code_specs(product_name, release_name) -> tuple[CodeSpec, ...]   () if no file
names_for(values, code_spec, unknown_name="unknown") -> numpy.ndarray of str

A value that the file does not list gets ``unknown_name``; it is never
dropped.  A masked value gets "masked".
A missing file is not an error.  A malformed one raises SpecificationError.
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
_FILE_KEYS = {"product", "release", "code"}
_CODE_KEYS = {"column", "added_column", "page", "value"}
_VALUE_KEYS = {"value", "name", "meaning"}


@dataclass(frozen=True)
class CodeValue:
    """One code: its integer value, its short name, its meaning."""

    value: int
    name: str
    meaning: str


@dataclass(frozen=True)
class CodeSpec:
    """One coded column.

    column        name of the coded column
    added_column  name of the text column that tidy adds
    page          documentation page
    values        the listed codes, in file order
    """

    column: str
    added_column: str
    page: str
    values: tuple


def _is_plain_int(value) -> bool:
    """Say whether value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_plain_name(name) -> None:
    """Raise SpecificationError unless name is a plain file-name word."""
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise SpecificationError("not a plain name")


def _build_code_value(value_table) -> CodeValue:
    """Validate one [[code.value]] table and return its CodeValue."""
    if not isinstance(value_table, dict) or set(value_table.keys()) != _VALUE_KEYS:
        raise SpecificationError("code value has wrong keys")
    if not _is_plain_int(value_table["value"]):
        raise SpecificationError("code value has a value of the wrong type")
    if not isinstance(value_table["name"], str) or not isinstance(value_table["meaning"], str):
        raise SpecificationError("code value has a value of the wrong type")
    if _SNAKE_PATTERN.fullmatch(value_table["name"]) is None:
        raise SpecificationError(f"code value name is not snake_case: {value_table['name']}")
    return CodeValue(
        value=value_table["value"],
        name=value_table["name"],
        meaning=value_table["meaning"],
    )


def _build_code_spec(code_table) -> CodeSpec:
    """Validate one [[code]] table and return its CodeSpec."""
    if not isinstance(code_table, dict) or set(code_table.keys()) != _CODE_KEYS:
        raise SpecificationError("code has wrong keys")
    for key in ("column", "added_column", "page"):
        if not isinstance(code_table[key], str):
            raise SpecificationError("code has a value of the wrong type")
    if not isinstance(code_table["value"], list):
        raise SpecificationError("code has a value of the wrong type")

    column = code_table["column"]
    if _SNAKE_PATTERN.fullmatch(code_table["added_column"]) is None:
        raise SpecificationError(f"code added column is not snake_case: {column}")

    code_values = []
    seen_values = set()
    seen_names = set()
    for value_table in code_table["value"]:
        code_value = _build_code_value(value_table)
        if code_value.value in seen_values:
            raise SpecificationError(f"duplicate code value in code: {column}")
        if code_value.name in seen_names:
            raise SpecificationError(f"duplicate code name: {code_value.name}")
        seen_values.add(code_value.value)
        seen_names.add(code_value.name)
        code_values.append(code_value)

    return CodeSpec(
        column=column,
        added_column=code_table["added_column"],
        page=code_table["page"],
        values=tuple(code_values),
    )


def _code_specs_from_parsed(parsed: dict, product_name, release_name) -> tuple:
    """Validate a parsed code file and build its CodeSpecs (None skips the product/release check)."""
    if set(parsed.keys()) != _FILE_KEYS:
        raise SpecificationError("code file has wrong keys")
    if product_name is not None and parsed["product"] != product_name:
        raise SpecificationError("code file is for another product")
    if release_name is not None and parsed["release"] != release_name:
        raise SpecificationError("code file is for another release")
    if not isinstance(parsed["code"], list):
        raise SpecificationError("code file has wrong keys")
    return tuple(_build_code_spec(code_table) for code_table in parsed["code"])


def _load_code_file(path: Path, product_name=None, release_name=None) -> tuple:
    """Parse and validate one code file from disk.

    Inputs: path of a TOML file; optionally the product and release it must
    belong to.
    Returns: tuple of CodeSpec in file order.
    """
    with open(path, "rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("code file is not valid TOML") from None
    return _code_specs_from_parsed(parsed, product_name, release_name)


def code_specs(product_name: str, release_name: str) -> tuple:
    """Return the coded columns of one product.

    Inputs: product name, release name (plain names).
    Returns: tuple of CodeSpec; the empty tuple if the product has no code file.
    """
    _check_plain_name(product_name)
    _check_plain_name(release_name)
    set_name = products.specification_set(release_name)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    packaged = specs_directory / f"codes_{set_name}" / f"{product_name}.toml"
    if not packaged.is_file():
        return ()
    with packaged.open("rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("code file is not valid TOML") from None
    return _code_specs_from_parsed(parsed, product_name, set_name)


def names_for(values, code_spec, unknown_name: str = "unknown") -> numpy.ndarray:
    """Give the name of each code in a column.

    Inputs: values, an integer array of shape (n,), plain or masked; code_spec,
    a CodeSpec; unknown_name, the text for a value the specification does not
    list.
    Returns: array of str of shape (n,).  A masked value gives "masked".
    """
    raw_values = numpy.ma.getdata(values)
    masked = numpy.ma.getmaskarray(values)
    name_of_value = {code_value.value: code_value.name for code_value in code_spec.values}

    names = []
    for raw_value, is_masked in zip(raw_values.tolist(), masked.tolist()):
        if is_masked:
            names.append("masked")
        else:
            names.append(name_of_value.get(raw_value, unknown_name))
    # Shape (n,); an empty list still gives a zero-length str array.
    return numpy.array(names, dtype=str)
