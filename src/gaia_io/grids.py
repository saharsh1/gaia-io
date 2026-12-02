"""Sampled columns: the grid that gives the coordinate of each sample.

Some archive columns hold, in each cell, one value per sample of a fixed grid
(for example a spectrum).  The coordinate of sample i is not in the file.  The
documentation gives it as ``start + i * step``.  That rule is read from a
stored file, ``gaia_io/specs/grids_<release>/<product>.toml``.  This module
holds no grid number, no unit and no column name.  It never touches the
network and reads nothing at import time.

Contract
--------
grid_specs(product_name, release_name) -> tuple[GridSpec, ...]   () if no file
grid_values(grid_spec) -> numpy.ndarray     start + step * arange(count), float64

The value of sample i is computed as ``start + step * i`` for each i, not by
adding ``step`` again and again, so rounding does not accumulate.
A missing file is not an error.  A malformed one raises SpecificationError.
"""

import importlib.resources
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import astropy.units
import numpy

from gaia_io import products
from gaia_io.errors import SpecificationError

_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
_SNAKE_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_FILE_KEYS = {"product", "release", "grid"}
_GRID_KEYS = {
    "name",
    "for_columns",
    "start",
    "step",
    "count",
    "unit",
    "medium",
    "meaning",
    "page",
}
_ALLOWED_MEDIUM = ("", "air", "vacuum")


@dataclass(frozen=True)
class GridSpec:
    """One grid.

    name         name of the column that tidy adds
    for_columns  names of the sampled columns the grid belongs to
    start        coordinate of sample 0, in ``unit``
    step         distance between neighbouring samples, in ``unit``
    count        number of samples in one cell
    unit         astropy unit string of start and step
    medium       "air", "vacuum", or "" if the documentation does not say
    meaning      what the coordinate is, in words
    page         documentation page
    """

    name: str
    for_columns: tuple
    start: float
    step: float
    count: int
    unit: str
    medium: str
    meaning: str
    page: str


def _is_plain_int(value) -> bool:
    """Say whether value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_plain_number(value) -> bool:
    """Say whether value is an int or a float and not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_plain_name(name) -> None:
    """Raise SpecificationError unless name is a plain file-name word."""
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise SpecificationError("not a plain name")


def _build_grid_spec(grid_table) -> GridSpec:
    """Validate one [[grid]] table and return its GridSpec."""
    if not isinstance(grid_table, dict) or set(grid_table.keys()) != _GRID_KEYS:
        raise SpecificationError("grid has wrong keys")
    for key in ("name", "unit", "medium", "meaning", "page"):
        if not isinstance(grid_table[key], str):
            raise SpecificationError("grid has a value of the wrong type")
    if not _is_plain_number(grid_table["start"]) or not _is_plain_number(grid_table["step"]):
        raise SpecificationError("grid has a value of the wrong type")
    if not _is_plain_int(grid_table["count"]):
        raise SpecificationError("grid has a value of the wrong type")
    if not isinstance(grid_table["for_columns"], list):
        raise SpecificationError("grid has a value of the wrong type")
    for column_name in grid_table["for_columns"]:
        if not isinstance(column_name, str):
            raise SpecificationError("grid has a value of the wrong type")

    grid_name = grid_table["name"]
    if _SNAKE_PATTERN.fullmatch(grid_name) is None:
        raise SpecificationError(f"grid name is not snake_case: {grid_name}")
    if len(grid_table["for_columns"]) == 0:
        raise SpecificationError(f"grid names no sampled column: {grid_name}")
    if grid_table["count"] < 1:
        raise SpecificationError(f"grid count is less than 1: {grid_name}")
    if grid_table["step"] == 0:
        raise SpecificationError(f"grid step is zero: {grid_name}")
    if grid_table["medium"] not in _ALLOWED_MEDIUM:
        raise SpecificationError(f"grid medium is not allowed: {grid_name}")
    try:
        astropy.units.Unit(grid_table["unit"])
    except ValueError:
        raise SpecificationError(f"grid unit is not an astropy unit: {grid_name}") from None

    return GridSpec(
        name=grid_name,
        for_columns=tuple(grid_table["for_columns"]),
        start=float(grid_table["start"]),
        step=float(grid_table["step"]),
        count=grid_table["count"],
        unit=grid_table["unit"],
        medium=grid_table["medium"],
        meaning=grid_table["meaning"],
        page=grid_table["page"],
    )


def _grid_specs_from_parsed(parsed: dict, product_name, release_name) -> tuple:
    """Validate a parsed grid file and build its GridSpecs (None skips the product/release check)."""
    if set(parsed.keys()) != _FILE_KEYS:
        raise SpecificationError("grid file has wrong keys")
    if product_name is not None and parsed["product"] != product_name:
        raise SpecificationError("grid file is for another product")
    if release_name is not None and parsed["release"] != release_name:
        raise SpecificationError("grid file is for another release")
    if not isinstance(parsed["grid"], list):
        raise SpecificationError("grid file has wrong keys")

    grid_specs_found = []
    seen_names = set()
    for grid_table in parsed["grid"]:
        grid_spec = _build_grid_spec(grid_table)
        if grid_spec.name in seen_names:
            raise SpecificationError(f"duplicate grid name: {grid_spec.name}")
        seen_names.add(grid_spec.name)
        grid_specs_found.append(grid_spec)
    return tuple(grid_specs_found)


def _load_grid_file(path: Path, product_name=None, release_name=None) -> tuple:
    """Parse and validate one grid file from disk.

    Inputs: path of a TOML file; optionally the product and release it must
    belong to.
    Returns: tuple of GridSpec in file order.
    """
    with open(path, "rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("grid file is not valid TOML") from None
    return _grid_specs_from_parsed(parsed, product_name, release_name)


def grid_specs(product_name: str, release_name: str) -> tuple:
    """Return the grids of one product.

    Inputs: product name, release name (plain names).
    Returns: tuple of GridSpec; the empty tuple if the product has no grid file.
    """
    _check_plain_name(product_name)
    _check_plain_name(release_name)
    set_name = products.specification_set(release_name)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    packaged = specs_directory / f"grids_{set_name}" / f"{product_name}.toml"
    if not packaged.is_file():
        return ()
    with packaged.open("rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("grid file is not valid TOML") from None
    return _grid_specs_from_parsed(parsed, product_name, set_name)


def grid_values(grid_spec) -> numpy.ndarray:
    """Return the coordinate of every sample of a grid.

    Inputs: a GridSpec.
    Returns: float64 array of shape (count,), in the unit of the grid spec;
    entry i is ``start + step * i``.
    """
    # Shape (count,): one coordinate per sample, each computed from its own index.
    sample_index = numpy.arange(grid_spec.count)
    return grid_spec.start + grid_spec.step * sample_index
