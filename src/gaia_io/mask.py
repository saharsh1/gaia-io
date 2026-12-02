"""Named quality masks.  Applied only when the caller asks.

A mask is a named rule that says which lines of a tidy table to keep.  No
rule is applied unless the caller calls it.  The table is never changed:
every function here returns a boolean array (True = keep line) and a report
of how many lines each rule removed.  The caller applies the array itself.

Which rules exist for a product, on which columns, with which numbers, is
data in ``gaia_io/specs/masks_<release>/<product>.toml``.  This module holds
no column name, no bound and no flag value.

Primitive rules
---------------
Each takes the tidy table and returns a boolean numpy array, one entry per
line.  A column with a unit is used by its plain values.  A masked value
counts as not finite and not set; for ``equal`` and ``not_equal`` a masked
value is not kept.

    is_finite(table, columns)             every named column is finite
    is_set(table, column)                 finite and > 0.5 (a flag)
    is_positive(table, column)            finite and > 0
    absolute_below(table, column, bound)  finite and |value| < bound
    not_equal(table, column, value)       value != the number (NaN is kept)
    equal(table, column, value)           value == the number

A missing column raises SpecificationError.

Reports and combination
-----------------------
combine_rules(table, rules) -> (keep, MaskReport)
    ``rules`` is a list of (rule_name, keep_array, reason).  ``keep`` is the
    logical AND.  The report says, for each rule, how many lines it removes
    alone and how many it removes that no earlier rule removed.

Presets
-------
preset_names(product_name, release_name) -> list[str]
apply_preset(table, product_name, release_name, preset_name) -> (keep, report)
    Evaluates the rules of the preset in file order.
"""

import importlib.resources
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy

from gaia_io import products
from gaia_io.errors import SpecificationError

_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
_RULE_KEYS = {"name", "function", "columns", "value", "reason", "page"}
_PRESET_KEYS = {"name", "description", "rule"}


@dataclass(frozen=True)
class MaskReport:
    """What a set of rules did to a table.

    lines: number of lines in the table.
    kept: lines kept by all rules together.
    rules: tuple of (rule_name, removed_alone, removed_in_order, reason).
    removed_in_order counts the lines a rule removes that no earlier rule
    in the list had removed; those counts plus kept add up to lines.
    """

    lines: int
    kept: int
    rules: tuple


@dataclass(frozen=True)
class MaskRule:
    """One rule of a preset, as written in the preset file."""

    name: str
    function: str
    columns: tuple
    value: float
    reason: str
    page: str


def _column_values(table, column_name: str):
    """Return (values, masked) of one column.

    Inputs: a table and a column name.
    Returns: a float array of plain values, shape (lines,), and a boolean
    array, same shape, True where the value is masked.
    """
    if column_name not in table.colnames:
        raise SpecificationError(f"the table has no such column: {column_name}")
    column = table[column_name]
    raw = getattr(column, "value", column)
    masked_from_raw = numpy.ma.getmaskarray(raw)
    masked_from_column = numpy.ma.getmaskarray(column)
    masked = numpy.logical_or(masked_from_raw, masked_from_column)
    values = numpy.asarray(numpy.ma.getdata(raw)).astype(float)
    return values, masked


def _finite_values(table, column_name: str):
    """Return (values, finite): the plain values and where they are usable."""
    values, masked = _column_values(table, column_name)
    finite = numpy.logical_and(numpy.isfinite(values), numpy.logical_not(masked))
    return values, finite


def is_finite(table, columns) -> numpy.ndarray:
    """Keep the lines on which every named column is finite.

    Inputs: tidy table; list of column names.
    Returns: boolean array, one entry per line, True = keep.
    """
    keep = numpy.ones(len(table), dtype=bool)
    for column_name in columns:
        _, finite = _finite_values(table, column_name)
        keep = numpy.logical_and(keep, finite)
    return keep


def is_set(table, column) -> numpy.ndarray:
    """Keep the lines on which a flag is set (finite and > 0.5).

    Inputs: tidy table; name of a flag column (number or boolean).
    Returns: boolean array, one entry per line, True = keep.
    """
    values, finite = _finite_values(table, column)
    with numpy.errstate(invalid="ignore"):
        above = values > 0.5
    return numpy.logical_and(finite, above)


def is_positive(table, column) -> numpy.ndarray:
    """Keep the lines on which the value is finite and greater than zero.

    Inputs: tidy table; column name.
    Returns: boolean array, one entry per line, True = keep.
    """
    values, finite = _finite_values(table, column)
    with numpy.errstate(invalid="ignore"):
        above = values > 0.0
    return numpy.logical_and(finite, above)


def absolute_below(table, column, bound) -> numpy.ndarray:
    """Keep the lines on which the value is finite and |value| < bound.

    Inputs: tidy table; column name; bound, a finite number > 0 in the
    plain unit of the column.
    Returns: boolean array, one entry per line, True = keep.
    """
    if isinstance(bound, bool) or not isinstance(bound, (int, float)):
        raise ValueError("the bound must be a positive number")
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("the bound must be a positive number")
    values, finite = _finite_values(table, column)
    with numpy.errstate(invalid="ignore"):
        below = numpy.abs(values) < bound
    return numpy.logical_and(finite, below)


def not_equal(table, column, value) -> numpy.ndarray:
    """Keep the lines on which the value differs from the given number.

    Inputs: tidy table; column name; the number.  A NaN differs from every
    number and is kept; a masked value is not kept.
    Returns: boolean array, one entry per line, True = keep.
    """
    values, masked = _column_values(table, column)
    different = values != value
    return numpy.logical_and(different, numpy.logical_not(masked))


def equal(table, column, value) -> numpy.ndarray:
    """Keep the lines on which the value equals the given number.

    Inputs: tidy table; column name; the number.  A masked value is not
    kept.
    Returns: boolean array, one entry per line, True = keep.
    """
    values, masked = _column_values(table, column)
    same = values == value
    return numpy.logical_and(same, numpy.logical_not(masked))


def combine_rules(table, rules):
    """Combine rules with a logical AND and report what each one removed.

    Inputs: tidy table; list of (rule_name, keep_array, reason), each array
    with one entry per line.
    Returns: (keep, MaskReport); keep is a boolean array, True = keep.
    """
    lines = len(table)
    keep = numpy.ones(lines, dtype=bool)
    report_rules = []
    for rule_name, keep_array, reason in rules:
        keep_array = numpy.asarray(keep_array, dtype=bool)
        if keep_array.shape != (lines,):
            raise ValueError(f"a rule does not have one entry per line: {rule_name}")
        removed_alone = int(numpy.count_nonzero(numpy.logical_not(keep_array)))
        keep_before = keep
        keep = numpy.logical_and(keep, keep_array)
        removed_in_order = int(numpy.count_nonzero(keep_before)) - int(
            numpy.count_nonzero(keep)
        )
        report_rules.append((rule_name, removed_alone, removed_in_order, reason))
    report = MaskReport(
        lines=lines,
        kept=int(numpy.count_nonzero(keep)),
        rules=tuple(report_rules),
    )
    return keep, report


def _rule_is_finite(table, columns, value):
    return is_finite(table, columns)


def _rule_is_set(table, columns, value):
    return is_set(table, columns[0])


def _rule_is_positive(table, columns, value):
    return is_positive(table, columns[0])


def _rule_absolute_below(table, columns, value):
    return absolute_below(table, columns[0], value)


def _rule_not_equal(table, columns, value):
    return not_equal(table, columns[0], value)


def _rule_equal(table, columns, value):
    return equal(table, columns[0], value)


# Every primitive rule by the name a preset file uses; each takes
# (table, columns, value).
_PRIMITIVES = {
    "is_finite": _rule_is_finite,
    "is_set": _rule_is_set,
    "is_positive": _rule_is_positive,
    "absolute_below": _rule_absolute_below,
    "not_equal": _rule_not_equal,
    "equal": _rule_equal,
}


def _check_plain_name(name) -> None:
    """Raise SpecificationError unless name is a plain file-name word."""
    if not isinstance(name, str) or _NAME_PATTERN.fullmatch(name) is None:
        raise SpecificationError("not a plain name")


def _rule_from_table(table: dict) -> MaskRule:
    """Validate one parsed [[preset.rule]] table and build its MaskRule."""
    rule_name = table.get("name", "?")
    if set(table.keys()) != _RULE_KEYS:
        raise SpecificationError(f"mask rule has wrong keys: {rule_name}")
    for key in ("name", "function", "reason", "page"):
        if not isinstance(table[key], str):
            raise SpecificationError(f"mask rule has a value of the wrong type: {rule_name}")
    value = table["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecificationError(f"mask rule has a value of the wrong type: {rule_name}")
    columns_list = table["columns"]
    if not isinstance(columns_list, list):
        raise SpecificationError(f"mask rule has a value of the wrong type: {rule_name}")
    for column_name in columns_list:
        if not isinstance(column_name, str):
            raise SpecificationError(f"mask rule has a value of the wrong type: {rule_name}")
    function_name = table["function"]
    if function_name not in _PRIMITIVES:
        raise SpecificationError(f"unknown mask function: {function_name}")
    if function_name == "is_finite":
        columns_ok = len(columns_list) >= 1
    else:
        columns_ok = len(columns_list) == 1
    if not columns_ok:
        raise SpecificationError(f"mask rule has the wrong number of columns: {rule_name}")
    return MaskRule(
        name=table["name"],
        function=function_name,
        columns=tuple(columns_list),
        value=float(value),
        reason=table["reason"],
        page=table["page"],
    )


def _presets_from_parsed(parsed: dict, product_name, release_name) -> dict:
    """Validate a parsed mask file and build its presets.

    Inputs: the parsed TOML dict; the product and release the file must
    belong to (None skips that check).
    Returns: dict of preset name -> tuple of MaskRule, in file order.
    """
    if product_name is not None:
        if parsed.get("product") != product_name:
            raise SpecificationError("mask file is for another product")
    if release_name is not None:
        if parsed.get("release") != release_name:
            raise SpecificationError("mask file is for another release")
    presets = {}
    for preset_table in parsed.get("preset", []):
        preset_name = preset_table.get("name", "?")
        if set(preset_table.keys()) != _PRESET_KEYS:
            raise SpecificationError(f"mask preset has wrong keys: {preset_name}")
        if preset_name in presets:
            raise SpecificationError(f"duplicate mask preset name: {preset_name}")
        rules = []
        seen_rule_names = set()
        for rule_table in preset_table["rule"]:
            rule = _rule_from_table(rule_table)
            if rule.name in seen_rule_names:
                raise SpecificationError(f"duplicate mask rule name: {rule.name}")
            seen_rule_names.add(rule.name)
            rules.append(rule)
        presets[preset_name] = tuple(rules)
    return presets


def _load_mask_file(path: Path, product_name=None, release_name=None) -> dict:
    """Parse and validate one mask file from disk.

    Inputs: path of a TOML file; optionally the product and release it must
    belong to.
    Returns: dict of preset name -> tuple of MaskRule.
    """
    with open(path, "rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("mask file is not valid TOML") from None
    return _presets_from_parsed(parsed, product_name, release_name)


def _packaged_presets(product_name: str, release_name: str) -> dict:
    """Return the presets of the packaged mask file of a product and release."""
    _check_plain_name(product_name)
    _check_plain_name(release_name)
    set_name = products.specification_set(release_name)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    packaged = specs_directory / f"masks_{set_name}" / f"{product_name}.toml"
    if not packaged.is_file():
        raise SpecificationError(f"no mask specification: {product_name}")
    with packaged.open("rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("mask file is not valid TOML") from None
    return _presets_from_parsed(parsed, product_name, set_name)


def preset_names(product_name: str, release_name: str) -> list[str]:
    """List the mask presets of one product and release.

    Inputs: product name such as "epoch_astrometry"; release name such as
    "DR4".
    Returns: list of preset names, in file order.
    Raises SpecificationError if there is no mask file.
    """
    return list(_packaged_presets(product_name, release_name).keys())


def apply_preset(table, product_name: str, release_name: str, preset_name: str):
    """Evaluate the rules of a preset on a tidy table, in file order.

    Inputs: tidy table; product name; release name; preset name.
    Returns: (keep, MaskReport); keep is a boolean array, one entry per
    line, True = keep.  The table is not changed.
    Raises SpecificationError for a missing file or an unknown preset.
    """
    presets = _packaged_presets(product_name, release_name)
    if preset_name not in presets:
        raise SpecificationError(f"unknown mask preset: {preset_name}")
    rules = []
    for rule in presets[preset_name]:
        keep_array = _PRIMITIVES[rule.function](table, list(rule.columns), rule.value)
        rules.append((rule.name, keep_array, rule.reason))
    return combine_rules(table, rules)
