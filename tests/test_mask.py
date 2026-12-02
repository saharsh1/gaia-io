"""Tests of gaia_io.mask on small hand-built tidy-like tables."""

import importlib.resources
from pathlib import Path

import astropy.table
import astropy.units
import numpy
import pytest

import gaia_io.mask
from gaia_io import flagbits, products, transitid
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.mask import (
    MaskReport,
    _load_mask_file,
    absolute_below,
    apply_preset,
    combine_rules,
    equal,
    is_finite,
    is_positive,
    is_set,
    not_equal,
    preset_names,
)

_PRODUCT = "epoch_astrometry"
_RELEASE = "DR4_RC3"
_PRESET = "as_gaia_orbits"
_LINES = 12


def _tidy_like_table():
    """Return a 12-line table; lines 0-5 each break at least one rule.

    Line 0: flag 0.  Line 1: Sky Mapper slot.  Line 2: NaN time.
    Line 3: zero error.  Line 4: position 5e6.  Line 5: flag 0 and Sky Mapper.
    Lines 6-11 are good.
    """
    table = astropy.table.Table()
    flag = numpy.ones(_LINES)
    flag[0] = 0.0
    flag[5] = 0.0
    ccd_index = numpy.arange(_LINES) % 9 + 1
    ccd_index[1] = 0
    ccd_index[5] = 0
    time = numpy.linspace(1.0, 2.0, _LINES)
    time[2] = numpy.nan
    scan_angle = numpy.linspace(0.1, 0.9, _LINES)
    position = numpy.linspace(-5.0, 5.0, _LINES)
    position[4] = 5.0e6
    error = numpy.full(_LINES, 0.2)
    error[3] = 0.0
    table["used_by_agis_al"] = flag
    table["ccd_index"] = ccd_index
    table["time"] = time
    table["scan_angle"] = scan_angle
    table["centroid_pos_al"] = position
    table["centroid_pos_error_al"] = error
    return table


def _tables_equal(first, second):
    assert first.colnames == second.colnames
    for name in first.colnames:
        numpy.testing.assert_array_equal(numpy.asarray(first[name]), numpy.asarray(second[name]))


def test_is_finite_on_plain_quantity_and_masked_columns():
    table = astropy.table.Table()
    table["a"] = [1.0, numpy.nan, 3.0, numpy.inf]
    table["b"] = astropy.table.MaskedColumn([1.0, 2.0, 3.0, 4.0], mask=[False, False, True, False])
    table["q"] = [1.0, 2.0, 3.0, 4.0] * astropy.units.mas
    numpy.testing.assert_array_equal(is_finite(table, ["a"]), [True, False, True, False])
    numpy.testing.assert_array_equal(is_finite(table, ["b"]), [True, True, False, True])
    numpy.testing.assert_array_equal(is_finite(table, ["q"]), [True, True, True, True])
    numpy.testing.assert_array_equal(is_finite(table, ["a", "b"]), [True, False, False, False])


def test_is_set_on_numbers_booleans_and_masked():
    table = astropy.table.Table()
    table["number"] = [0.0, 1.0, numpy.nan, 2.0]
    table["flag"] = [True, False, True, False]
    table["masked"] = astropy.table.MaskedColumn([1.0, 1.0, 0.0, 1.0], mask=[False, True, False, False])
    numpy.testing.assert_array_equal(is_set(table, "number"), [False, True, False, True])
    numpy.testing.assert_array_equal(is_set(table, "flag"), [True, False, True, False])
    numpy.testing.assert_array_equal(is_set(table, "masked"), [True, False, False, True])


def test_is_positive():
    table = astropy.table.Table()
    table["x"] = [-1.0, 0.0, 0.5, numpy.nan] * astropy.units.mas
    numpy.testing.assert_array_equal(is_positive(table, "x"), [False, False, True, False])


def test_absolute_below():
    table = astropy.table.Table()
    table["x"] = [-3.0, 3.0, 1.0, numpy.nan, 2.0]
    numpy.testing.assert_array_equal(
        absolute_below(table, "x", 2.5), [False, False, True, False, True]
    )


def test_equal_and_not_equal():
    table = astropy.table.Table()
    table["x"] = astropy.table.MaskedColumn([0, 1, 2, 0], mask=[False, False, False, True])
    numpy.testing.assert_array_equal(equal(table, "x", 0), [True, False, False, False])
    numpy.testing.assert_array_equal(not_equal(table, "x", 0), [False, True, True, False])


def test_missing_column_raises():
    table = astropy.table.Table()
    table["x"] = [1.0]
    for call in (
        lambda: is_finite(table, ["nope"]),
        lambda: is_set(table, "nope"),
        lambda: is_positive(table, "nope"),
        lambda: absolute_below(table, "nope", 1.0),
        lambda: equal(table, "nope", 1.0),
        lambda: not_equal(table, "nope", 1.0),
    ):
        with pytest.raises(SpecificationError, match="the table has no such column: nope"):
            call()


@pytest.mark.parametrize("bound", [0.0, -1.0, numpy.nan, numpy.inf, "a", None, True])
def test_bad_bound_raises(bound):
    table = astropy.table.Table()
    table["x"] = [1.0]
    with pytest.raises(ValueError, match="the bound must be a positive number"):
        absolute_below(table, "x", bound)


def test_combine_rules_and_report():
    table = astropy.table.Table()
    table["x"] = numpy.zeros(4)
    rule_a = ("a", numpy.array([True, True, False, False]), "reason a")
    rule_b = ("b", numpy.array([True, False, False, True]), "reason b")
    keep, report = combine_rules(table, [rule_a, rule_b])
    numpy.testing.assert_array_equal(keep, [True, False, False, False])
    assert isinstance(report, MaskReport)
    assert report.lines == 4
    assert report.kept == 1
    assert report.rules == (("a", 2, 2, "reason a"), ("b", 2, 1, "reason b"))
    removed_in_order = sum(entry[2] for entry in report.rules)
    assert report.kept + removed_in_order == report.lines


def test_combine_rules_with_no_rules_keeps_everything():
    table = astropy.table.Table()
    table["x"] = numpy.zeros(3)
    keep, report = combine_rules(table, [])
    assert keep.all()
    assert report.kept == 3
    assert report.rules == ()


def test_combine_rules_wrong_length_raises():
    table = astropy.table.Table()
    table["x"] = numpy.zeros(4)
    with pytest.raises(ValueError, match="a rule does not have one entry per line: short"):
        combine_rules(table, [("short", numpy.array([True, True]), "r")])


def test_apply_preset_keeps_the_expected_lines():
    table = _tidy_like_table()
    keep, report = apply_preset(table, _PRODUCT, _RELEASE, _PRESET)
    expected = numpy.array([False] * 6 + [True] * 6)
    numpy.testing.assert_array_equal(keep, expected)
    assert report.lines == _LINES
    assert report.kept == 6
    names = [entry[0] for entry in report.rules]
    assert names == [
        "used_by_agis",
        "not_sky_mapper",
        "finite",
        "positive_error",
        "not_gross_outlier",
    ]
    removed_alone = [entry[1] for entry in report.rules]
    removed_in_order = [entry[2] for entry in report.rules]
    assert removed_alone == [2, 2, 1, 1, 1]
    assert removed_in_order == [2, 1, 1, 1, 1]
    assert report.kept + sum(removed_in_order) == report.lines
    reasons = [entry[3] for entry in report.rules]
    assert reasons[0].startswith("Keep the CCD measurements")
    assert all(len(reason) > 0 for reason in reasons)


def test_calls_do_not_change_the_table():
    table = _tidy_like_table()
    copy = table.copy(copy_data=True)
    apply_preset(table, _PRODUCT, _RELEASE, _PRESET)
    is_finite(table, ["time"])
    is_set(table, "used_by_agis_al")
    is_positive(table, "centroid_pos_error_al")
    absolute_below(table, "centroid_pos_al", 10.0)
    equal(table, "ccd_index", 0)
    not_equal(table, "ccd_index", 0)
    combine_rules(table, [("a", numpy.ones(len(table), dtype=bool), "r")])
    _tables_equal(table, copy)


def test_preset_names_lists_as_gaia_orbits():
    assert _PRESET in preset_names(_PRODUCT, _RELEASE)


def test_unknown_preset_and_missing_file_raise():
    table = _tidy_like_table()
    with pytest.raises(SpecificationError, match="unknown mask preset: nope"):
        apply_preset(table, _PRODUCT, _RELEASE, "nope")
    with pytest.raises(SpecificationError, match="no mask specification: no_such_product"):
        preset_names("no_such_product", _RELEASE)
    with pytest.raises(SpecificationError):
        preset_names("../bad", _RELEASE)


_GOOD_RULE = """
[[preset.rule]]
name = "r1"
function = "is_set"
columns = ["x"]
value = 0.0
reason = "why"
page = ""
"""

_GOOD_HEADER = """
product = "epoch_astrometry"
release = "DR4_RC3"

[[preset]]
name = "p1"
description = "d"
"""


def _write(tmp_path, text):
    path = tmp_path / "masks.toml"
    path.write_text(text)
    return path


def test_good_file_loads(tmp_path):
    presets = _load_mask_file(_write(tmp_path, _GOOD_HEADER + _GOOD_RULE), _PRODUCT, _RELEASE)
    assert list(presets.keys()) == ["p1"]
    assert presets["p1"][0].name == "r1"
    assert presets["p1"][0].columns == ("x",)


def _bad_rule(**changes):
    fields = {
        "name": '"r1"',
        "function": '"is_set"',
        "columns": '["x"]',
        "value": "0.0",
        "reason": '"why"',
        "page": '""',
    }
    fields.update(changes)
    lines = ["[[preset.rule]]"]
    for key, text in fields.items():
        if text is not None:
            lines.append(f"{key} = {text}")
    return "\n" + "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "text, message",
    [
        (_GOOD_HEADER + _bad_rule(function='"shout"'), "unknown mask function: shout"),
        (_GOOD_HEADER + _bad_rule(page=None), "mask rule has wrong keys: r1"),
        (_GOOD_HEADER + _bad_rule(columns='["x", "y"]'), "wrong number of columns: r1"),
        (_GOOD_HEADER + _bad_rule(columns="[]"), "wrong number of columns: r1"),
        (
            _GOOD_HEADER + _bad_rule(function='"is_finite"', columns="[]"),
            "wrong number of columns: r1",
        ),
        (_GOOD_HEADER + _bad_rule(value='"zero"'), "wrong type: r1"),
        (_GOOD_HEADER + _GOOD_RULE + _GOOD_RULE, "duplicate mask rule name: r1"),
        (
            _GOOD_HEADER + _GOOD_RULE + '\n[[preset]]\nname = "p1"\ndescription = "d"\n' + _GOOD_RULE,
            "duplicate mask preset name: p1",
        ),
        ("this is not toml [", "not valid TOML"),
    ],
)
def test_validation_errors(tmp_path, text, message):
    with pytest.raises(SpecificationError, match=message):
        _load_mask_file(_write(tmp_path, text))


def test_file_for_another_product_or_release_raises(tmp_path):
    path = _write(tmp_path, _GOOD_HEADER + _GOOD_RULE)
    with pytest.raises(SpecificationError, match="another product"):
        _load_mask_file(path, "other_product", _RELEASE)
    with pytest.raises(SpecificationError, match="another release"):
        _load_mask_file(path, _PRODUCT, "other_release")


def test_mask_source_has_no_typed_in_data_model_facts():
    source_text = Path(gaia_io.mask.__file__).read_text()
    for forbidden_text in ["used_by_agis", "centroid", "ccd_index", "1e6", "1000000"]:
        assert forbidden_text not in source_text


def test_every_packaged_mask_file_is_consistent_with_the_columns():
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    index_columns = {"transit_index", "ccd_index"}
    checked = 0
    for release_directory in specs_directory.iterdir():
        if not release_directory.name.startswith("masks_"):
            continue
        release_name = release_directory.name[len("masks_"):]
        for mask_file in release_directory.iterdir():
            if not mask_file.name.endswith(".toml"):
                continue
            product_name = mask_file.name[: -len(".toml")]
            presets = _load_mask_file(Path(str(mask_file)), product_name, release_name)
            assert product_name in products.product_names()
            records = columns(product_name, release_name)
            known = set(index_columns)
            for record in records:
                known.add(record.name)
                if record.tidy_name:
                    known.add(record.tidy_name)
            # Columns that tidy adds by decoding: flag bits and fields, and
            # the parts of transit_id.
            for flag_spec in flagbits.flag_specs(product_name, release_name):
                for entry in flag_spec.bits + flag_spec.fields:
                    known.add(f"{flag_spec.prefix}_{entry.name}")
                known.add(f"{flag_spec.prefix}_unknown_bit")
            transit_spec = transitid.transit_id_spec(release_name)
            if transit_spec is not None and product_name in transit_spec.products:
                for part in transit_spec.parts:
                    known.add(part.added_column)
            for rules in presets.values():
                for rule in rules:
                    for column_name in rule.columns:
                        assert column_name in known
            checked += 1
    assert checked >= 1
