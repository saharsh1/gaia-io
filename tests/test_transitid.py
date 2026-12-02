"""Tests of gaia_io.transitid: the parts of the transit identifier, and their place in tidy."""

import dataclasses
from pathlib import Path

import astropy.table
import astropy.units
import numpy
import pytest

import gaia_io.transitid
from gaia_io import units
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.tidy import epoch_astrometry, epoch_rv_single
from gaia_io.transitid import _load_transit_id_file, decode, not_allowed, transit_id_spec

_RELEASE = "DR4_RC3"
_SPEC = transit_id_spec(_RELEASE)


def _part(spec, added_column):
    """Return the TransitPart of the spec with this added column."""
    for part in spec.parts:
        if part.added_column == added_column:
            return part
    raise AssertionError(f"no such part: {added_column}")


def _identifier(time_units, field_bits, row, pixel):
    """Build a transit identifier from its parts, with the shifts of the packaged spec.

    Inputs: time in units of the time part, the two field-of-view bits, the
    CCD row, the AF1 pixel.
    Returns: a Python int.
    """
    time_part = _part(_SPEC, "transit_id_obmt")
    field_part = _part(_SPEC, "transit_id_field_of_view")
    row_part = _part(_SPEC, "transit_id_ccd_row")
    pixel_part = _part(_SPEC, "transit_id_af1_reference_pixel_ac")
    identifier = time_units << time_part.shift
    identifier = identifier | (field_bits << field_part.shift)
    identifier = identifier | (row << row_part.shift)
    identifier = identifier | (pixel << pixel_part.shift)
    return identifier


def test_packaged_spec_lists_the_four_parts_and_the_epoch_products():
    added_columns = [part.added_column for part in _SPEC.parts]
    assert added_columns == [
        "transit_id_obmt",
        "transit_id_field_of_view",
        "transit_id_ccd_row",
        "transit_id_af1_reference_pixel_ac",
    ]
    assert "epoch_image" in _SPEC.products
    assert "epoch_astrometry" in _SPEC.products
    assert _SPEC.erratum == "E003"


@pytest.mark.parametrize("product_name", _SPEC.products)
def test_every_listed_product_has_a_documented_transit_id_column(product_name):
    records = [record for record in columns(product_name, _RELEASE) if record.name == "transit_id"]
    assert len(records) == 1
    assert records[0].page.startswith("DR4-draft data model, p")
    assert records[0].meaning != ""


def test_decode_gives_each_part():
    identifier = _identifier(time_units=123456789, field_bits=1, row=5, pixel=1023)
    decoded = decode(numpy.array([identifier], dtype=numpy.int64), _SPEC)
    time_part = _part(_SPEC, "transit_id_obmt")
    assert decoded["transit_id_obmt"].tolist() == [time_part.scale * 123456789]
    assert decoded["transit_id_field_of_view"].tolist() == [2]
    assert decoded["transit_id_ccd_row"].tolist() == [5]
    assert decoded["transit_id_af1_reference_pixel_ac"].tolist() == [1023]
    for values in decoded.values():
        assert values.dtype == numpy.int64


def test_field_of_view_is_one_plus_the_masked_bits():
    # With the precedence of C, (1 + (id >> 15)) & 3 gives 0 for the bits 3;
    # the parenthesised reading gives 4.  The packaged spec allows only 1 and
    # 2, so the check uses a copy without that list.
    field_part = _part(_SPEC, "transit_id_field_of_view")
    open_field_part = dataclasses.replace(field_part, allowed=())
    open_spec = dataclasses.replace(_SPEC, parts=(open_field_part,))
    identifiers = numpy.array(
        [_identifier(7, 0, 1, 1), _identifier(7, 1, 1, 1), _identifier(7, 3, 1, 1)],
        dtype=numpy.int64,
    )
    decoded = decode(identifiers, open_spec)
    assert decoded["transit_id_field_of_view"].tolist() == [1, 2, 4]


@pytest.mark.parametrize("field_bits", [2, 3])
def test_a_field_of_view_outside_one_and_two_is_masked_in_that_part_only(field_bits):
    identifiers = numpy.array([_identifier(7, 0, 4, 9), _identifier(7, field_bits, 5, 10)])
    decoded = decode(identifiers, _SPEC)
    field_of_view = decoded["transit_id_field_of_view"]
    assert numpy.ma.getmaskarray(field_of_view).tolist() == [False, True]
    assert field_of_view[0] == 1
    # The other parts of the same line are returned.
    assert decoded["transit_id_ccd_row"].tolist() == [4, 5]
    assert decoded["transit_id_af1_reference_pixel_ac"].tolist() == [9, 10]
    assert not numpy.ma.isMaskedArray(decoded["transit_id_ccd_row"])
    outside = not_allowed(identifiers, _SPEC)
    assert list(outside.keys()) == ["transit_id_field_of_view", "transit_id_ccd_row"]
    assert outside["transit_id_field_of_view"].tolist() == [False, True]
    assert outside["transit_id_ccd_row"].tolist() == [False, False]


def test_a_ccd_row_of_zero_is_masked_in_that_part_only():
    # Three bits can hold 0, but the focal plane has the rows 1 to 7.
    identifiers = numpy.array([_identifier(7, 0, 0, 9), _identifier(7, 1, 7, 10)])
    decoded = decode(identifiers, _SPEC)
    assert numpy.ma.getmaskarray(decoded["transit_id_ccd_row"]).tolist() == [True, False]
    assert decoded["transit_id_ccd_row"][1] == 7
    assert decoded["transit_id_field_of_view"].tolist() == [1, 2]
    assert not_allowed(identifiers, _SPEC)["transit_id_ccd_row"].tolist() == [True, False]


def test_a_masked_identifier_is_not_counted_as_not_allowed():
    identifiers = numpy.ma.MaskedArray(
        [_identifier(7, 1, 2, 3), _identifier(7, 3, 1, 1)], mask=[False, True], dtype=numpy.int64
    )
    assert not_allowed(identifiers, _SPEC)["transit_id_field_of_view"].tolist() == [False, False]


def test_a_masked_identifier_is_masked_in_every_part_and_never_raises():
    bad_identifier = _identifier(7, 3, 1, 1)
    identifiers = numpy.ma.MaskedArray(
        [_identifier(7, 1, 2, 3), bad_identifier], mask=[False, True], dtype=numpy.int64
    )
    decoded = decode(identifiers, _SPEC)
    for values in decoded.values():
        assert numpy.ma.getmaskarray(values).tolist() == [False, True]
    assert decoded["transit_id_ccd_row"][0] == 2


def test_the_top_bit_does_not_spread_into_the_time():
    # A set top bit makes the int64 negative; a signed right shift would fill
    # the high bits of the time part with ones.
    identifier = numpy.array([_identifier(5, 0, 1, 1)], dtype=numpy.uint64)
    identifier = identifier | numpy.uint64(1 << 63)
    decoded = decode(identifier.astype(numpy.int64), _SPEC)
    time_part = _part(_SPEC, "transit_id_obmt")
    assert decoded["transit_id_obmt"].tolist() == [time_part.scale * 5]


def test_a_column_that_is_not_integer_raises():
    with pytest.raises(SpecificationError, match="not an integer column"):
        decode(numpy.array([1.0, 2.0]), _SPEC)


def _file_text(part_lines="", extra_part="", file_lines=""):
    """Return the text of a transit_id file with one part."""
    text = 'release = "R"\ncolumn = "transit_id"\npage = ""\nerratum = ""\n'
    text += 'products = ["p"]\n' + file_lines
    text += '\n[[part]]\nadded_column = "a"\nshift = 4\nmask = 0x0F\nscale = 1\n'
    text += 'offset = 0\nunit = ""\nallowed = []\nmeaning = "m"\n' + part_lines
    text += extra_part
    return text


def _load_text(tmp_path, text, **kwargs):
    path = tmp_path / "transit_id.toml"
    path.write_text(text)
    return _load_transit_id_file(path, **kwargs)


def test_a_valid_file_loads(tmp_path):
    spec = _load_text(tmp_path, _file_text())
    assert spec.products == ("p",)
    assert spec.parts[0].mask == 15


def test_a_file_for_another_release_raises(tmp_path):
    with pytest.raises(SpecificationError, match="another release"):
        _load_text(tmp_path, _file_text(), release_name="OTHER")


def test_an_unknown_part_key_raises(tmp_path):
    with pytest.raises(SpecificationError, match="wrong keys"):
        _load_text(tmp_path, _file_text(part_lines="extra = 1\n"))


def test_a_shift_outside_0_to_63_raises(tmp_path):
    text = _file_text().replace("shift = 4", "shift = 64")
    with pytest.raises(SpecificationError, match="shift outside"):
        _load_text(tmp_path, text)


def test_a_part_that_does_not_fit_in_64_bits_raises(tmp_path):
    text = _file_text().replace("mask = 0x0F", "mask = 0x7FFFFFFFFFFFFFFF").replace(
        "scale = 1", "scale = 2"
    )
    with pytest.raises(SpecificationError, match="does not fit"):
        _load_text(tmp_path, text)


def test_a_duplicate_part_raises(tmp_path):
    second = '\n[[part]]\nadded_column = "a"\nshift = 0\nmask = 1\nscale = 1\n'
    second += 'offset = 0\nunit = ""\nallowed = []\nmeaning = "m"\n'
    with pytest.raises(SpecificationError, match="duplicate"):
        _load_text(tmp_path, _file_text(extra_part=second))


def test_a_release_without_a_file_gives_none(monkeypatch):
    monkeypatch.setattr(gaia_io.transitid.products, "specification_set", lambda name: "NO_SUCH_SET")
    assert transit_id_spec("ANY") is None


def test_the_module_holds_no_shift_mask_or_unit():
    source_text = Path(gaia_io.transitid.__file__).read_text()
    for forbidden_text in ["204800", "0x", ">> 15", ">> 17", '"ns"', "field_of_view"]:
        assert forbidden_text not in source_text


def _synthetic_table(product_name, rows, rng):
    """Build a table with the columns, kinds, dtypes and units of a product (values 0 to 4).

    per_transit scalar: shape (rows,).  per_transit array and per_ccd: object
    cells of length length_max (at least 1).  other and per_sample: object
    cells of empty arrays.  The unit of the file is set where there is one.
    """
    table = astropy.table.Table()
    for record in columns(product_name, _RELEASE):
        try:
            dtype = numpy.dtype(record.element_type)
        except TypeError:
            dtype = numpy.dtype(numpy.float64)
        if record.kind == "per_transit" and record.cell == "scalar":
            column_data = rng.integers(0, 5, size=rows).astype(dtype)
        elif record.kind in ("per_transit", "per_ccd"):
            column_data = numpy.empty(rows, dtype=object)
            for row in range(rows):
                column_data[row] = rng.integers(0, 5, size=max(record.length_max, 1)).astype(dtype)
        else:
            column_data = numpy.empty(rows, dtype=object)
            for row in range(rows):
                column_data[row] = numpy.array([])
        table[record.name] = column_data
        file_unit = units.parse_file_unit(record.unit_in_file)
        if file_unit is not None:
            table[record.name].unit = file_unit
    return table


def test_tidy_adds_the_parts_to_a_per_row_product():
    rng = numpy.random.default_rng(20261129)
    table = _synthetic_table("epoch_rv_single", 4, rng)
    identifiers = [_identifier(11, 0, 3, 9), _identifier(12, 1, 4, 10)] * 2
    table["transit_id"] = numpy.array(identifiers, dtype=numpy.int64)
    tidy_table, tidy_record = epoch_rv_single(table, _RELEASE)
    assert tidy_record.transit_id_parts == tuple(part.added_column for part in _SPEC.parts)
    assert tidy_table["transit_id_field_of_view"].tolist() == [1, 2, 1, 2]
    assert tidy_table["transit_id_ccd_row"].tolist() == [3, 4, 3, 4]
    time_part = _part(_SPEC, "transit_id_obmt")
    assert tidy_table["transit_id_obmt"].unit == astropy.units.Unit(time_part.unit)
    assert "E003" in tidy_record.errata
    assert tidy_table.colnames[-len(_SPEC.parts) :] == list(tidy_record.transit_id_parts)


def test_tidy_repeats_the_parts_on_every_line_of_a_transit():
    rng = numpy.random.default_rng(20261130)
    table = _synthetic_table("epoch_astrometry", 3, rng)
    table["transit_id"] = numpy.array(
        [_identifier(1, 0, 2, 5), _identifier(2, 1, 6, 7), _identifier(3, 0, 7, 8)],
        dtype=numpy.int64,
    )
    tidy_table, tidy_record = epoch_astrometry(table, _RELEASE)
    slots = tidy_record.slots_per_row
    assert tidy_table["transit_id_field_of_view"].tolist() == [1] * slots + [2] * slots + [1] * slots
    assert tidy_table["transit_id_ccd_row"].tolist() == [2] * slots + [6] * slots + [7] * slots


def test_tidy_masks_and_counts_a_field_of_view_that_is_not_allowed():
    rng = numpy.random.default_rng(20261131)
    table = _synthetic_table("epoch_rv_single", 3, rng)
    table["transit_id"] = numpy.array(
        [_identifier(1, 0, 1, 1), _identifier(1, 2, 6, 1), _identifier(1, 1, 1, 1)]
    )
    tidy_table, tidy_record = epoch_rv_single(table, _RELEASE)
    assert len(tidy_table) == 3
    assert numpy.ma.getmaskarray(tidy_table["transit_id_field_of_view"]).tolist() == [False, True, False]
    assert tidy_table["transit_id_field_of_view"][0] == 1
    assert tidy_table["transit_id_field_of_view"][2] == 2
    assert tidy_table["transit_id_ccd_row"].tolist() == [1, 6, 1]
    assert tidy_record.transit_id_not_allowed == (
        ("transit_id_field_of_view", 1),
        ("transit_id_ccd_row", 0),
    )


def test_tidy_counts_zero_lines_when_every_field_of_view_is_allowed():
    rng = numpy.random.default_rng(20261132)
    table = _synthetic_table("epoch_rv_single", 2, rng)
    table["transit_id"] = numpy.array([_identifier(1, 0, 1, 1), _identifier(1, 1, 1, 1)])
    _, tidy_record = epoch_rv_single(table, _RELEASE)
    assert tidy_record.transit_id_not_allowed == (
        ("transit_id_field_of_view", 0),
        ("transit_id_ccd_row", 0),
    )
