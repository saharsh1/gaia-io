"""Tests of gaia_io.tidy for epoch astrometry, on synthetic tables built from the real column records."""

import dataclasses
from pathlib import Path

import astropy.table
import astropy.units
import numpy
import pytest

import gaia_io.tidy
from gaia_io import units
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.tidy import epoch_astrometry, unpack_per_slot

_PRODUCT = "epoch_astrometry"
_RELEASE = "DR4_RC3"
_SEED = 20261121
_ROWS = 7
_SLOTS = 10


def _random_values(dtype_name, size, rng):
    """Return random values of the given numpy dtype name, shape (size,)."""
    dtype = numpy.dtype(dtype_name)
    if dtype.kind == "b":
        return rng.integers(0, 2, size=size).astype(dtype)
    if dtype.kind in "iu":
        return rng.integers(0, 5, size=size).astype(dtype)
    return rng.normal(size=size).astype(dtype)


def _synthetic_table(column_records, rows, rng):
    """Build an astropy Table with the columns, kinds and dtypes of the records.

    per_transit: 1-D array of shape (rows,).  per_ccd: object array of shape
    (rows,) whose cells are arrays of length length_max.  other: object array
    of empty arrays.
    """
    table = astropy.table.Table()
    for record in column_records:
        if record.kind == "per_transit":
            column_data = _random_values(record.element_type, rows, rng)
        elif record.kind == "per_ccd":
            column_data = numpy.empty(rows, dtype=object)
            for row in range(rows):
                column_data[row] = _random_values(record.element_type, record.length_max, rng)
        else:
            column_data = numpy.empty(rows, dtype=object)
            for row in range(rows):
                column_data[row] = numpy.array([])
        table[record.name] = column_data
        file_unit = units.parse_file_unit(record.unit_in_file)
        if file_unit is not None:
            table[record.name].unit = file_unit
    return table


@pytest.fixture
def records():
    return columns(_PRODUCT, _RELEASE)


@pytest.fixture
def table(records):
    rng = numpy.random.default_rng(_SEED)
    return _synthetic_table(records, _ROWS, rng)


def _records_with_tidy_name(records, tidy_name):
    matches = [record for record in records if record.tidy_name == tidy_name]
    assert len(matches) == 1
    return matches[0]


def test_line_count_and_indices(table):
    tidy_table, tidy_record = epoch_astrometry(table, _RELEASE)
    assert len(tidy_table) == _ROWS * _SLOTS
    expected_transit_index = numpy.repeat(numpy.arange(_ROWS), _SLOTS)
    expected_ccd_index = numpy.tile(numpy.arange(_SLOTS), _ROWS)
    numpy.testing.assert_array_equal(tidy_table["transit_index"], expected_transit_index)
    numpy.testing.assert_array_equal(tidy_table["ccd_index"], expected_ccd_index)
    assert tidy_table["transit_index"].dtype == numpy.int64
    assert tidy_table["ccd_index"].dtype == numpy.int64


def test_archive_columns_stay_and_tidy_columns_are_added(table, records):
    tidy_table, _ = epoch_astrometry(table, _RELEASE)
    for record in records:
        assert record.name in tidy_table.colnames
    assert "time" in tidy_table.colnames
    assert "scan_angle" in tidy_table.colnames


def test_per_transit_values_repeat_on_the_lines_of_their_transit(table, records):
    tidy_table, _ = epoch_astrometry(table, _RELEASE)
    per_transit_records = [record for record in records if record.kind == "per_transit"]
    for record in per_transit_records[:2]:
        for transit in range(_ROWS):
            lines = tidy_table[record.name][transit * _SLOTS : (transit + 1) * _SLOTS]
            assert numpy.all(numpy.asarray(lines) == table[record.name][transit])
        assert tidy_table[record.name].dtype == table[record.name].dtype


def test_per_ccd_values_are_unpacked_in_row_major_order(table, records):
    tidy_table, _ = epoch_astrometry(table, _RELEASE)
    per_ccd_records = [record for record in records if record.kind == "per_ccd"]
    assert len(per_ccd_records) > 0
    for record in per_ccd_records:
        for transit in range(_ROWS):
            for slot in range(_SLOTS):
                line = transit * _SLOTS + slot
                assert tidy_table[record.name][line] == table[record.name][transit][slot]
        assert tidy_table[record.name].dtype == numpy.dtype(record.element_type)


@pytest.mark.parametrize("tidy_name", ["time", "scan_angle"])
def test_converted_columns_match_astropy(table, records, tidy_name):
    tidy_table, _ = epoch_astrometry(table, _RELEASE)
    record = _records_with_tidy_name(records, tidy_name)
    source_values = numpy.asarray(tidy_table[record.name])
    expected = (source_values * units.parse_file_unit(record.unit_in_file)).to(
        astropy.units.Unit(record.tidy_unit)
    )
    numpy.testing.assert_allclose(numpy.asarray(tidy_table[tidy_name]), expected.value)
    assert tidy_table[tidy_name].unit == astropy.units.Unit(record.tidy_unit)


def test_input_table_is_unchanged(table):
    table_before = table.copy(copy_data=True)
    epoch_astrometry(table, _RELEASE)
    assert table.colnames == table_before.colnames
    assert len(table) == len(table_before)
    for name in table.colnames:
        for row in range(len(table)):
            numpy.testing.assert_array_equal(
                numpy.asarray(table[name][row]), numpy.asarray(table_before[name][row])
            )


def test_table_with_a_missing_column_raises(table):
    table.remove_column(table.colnames[0])
    with pytest.raises(SpecificationError):
        epoch_astrometry(table, _RELEASE)


def test_table_with_an_extra_column_raises(table):
    table["an_extra_column"] = numpy.zeros(len(table))
    with pytest.raises(SpecificationError, match="an_extra_column"):
        epoch_astrometry(table, _RELEASE)


def test_per_ccd_cell_of_the_wrong_length_raises(table, records):
    per_ccd_record = [record for record in records if record.kind == "per_ccd"][0]
    short_cell = table[per_ccd_record.name][2][:9]
    table[per_ccd_record.name][2] = short_cell
    with pytest.raises(SpecificationError):
        epoch_astrometry(table, _RELEASE)


def test_file_unit_that_differs_from_the_specification_raises(table, records):
    time_record = _records_with_tidy_name(records, "time")
    changed_record = dataclasses.replace(time_record, unit_in_file="s")
    changed_records = tuple(
        changed_record if record.name == time_record.name else record for record in records
    )
    with pytest.raises(SpecificationError, match=time_record.name):
        unpack_per_slot(table, changed_records, _PRODUCT, _RELEASE)


def test_empty_file_unit_is_asserted_by_the_specification(table, records):
    time_record = _records_with_tidy_name(records, "time")
    changed_record = dataclasses.replace(time_record, unit_in_file="")
    changed_records = tuple(
        changed_record if record.name == time_record.name else record for record in records
    )
    tidy_table, tidy_record = unpack_per_slot(table, changed_records, _PRODUCT, _RELEASE)
    assert time_record.name in tidy_record.asserted_units
    expected = (
        numpy.asarray(tidy_table[time_record.name]) * astropy.units.Unit(time_record.unit)
    ).to(astropy.units.Unit(time_record.tidy_unit))
    numpy.testing.assert_allclose(numpy.asarray(tidy_table["time"]), expected.value)


def test_tidy_record_counts(table, records):
    scan_record = _records_with_tidy_name(records, "scan_angle")
    table[scan_record.name][0][3] = numpy.nan
    tidy_table, tidy_record = epoch_astrometry(table, _RELEASE)
    assert tidy_record.product == _PRODUCT
    assert tidy_record.release == _RELEASE
    assert tidy_record.rows_in == _ROWS
    assert tidy_record.slots_per_row == _SLOTS
    assert tidy_record.lines_out == _ROWS * _SLOTS
    assert len(tidy_record.conversions) == 2
    assert tidy_record.non_finite["scan_angle"] == 1
    assert tidy_record.non_finite["time"] == 0
    assert tidy_record.asserted_units == ()


def test_zero_rows_give_zero_lines(records):
    rng = numpy.random.default_rng(_SEED)
    empty_table = _synthetic_table(records, 0, rng)
    tidy_table, tidy_record = epoch_astrometry(empty_table, _RELEASE)
    assert len(tidy_table) == 0
    assert tidy_record.rows_in == 0
    assert tidy_record.lines_out == 0
    assert tidy_record.slots_per_row == _SLOTS
    assert "time" in tidy_table.colnames


def test_tidy_source_has_no_typed_in_data_model_facts():
    source_text = Path(gaia_io.tidy.__file__).read_text()
    forbidden_texts = [
        "86400",
        "1e9",
        "obs_time",
        "scan_pos",
        "centroid",
        '"ns"',
        '"deg"',
    ]
    for forbidden_text in forbidden_texts:
        assert forbidden_text not in source_text
