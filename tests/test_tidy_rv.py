"""Tests of gaia_io.tidy for epoch radial velocities, on synthetic tables built from the real column records."""

import dataclasses
from pathlib import Path

import astropy.table
import astropy.units
import numpy
import pytest

import gaia_io.flagbits
import gaia_io.tidy
from gaia_io import units
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.flagbits import FlagBit, FlagSpec, flag_specs
from gaia_io.tidy import TidyRecord, convert_per_row, epoch_astrometry, epoch_rv_single

_PRODUCT = "epoch_rv_single"
_ASTROMETRY_PRODUCT = "epoch_astrometry"
_RELEASE = "DR4_RC3"
_SEED = 20261122
_ROWS = 8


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
def spec():
    return flag_specs(_PRODUCT, _RELEASE)[0]


def _bit_by_name(spec, name):
    return [flag_bit for flag_bit in spec.bits if flag_bit.name == name][0]


@pytest.fixture
def planted(spec):
    """Return {row: (bit names planted)} for a few rows."""
    first_name = spec.bits[0].name
    second_name = spec.bits[5].name
    return {1: (first_name,), 3: (first_name, second_name), 6: (second_name,)}


@pytest.fixture
def table(records, spec, planted):
    rng = numpy.random.default_rng(_SEED)
    synthetic = _synthetic_table(records, _ROWS, rng)
    reason_values = numpy.zeros(_ROWS, dtype=numpy.int64)
    for row, names in planted.items():
        for name in names:
            flag_bit = _bit_by_name(spec, name)
            reason_values[row] |= numpy.int64(1) << (flag_bit.bit - spec.bit_offset)
    synthetic[spec.column] = reason_values
    return synthetic


def _same_cells(table_a, table_b, name):
    assert len(table_a) == len(table_b)
    for row in range(len(table_a)):
        numpy.testing.assert_array_equal(
            numpy.asarray(table_a[name][row]), numpy.asarray(table_b[name][row])
        )


def test_rows_and_archive_columns_are_unchanged(table, records):
    tidy_table, _ = epoch_rv_single(table, _RELEASE)
    assert len(tidy_table) == _ROWS
    assert tidy_table.colnames[: len(records)] == [record.name for record in records]
    for record in records:
        _same_cells(tidy_table, table, record.name)
        assert tidy_table[record.name].dtype == table[record.name].dtype


def test_input_table_is_unchanged(table):
    table_before = table.copy(copy_data=True)
    epoch_rv_single(table, _RELEASE)
    assert table.colnames == table_before.colnames
    for name in table.colnames:
        _same_cells(table, table_before, name)


def test_time_matches_the_astropy_conversion(table, records):
    tidy_table, _ = epoch_rv_single(table, _RELEASE)
    time_record = [record for record in records if record.tidy_name == "time"][0]
    expected = (
        numpy.asarray(table[time_record.name]) * units.parse_file_unit(time_record.unit_in_file)
    ).to(astropy.units.Unit(time_record.tidy_unit))
    numpy.testing.assert_allclose(numpy.asarray(tidy_table["time"]), expected.value)
    assert tidy_table["time"].unit == astropy.units.Unit(time_record.tidy_unit)


def test_one_boolean_column_per_bit_true_exactly_where_planted(table, spec, planted):
    tidy_table, _ = epoch_rv_single(table, _RELEASE)
    for flag_bit in spec.bits:
        column_name = f"{spec.prefix}_{flag_bit.name}"
        assert tidy_table[column_name].dtype == bool
        expected = [flag_bit.name in planted.get(row, ()) for row in range(_ROWS)]
        assert numpy.asarray(tidy_table[column_name]).tolist() == expected
    # Added columns come in specification order, then the unknown-bit column
    # (the transit_id parts follow them).
    expected_names = [f"{spec.prefix}_{flag_bit.name}" for flag_bit in spec.bits]
    expected_names.append(f"{spec.prefix}_unknown_bit")
    first_position = tidy_table.colnames.index(expected_names[0])
    added_names = tidy_table.colnames[first_position : first_position + len(expected_names)]
    assert added_names == expected_names


def test_unknown_bit_is_flagged_and_counted(table, spec):
    listed_numbers = [flag_bit.bit for flag_bit in spec.bits]
    free_bit = [number for number in range(2, 60) if number not in listed_numbers][0]
    table[spec.column][2] |= numpy.int64(1) << (free_bit - spec.bit_offset)
    tidy_table, tidy_record = epoch_rv_single(table, _RELEASE)
    unknown_column = f"{spec.prefix}_unknown_bit"
    assert numpy.asarray(tidy_table[unknown_column]).tolist() == [row == 2 for row in range(_ROWS)]
    assert tidy_record.decoded_flags == ((spec.column, len(spec.bits), 1),)


def test_missing_flag_column_raises(table, records, spec):
    changed_spec = dataclasses.replace(spec, column="a_column_that_is_absent")
    with pytest.raises(SpecificationError, match="a_column_that_is_absent"):
        convert_per_row(table, records, (changed_spec,), _PRODUCT, _RELEASE)


def test_tidy_column_collision_raises(table, records):
    time_record = [record for record in records if record.tidy_name == "time"][0]
    existing_name = records[0].name
    changed_record = dataclasses.replace(time_record, tidy_name=existing_name)
    changed_records = tuple(
        changed_record if record.name == time_record.name else record for record in records
    )
    with pytest.raises(SpecificationError, match=existing_name):
        convert_per_row(table, changed_records, (), _PRODUCT, _RELEASE)


def test_flag_column_collision_raises(table, records):
    reason_spec = flag_specs(_PRODUCT, _RELEASE)[0]
    # A bit column named <prefix>_<name> that equals an existing archive column.
    existing_name = records[0].name
    prefix, _, bit_name = existing_name.partition("_")
    colliding_spec = FlagSpec(
        column=reason_spec.column,
        prefix=prefix,
        page="",
        bit_offset=0,
        bits=(FlagBit(bit=1, name=bit_name, meaning="m"),),
    )
    with pytest.raises(SpecificationError, match=existing_name):
        convert_per_row(table, records, (colliding_spec,), _PRODUCT, _RELEASE)
    # The same flag spec given twice repeats its own added column names.
    with pytest.raises(SpecificationError, match="would replace"):
        convert_per_row(table, records, (reason_spec, reason_spec), _PRODUCT, _RELEASE)


def test_converting_a_non_per_transit_column_raises(table, records):
    array_record = [record for record in records if record.kind == "other"][0]
    changed_record = dataclasses.replace(array_record, tidy_name="a_new_name", tidy_unit="d")
    changed_records = tuple(
        changed_record if record.name == array_record.name else record for record in records
    )
    with pytest.raises(SpecificationError, match="only a per-transit column"):
        convert_per_row(table, changed_records, (), _PRODUCT, _RELEASE)


def test_table_that_does_not_match_raises(table):
    table["an_extra_column"] = numpy.zeros(len(table))
    with pytest.raises(SpecificationError, match="an_extra_column"):
        epoch_rv_single(table, _RELEASE)


def test_tidy_record_fields(table, spec):
    _, tidy_record = epoch_rv_single(table, _RELEASE)
    assert tidy_record.product == _PRODUCT
    assert tidy_record.release == _RELEASE
    assert tidy_record.rows_in == _ROWS
    assert tidy_record.slots_per_row == 1
    assert tidy_record.lines_out == _ROWS
    assert len(tidy_record.conversions) == 1
    assert tidy_record.conversions[0][3] == "time"
    assert tidy_record.non_finite == {"time": 0}
    assert tidy_record.asserted_units == ()
    assert tidy_record.decoded_flags == ((spec.column, len(spec.bits), 0),)


def test_tidy_record_can_still_be_built_without_decoded_flags():
    tidy_record = TidyRecord("p", "r", 1, 1, 1, (), (), (), {})
    assert tidy_record.decoded_flags == ()


def test_sources_hold_no_typed_in_data_model_facts():
    for module in (gaia_io.tidy, gaia_io.flagbits):
        source_text = Path(module.__file__).read_text()
        for forbidden_text in ["rv_invalid", "radial_velocity", "obs_time", "86400"]:
            assert forbidden_text not in source_text


def test_unpack_per_slot_still_works_for_epoch_astrometry():
    astrometry_records = columns(_ASTROMETRY_PRODUCT, _RELEASE)
    rng = numpy.random.default_rng(_SEED)
    astrometry_table = _synthetic_table(astrometry_records, 3, rng)
    tidy_table, tidy_record = epoch_astrometry(astrometry_table, _RELEASE)
    assert tidy_record.lines_out == 3 * 10
    assert len(tidy_table) == 3 * 10
    assert tidy_record.decoded_flags == ()
