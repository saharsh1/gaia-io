"""Tests of gaia_io.tidy for epoch spectra, on synthetic tables built from the real column records."""

import dataclasses
from pathlib import Path

import astropy.table
import astropy.units
import numpy
import pytest

import gaia_io.codes
import gaia_io.grids
import gaia_io.tidy
from gaia_io import mask, units
from gaia_io.codes import code_specs
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.grids import grid_specs, grid_values
from gaia_io.tidy import (
    TidyRecord,
    convert_per_row_sampled,
    epoch_astrometry,
    epoch_rv_single,
    epoch_spectrum_rvs,
)

_PRODUCT = "epoch_spectrum_rvs"
_RV_PRODUCT = "epoch_rv_single"
_ASTROMETRY_PRODUCT = "epoch_astrometry"
_RELEASE = "DR4_RC3"
_SEED = 20261122
_ROWS = 8


def _random_values(dtype_name, shape, rng):
    """Return random values of the given numpy dtype name and shape."""
    dtype = numpy.dtype(dtype_name)
    if dtype.kind == "b":
        return rng.integers(0, 2, size=shape).astype(dtype)
    if dtype.kind in "iu":
        return rng.integers(0, 5, size=shape).astype(dtype)
    return rng.normal(size=shape).astype(dtype)


def _synthetic_table(column_records, rows, rng):
    """Build an astropy Table with the columns, kinds and dtypes of the records.

    per_transit: array of shape (rows,).  per_sample: array of shape
    (rows, length_max).  per_ccd: object array of shape (rows,) whose cells
    have length length_max.  other: object array of empty arrays.
    """
    table = astropy.table.Table()
    for record in column_records:
        if record.kind == "per_transit":
            column_data = _random_values(record.element_type, rows, rng)
        elif record.kind == "per_sample":
            column_data = _random_values(record.element_type, (rows, record.length_max), rng)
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


def _same_cells(table_a, table_b, name):
    assert len(table_a) == len(table_b)
    for row in range(len(table_a)):
        numpy.testing.assert_array_equal(
            numpy.asarray(table_a[name][row]), numpy.asarray(table_b[name][row])
        )


@pytest.fixture
def records():
    return columns(_PRODUCT, _RELEASE)


@pytest.fixture
def grid_spec():
    return grid_specs(_PRODUCT, _RELEASE)[0]


@pytest.fixture
def code_spec():
    return code_specs(_PRODUCT, _RELEASE)[0]


# Codes planted in the rows; 7 is not in the specification.
_PLANTED_CODES = [3, 3, 0, 2, 3, 4, 7, 3]
_PLANTED_NAMES = [
    "divided_by_median",
    "divided_by_median",
    "not_normalised",
    "spurious_flux",
    "divided_by_median",
    "negative_median_not_normalised",
    "unknown",
    "divided_by_median",
]
_CONTAMINATED_ROW = 1


@pytest.fixture
def table(records, code_spec):
    rng = numpy.random.default_rng(_SEED)
    synthetic = _synthetic_table(records, _ROWS, rng)
    synthetic[code_spec.column] = numpy.array(_PLANTED_CODES, dtype=numpy.int16)
    contaminated = numpy.zeros(_ROWS, dtype=bool)
    contaminated[_CONTAMINATED_ROW] = True
    synthetic["is_contaminated"] = contaminated
    return synthetic


def test_rows_and_archive_columns_are_unchanged(table, records):
    tidy_table, _ = epoch_spectrum_rvs(table, _RELEASE)
    assert len(tidy_table) == _ROWS
    assert tidy_table.colnames[: len(records)] == [record.name for record in records]
    for record in records:
        _same_cells(tidy_table, table, record.name)
        assert tidy_table[record.name].dtype == table[record.name].dtype


def test_input_table_is_unchanged(table):
    table_before = table.copy(copy_data=True)
    epoch_spectrum_rvs(table, _RELEASE)
    assert table.colnames == table_before.colnames
    for name in table.colnames:
        _same_cells(table, table_before, name)


def test_time_is_added(table, records):
    tidy_table, tidy_record = epoch_spectrum_rvs(table, _RELEASE)
    time_record = [record for record in records if record.tidy_name == "time"][0]
    expected = (
        numpy.asarray(table[time_record.name]) * units.parse_file_unit(time_record.unit_in_file)
    ).to(astropy.units.Unit(time_record.tidy_unit))
    numpy.testing.assert_allclose(numpy.asarray(tidy_table["time"]), expected.value)
    assert tidy_table["time"].unit == astropy.units.Unit(time_record.tidy_unit)
    assert tidy_record.conversions[0][3] == "time"


def test_wavelength_is_a_2d_column_equal_to_the_grid(table, grid_spec):
    tidy_table, tidy_record = epoch_spectrum_rvs(table, _RELEASE)
    wavelength = tidy_table[grid_spec.name]
    assert wavelength.shape == (_ROWS, grid_spec.count)
    assert wavelength.dtype == numpy.float64
    assert wavelength.unit == astropy.units.Unit(grid_spec.unit)
    expected_row = grid_values(grid_spec)
    for row in range(_ROWS):
        numpy.testing.assert_array_equal(numpy.asarray(wavelength[row]), expected_row)
    assert tidy_record.grids == (
        (grid_spec.name, grid_spec.count, grid_spec.unit, grid_spec.medium),
    )


def test_code_names_are_added_and_unknown_values_are_counted(table, code_spec):
    tidy_table, tidy_record = epoch_spectrum_rvs(table, _RELEASE)
    assert numpy.asarray(tidy_table[code_spec.added_column]).tolist() == _PLANTED_NAMES
    assert tidy_record.coded == ((code_spec.column, code_spec.added_column, 1),)


def test_a_sampled_cell_with_the_wrong_length_raises(table, records):
    flux_name = grid_specs(_PRODUCT, _RELEASE)[0].for_columns[0]
    sample_count = grid_specs(_PRODUCT, _RELEASE)[0].count
    ragged = numpy.empty(_ROWS, dtype=object)
    for row in range(_ROWS):
        ragged[row] = numpy.zeros(sample_count, dtype=numpy.float32)
    ragged[3] = numpy.zeros(sample_count - 1, dtype=numpy.float32)
    table.replace_column(flux_name, astropy.table.Column(ragged, name=flux_name))
    with pytest.raises(SpecificationError, match=flux_name):
        epoch_spectrum_rvs(table, _RELEASE)


def test_a_missing_sampled_column_raises(table, records, grid_spec, code_spec):
    changed_grid = dataclasses.replace(grid_spec, for_columns=("a_column_that_is_absent",))
    with pytest.raises(SpecificationError, match="a_column_that_is_absent"):
        convert_per_row_sampled(
            table, records, (), (changed_grid,), (code_spec,), _PRODUCT, _RELEASE
        )


def test_a_missing_coded_column_raises(table, records, grid_spec, code_spec):
    changed_code = dataclasses.replace(code_spec, column="a_column_that_is_absent")
    with pytest.raises(SpecificationError, match="a_column_that_is_absent"):
        convert_per_row_sampled(
            table, records, (), (grid_spec,), (changed_code,), _PRODUCT, _RELEASE
        )


def test_an_added_column_that_collides_raises(table, records, grid_spec, code_spec):
    existing_name = records[0].name
    changed_grid = dataclasses.replace(grid_spec, name=existing_name)
    with pytest.raises(SpecificationError, match=existing_name):
        convert_per_row_sampled(
            table, records, (), (changed_grid,), (code_spec,), _PRODUCT, _RELEASE
        )
    changed_code = dataclasses.replace(code_spec, added_column=existing_name)
    with pytest.raises(SpecificationError, match=existing_name):
        convert_per_row_sampled(
            table, records, (), (grid_spec,), (changed_code,), _PRODUCT, _RELEASE
        )


def test_zero_rows_work(records, grid_spec, code_spec):
    rng = numpy.random.default_rng(_SEED)
    empty_table = _synthetic_table(records, 0, rng)
    tidy_table, tidy_record = epoch_spectrum_rvs(empty_table, _RELEASE)
    assert len(tidy_table) == 0
    assert tidy_table[grid_spec.name].shape == (0, grid_spec.count)
    assert len(tidy_table[code_spec.added_column]) == 0
    assert tidy_record.rows_in == 0
    assert tidy_record.coded == ((code_spec.column, code_spec.added_column, 0),)


def test_the_record_keeps_the_fields_of_convert_per_row(table):
    _, tidy_record = epoch_spectrum_rvs(table, _RELEASE)
    assert tidy_record.product == _PRODUCT
    assert tidy_record.release == _RELEASE
    assert tidy_record.rows_in == _ROWS
    assert tidy_record.slots_per_row == 1
    assert tidy_record.lines_out == _ROWS
    assert tidy_record.decoded_flags == ()


def test_a_record_can_still_be_built_without_grids_and_codes():
    tidy_record = TidyRecord("p", "r", 1, 1, 1, (), (), (), {})
    assert tidy_record.grids == ()
    assert tidy_record.coded == ()


def test_as_gaia_orbits_drops_the_contaminated_row(table):
    tidy_table, _ = epoch_spectrum_rvs(table, _RELEASE)
    keep, report = mask.apply_preset(tidy_table, _PRODUCT, _RELEASE, "as_gaia_orbits")
    expected = [row != _CONTAMINATED_ROW for row in range(_ROWS)]
    assert keep.tolist() == expected
    assert report.kept == _ROWS - 1


def test_normalised_only_keeps_the_rows_divided_by_the_median(table):
    tidy_table, _ = epoch_spectrum_rvs(table, _RELEASE)
    keep, _ = mask.apply_preset(tidy_table, _PRODUCT, _RELEASE, "normalised_only")
    expected = [
        code == 3 and row != _CONTAMINATED_ROW for row, code in enumerate(_PLANTED_CODES)
    ]
    assert keep.tolist() == expected
    assert numpy.flatnonzero(keep).tolist() == [0, 4, 7]


def test_the_mask_presets_are_listed():
    assert mask.preset_names(_PRODUCT, _RELEASE) == ["as_gaia_orbits", "normalised_only"]


def test_sources_hold_no_typed_in_data_model_facts():
    for module in (gaia_io.tidy, gaia_io.grids, gaia_io.codes):
        source_text = Path(module.__file__).read_text()
        for forbidden_text in ["846", "0.025", "961", "flux", "normalisation"]:
            assert forbidden_text not in source_text


def test_epoch_rv_single_and_epoch_astrometry_still_work():
    rng = numpy.random.default_rng(_SEED)
    rv_records = columns(_RV_PRODUCT, _RELEASE)
    rv_table = _synthetic_table(rv_records, 3, rng)
    rv_tidy_table, rv_record = epoch_rv_single(rv_table, _RELEASE)
    assert len(rv_tidy_table) == 3
    assert rv_record.grids == ()
    assert rv_record.coded == ()

    astrometry_records = columns(_ASTROMETRY_PRODUCT, _RELEASE)
    astrometry_table = _synthetic_table(astrometry_records, 3, rng)
    astrometry_tidy_table, astrometry_record = epoch_astrometry(astrometry_table, _RELEASE)
    assert len(astrometry_tidy_table) == 3 * 10
    assert astrometry_record.lines_out == 3 * 10
