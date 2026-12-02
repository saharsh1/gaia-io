"""Tests of gaia_io.tidy.per_row_product and gaia_io.tidy.catalogue, on synthetic tables built from the real column records."""

import importlib.resources

import astropy.table
import numpy
import pytest

from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.tidy import (
    TidyRecord,
    catalogue,
    epoch_rv_single,
    epoch_spectrum_rvs,
    per_row_product,
)

_RELEASE = "DR4_RC3"
_SEED = 20261122
_ROWS = 6
_RV_PRODUCT = "epoch_rv_single"
_SPECTRUM_PRODUCT = "epoch_spectrum_rvs"


def _packaged_product_names():
    """Return the product names that have a packaged column file, sorted."""
    specs_directory = importlib.resources.files("gaia_io") / "specs" / f"columns_{_RELEASE}"
    names = []
    for entry in specs_directory.iterdir():
        if entry.name.endswith(".toml"):
            names.append(entry.name[: -len(".toml")])
    return sorted(names)


def _per_row_product_names():
    """Return the packaged products that have no per-CCD column."""
    names = []
    for product_name in _packaged_product_names():
        kinds = [record.kind for record in columns(product_name, _RELEASE)]
        if "per_ccd" not in kinds:
            names.append(product_name)
    return names


def _dtype_of(record):
    """Return the numpy dtype of one element of a record; float64 if it is not a numpy name."""
    try:
        return numpy.dtype(record.element_type)
    except TypeError:
        return numpy.dtype(numpy.float64)


def _random_values(dtype, shape, rng):
    """Return random values of the dtype and shape."""
    if dtype.kind == "b":
        return rng.integers(0, 2, size=shape).astype(dtype)
    if dtype.kind in "iu":
        return rng.integers(0, 5, size=shape).astype(dtype)
    return rng.normal(size=shape).astype(dtype)


def _synthetic_table(product_name, rows, rng):
    """Build an astropy Table with the columns, cells and dtypes of a product's records.

    scalar: array of shape (rows,).  text: short strings, shape (rows,).
    Fixed-length array: array of shape (rows, length).  Variable-length
    array: object array of shape (rows,), each cell an array whose length is
    between length_min and length_max.  Array of length 0: object cells that
    are empty arrays.
    """
    table = astropy.table.Table()
    for record in columns(product_name, _RELEASE):
        if record.cell == "text":
            column_data = rng.choice(["a", "bb", "ccc"], size=rows)
        elif record.cell == "scalar":
            column_data = _random_values(_dtype_of(record), rows, rng)
        elif record.length_min == record.length_max and record.length_max > 0:
            column_data = _random_values(_dtype_of(record), (rows, record.length_max), rng)
        else:
            column_data = numpy.empty(rows, dtype=object)
            for row in range(rows):
                cell_length = int(rng.integers(record.length_min, record.length_max + 1))
                column_data[row] = _random_values(_dtype_of(record), cell_length, rng)
        table[record.name] = column_data
    return table


def _cells_equal(cell_a, cell_b):
    """Say whether two cells have the same shape and content (NaN equals NaN)."""
    array_a = numpy.asarray(cell_a)
    array_b = numpy.asarray(cell_b)
    if array_a.shape != array_b.shape:
        return False
    if array_a.dtype.kind in "fc" and array_b.dtype.kind in "fc":
        return bool(numpy.array_equal(array_a, array_b, equal_nan=True))
    return bool(numpy.array_equal(array_a, array_b))


def _columns_equal(table_a, table_b, name):
    """Say whether one named column is equal, cell by cell, in two tables."""
    if len(table_a) != len(table_b):
        return False
    for row in range(len(table_a)):
        if not _cells_equal(table_a[name][row], table_b[name][row]):
            return False
    return True


def _first_record_of_kind(kind):
    """Return (product_name, record) of the first column of this kind in a per-row product."""
    for product_name in _per_row_product_names():
        for record in columns(product_name, _RELEASE):
            if record.kind == kind:
                return product_name, record
    raise AssertionError(f"no per-row product has a column of kind {kind}")


@pytest.mark.parametrize("product_name", _per_row_product_names())
def test_per_row_product_is_a_full_copy(product_name):
    rng = numpy.random.default_rng(_SEED)
    table = _synthetic_table(product_name, _ROWS, rng)
    table_before = table.copy(copy_data=True)

    tidy_table, tidy_record = per_row_product(table, product_name, _RELEASE)

    assert len(tidy_table) == _ROWS
    assert tidy_record.rows_in == _ROWS
    assert tidy_record.lines_out == tidy_record.rows_in
    assert tidy_record.product == product_name
    assert tidy_record.release == _RELEASE
    for name in table_before.colnames:
        assert name in tidy_table.colnames
        assert _columns_equal(tidy_table, table_before, name)
    # The input table is unchanged.
    assert table.colnames == table_before.colnames
    for name in table_before.colnames:
        assert _columns_equal(table, table_before, name)


def test_every_packaged_column_has_a_kind():
    product_names = _packaged_product_names()
    assert len(product_names) > 0
    for product_name in product_names:
        for record in columns(product_name, _RELEASE):
            assert record.kind != "", f"{product_name}: {record.name}"


@pytest.mark.parametrize(
    "product_name, product_function",
    [(_RV_PRODUCT, epoch_rv_single), (_SPECTRUM_PRODUCT, epoch_spectrum_rvs)],
)
def test_named_product_functions_equal_the_generic_one(product_name, product_function):
    rng = numpy.random.default_rng(_SEED)
    table = _synthetic_table(product_name, _ROWS, rng)

    named_table, named_record = product_function(table, _RELEASE)
    generic_table, generic_record = per_row_product(table, product_name, _RELEASE)

    assert named_table.colnames == generic_table.colnames
    for name in named_table.colnames:
        assert _columns_equal(named_table, generic_table, name)
    assert named_record == generic_record


@pytest.mark.parametrize("kind", ["other", "per_sample"])
def test_other_and_per_sample_columns_are_carried_unchanged(kind):
    product_name, record = _first_record_of_kind(kind)
    rng = numpy.random.default_rng(_SEED)
    table = _synthetic_table(product_name, _ROWS, rng)

    tidy_table, _ = per_row_product(table, product_name, _RELEASE)

    assert tidy_table[record.name].dtype == table[record.name].dtype
    assert tidy_table[record.name].shape == table[record.name].shape
    assert not numpy.ma.is_masked(tidy_table[record.name])
    assert _columns_equal(tidy_table, table, record.name)


def test_catalogue_returns_an_equal_copy_and_the_stated_record():
    table = astropy.table.Table()
    table["source_id"] = numpy.arange(4, dtype=numpy.int64)
    table["ra"] = numpy.linspace(10.0, 11.0, 4)
    table_before = table.copy(copy_data=True)

    tidy_table, tidy_record = catalogue(table)

    assert tidy_table.colnames == table.colnames
    for name in table.colnames:
        assert _columns_equal(tidy_table, table, name)
    # A change to the copy does not change the input.
    tidy_table["ra"][0] = 99.0
    for name in table_before.colnames:
        assert _columns_equal(table, table_before, name)
    assert tidy_record == TidyRecord(
        product="catalogue",
        release="",
        rows_in=4,
        slots_per_row=1,
        lines_out=4,
        conversions=(),
        asserted_units=(),
        errata=(),
        non_finite={},
    )


def test_a_product_without_a_column_file_raises():
    table = astropy.table.Table()
    table["a"] = numpy.zeros(2)
    with pytest.raises(SpecificationError):
        per_row_product(table, "no_such_product", _RELEASE)
