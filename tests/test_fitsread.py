"""Tests of gaia_io.fitsread on small synthetic FITS files.  No network."""

import numpy
import pytest
from astropy.io import fits
from astropy.table import Table

from gaia_io import fitsread
from gaia_io.errors import SpecificationError

CODE_TRUE = ord("T")
CODE_FALSE = ord("F")


def _write_logical_fits(path, cells=None):
    """Write a binary table with a variable-length logical column.

    Columns: ``flags`` (PL, one boolean array per row), ``count`` (int64) and
    ``scalar_flag`` (a scalar L column).  Returns the list of cells written.
    """
    if cells is None:
        cells = [
            numpy.array([True, False, True]),
            numpy.array([False, False]),
        ]
    number_of_rows = len(cells)
    flag_cells = numpy.empty(number_of_rows, dtype=object)
    for row_index, cell in enumerate(cells):
        flag_cells[row_index] = cell
    column_list = [
        fits.Column(name="flags", format="PL()", array=flag_cells),
        fits.Column(name="count", format="K", array=numpy.arange(number_of_rows, dtype="int64")),
        fits.Column(
            name="scalar_flag",
            format="L",
            array=numpy.array([row_index % 2 == 0 for row_index in range(number_of_rows)]),
        ),
    ]
    fits.BinTableHDU.from_columns(column_list).writeto(path)
    return cells


def test_logical_array_columns_finds_only_the_variable_length_logical(tmp_path):
    path = tmp_path / "logical.fits"
    _write_logical_fits(path)
    assert fitsread.logical_array_columns(path) == ["flags"]


def test_read_fits_table_decodes_to_booleans(tmp_path):
    path = tmp_path / "logical.fits"
    written = _write_logical_fits(path)

    table = fitsread.read_fits_table(path)

    assert len(table) == len(written)
    for row_index, expected in enumerate(written):
        cell = numpy.asarray(table["flags"][row_index])
        assert cell.dtype == bool
        assert numpy.array_equal(cell, expected)
    assert numpy.asarray(table["scalar_flag"]).dtype == bool
    assert list(table["scalar_flag"]) == [True, False]
    assert list(table["count"]) == [0, 1]
    # FITS stores integers big-endian; only the kind and size matter here.
    count_dtype = numpy.asarray(table["count"]).dtype
    assert count_dtype.kind == "i"
    assert count_dtype.itemsize == 8


def test_plain_astropy_read_does_not_give_booleans(tmp_path):
    """Why the shared reader exists: astropy returns integer codes, not booleans.

    astropy writes such a column as raw 1/0, and reads it back as int8.  The
    Gaia archive writes the letters T and F, which astropy returns as their
    ASCII codes: both are above 0.5, so a "flag is set" test keeps a False.
    If a later astropy returns booleans, this test fails and the reader can
    be simplified.
    """
    path = tmp_path / "logical.fits"
    _write_logical_fits(path)

    plain = Table.read(path, format="fits")
    cell_with_false = numpy.asarray(plain["flags"][1])
    assert cell_with_false.dtype != bool

    archive_style_cell = numpy.array([CODE_TRUE, CODE_FALSE], dtype=numpy.int8)
    assert numpy.all(archive_style_cell > 0.5)


def test_raw_ones_and_zeros_are_decoded_per_column():
    raw_cells = [numpy.array([1, 0, 1], dtype=numpy.int8), numpy.array([0, 0], dtype=numpy.int8)]
    assert fitsread.column_holds_raw_ones_and_zeros(raw_cells) is True
    decoded = fitsread.decode_logical_cell(raw_cells[1], "flags", raw_ones_and_zeros=True)
    assert decoded.tolist() == [False, False]

    letter_cells = [numpy.array([CODE_TRUE, CODE_FALSE, 0], dtype=numpy.int8)]
    assert fitsread.column_holds_raw_ones_and_zeros(letter_cells) is False


def test_decode_logical_cell_codes_to_booleans():
    cell = numpy.array([CODE_TRUE, CODE_FALSE], dtype=numpy.int8)
    decoded = fitsread.decode_logical_cell(cell, "flags")
    assert isinstance(decoded, numpy.ndarray)
    assert not isinstance(decoded, numpy.ma.MaskedArray)
    assert decoded.dtype == bool
    assert decoded.tolist() == [True, False]


def test_decode_logical_cell_masks_the_null():
    cell = numpy.array([CODE_TRUE, 0, CODE_FALSE], dtype=numpy.int8)
    decoded = fitsread.decode_logical_cell(cell, "flags")
    assert isinstance(decoded, numpy.ma.MaskedArray)
    assert decoded.dtype == bool
    assert numpy.ma.getmaskarray(decoded).tolist() == [False, True, False]
    assert decoded[0] == True  # noqa: E712 - element of a masked bool array
    assert decoded[2] == False  # noqa: E712


def test_decode_logical_cell_refuses_another_code():
    cell = numpy.array([CODE_TRUE, 7], dtype=numpy.int8)
    with pytest.raises(SpecificationError, match="neither T nor F: flags"):
        fitsread.decode_logical_cell(cell, "flags")


def test_decode_logical_cell_passes_booleans_through():
    cell = numpy.array([True, False, True])
    decoded = fitsread.decode_logical_cell(cell, "flags")
    assert decoded.dtype == bool
    assert decoded.tolist() == [True, False, True]


def test_decode_logical_cell_empty():
    decoded = fitsread.decode_logical_cell(numpy.array([], dtype=numpy.int8), "flags")
    assert decoded.dtype == bool
    assert decoded.shape == (0,)


def test_read_fits_table_leaves_the_file_unchanged(tmp_path):
    path = tmp_path / "logical.fits"
    _write_logical_fits(path)
    bytes_before = path.read_bytes()

    fitsread.read_fits_table(path)

    assert path.read_bytes() == bytes_before


def test_equal_length_cells_stay_per_cell_arrays(tmp_path):
    path = tmp_path / "equal.fits"
    cells = [
        numpy.array([row_index % 2 == 0] * 5 + [True] * 5)
        for row_index in range(3)
    ]
    _write_logical_fits(path, cells=cells)

    table = fitsread.read_fits_table(path)

    assert len(table["flags"]) == 3
    for row_index in range(3):
        cell = numpy.asarray(table["flags"][row_index])
        assert cell.shape == (10,)
        assert cell.dtype == bool
        assert numpy.array_equal(cell, cells[row_index])
