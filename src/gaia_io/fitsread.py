"""The one reader of stored and served FITS tables.

Some archive columns are FITS variable-length arrays of logicals (header
``TFORMn = 'PL(10)'`` or ``'QL(...)'``).  ``astropy.table.Table.read`` returns
their cells as int8 arrays that hold the ASCII codes of the FITS characters
``T`` and ``F``, so a test such as ``value > 0.5`` is true for both.  This
module reads the table and decodes those cells to boolean arrays.  It is a
correction of how the file is READ, not a change of archive values: the file
on disk is never changed.

Contract
--------
logical_array_columns(path) -> list[str]
decode_logical_cell(cell, column_name) -> boolean array (masked where null)
read_fits_table(path) -> astropy Table
"""

import re
import warnings

import numpy

from gaia_io.errors import SpecificationError

# FITS standard: a logical value is the ASCII character T (true) or F (false),
# and a zero byte is the FITS null for a logical.
_TRUE_CODE = ord("T")
_FALSE_CODE = ord("F")
_NULL_CODE = 0

# A variable-length array of logicals: 'PL', 'QL', with an optional maximum
# length in brackets and an optional repeat count.
_LOGICAL_ARRAY_FORMAT = re.compile(r"^\d*[PQ]L(\(\d*\))?$")

_BAD_LOGICAL_VALUE = "a logical column holds a value that is neither T nor F: "


def is_logical_array_format(format_text) -> bool:
    """Say whether a TFORM text is a variable-length array of logicals.

    Inputs: format_text, the TFORMn value (str).
    Returns: True for forms such as 'PL(10)', 'QL()', 'PL'.
    """
    cleaned = str(format_text).strip().upper()
    return _LOGICAL_ARRAY_FORMAT.match(cleaned) is not None


def logical_array_columns(path) -> list[str]:
    """List the variable-length logical columns of a FITS table file.

    Inputs: path of the FITS file.  The header of the first binary-table HDU
    (index 1) is read.
    Returns: the column names (TTYPEn) whose TFORMn is a variable-length array
    of logicals.  A file with no table HDU gives an empty list.
    """
    from astropy.io import fits

    names = []
    with fits.open(path, memmap=False) as hdul:
        if len(hdul) < 2:
            return names
        header = hdul[1].header
        number_of_columns = int(header.get("TFIELDS", 0))
        for index in range(1, number_of_columns + 1):
            format_text = header.get(f"TFORM{index}", "")
            if is_logical_array_format(format_text):
                names.append(str(header.get(f"TTYPE{index}", "")))
    return names


def column_holds_raw_ones_and_zeros(cells) -> bool:
    """Say whether a logical-array column is stored as 1/0 instead of T/F.

    The FITS standard, and the Gaia archive, write the letters T and F.
    astropy itself writes such a column as the raw bytes 1 and 0.  Both occur,
    so the encoding is decided once per column: a column with at least one
    T or F uses letters; a column whose only values are 1 and 0 is raw.

    Inputs: cells, the cells of one column as astropy returned them.
    Returns: True for the raw 1/0 encoding, False for letters (or for a
    column that is already boolean, or empty).
    """
    seen_codes = set()
    for cell in cells:
        values = numpy.asarray(cell)
        if values.dtype == bool:
            return False
        seen_codes.update(int(code) for code in numpy.unique(values))
    if _TRUE_CODE in seen_codes or _FALSE_CODE in seen_codes:
        return False
    return 1 in seen_codes and seen_codes.issubset({0, 1})


def decode_logical_cell(cell, column_name, raw_ones_and_zeros=False):
    """Decode one cell of a logical-array column to booleans.

    Inputs
    ------
    cell : the cell as astropy returned it (boolean, or int8 ASCII codes).
    column_name : the column name, used in the error message only.
    raw_ones_and_zeros : True if the column is stored as 1/0 (see
        ``column_holds_raw_ones_and_zeros``); then 1 is true, 0 is false,
        and there is no null.

    Returns
    -------
    A boolean numpy array.  If some elements are FITS nulls, a numpy masked
    array of dtype bool with those elements masked.  An empty cell gives an
    empty boolean array.

    Raises
    ------
    SpecificationError if an element is neither T, F nor the null.
    """
    values = numpy.asarray(cell)
    if values.dtype == bool:
        return numpy.asarray(values, dtype=bool)

    codes = values.astype(numpy.int64)
    if raw_ones_and_zeros:
        if not numpy.all((codes == 0) | (codes == 1)):
            raise SpecificationError(_BAD_LOGICAL_VALUE + str(column_name))
        return numpy.asarray(codes == 1, dtype=bool)
    is_true = codes == _TRUE_CODE
    is_false = codes == _FALSE_CODE
    is_null = codes == _NULL_CODE
    is_known = is_true | is_false | is_null
    if not numpy.all(is_known):
        raise SpecificationError(_BAD_LOGICAL_VALUE + str(column_name))

    if numpy.any(is_null):
        return numpy.ma.MaskedArray(is_true, mask=is_null, dtype=bool)
    return numpy.asarray(is_true, dtype=bool)


def read_fits_table(path):
    """Read a FITS table fully in memory, with logical arrays as booleans.

    Inputs: path of the FITS file.
    Returns: the astropy Table.  Variable-length logical columns hold one
    boolean array per row (object column); every other column is as astropy
    reads it.  Units astropy cannot parse raise a UnitsWarning, which is
    ignored here.  Nothing is written to disk.
    """
    from astropy.table import Column, Table
    from astropy.units import UnitsWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnitsWarning)
        table = Table.read(path, format="fits", memmap=False)

    for name in logical_array_columns(path):
        if name not in table.colnames:
            continue
        old_column = table[name]
        number_of_rows = len(old_column)
        # An object array filled cell by cell, so numpy does not stack
        # equal-length cells into a 2-D array.
        decoded_cells = numpy.empty(number_of_rows, dtype=object)
        raw_ones_and_zeros = column_holds_raw_ones_and_zeros(old_column)
        for row_index in range(number_of_rows):
            decoded_cells[row_index] = decode_logical_cell(
                old_column[row_index], name, raw_ones_and_zeros
            )
        new_column = Column(
            data=decoded_cells,
            name=name,
            dtype=object,
            unit=old_column.unit,
            description=old_column.description,
        )
        table.replace_column(name, new_column)
    return table
