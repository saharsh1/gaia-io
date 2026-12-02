"""Archive table -> one line per (transit, detector slot).  Adds, never replaces.

What tidy does
--------------
1. Unpack.  The archive puts one transit per row.  Some columns hold one value
   per transit.  Others hold a list in each cell, one value per detector slot
   (slot 0 is the Sky Mapper, slots 1 to 9 are the astrometric CCDs AF1 to
   AF9).  Tidy writes one line per (transit, slot), in row-major order: all
   slots of transit 0, then all slots of transit 1, and so on.
2. Repeat.  A per-transit value is repeated on every line of its transit.
3. Convert.  A column that has a ``tidy_name`` in the column specification
   gets a NEW column of that name, in the ``tidy_unit`` of the specification.
   The unit of the source comes from the file, or from the specification if
   the file has none (the record says so).  Astropy converts.  If the file
   and the specification disagree, the call stops and names the column.

What tidy never does
--------------------
It removes no line, replaces no value and no column, and fits nothing.
Every archive column is still present under its own name, with its values
unchanged.  Columns that have no per-slot meaning in this product are carried
as fully masked columns, so the name is still present.

Contract
--------
epoch_astrometry(table, release_name) -> (tidy_table, TidyRecord)
unpack_per_slot(table, column_records, product_name, release_name,
    flag_specs=(), transit_spec=None) -> (tidy_table, TidyRecord)
epoch_rv_single(table, release_name) -> (tidy_table, TidyRecord)
convert_per_row(table, column_records, flag_specs, product_name, release_name,
    transit_spec=None) -> (tidy_table, TidyRecord)

Decoded columns (both shapes)
-----------------------------
4. Decode.  Per flag spec (``gaia_io.flagbits``): one boolean column per listed
   bit, one integer column per listed field, and one boolean column
   ``<prefix>_unknown_bit``.  In the per-slot shape a per-CCD flag column is
   decoded line by line.
5. Transit identifier.  If a transit spec is given and lists the product
   (``gaia_io.transitid``): one integer column per part of ``transit_id``
   (time, field of view, CCD row, AF1 reference pixel).  A part whose value
   is outside the allowed list of the spec (a field of view that is not 1 or
   2, a CCD row that is not 1 to 7) is masked on that line and counted in the record; the call goes on.

Per-row tidy (epoch radial velocities)
--------------------------------------
Every column holds one value per transit, so no row is added or removed.  The
output is a copy of the input with NEW columns: the unit conversions named by
the column specification, and one boolean column per listed bit of each
bit-mask column (meanings from the flag file; see ``gaia_io.flagbits``), plus
one boolean column that is True where a bit outside the file is set.

The input table is not changed.

Per-row tidy with sampled and coded columns (epoch spectra)
-----------------------------------------------------------
convert_per_row_sampled(table, column_records, flag_specs, grid_specs,
    code_specs, product_name, release_name) -> (tidy_table, TidyRecord)
epoch_spectrum_rvs(table, release_name) -> (tidy_table, TidyRecord)
per_row_product(table, product_name, release_name) -> (tidy_table, TidyRecord)
catalogue(table) -> (tidy_table, TidyRecord)

``per_row_product`` tidies any per-row product from its stored specifications.
Columns of kind per_sample or other are carried unchanged, cell by cell.

As per-row tidy, and then, per grid of the grid file (see ``gaia_io.grids``),
one NEW 2-D column of shape (rows, count) that holds the coordinate of each
sample, and, per coded column of the code file (see ``gaia_io.codes``), one NEW
text column with the name of each code.  A cell of a sampled column that does
not have exactly ``count`` samples stops the call.
"""

import dataclasses
from dataclasses import dataclass

import astropy.table
import astropy.units
import numpy

from gaia_io import codes, flagbits, grids, transitid, units
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError

_EPOCH_ASTROMETRY_PRODUCT = "epoch_astrometry"
_EPOCH_RV_SINGLE_PRODUCT = "epoch_rv_single"
_EPOCH_SPECTRUM_RVS_PRODUCT = "epoch_spectrum_rvs"

# The two columns that unpack_per_slot puts first: the line indices.
LINE_INDEX_COLUMNS = ("transit_index", "ccd_index")


@dataclass(frozen=True)
class TidyRecord:
    """What a tidy call did.

    product, release   which specification was used
    rows_in            number of transits (rows) in the input table
    slots_per_row      number of detector slots per transit
    lines_out          rows_in * slots_per_row
    conversions        tuple of (source_column, from_unit_text, to_unit_text,
                       added_column)
    asserted_units     names of columns whose unit came from the specification
    errata             erratum ids of the columns used, without duplicates,
                       in file order
    non_finite         added_column -> number of non-finite values in it
    decoded_flags      tuple of (bit_mask_column, number_of_columns_added,
                       lines_with_an_unknown_bit), one per decoded bit-mask
                       column; number_of_columns_added counts the bit and
                       field columns, not <prefix>_unknown_bit; empty for a
                       call that decodes none
    grids              tuple of (grid_name, count, unit, medium), one per grid
                       added; empty for a call that adds none
    coded              tuple of (column, added_column,
                       rows_with_an_unknown_value), one per coded column
                       decoded; empty for a call that decodes none
    transit_id_parts   names of the columns added from transit_id, in the
                       order of the transit spec; empty if none
    transit_id_not_allowed
                       tuple of (added_column, lines_with_a_value_outside_
                       the_allowed_list), one per transit_id part that has a
                       list of allowed values; those lines are masked in that
                       column; empty if no part was added
    truncated_windows  tuple with one (added_column, lines_with_a_truncated_
                       window) pair, set by ``gaia_io.windows.add_windows``
                       when the windows file has a truncation table; empty
                       otherwise
    """

    product: str
    release: str
    rows_in: int
    slots_per_row: int
    lines_out: int
    conversions: tuple
    asserted_units: tuple
    errata: tuple
    non_finite: dict
    decoded_flags: tuple = ()
    grids: tuple = ()
    coded: tuple = ()
    transit_id_parts: tuple = ()
    transit_id_not_allowed: tuple = ()
    truncated_windows: tuple = ()


def _check_table_matches_records(table, column_records) -> None:
    """Raise SpecificationError unless the table and the records have the same column names."""
    table_names = set(table.colnames)
    record_names = set(record.name for record in column_records)
    differing_names = sorted(table_names.symmetric_difference(record_names))
    if len(differing_names) > 0:
        raise SpecificationError(
            f"the table does not match the column specification: {differing_names[0]}"
        )


def _check_every_record_has_a_kind(column_records) -> None:
    """Raise SpecificationError for the first record with an empty kind."""
    for record in column_records:
        if record.kind == "":
            raise SpecificationError(f"column has no kind in the specification: {record.name}")


def _find_slots_per_row(table, column_records, rows_in) -> int:
    """Return the common number of slots per transit.

    Inputs: the table, the records, the number of rows.
    Returns: the common cell length of the per-CCD columns; 1 if there is no
    per-CCD column.  With zero rows the length comes from the specification.
    Raises SpecificationError if the cell lengths differ.
    """
    per_ccd_records = [record for record in column_records if record.kind == "per_ccd"]
    if len(per_ccd_records) == 0:
        return 1

    if rows_in == 0:
        return per_ccd_records[0].length_max

    common_length = None
    for record in per_ccd_records:
        for cell in table[record.name]:
            cell_length = len(numpy.asarray(cell))
            if common_length is None:
                common_length = cell_length
            if cell_length != common_length:
                raise SpecificationError(
                    f"per-CCD columns do not have one common length: {record.name}"
                )
    return common_length


def _make_column(values, mask, name, unit):
    """Build a Column, or a MaskedColumn if any value is masked, carrying the unit."""
    if mask.any():
        return astropy.table.MaskedColumn(data=values, mask=mask, name=name, unit=unit)
    return astropy.table.Column(data=values, name=name, unit=unit)


def _repeat_per_transit(column, slots_per_row, name):
    """Repeat each per-transit value on the lines of its transit.

    Inputs: one table column of shape (rows_in,); the number of slots.
    Returns: a column of shape (rows_in * slots_per_row,), same dtype and
    unit; a masked value stays masked.
    """
    values = numpy.ma.getdata(column)
    mask = numpy.ma.getmaskarray(column)
    # Shape (rows_in,) -> (rows_in * slots_per_row,); each value is repeated
    # slots_per_row times in a row (row-major: transit varies slowest).
    repeated_values = numpy.repeat(values, slots_per_row)
    repeated_mask = numpy.repeat(mask, slots_per_row)
    return _make_column(repeated_values, repeated_mask, name, column.unit)


def _unpack_per_ccd(column, record, rows_in, slots_per_row, lines_out):
    """Flatten a per-CCD column (one list per cell) to one value per line.

    Inputs: the table column, its record, the sizes.
    Returns: a column of shape (lines_out,) with the element dtype and the
    unit of the input column.
    """
    if rows_in == 0:
        flat_values = numpy.empty(0, dtype=numpy.dtype(record.element_type))
    else:
        # Stack the cells to shape (rows_in, slots_per_row): axis 0 is the
        # transit, axis 1 is the detector slot.
        stacked_cells = numpy.stack([numpy.asarray(cell) for cell in column])
        # Flatten in C order to shape (lines_out,): line = transit * slots + slot.
        flat_values = stacked_cells.reshape(lines_out)
    no_mask = numpy.zeros(lines_out, dtype=bool)
    return _make_column(flat_values, no_mask, record.name, column.unit)


def _masked_placeholder(record, column, lines_out):
    """Return a fully masked float64 column of lines_out values, so the name is present."""
    return astropy.table.MaskedColumn(
        data=numpy.zeros(lines_out, dtype=numpy.float64),
        mask=numpy.ones(lines_out, dtype=bool),
        name=record.name,
        unit=column.unit,
    )


def _values_for_conversion(column):
    """Return the column values as a plain array; masked values become NaN (floats)."""
    if numpy.ma.is_masked(column):
        return numpy.ma.filled(column.astype(numpy.float64), numpy.nan)
    return numpy.asarray(numpy.ma.getdata(column))


def _add_column_once(tidy_table, name, values, unit=None) -> None:
    """Add a column; raise SpecificationError if the name exists.

    Inputs: the table, the new name, an array of shape (lines,) (a masked
    array gives a MaskedColumn), an optional unit.
    """
    if name in tidy_table.colnames:
        raise SpecificationError(f"a tidy column would replace an existing column: {name}")
    if numpy.ma.isMaskedArray(values):
        tidy_table[name] = astropy.table.MaskedColumn(data=values, name=name, unit=unit)
    else:
        tidy_table[name] = astropy.table.Column(data=numpy.asarray(values), name=name, unit=unit)


def _add_decoded_flags(tidy_table, flag_specs) -> tuple:
    """Add the decoded bit and field columns of every flag spec.

    Inputs: the tidy table (changed in place); the FlagSpecs.
    Returns: the decoded_flags tuple of the TidyRecord.
    Raises SpecificationError if a flag column is missing, is not an integer
    column with one value per line, or an added column would replace one.
    """
    decoded_flags = []
    for flag_spec in flag_specs:
        if flag_spec.column not in tidy_table.colnames:
            raise SpecificationError(f"the table has no such flag column: {flag_spec.column}")
        flag_values = tidy_table[flag_spec.column]
        if flag_values.ndim != 1:
            raise SpecificationError(
                f"a flag column must hold one value per line: {flag_spec.column}"
            )

        # Each decoded array has shape (lines,): one value per line.
        decoded_bits = flagbits.decode(flag_values, flag_spec)
        for bit_column_name, bit_is_set in decoded_bits.items():
            _add_bool_column(tidy_table, bit_column_name, bit_is_set)
        decoded_fields = flagbits.decode_fields(flag_values, flag_spec)
        for field_column_name, field_values in decoded_fields.items():
            _add_column_once(tidy_table, field_column_name, field_values)

        has_unknown_bit = flagbits.unknown_bits(flag_values, flag_spec)
        _add_bool_column(tidy_table, f"{flag_spec.prefix}_unknown_bit", has_unknown_bit)
        columns_added = len(decoded_bits) + len(decoded_fields)
        decoded_flags.append((flag_spec.column, columns_added, int(numpy.sum(has_unknown_bit))))
    return tuple(decoded_flags)


def _add_transit_id_parts(tidy_table, transit_spec, product_name) -> tuple:
    """Add one column per part of the transit identifier, if the spec lists the product.

    Inputs: the tidy table (changed in place); a TransitIdSpec or None; the
    product name.
    Returns: (the names of the added columns, the transit_id_not_allowed
    tuple of the TidyRecord); ((), ()) if nothing is added.  A value outside
    the allowed list of its part is masked in the added column and counted.
    Raises SpecificationError if the identifier column is missing or an
    added column would replace one.
    """
    if transit_spec is None or product_name not in transit_spec.products:
        return (), ()
    if transit_spec.column not in tidy_table.colnames:
        raise SpecificationError(f"the table has no such column: {transit_spec.column}")
    identifiers = tidy_table[transit_spec.column]
    decoded_parts = transitid.decode(identifiers, transit_spec)
    not_allowed_counts = []
    for added_column, is_outside in transitid.not_allowed(identifiers, transit_spec).items():
        not_allowed_counts.append((added_column, int(numpy.sum(is_outside))))
    added_names = []
    for part in transit_spec.parts:
        part_unit = None
        if part.unit != "":
            part_unit = astropy.units.Unit(part.unit)
        _add_column_once(tidy_table, part.added_column, decoded_parts[part.added_column], part_unit)
        added_names.append(part.added_column)
    return tuple(added_names), tuple(not_allowed_counts)


def unpack_per_slot(
    table, column_records, product_name, release_name, flag_specs=(), transit_spec=None
):
    """Unpack a per-transit table to one line per (transit, detector slot).

    Inputs:
        table           astropy Table, one row per transit (not changed)
        column_records  the ColumnRecords of the product, in file order
        product_name    product name, written into the record
        release_name    release name, written into the record
        flag_specs      the FlagSpecs to decode, line by line (may be empty)
        transit_spec    a TransitIdSpec, or None for no transit_id parts
    Returns: (tidy_table, TidyRecord).  The tidy table has the columns
    transit_index, ccd_index, every archive column, then the added converted
    columns, the decoded flag columns and the transit_id parts.  Lines are
    in row-major order.  Nothing is removed or replaced.
    Raises SpecificationError if the table does not match the records, a kind
    is missing, the per-CCD lengths differ, a unit disagrees, a flag column
    is missing, or an added column would replace an existing one.
    """
    _check_table_matches_records(table, column_records)
    _check_every_record_has_a_kind(column_records)

    rows_in = len(table)
    slots_per_row = _find_slots_per_row(table, column_records, rows_in)
    lines_out = rows_in * slots_per_row

    tidy_table = astropy.table.Table()
    # Line index -> transit: 0,0,...,0 (slots times), 1,1,...,1, ...
    transit_index = numpy.repeat(numpy.arange(rows_in, dtype=numpy.int64), slots_per_row)
    # Line index -> slot: 0..slots-1, tiled once per transit.
    ccd_index = numpy.tile(numpy.arange(slots_per_row, dtype=numpy.int64), rows_in)
    transit_index_name, ccd_index_name = LINE_INDEX_COLUMNS
    tidy_table[transit_index_name] = transit_index
    tidy_table[ccd_index_name] = ccd_index

    for record in column_records:
        column = table[record.name]
        if record.kind == "per_transit":
            tidy_table[record.name] = _repeat_per_transit(column, slots_per_row, record.name)
        elif record.kind == "per_ccd":
            tidy_table[record.name] = _unpack_per_ccd(
                column, record, rows_in, slots_per_row, lines_out
            )
        elif record.kind == "other":
            tidy_table[record.name] = _masked_placeholder(record, column, lines_out)
        else:
            raise SpecificationError(
                f"unpack_per_slot does not handle per-sample columns: {record.name}"
            )

    conversions = []
    asserted_units = []
    non_finite = {}
    for record in column_records:
        if record.tidy_name == "":
            continue
        if record.tidy_name in tidy_table.colnames:
            raise SpecificationError(
                f"a tidy column would replace an existing column: {record.tidy_name}"
            )

        unpacked_values = _values_for_conversion(tidy_table[record.name])
        quantity, note = units.convert(
            unpacked_values,
            record.unit_in_file,
            record.unit,
            record.tidy_unit,
            record.name,
        )
        tidy_table[record.tidy_name] = astropy.table.Column(
            data=quantity.value, name=record.tidy_name, unit=quantity.unit
        )

        if note == "":
            from_unit_text = record.unit_in_file
        else:
            from_unit_text = record.unit
            asserted_units.append(record.name)
        conversions.append((record.name, from_unit_text, record.tidy_unit, record.tidy_name))
        non_finite[record.tidy_name] = int(numpy.sum(~numpy.isfinite(quantity.value)))

    decoded_flags = _add_decoded_flags(tidy_table, flag_specs)
    transit_id_parts, transit_id_not_allowed = _add_transit_id_parts(
        tidy_table, transit_spec, product_name
    )
    errata = _errata_of(column_records, transit_id_parts, transit_spec)

    tidy_record = TidyRecord(
        product=product_name,
        release=release_name,
        rows_in=rows_in,
        slots_per_row=slots_per_row,
        lines_out=lines_out,
        conversions=tuple(conversions),
        asserted_units=tuple(asserted_units),
        errata=errata,
        non_finite=non_finite,
        decoded_flags=decoded_flags,
        transit_id_parts=transit_id_parts,
        transit_id_not_allowed=transit_id_not_allowed,
    )
    return tidy_table, tidy_record


def _errata_of(column_records, transit_id_parts, transit_spec) -> tuple:
    """Return the erratum ids of the columns used, without duplicates, in file order.

    Inputs: the ColumnRecords; the names of the transit_id parts added (may
    be empty); the TransitIdSpec or None.
    Returns: tuple of erratum ids; the erratum of the transit spec comes
    last, and only if parts were added.
    """
    errata = []
    for record in column_records:
        if record.erratum != "" and record.erratum not in errata:
            errata.append(record.erratum)
    if len(transit_id_parts) > 0 and transit_spec.erratum != "":
        if transit_spec.erratum not in errata:
            errata.append(transit_spec.erratum)
    return tuple(errata)


def epoch_astrometry(table, release_name):
    """Tidy an epoch-astrometry table: one line per (transit, detector slot).

    Inputs: astropy Table, one row per transit (not changed); release name
    such as "DR4".
    Returns: (tidy_table, TidyRecord).  See ``unpack_per_slot``.
    """
    column_records = columns(_EPOCH_ASTROMETRY_PRODUCT, release_name)
    return unpack_per_slot(
        table,
        column_records,
        _EPOCH_ASTROMETRY_PRODUCT,
        release_name,
        flag_specs=flagbits.flag_specs(_EPOCH_ASTROMETRY_PRODUCT, release_name),
        transit_spec=transitid.transit_id_spec(release_name),
    )


def _add_bool_column(tidy_table, name, values) -> None:
    """Add a boolean column; raise SpecificationError if the name exists.

    Inputs: the table, the new name, a bool array of shape (rows,).
    """
    if name in tidy_table.colnames:
        raise SpecificationError(f"a tidy column would replace an existing column: {name}")
    tidy_table[name] = astropy.table.Column(data=numpy.asarray(values, dtype=bool), name=name)


def convert_per_row(
    table, column_records, flag_specs, product_name, release_name, transit_spec=None
):
    """Add converted columns and decoded flag columns to a one-row-per-transit table.

    Inputs:
        table           astropy Table, one row per transit (not changed)
        column_records  the ColumnRecords of the product, in file order
        flag_specs      the FlagSpecs of the product (may be empty)
        product_name    product name, written into the record
        release_name    release name, written into the record
        transit_spec    a TransitIdSpec, or None for no transit_id parts
    Returns: (tidy_table, TidyRecord).  The tidy table is a copy of the input
    (same rows, columns, order and values) followed by the converted columns,
    then, per flag spec, one boolean column per listed bit, one integer
    column per listed field and one boolean column <prefix>_unknown_bit, then
    the transit_id parts.  No row is removed.
    Raises SpecificationError if the table does not match the records, a kind
    is missing, a converted column is not per-transit, a unit disagrees, a flag
    column is missing or not an integer column, or an added column would
    replace an existing one.
    """
    _check_table_matches_records(table, column_records)
    _check_every_record_has_a_kind(column_records)

    rows_in = len(table)
    tidy_table = table.copy(copy_data=True)

    conversions = []
    asserted_units = []
    non_finite = {}
    for record in column_records:
        if record.tidy_name == "":
            continue
        if record.kind != "per_transit":
            raise SpecificationError(
                f"only a per-transit column can be converted per row: {record.name}"
            )
        if record.tidy_name in tidy_table.colnames:
            raise SpecificationError(
                f"a tidy column would replace an existing column: {record.tidy_name}"
            )

        source_values = _values_for_conversion(table[record.name])
        quantity, note = units.convert(
            source_values,
            record.unit_in_file,
            record.unit,
            record.tidy_unit,
            record.name,
        )
        tidy_table[record.tidy_name] = astropy.table.Column(
            data=quantity.value, name=record.tidy_name, unit=quantity.unit
        )

        if note == "":
            from_unit_text = record.unit_in_file
        else:
            from_unit_text = record.unit
            asserted_units.append(record.name)
        conversions.append((record.name, from_unit_text, record.tidy_unit, record.tidy_name))
        non_finite[record.tidy_name] = int(numpy.sum(~numpy.isfinite(quantity.value)))

    decoded_flags = _add_decoded_flags(tidy_table, flag_specs)
    transit_id_parts, transit_id_not_allowed = _add_transit_id_parts(
        tidy_table, transit_spec, product_name
    )
    errata = _errata_of(column_records, transit_id_parts, transit_spec)

    tidy_record = TidyRecord(
        product=product_name,
        release=release_name,
        rows_in=rows_in,
        slots_per_row=1,
        lines_out=rows_in,
        conversions=tuple(conversions),
        asserted_units=tuple(asserted_units),
        errata=errata,
        non_finite=non_finite,
        decoded_flags=decoded_flags,
        transit_id_parts=transit_id_parts,
        transit_id_not_allowed=transit_id_not_allowed,
    )
    return tidy_table, tidy_record


def epoch_rv_single(table, release_name):
    """Tidy an epoch-RV table: the same rows, plus converted and decoded columns.

    Inputs: astropy Table, one row per transit (not changed); release name
    such as "DR4".
    Returns: (tidy_table, TidyRecord).  See ``per_row_product``.
    """
    return per_row_product(table, _EPOCH_RV_SINGLE_PRODUCT, release_name)


def _check_sampled_column(tidy_table, column_name, sample_count) -> None:
    """Raise SpecificationError unless the column exists and every cell has sample_count samples.

    Inputs: the table, the sampled column name, the number of samples a cell
    must have.  A table with zero rows passes.
    """
    if column_name not in tidy_table.colnames:
        raise SpecificationError(f"the table has no such sampled column: {column_name}")
    for cell in tidy_table[column_name]:
        if len(numpy.asarray(cell)) != sample_count:
            raise SpecificationError(f"a sampled column does not match its grid: {column_name}")


def _add_grid_column(tidy_table, grid_spec) -> None:
    """Add the 2-D coordinate column of one grid.

    Inputs: the table; a GridSpec.
    Returns: nothing; the table gains a float64 column of shape
    (rows, count) in the unit of the grid, every row equal to the grid.
    """
    for column_name in grid_spec.for_columns:
        _check_sampled_column(tidy_table, column_name, grid_spec.count)
    if grid_spec.name in tidy_table.colnames:
        raise SpecificationError(
            f"a tidy column would replace an existing column: {grid_spec.name}"
        )
    # Shape (count,) repeated to (rows, count): axis 0 is the transit, axis 1
    # is the sample.
    one_row = grids.grid_values(grid_spec)
    every_row = numpy.tile(one_row, (len(tidy_table), 1))
    tidy_table[grid_spec.name] = astropy.table.Column(
        data=every_row, name=grid_spec.name, unit=grid_spec.unit
    )


def _add_code_name_column(tidy_table, code_spec) -> int:
    """Add the text column that names each code of one coded column.

    Inputs: the table; a CodeSpec.
    Returns: the number of rows whose value is not listed in the specification
    (a masked value is not counted).
    """
    if code_spec.column not in tidy_table.colnames:
        raise SpecificationError(f"the table has no such coded column: {code_spec.column}")
    if code_spec.added_column in tidy_table.colnames:
        raise SpecificationError(
            f"a tidy column would replace an existing column: {code_spec.added_column}"
        )
    code_values = tidy_table[code_spec.column]
    # Shape (rows,): one text name per transit.
    names = codes.names_for(code_values, code_spec)
    tidy_table[code_spec.added_column] = astropy.table.Column(
        data=names, name=code_spec.added_column
    )

    listed_values = [code_value.value for code_value in code_spec.values]
    is_listed = numpy.isin(numpy.ma.getdata(code_values), listed_values)
    is_masked = numpy.ma.getmaskarray(code_values)
    is_unknown = numpy.logical_and(~is_listed, ~is_masked)
    return int(numpy.sum(is_unknown))


def convert_per_row_sampled(
    table,
    column_records,
    flag_specs,
    grid_specs,
    code_specs,
    product_name,
    release_name,
    transit_spec=None,
):
    """Per-row tidy, plus coordinate columns for sampled columns and names for coded columns.

    Inputs:
        table           astropy Table, one row per transit (not changed)
        column_records  the ColumnRecords of the product, in file order
        flag_specs      the FlagSpecs of the product (may be empty)
        grid_specs      the GridSpecs of the product (may be empty)
        code_specs      the CodeSpecs of the product (may be empty)
        product_name    product name, written into the record
        release_name    release name, written into the record
        transit_spec    a TransitIdSpec, or None for no transit_id parts
    Returns: (tidy_table, TidyRecord).  The table is what ``convert_per_row``
    returns, followed by one 2-D column of shape (rows, count) per grid and one
    text column per coded column.  The record is the one ``convert_per_row``
    returns, with its ``grids`` and ``coded`` fields filled.
    Raises SpecificationError for every case of ``convert_per_row``, and if a
    sampled or coded column is missing, if a cell of a sampled column does not
    have the number of samples of its grid, or if an added column would
    replace an existing one.
    """
    tidy_table, base_record = convert_per_row(
        table, column_records, flag_specs, product_name, release_name, transit_spec
    )

    grids_added = []
    for grid_spec in grid_specs:
        _add_grid_column(tidy_table, grid_spec)
        grids_added.append((grid_spec.name, grid_spec.count, grid_spec.unit, grid_spec.medium))

    coded_decoded = []
    for code_spec in code_specs:
        unknown_rows = _add_code_name_column(tidy_table, code_spec)
        coded_decoded.append((code_spec.column, code_spec.added_column, unknown_rows))

    tidy_record = dataclasses.replace(
        base_record, grids=tuple(grids_added), coded=tuple(coded_decoded)
    )
    return tidy_table, tidy_record


def epoch_spectrum_rvs(table, release_name):
    """Tidy an epoch-spectrum table: the same rows, plus time, wavelength and code names.

    Inputs: astropy Table, one row per transit (not changed); release name
    such as "DR4".
    Returns: (tidy_table, TidyRecord).  See ``per_row_product``.
    """
    return per_row_product(table, _EPOCH_SPECTRUM_RVS_PRODUCT, release_name)


def per_row_product(table, product_name, release_name):
    """Tidy any per-row product from its stored specifications.

    Inputs:
        table         astropy Table, one row per record (not changed)
        product_name  product name such as "epoch_spectrum_xp"
        release_name  release name such as "DR4"
    Returns: (tidy_table, TidyRecord).  The tidy table is a full copy of the
    input: every column, including per-sample and other columns, with every
    cell unchanged, followed by the added columns that the specifications of
    the product name (conversions, flag bits, grids, coded names, transit_id
    parts).  A product whose specifications name none of these returns an
    equal copy.
    Raises SpecificationError if the product has no column specification, a
    column has no kind, or the table does not match the specification.
    """
    column_records = columns(product_name, release_name)
    product_flag_specs = flagbits.flag_specs(product_name, release_name)
    product_grid_specs = grids.grid_specs(product_name, release_name)
    product_code_specs = codes.code_specs(product_name, release_name)
    release_transit_spec = transitid.transit_id_spec(release_name)
    return convert_per_row_sampled(
        table,
        column_records,
        product_flag_specs,
        product_grid_specs,
        product_code_specs,
        product_name,
        release_name,
        release_transit_spec,
    )


def catalogue(table):
    """Return a catalogue table unchanged, with a TidyRecord.

    A catalogue table (a query result read from a VOTable) has no column
    specification.  This function exists so that every table has the same
    two-value tidy result: (table, TidyRecord).

    Inputs: astropy Table (not changed); its column names are already lower
    case, as the reader makes them.
    Returns: (tidy_table, TidyRecord).  The tidy table is a copy with no
    change.  The record has product "catalogue", an empty release, and
    rows_in == lines_out == len(table).
    """
    tidy_table = table.copy(copy_data=True)
    tidy_record = TidyRecord(
        product="catalogue",
        release="",
        rows_in=len(table),
        slots_per_row=1,
        lines_out=len(table),
        conversions=(),
        asserted_units=(),
        errata=(),
        non_finite={},
    )
    return tidy_table, tidy_record
