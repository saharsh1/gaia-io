"""Epoch-image windows: one line per (transit, detector slot) plus a 2-D window.

Layout of the epoch-image product (facts checked on real files)
---------------------------------------------------------------
One row is one transit.  Detector slot 0 is the Sky Mapper (SM); slots 1 to 9
are the astrometric CCDs AF1 to AF9.  The pixel samples of a transit are in
flat lists.  One list holds the SM window.  Another holds the windows of
AF1 to AF9 one after another.  Two columns of 10 values per row give the size
of the window of each slot: the number of samples along scan and across scan.
A window of slot s holds ``n_along[s] * n_across[s]`` samples, stored along-scan
line by along-scan line, with the across-scan index increasing inside a line.
It reshapes to ``(n_along, n_across)`` in C order.  A slot with no CCD has size
(0, 0).  Some windows are 2-D and some are 1-D (n_across == 1).  Which columns
hold the samples, which slots each list feeds and which columns hold the sizes
is written in ``specs/windows_<release>/<product>.toml``, not in this module.

What this module adds
---------------------
``epoch_image`` unpacks the table with ``gaia_io.tidy.unpack_per_slot`` (one
line per transit and slot, with the acquisition flags decoded line by line
and the parts of ``transit_id``) and ADDS one column, whose name comes from
the windows file.  The cell of line (transit, slot) is the window of that slot, a
2-D array of shape ``(n_along, n_across)`` with the dtype of the samples.
A window stays 2-D.  ``sum_across_scan`` is a separate function that turns a
window into a 1-D along-scan profile; the caller asks for it by name.

Truncated windows (a warning, not a cut)
----------------------------------------
The windows file may have a ``[truncation]`` table.  It names a per-transit
column with one value per along-scan sample, the value of a full sample, and
the slots that the column describes.  ``add_windows`` then adds one boolean
column: True on a line whose window is not empty, whose slot is listed, and
whose transit has at least one sample that is not full (summed over fewer
pixels across scan, or eliminated).  The line and the window are kept as
they are, and the tidy record counts the lines.

Array columns that hold one value per transit (for example the two sample
lists) cannot be repeated by ``unpack_per_slot`` without flattening them.
Here they are taken out of the table before that call and put back as object
columns: the cell on every line of a transit is the array of that transit.
All lines of a transit share the same array object.  No value changes.

What this module never does
---------------------------
It does not sum, resample, normalise, subtract a background or mask anything.
It removes no line and no column.  The input table is not changed.
"""

import dataclasses
import importlib.resources
import tomllib
from dataclasses import dataclass
from pathlib import Path

import astropy.table
import numpy

from gaia_io import flagbits, products, tidy, transitid
from gaia_io.columns import _check_plain_name, columns
from gaia_io.errors import SpecificationError

_EPOCH_IMAGE_PRODUCT = "epoch_image"

_EXPECTED_FILE_KEYS = (
    "product",
    "release",
    "added_column",
    "size_along_column",
    "size_across_column",
    "page",
    "samples",
)
_OPTIONAL_FILE_KEYS = ("truncation",)
_TRUNCATION_KEYS = {"column", "full_value", "slots", "added_column", "page"}


@dataclass(frozen=True)
class TruncationSpec:
    """How to tell that a window is truncated.

    column        per-transit column with one value per along-scan sample
    full_value    the value of a sample that is not truncated
    slots         tuple of the detector slots that the column describes
    added_column  name of the boolean column that is added
    page          documentation page
    """

    column: str
    full_value: int
    slots: tuple
    added_column: str
    page: str


@dataclass(frozen=True)
class WindowSpec:
    """Where the windows of a product come from.

    product, release     which specification this is
    added_column         name of the column that holds the windows
    size_along_column    per-slot sizes along scan (10 values per row)
    size_across_column   per-slot sizes across scan (10 values per row)
    page                 documentation page
    samples              tuple of (sample_column_name, slots), where slots is a
                         tuple of detector slots; the listed slots take their
                         windows from that column, consecutively, in that order
    truncation           a TruncationSpec, or None if the file has none
    """

    product: str
    release: str
    added_column: str
    size_along_column: str
    size_across_column: str
    page: str
    samples: tuple
    truncation: object = None


def _is_count(value) -> bool:
    """Say whether value is an int that is not negative and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _truncation_from_parsed(truncation_table) -> TruncationSpec:
    """Validate the [truncation] table of a windows file and build its TruncationSpec."""
    if not isinstance(truncation_table, dict) or set(truncation_table.keys()) != _TRUNCATION_KEYS:
        raise SpecificationError("windows file has a truncation table with wrong keys")
    for key in ("column", "added_column", "page"):
        if not isinstance(truncation_table[key], str):
            raise SpecificationError(f"windows file has a truncation value of the wrong type: {key}")
    full_value = truncation_table["full_value"]
    if isinstance(full_value, bool) or not isinstance(full_value, int):
        raise SpecificationError("windows file has a truncation value of the wrong type: full_value")
    slots = truncation_table["slots"]
    if not isinstance(slots, list) or len(slots) == 0:
        raise SpecificationError("windows file has truncation slots of the wrong type")
    for slot in slots:
        if not _is_count(slot):
            raise SpecificationError("windows file has a truncation slot that is not a count")
    return TruncationSpec(
        column=truncation_table["column"],
        full_value=full_value,
        slots=tuple(slots),
        added_column=truncation_table["added_column"],
        page=truncation_table["page"],
    )


def _spec_from_parsed(parsed: dict) -> WindowSpec:
    """Validate a parsed windows file and build its WindowSpec."""
    required_keys = set(_EXPECTED_FILE_KEYS)
    allowed_keys = required_keys | set(_OPTIONAL_FILE_KEYS)
    if not required_keys <= set(parsed.keys()) or not set(parsed.keys()) <= allowed_keys:
        raise SpecificationError("windows file has wrong keys")
    for key in _EXPECTED_FILE_KEYS:
        if key == "samples":
            continue
        if not isinstance(parsed[key], str):
            raise SpecificationError(f"windows file has a value of the wrong type: {key}")

    sample_entries = []
    for entry in parsed["samples"]:
        if set(entry.keys()) != {"column", "slots"}:
            raise SpecificationError("windows file has a samples entry with wrong keys")
        if not isinstance(entry["column"], str):
            raise SpecificationError("windows file has a samples column of the wrong type")
        slots = entry["slots"]
        if not isinstance(slots, list):
            raise SpecificationError("windows file has slots of the wrong type")
        for slot in slots:
            if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                raise SpecificationError("windows file has a slot that is not a count")
        sample_entries.append((entry["column"], tuple(slots)))

    truncation = None
    if "truncation" in parsed:
        truncation = _truncation_from_parsed(parsed["truncation"])

    return WindowSpec(
        product=parsed["product"],
        release=parsed["release"],
        added_column=parsed["added_column"],
        size_along_column=parsed["size_along_column"],
        size_across_column=parsed["size_across_column"],
        page=parsed["page"],
        samples=tuple(sample_entries),
        truncation=truncation,
    )


def _load_window_file(path: Path) -> WindowSpec:
    """Parse and validate one windows file from disk.

    Inputs: path of a TOML file.
    Returns: a WindowSpec.  Raises SpecificationError for bad TOML or keys.
    """
    with open(path, "rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("windows file is not valid TOML") from None
    return _spec_from_parsed(parsed)


def window_spec(product_name: str, release_name: str) -> WindowSpec:
    """Read the packaged windows file of a product and release.

    Inputs: product name such as "epoch_image", release name such as "DR4".
    Returns: a WindowSpec.  Raises SpecificationError if there is no such file,
    or if the file is for another product or release.
    """
    _check_plain_name(product_name)
    _check_plain_name(release_name)
    set_name = products.specification_set(release_name)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    packaged = specs_directory / f"windows_{set_name}" / f"{product_name}.toml"
    if not packaged.is_file():
        raise SpecificationError(f"no windows specification: {product_name}")
    with packaged.open("rb") as handle:
        try:
            parsed = tomllib.load(handle)
        except tomllib.TOMLDecodeError:
            raise SpecificationError("windows file is not valid TOML") from None
    spec = _spec_from_parsed(parsed)
    if spec.product != product_name:
        raise SpecificationError("windows file is for another product")
    if spec.release != set_name:
        raise SpecificationError("windows file is for another release")
    return spec


def cut_windows(sample_cells, sizes_along, sizes_across, slots, column_name) -> list:
    """Cut the windows of the listed slots out of one row's flat sample list.

    Inputs:
        sample_cells   flat samples of ONE transit, shape (n_values,)
        sizes_along    samples along scan of every slot of that transit, shape (n_slots,)
        sizes_across   samples across scan of every slot, shape (n_slots,)
        slots          the slots this list feeds, in storage order
        column_name    name of the sample column (used in error messages only)
    Returns: a list with one array per listed slot, each of shape
    (n_along, n_across), C order (along scan is the slow axis), same dtype as
    the samples.  A slot of size (0, 0) gives an empty array of shape (0, 0).
    Raises SpecificationError if a size is negative, or if the sizes of the
    listed slots do not add up exactly to the length of the list.
    """
    samples = numpy.asarray(sample_cells)
    along_values = numpy.asarray(sizes_along)
    across_values = numpy.asarray(sizes_across)

    window_shapes = []
    for slot in slots:
        if slot >= len(along_values) or slot >= len(across_values):
            raise SpecificationError(f"a slot is outside the window sizes: {column_name}")
        n_along = int(along_values[slot])
        n_across = int(across_values[slot])
        if n_along < 0 or n_across < 0:
            raise SpecificationError(f"a window size is negative: {column_name}")
        window_shapes.append((n_along, n_across))

    total_samples = sum(n_along * n_across for n_along, n_across in window_shapes)
    if total_samples != samples.size:
        raise SpecificationError(
            f"the window sizes do not add up to the number of samples: {column_name}"
        )

    windows = []
    offset = 0
    for n_along, n_across in window_shapes:
        block_length = n_along * n_across
        block = samples[offset : offset + block_length]
        offset += block_length
        # (block_length,) -> (n_along, n_across): C order, so element [i, j]
        # is flat index i * n_across + j.  The copy detaches it from the input.
        windows.append(block.reshape(n_along, n_across).copy())
    return windows


def _check_covers_every_slot_once(spec: WindowSpec, slots_per_row: int) -> None:
    """Raise SpecificationError unless the samples entries list each slot exactly once."""
    listed_slots = []
    for _, slots in spec.samples:
        listed_slots.extend(slots)
    if sorted(listed_slots) != list(range(slots_per_row)):
        raise SpecificationError("the windows specification does not cover every slot once")


def _check_columns_exist(table, spec: WindowSpec) -> None:
    """Raise SpecificationError, naming the column, if the table lacks a column the spec needs."""
    needed_names = [spec.size_along_column, spec.size_across_column]
    needed_names.extend(column_name for column_name, _ in spec.samples)
    if spec.truncation is not None:
        needed_names.append(spec.truncation.column)
    for name in needed_names:
        if name not in table.colnames:
            raise SpecificationError(f"the table has no such column: {name}")


def _carried_array_names(column_records) -> list:
    """Return the names of per-transit columns whose cells are arrays, in file order."""
    return [
        record.name
        for record in column_records
        if record.kind == "per_transit" and record.cell == "array"
    ]


def _object_column_repeated(table_column, slots_per_row, name):
    """Repeat the array cell of each transit on every line of that transit.

    Inputs: one table column of shape (rows,) of arrays (object dtype), or a
    fixed-length array column of shape (rows, length); the slot count.
    Returns: an object Column of shape (rows * slots_per_row,); line
    transit * slots + slot holds the array of that transit, unchanged.
    """
    cell_values = numpy.ma.getdata(table_column)
    rows = len(cell_values)
    repeated = numpy.empty(rows * slots_per_row, dtype=object)
    for transit in range(rows):
        transit_cell = numpy.asarray(cell_values[transit])
        for slot in range(slots_per_row):
            repeated[transit * slots_per_row + slot] = transit_cell
    return astropy.table.Column(data=repeated, name=name, unit=table_column.unit)


def truncated_windows(shape_cells, window_cells, slots_per_row, truncation) -> numpy.ndarray:
    """Say, per line, whether the window is truncated.

    Inputs:
        shape_cells    per transit, the values of the truncation column: one
                       value per along-scan sample, or an empty cell if the
                       column does not apply (shape (rows,) of arrays)
        window_cells   the window of every line, shape (rows * slots_per_row,)
        slots_per_row  the number of detector slots of a transit
        truncation     the TruncationSpec
    Returns: bool array of shape (rows * slots_per_row,).  True on a line
    whose slot is listed in the spec, whose window is not empty, and whose
    transit has at least one value that is not the full value and not masked.
    """
    rows = len(shape_cells)
    is_truncated = numpy.zeros(rows * slots_per_row, dtype=bool)
    for transit in range(rows):
        shape_values = numpy.ma.asarray(shape_cells[transit])
        if shape_values.size == 0:
            continue
        differs_from_full = numpy.ma.filled(shape_values != truncation.full_value, False)
        if not differs_from_full.any():
            continue
        for slot in truncation.slots:
            if slot >= slots_per_row:
                raise SpecificationError("a truncation slot is outside the detector slots")
            # Line index = transit * slots_per_row + slot (row-major).
            line = transit * slots_per_row + slot
            if numpy.asarray(window_cells[line]).size > 0:
                is_truncated[line] = True
    return is_truncated


def add_windows(
    table, spec, column_records, product_name, release_name, flag_specs=(), transit_spec=None
):
    """Unpack a per-transit table to one line per (transit, slot) and add the windows.

    Inputs:
        table           astropy Table, one row per transit (not changed)
        spec            the WindowSpec of the product
        column_records  the ColumnRecords of the product, in file order
        product_name    product name, written into the record
        release_name    release name, written into the record
        flag_specs      the FlagSpecs to decode, line by line (may be empty)
        transit_spec    a TransitIdSpec, or None for no transit_id parts
    Returns: (tidy_table, TidyRecord).  The tidy table has the columns of
    ``gaia_io.tidy.unpack_per_slot`` (same order, same values; the decoded
    flag columns and the transit_id parts among the added columns), then the
    boolean truncation column if the spec has a truncation table (see
    ``truncated_windows``; the record counts its True lines in
    ``truncated_windows``), then the added column of the spec.  Its cell on
    line (transit, slot) is a 2-D array of shape (n_along, n_across).
    Nothing is removed or summed.
    Raises SpecificationError if the table lacks a column of the spec, a size
    is wrong (see ``cut_windows``), the spec does not list every slot once, or
    the added column would replace an existing one.
    """
    _check_columns_exist(table, spec)
    differing_names = sorted(
        set(table.colnames).symmetric_difference(record.name for record in column_records)
    )
    if len(differing_names) > 0:
        raise SpecificationError(
            f"the table does not match the column specification: {differing_names[0]}"
        )

    # Array columns with one value per transit are carried outside
    # unpack_per_slot, which would flatten a fixed-length one.
    carried_names = _carried_array_names(column_records)
    kept_records = tuple(record for record in column_records if record.name not in carried_names)
    kept_table = table[[record.name for record in kept_records]]
    tidy_table, tidy_record = tidy.unpack_per_slot(
        kept_table,
        kept_records,
        product_name,
        release_name,
        flag_specs=flag_specs,
        transit_spec=transit_spec,
    )
    slots_per_row = tidy_record.slots_per_row
    _check_covers_every_slot_once(spec, slots_per_row)

    archive_order = [record.name for record in column_records]
    index_names = list(tidy.LINE_INDEX_COLUMNS)

    for name in carried_names:
        tidy_table[name] = _object_column_repeated(table[name], slots_per_row, name)

    if spec.added_column in tidy_table.colnames:
        raise SpecificationError(
            f"a tidy column would replace an existing column: {spec.added_column}"
        )

    rows_in = len(table)
    window_cells = numpy.empty(rows_in * slots_per_row, dtype=object)
    for transit in range(rows_in):
        sizes_along = numpy.ma.getdata(table[spec.size_along_column])[transit]
        sizes_across = numpy.ma.getdata(table[spec.size_across_column])[transit]
        for sample_column_name, slots in spec.samples:
            sample_cells = numpy.ma.getdata(table[sample_column_name])[transit]
            windows = cut_windows(sample_cells, sizes_along, sizes_across, slots, sample_column_name)
            for slot, window in zip(slots, windows):
                # Line index = transit * slots_per_row + slot (row-major).
                window_cells[transit * slots_per_row + slot] = window
    # The truncation warning goes before the windows, so that the windows
    # stay the last column.
    if spec.truncation is not None:
        truncation_name = spec.truncation.added_column
        if truncation_name in tidy_table.colnames or truncation_name == spec.added_column:
            raise SpecificationError(
                f"a tidy column would replace an existing column: {truncation_name}"
            )
        shape_cells = numpy.ma.getdata(table[spec.truncation.column])
        is_truncated = truncated_windows(shape_cells, window_cells, slots_per_row, spec.truncation)
        tidy_table[truncation_name] = astropy.table.Column(data=is_truncated, name=truncation_name)
        tidy_record = dataclasses.replace(
            tidy_record, truncated_windows=((truncation_name, int(is_truncated.sum())),)
        )

    tidy_table[spec.added_column] = astropy.table.Column(
        data=window_cells, name=spec.added_column
    )

    # Put the carried columns back at their place in the file order; the
    # added columns (converted, decoded, transit_id parts) and the windows
    # stay at the end.
    leading_names = index_names + archive_order
    trailing_names = [name for name in tidy_table.colnames if name not in leading_names]
    tidy_table = tidy_table[leading_names + trailing_names]
    return tidy_table, tidy_record


def epoch_image(table, release_name):
    """Tidy an epoch-image table: one line per (transit, slot), plus the windows.

    Inputs: astropy Table, one row per transit (not changed); release name
    such as "DR4".
    Returns: (tidy_table, TidyRecord).  See ``add_windows``.
    """
    column_records = columns(_EPOCH_IMAGE_PRODUCT, release_name)
    spec = window_spec(_EPOCH_IMAGE_PRODUCT, release_name)
    return add_windows(
        table,
        spec,
        column_records,
        _EPOCH_IMAGE_PRODUCT,
        release_name,
        flag_specs=flagbits.flag_specs(_EPOCH_IMAGE_PRODUCT, release_name),
        transit_spec=transitid.transit_id_spec(release_name),
    )


def sum_across_scan(window):
    """Sum a window across scan: the 1-D along-scan profile.

    Inputs: a window of shape (n_along, n_across), or a 1-D array of shape (n_along,).
    Returns: array of shape (n_along,), the sum over the across-scan axis
    (axis 1).  A 1-D input, or a window with n_across == 1, gives the same
    values as a 1-D array.
    This LOSES the across-scan detail.  ``epoch_image`` never does it.

    The result is float64.  The archive stores the samples in single
    precision; adding up to twelve of them in single precision loses digits
    (differences of 2e-7 relative were measured on real windows), so the
    samples are converted first.
    """
    window_array = numpy.asarray(window, dtype=numpy.float64)
    if window_array.ndim == 1:
        return window_array.copy()
    if window_array.ndim != 2:
        raise SpecificationError("a window must have one or two axes")
    # (n_along, n_across) -> (n_along,): axis 1 is the across-scan index.
    return window_array.sum(axis=1)
