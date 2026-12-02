"""Follow-up radial velocities that the user gives, as a table.

gaia-io records what was measured and fits nothing. This module turns the
radial velocities of a follow-up spectrograph, given as arrays, into one
table with the times in barycentric TDB and the velocities in the unit of
the convention. The facts of the convention (the columns and their units, the
accepted time references and formats, the plausible time range, the accepted
reference names, the metadata keys) are data, in ``specs/followup_rv.toml``.
This module reads that file on first use and holds none of those facts.

Contract
--------
rv_table(time, rv, rv_error, *, time_reference, instrument, dataset,
         source_id, source_id_release, time_format="jd", rv_unit="km/s",
         offset_group=None, rv_reference="barycentric", reference="",
         notes="") -> Table
    One row per measurement, the columns of the specification in its order.
    Nothing is stored and no row is dropped. A bad argument raises
    ValueError with a fixed message that holds no value of the data.

read_rv_text(path, column_map, **keywords) -> Table
    Read a text file of velocities (CSV, whitespace, ECSV; astropy guesses
    the format), name its columns with ``column_map`` (file column name to
    "time", "rv", "rv_error" or "instrument"), and return what ``rv_table``
    returns for the keywords. Nothing is stored. A unit of the file on rv or
    rv_error is converted by astropy to ``rv_unit``; a unit on the time column
    is ignored (``time_format`` governs). A bad argument or file raises
    ValueError with a fixed message that holds no value of the file.

add_rv(store, table, original_file=None) -> Path
    Write the table of ``rv_table`` (one dataset) as one file in the folder
    of the source. No other file is read or changed. A dataset that already
    has a file is refused: nothing is overwritten. ``original_file``, the
    user's file, is kept byte for byte. Returns the path of the written file.
get_rv(store, source_id) -> Table | None
    The rows of every dataset file of the source, as one table, or None.
    A read creates nothing.

orblet_inputs(table) -> dict
    The rows with ``keep`` true, as the arrays of a fit with one zero point
    per group: t_mjd, rv, rv_err, offset_index, offset_groups, instruments,
    rows_per_group. Nothing is fitted here.
stack_rv_sets(sets) -> dict
    One such dict from a list of them; the groups are renumbered, the first
    set's first group is index 0, the reference.

The folder
----------
<data_root>/<collection>/followup/<source_id>/
    rv/<dataset>.ecsv            one file per dataset, in the convention
    original/<dataset>/<file>    the user's file, as given
(the folder names and the suffix are in ``specs/followup_rv.toml``).

Follow-up data are the user's, not the archive's: they cannot be fetched
again, and a new dataset comes beside the old ones. So this folder is not a
store of served products: it has no manifest, no versions and no time
stamps. Every file in ``rv/`` counts. The files are ECSV, plain text with
units and types, so they can be read and edited by eye (for example to set
``keep`` to False on a row). This module never deletes and never overwrites:
to change a dataset, add it under a new name and remove the old file
yourself.

What describes one dataset (its time reference, its RV reference, its
reference and its notes) is a column, one value per row. The metadata of a
dataset file holds what describes the source and the writing of the file.

Symbols
-------
bjd_tdb      mid-exposure time, barycentric Julian date, TDB scale (d)
time_given   the time as given, as a Julian date in its own scale (d)
rv           radial velocity, positive = receding (km / s)
rv_error     the 1-sigma error as given (km / s)
offset_group the rows that share one zero point
keep         the user's selection; True on every row made here
"""

import importlib.resources
import re
import tempfile
import tomllib
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy import units
from astropy.io import ascii as astropy_ascii
from astropy.table import Column, MaskedColumn, Table, vstack
from astropy.time import Time

from gaia_io import __version__
from gaia_io.errors import SpecificationError, StoreError

# Fixed refusal messages. None holds a value given by the user.
NO_TIME_REFERENCE_MESSAGE = "rv_table: time_reference is required"
UNKNOWN_TIME_REFERENCE_MESSAGE = (
    "rv_table: time_reference must be one of {accepted}; "
    "a geocentric or unknown time is refused"
)
TIME_FORMAT_MESSAGE = "rv_table: time_format must be one of {accepted}"
NOT_NUMBERS_MESSAGE = "rv_table: time, rv and rv_error must be one-dimensional numbers"
UNEQUAL_LENGTH_MESSAGE = (
    "rv_table: time, rv, rv_error and any per-row instrument or "
    "offset_group must have the same length"
)
NO_ROW_MESSAGE = "rv_table: there is no row"
NOT_FINITE_MESSAGE = "rv_table: time, rv and rv_error must be finite"
NOT_POSITIVE_ERROR_MESSAGE = "rv_table: rv_error must be positive"
TIME_RANGE_MESSAGE = "rv_table: a time is outside the plausible range {earliest} to {latest}"
DATASET_MESSAGE = "rv_table: dataset must be a plain name (pattern {pattern})"
RV_UNIT_MESSAGE = "rv_table: rv_unit must be a unit of velocity"
RV_REFERENCE_MESSAGE = "rv_table: rv_reference must be one of {accepted}"
SOURCE_ID_RELEASE_MESSAGE = "rv_table: source_id_release must be one of {accepted}"
SOURCE_ID_MESSAGE = "rv_table: source_id must be a non-negative integer"
NAME_TEXT_MESSAGE = "rv_table: instrument and offset_group must be non-empty text"
NOT_ASCII_MESSAGE = (
    "rv_table: instrument, offset_group, reference and notes must be ASCII text"
)

READ_NO_FILE_MESSAGE = "read_rv_text: the file does not exist or is not a file"
READ_UNREADABLE_MESSAGE = "read_rv_text: the file cannot be read as a table"
READ_MAP_NOT_DICT_MESSAGE = "read_rv_text: column_map must be a dict"
READ_TARGET_MESSAGE = (
    "read_rv_text: each target of column_map must be one of {accepted}"
)
READ_TARGET_TWICE_MESSAGE = "read_rv_text: a target is mapped to more than one file column"
READ_TARGET_MISSING_MESSAGE = "read_rv_text: column_map must map {required}"
READ_COLUMN_MISSING_MESSAGE = "read_rv_text: a mapped column is not in the file"
READ_INSTRUMENT_TWICE_MESSAGE = (
    "read_rv_text: instrument is mapped to a column and also given as a keyword"
)
READ_UNIT_MESSAGE = "read_rv_text: the unit of an rv or rv_error column is not a velocity"
READ_NOT_NUMBERS_MESSAGE = "read_rv_text: a mapped time, rv or rv_error column is not numbers"
READ_INSTRUMENT_CELL_MESSAGE = "read_rv_text: an instrument cell is empty"

_READ_REQUIRED_TARGETS = ("time", "rv", "rv_error")
_READ_TARGETS = (*_READ_REQUIRED_TARGETS, "instrument")

ADD_NOT_TABLE_MESSAGE = "add_rv: table must be an astropy Table"
ADD_COLUMNS_MESSAGE = (
    "add_rv: the columns must be those of the specification, with a unit "
    "that converts to its unit, without masked cells, and ASCII text"
)
ADD_META_MESSAGE = "add_rv: table.meta must hold every key of the specification, as text or numbers"
ADD_NO_ROW_MESSAGE = "add_rv: there is no row"
ADD_ONE_DATASET_MESSAGE = "add_rv: the table must hold one dataset; add one dataset at a time"
ADD_DATASET_MESSAGE = "add_rv: the dataset must be a plain name (pattern {pattern})"
ADD_SOURCE_ID_MESSAGE = "followup: source_id must be a non-negative integer"
ADD_ORIGINAL_MESSAGE = "add_rv: original_file must be an existing file"
ADD_DATASET_STORED_MESSAGE = (
    "add_rv: this dataset already has a file for the source, and nothing is "
    "overwritten; add it under a new dataset name, and remove the old file yourself"
)
ADD_ORIGINAL_STORED_MESSAGE = (
    "add_rv: a file of this name is already kept as the original of this dataset"
)
ADD_SOURCE_LEVEL_MESSAGE = (
    "add_rv: the table differs from the stored table in a key that "
    "describes the source (source_id, source_id_release)"
)
GET_FILE_MESSAGE = "get_rv: a dataset file does not follow the specification"

INPUTS_NOT_TABLE_MESSAGE = "orblet_inputs: table must be an astropy Table"
INPUTS_COLUMNS_MESSAGE = (
    "orblet_inputs: the columns must be those of the specification, with a unit "
    "that converts to its unit, without masked cells, and ASCII text"
)
INPUTS_NO_KEPT_ROW_MESSAGE = "orblet_inputs: no row has keep true"
INPUTS_MIXED_INSTRUMENT_MESSAGE = (
    "orblet_inputs: a group must hold one instrument; the zero point of a group "
    "belongs to one spectrograph"
)
STACK_NOT_LIST_MESSAGE = "stack_rv_sets: sets must be a non-empty list or tuple"
STACK_BAD_SET_MESSAGE = (
    "stack_rv_sets: each set must be a dict made by orblet_inputs, with exactly "
    "its keys, arrays of one length, lists of one length, and offset_index "
    "values 0 to n-1 of its own groups"
)
STACK_SHARED_GROUP_MESSAGE = (
    "stack_rv_sets: a group name appears in two sets; give the same "
    "offset_group in rv_table to merge their zero points"
)

_INPUT_KEYS = (
    "t_mjd",
    "rv",
    "rv_err",
    "offset_index",
    "offset_groups",
    "instruments",
    "rows_per_group",
)
_INPUT_ARRAY_KEYS = ("t_mjd", "rv", "rv_err", "offset_index")
_INPUT_LIST_KEYS = ("offset_groups", "instruments", "rows_per_group")

_ERFA_DUBIOUS_YEAR = ".*dubious year"  # the text of the ERFA warning silenced for the range bounds
_ALLOWED_DTYPES = ("float64", "str", "bool")
_ALLOWED_LEVELS = ("source", "version")
_TOP_KEYS = {
    "folder",
    "rv_folder",
    "original_folder",
    "file_suffix",
    "dataset_pattern",
    "time_formats",
    "earliest_time",
    "latest_time",
    "rv_references",
    "source_id_releases",
    "column",
    "time_reference",
    "metadata",
}
_COLUMN_KEYS = {"name", "unit", "dtype", "may_be_empty", "meaning"}
_TIME_REFERENCE_KEYS = {"name", "scale", "meaning"}
_METADATA_KEYS = {"name", "level", "meaning"}

_specification_cache: dict = {}


@dataclass(frozen=True)
class ColumnRecord:
    """One column of the table: its name, astropy unit string ("" for none), dtype,
    and whether a text cell may be empty."""

    name: str
    unit: str
    dtype: str
    may_be_empty: bool


@dataclass(frozen=True)
class FollowupSpecification:
    """The follow-up RV convention, as written in ``specs/followup_rv.toml``.

    folder             : the folder beside the release folders that holds the follow-up data
    rv_folder          : in a source's folder, the folder of the dataset files
    original_folder    : in a source's folder, the folder of the user's own files
    file_suffix        : suffix of a dataset file
    dataset_pattern    : regular expression a dataset name must match
    time_formats       : astropy Time formats accepted for the given times
    earliest_time      : ISO text, start of the plausible range of a time
    latest_time        : ISO text, end of the plausible range of a time
    rv_references      : accepted values of rv_reference
    source_id_releases : accepted values of source_id_release
    columns            : tuple of ColumnRecord, in table order
    time_references    : dict from time reference name to astropy time scale
    metadata           : tuple of (key name, level), in table order
    """

    folder: str
    rv_folder: str
    original_folder: str
    file_suffix: str
    dataset_pattern: str
    time_formats: tuple
    earliest_time: str
    latest_time: str
    rv_references: tuple
    source_id_releases: tuple
    columns: tuple
    time_references: dict
    metadata: tuple


def _check_keys(table: dict, expected: set, what: str) -> None:
    """Raise SpecificationError if a table does not have exactly the expected keys.

    Inputs: the parsed table, the set of keys, a short name of the table.
    Returns: nothing.
    """
    if set(table.keys()) != expected:
        raise SpecificationError(f"follow-up specification: {what} has wrong keys")


def _check_text_list(value, what: str) -> tuple:
    """Return a list of non-empty strings as a tuple, or raise SpecificationError.

    Inputs: the parsed value, a short name for the message.
    Returns: tuple of str.
    """
    is_list = isinstance(value, list) and len(value) > 0
    if not is_list or not all(isinstance(item, str) and item for item in value):
        raise SpecificationError(f"follow-up specification: {what} must be a list of text")
    return tuple(value)


def load_specification(path: str | Path) -> FollowupSpecification:
    """Parse and validate a follow-up RV specification file.

    Inputs: path of the TOML file.
    Returns: a FollowupSpecification. Raises SpecificationError for a
    malformed file: a missing or extra key, a column dtype that is not
    float64, str or bool, a column unit astropy cannot parse, a metadata level
    that is not source, dataset or version, a time scale or a time format that
    astropy does not know.
    """
    # step 1, read the file
    with open(path, "rb") as handle:
        parsed = tomllib.load(handle)
    _check_keys(parsed, _TOP_KEYS, "the file")

    # step 2, the plain values
    for key in ("folder", "rv_folder", "original_folder", "file_suffix",
                "dataset_pattern", "earliest_time", "latest_time"):
        if not isinstance(parsed[key], str) or not parsed[key]:
            raise SpecificationError(f"follow-up specification: {key} must be text")
    time_formats = _check_text_list(parsed["time_formats"], "time_formats")
    for time_format in time_formats:
        if time_format not in Time.FORMATS:
            raise SpecificationError("follow-up specification: unknown time format")
    rv_references = _check_text_list(parsed["rv_references"], "rv_references")
    source_id_releases = _check_text_list(parsed["source_id_releases"], "source_id_releases")

    # step 3, the columns, in file order
    columns = []
    for table in parsed["column"]:
        _check_keys(table, _COLUMN_KEYS, "a column")
        if table["dtype"] not in _ALLOWED_DTYPES:
            raise SpecificationError("follow-up specification: column dtype is not allowed")
        try:
            units.Unit(table["unit"])
        except (ValueError, TypeError):
            raise SpecificationError("follow-up specification: column unit is not a unit")
        if not isinstance(table["may_be_empty"], bool):
            raise SpecificationError("follow-up specification: may_be_empty must be true or false")
        columns.append(
            ColumnRecord(table["name"], table["unit"], table["dtype"], table["may_be_empty"])
        )
    if not columns:
        raise SpecificationError("follow-up specification: there is no column")

    # step 4, the time references: name to scale
    time_references = {}
    for table in parsed["time_reference"]:
        _check_keys(table, _TIME_REFERENCE_KEYS, "a time reference")
        if table["scale"] not in Time.SCALES:
            raise SpecificationError("follow-up specification: unknown time scale")
        time_references[table["name"]] = table["scale"]
    if not time_references:
        raise SpecificationError("follow-up specification: there is no time reference")

    # step 5, the metadata keys, in file order
    metadata = []
    for table in parsed["metadata"]:
        _check_keys(table, _METADATA_KEYS, "a metadata key")
        if table["level"] not in _ALLOWED_LEVELS:
            raise SpecificationError("follow-up specification: metadata level is not allowed")
        metadata.append((table["name"], table["level"]))
    if not metadata:
        raise SpecificationError("follow-up specification: there is no metadata key")

    return FollowupSpecification(
        folder=parsed["folder"],
        rv_folder=parsed["rv_folder"],
        original_folder=parsed["original_folder"],
        file_suffix=parsed["file_suffix"],
        dataset_pattern=parsed["dataset_pattern"],
        time_formats=time_formats,
        earliest_time=parsed["earliest_time"],
        latest_time=parsed["latest_time"],
        rv_references=rv_references,
        source_id_releases=source_id_releases,
        columns=tuple(columns),
        time_references=time_references,
        metadata=tuple(metadata),
    )


def specification() -> FollowupSpecification:
    """Return the packaged follow-up RV specification, parsed on first use.

    Inputs: none.
    Returns: a FollowupSpecification.
    """
    if "followup_rv" not in _specification_cache:
        packaged_file = importlib.resources.files("gaia_io") / "specs" / "followup_rv.toml"
        with importlib.resources.as_file(packaged_file) as path:
            _specification_cache["followup_rv"] = load_specification(path)
    return _specification_cache["followup_rv"]


def _accepted_text(names) -> str:
    """Join accepted names into one text for a message (names of the spec, not data)."""
    return ", ".join(names)


def _check_time_reference(time_reference, spec: FollowupSpecification) -> str:
    """Refuse a missing or unaccepted time reference; return its astropy scale."""
    if time_reference is None or (isinstance(time_reference, str) and time_reference == ""):
        raise ValueError(NO_TIME_REFERENCE_MESSAGE)
    if not isinstance(time_reference, str) or time_reference not in spec.time_references:
        raise ValueError(
            UNKNOWN_TIME_REFERENCE_MESSAGE.format(
                accepted=_accepted_text(spec.time_references)
            )
        )
    return spec.time_references[time_reference]


def _check_time_format(time_format, spec: FollowupSpecification) -> None:
    """Refuse a time format that the specification does not accept."""
    if not isinstance(time_format, str) or time_format not in spec.time_formats:
        raise ValueError(
            TIME_FORMAT_MESSAGE.format(accepted=_accepted_text(spec.time_formats))
        )


def _as_numbers(values) -> np.ndarray:
    """Return a one-dimensional float array, or raise the fixed message.

    A copy is made, so the caller's array is never changed.
    """
    try:
        array = np.array(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(NOT_NUMBERS_MESSAGE) from None
    if array.ndim != 1:
        raise ValueError(NOT_NUMBERS_MESSAGE)
    return array


def _row_list(value):
    """Return None for a single name (str or None), or a list of the per-row names."""
    if value is None or isinstance(value, str):
        return None
    try:
        return list(value)
    except TypeError:
        raise ValueError(NAME_TEXT_MESSAGE) from None


def _check_name(name) -> str:
    """Return a non-empty str name, or raise the fixed message."""
    if not isinstance(name, str) or name == "":
        raise ValueError(NAME_TEXT_MESSAGE)
    return str(name)


def _check_ascii(text) -> str:
    """Return a str that is ASCII, or raise the fixed message."""
    if not isinstance(text, str) or not text.isascii():
        raise ValueError(NOT_ASCII_MESSAGE)
    return str(text)


def _check_rv_unit(rv_unit, spec_unit: str) -> None:
    """Refuse an rv_unit that astropy cannot parse or that cannot convert to the spec unit."""
    try:
        given_unit = units.Unit(rv_unit)
        given_unit.to(units.Unit(spec_unit))
    except (ValueError, TypeError, units.UnitsError):
        raise ValueError(RV_UNIT_MESSAGE) from None


def _check_source_id(source_id) -> int:
    """Return the source id as a Python int, or raise the fixed message."""
    if isinstance(source_id, bool) or not isinstance(source_id, (int, np.integer)):
        raise ValueError(SOURCE_ID_MESSAGE)
    if source_id < 0:
        raise ValueError(SOURCE_ID_MESSAGE)
    return int(source_id)


def rv_table(time, rv, rv_error, *, time_reference, instrument, dataset, source_id,
             source_id_release, time_format="jd", rv_unit="km/s", offset_group=None,
             rv_reference="barycentric", reference="", notes=""):
    """Make the follow-up RV table of one source and one dataset.

    The scale change UTC to TDB is made by astropy (TDB - UTC = 69.2 s in
    2025). For ``hjd_utc`` the light time from the Sun to the barycentre is
    NOT removed: the result differs from a true BJD_TDB by that light time,
    at most 4.6 s over 1990-2035 (computed with the astropy ephemeris).
    ``rv_reference`` is recorded, not converted. Nothing is stored and no row
    is dropped.

    Inputs:
        time              : 1-D numbers, the mid-exposure times, in the
                            ``time_format`` and the reference and scale of
                            ``time_reference`` (days)
        rv                : 1-D numbers, radial velocities, in ``rv_unit``
        rv_error          : 1-D numbers, the 1-sigma errors, in ``rv_unit``
        time_reference    : name of the time reference, one that the
                            specification lists (bjd_tdb, bjd_utc, hjd_utc, jd_tcb)
        instrument        : str for every row, or one str per row
        dataset           : plain name, matching the specification pattern
        source_id         : the Gaia source identifier, a non-negative int
        source_id_release : the release of the identifier ("DR3" or "DR4")
        time_format       : astropy Time format of ``time`` ("jd" or "mjd")
        rv_unit           : astropy unit string of rv and rv_error, any
                            velocity unit ("km/s", "m/s", ...)
        offset_group      : None for "<instrument>.<dataset>" on each row; a
                            str for every row; or one str per row
        rv_reference      : "barycentric" or "heliocentric", recorded only
        reference         : text, bibcode or observer (ASCII)
        notes             : free text (ASCII)

    Returns: an astropy Table with the columns of the specification, in its
    order, each with the unit of the specification:
        bjd_tdb      (d)      the given time converted to TDB; for a
                              bjd_tdb input, the given number
        time_given   (d)      the given time as a Julian date, in its own
                              scale
        rv, rv_error (km / s) converted from ``rv_unit`` by astropy
        instrument, dataset, offset_group    text
        time_reference, rv_reference, reference, notes
                              text, as given, the same on every row
                              (reference and notes may be empty)
        keep                  bool, True on every row
    ``table.meta`` holds, in the order of the specification: source_id (int),
    source_id_release, converter_version (the gaia-io version), written_utc (ISO 8601,
    UTC, to the second).

    Raises ValueError, with a fixed message that holds no value of the data,
    for: no time_reference; a time_reference that is not listed (a
    geocentric time, an unknown name); a time_format that is not listed; time,
    rv or rv_error that are not one-dimensional numbers; unequal lengths
    (also of a per-row instrument or offset_group); no row; a value that is
    not finite; an rv_error that is not positive; a time outside the
    plausible range of the specification; a dataset that is not a plain name;
    an rv_unit that is not a velocity unit; an rv_reference or a
    source_id_release that is not listed; a source_id that is not a
    non-negative integer; an instrument or offset_group that is not
    non-empty text; text that is not ASCII.
    """
    spec = specification()

    # step 1, the time reference and the time format
    scale = _check_time_reference(time_reference, spec)
    _check_time_format(time_format, spec)

    # step 2, the numbers: one-dimensional arrays of the same length
    time_values = _as_numbers(time)
    rv_values = _as_numbers(rv)
    rv_error_values = _as_numbers(rv_error)
    row_count = len(time_values)
    instrument_rows = _row_list(instrument)
    offset_rows = _row_list(offset_group)
    lengths = [len(rv_values), len(rv_error_values)]
    for rows in (instrument_rows, offset_rows):
        if rows is not None:
            lengths.append(len(rows))
    if any(length != row_count for length in lengths):
        raise ValueError(UNEQUAL_LENGTH_MESSAGE)
    if row_count == 0:
        raise ValueError(NO_ROW_MESSAGE)

    # step 3, finite values and positive errors
    for values in (time_values, rv_values, rv_error_values):
        if not np.all(np.isfinite(values)):
            raise ValueError(NOT_FINITE_MESSAGE)
    if not np.all(rv_error_values > 0):
        raise ValueError(NOT_POSITIVE_ERROR_MESSAGE)

    # step 4, the times: in the plausible range, in the scale of the reference
    range_message = TIME_RANGE_MESSAGE.format(
        earliest=spec.earliest_time, latest=spec.latest_time
    )
    try:
        given = Time(time_values, format=time_format, scale=scale)
        given_jd = given.jd
    except (ValueError, OverflowError):
        raise ValueError(range_message) from None
    with warnings.catch_warnings():
        # a far-future UTC bound is a "dubious year" to ERFA (no leap
        # second is known so far ahead); it is only a bound.  Matched by its
        # text, because astropy no longer exports the warning class.
        warnings.filterwarnings("ignore", message=_ERFA_DUBIOUS_YEAR)
        earliest_jd = Time(spec.earliest_time, format="isot", scale=scale).jd
        latest_jd = Time(spec.latest_time, format="isot", scale=scale).jd
    if np.any(given_jd < earliest_jd) or np.any(given_jd > latest_jd):
        raise ValueError(range_message)

    # step 5, the dataset name
    if not isinstance(dataset, str) or re.fullmatch(spec.dataset_pattern, dataset) is None:
        raise ValueError(DATASET_MESSAGE.format(pattern=spec.dataset_pattern))

    # step 6, the velocity unit
    spec_rv_unit = _spec_column(spec, "rv").unit
    _check_rv_unit(rv_unit, spec_rv_unit)

    # step 7, the reference names and the source id
    if not isinstance(rv_reference, str) or rv_reference not in spec.rv_references:
        raise ValueError(
            RV_REFERENCE_MESSAGE.format(accepted=_accepted_text(spec.rv_references))
        )
    if not isinstance(source_id_release, str) or source_id_release not in spec.source_id_releases:
        raise ValueError(
            SOURCE_ID_RELEASE_MESSAGE.format(accepted=_accepted_text(spec.source_id_releases))
        )
    source_id_value = _check_source_id(source_id)

    # step 8, the text: instrument and offset_group names, then reference and notes
    if instrument_rows is None:
        instrument_rows = [_check_name(instrument)] * row_count
    else:
        instrument_rows = [_check_name(name) for name in instrument_rows]
    if offset_group is None:
        offset_rows = [f"{name}.{dataset}" for name in instrument_rows]
    elif offset_rows is None:
        offset_rows = [_check_name(offset_group)] * row_count
    else:
        offset_rows = [_check_name(name) for name in offset_rows]
    for text in (*instrument_rows, *offset_rows, reference, notes):
        _check_ascii(text)

    # step 9, the conversions, by astropy
    spec_rv_error_unit = _spec_column(spec, "rv_error").unit
    rv_converted = units.Quantity(rv_values, rv_unit).to(units.Unit(spec_rv_unit)).value
    rv_error_converted = (
        units.Quantity(rv_error_values, rv_unit).to(units.Unit(spec_rv_error_unit)).value
    )
    column_values = {
        "bjd_tdb": given.tdb.jd,
        "time_given": given_jd,
        "rv": rv_converted,
        "rv_error": rv_error_converted,
        "instrument": instrument_rows,
        "dataset": [str(dataset)] * row_count,
        "offset_group": offset_rows,
        # what describes the dataset: the same value on every row of it
        "time_reference": [str(time_reference)] * row_count,
        "rv_reference": [str(rv_reference)] * row_count,
        "reference": [str(reference)] * row_count,
        "notes": [str(notes)] * row_count,
        "keep": np.ones(row_count, dtype=bool),
    }

    # step 10, the table, with the columns of the specification
    table = Table()
    for record in spec.columns:
        if record.name not in column_values:
            raise SpecificationError("follow-up specification names a column the code does not make")
        data = np.asarray(column_values[record.name], dtype=record.dtype)
        table[record.name] = Column(data, name=record.name, unit=record.unit or None)

    # step 11, the metadata, in the order of the specification
    meta_values = {
        "source_id": source_id_value,
        "source_id_release": source_id_release,
        "converter_version": __version__,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for key, _level in spec.metadata:
        if key not in meta_values:
            raise SpecificationError("follow-up specification names a key the code does not make")
        table.meta[key] = meta_values[key]
    return table


def _spec_column(spec: FollowupSpecification, name: str) -> ColumnRecord:
    """Return the column record of a name, or raise SpecificationError.

    Inputs: the specification, the column name.
    Returns: a ColumnRecord.
    """
    for record in spec.columns:
        if record.name == name:
            return record
    raise SpecificationError("follow-up specification has no such column")


def _check_column_map(column_map) -> None:
    """Refuse a column_map that is not a dict, or whose targets are wrong.

    Inputs: the argument.
    Returns: nothing.
    """
    if not isinstance(column_map, dict):
        raise ValueError(READ_MAP_NOT_DICT_MESSAGE)
    targets = list(column_map.values())
    for target in targets:
        if not isinstance(target, str) or target not in _READ_TARGETS:
            raise ValueError(READ_TARGET_MESSAGE.format(accepted=_accepted_text(_READ_TARGETS)))
    if len(set(targets)) != len(targets):
        raise ValueError(READ_TARGET_TWICE_MESSAGE)
    for required in _READ_REQUIRED_TARGETS:
        if required not in targets:
            raise ValueError(
                READ_TARGET_MISSING_MESSAGE.format(
                    required=_accepted_text(_READ_REQUIRED_TARGETS)
                )
            )


def _numbers_of_column(column) -> np.ndarray:
    """Return a column as floats; a masked cell becomes NaN.

    Inputs: an astropy Column or MaskedColumn.
    Returns: a 1-D float array. Raises ValueError (fixed message) if the
    column is not numbers.
    """
    try:
        masked = np.ma.asarray(column).astype(float)
    except (TypeError, ValueError):
        raise ValueError(READ_NOT_NUMBERS_MESSAGE) from None
    return np.ma.filled(masked, np.nan)


def _velocity_in_unit(column, wanted_unit: units.UnitBase) -> np.ndarray:
    """Return the numbers of a velocity column, in the wanted unit.

    A column without a unit is taken to be in the wanted unit already. A
    column with a unit is converted by astropy; a unit that is not a velocity
    raises ValueError (fixed message).

    Inputs: the column, the astropy unit of the result.
    Returns: a 1-D float array.
    """
    values = _numbers_of_column(column)
    file_unit = getattr(column, "unit", None)
    if file_unit is None:
        return values
    try:
        return units.Quantity(values, file_unit).to(wanted_unit).value
    except (ValueError, TypeError, units.UnitsError):
        raise ValueError(READ_UNIT_MESSAGE) from None


def _instrument_of_column(column) -> list:
    """Return the per-row instrument text of a column; refuse an empty cell.

    Inputs: the column.
    Returns: list of str.
    """
    if np.any(np.ma.getmaskarray(column)):
        raise ValueError(READ_INSTRUMENT_CELL_MESSAGE)
    names = [str(value) for value in column]
    if any(name.strip() == "" for name in names):
        raise ValueError(READ_INSTRUMENT_CELL_MESSAGE)
    return names


def read_rv_text(path, column_map, **keywords):
    """Read velocities from a text file and make the follow-up RV table.

    astropy guesses the format (CSV, whitespace-separated, ECSV). Nothing is
    stored. The unit of a time column in the file is ignored: ``time_format``
    governs. A unit on the rv or rv_error column (ECSV can carry one) is
    converted by astropy from the file unit to ``rv_unit``; a column without a
    unit is taken to be in ``rv_unit``. A masked (empty) cell of a numeric
    column becomes NaN, so that ``rv_table`` refuses it as not finite.

    Inputs:
        path       : path of the text file
        column_map : dict from a column name of the file to "time", "rv",
                     "rv_error" or "instrument". time, rv and rv_error are
                     required; instrument is optional and gives one
                     instrument per row, and then the ``instrument`` keyword
                     must not be given
        keywords   : the keyword arguments of ``rv_table`` (time_reference,
                     instrument, dataset, source_id, source_id_release,
                     time_format, rv_unit, offset_group, rv_reference,
                     reference, notes)

    Returns: the astropy Table of ``rv_table``.

    Raises ValueError, with a fixed message that holds no value of the file
    (no path, no column name, no text of the file), for: a file that does not
    exist or is not a file; a file astropy cannot read; a column_map that is
    not a dict; a target that is not one of the four; a target mapped twice;
    a required target missing; a mapped column that is not in the file;
    instrument both mapped and given; a unit of rv or rv_error that is not a
    velocity; a mapped numeric column that is not numbers; an empty
    instrument cell. All other refusals are those of ``rv_table``.
    """
    # step 1, the arguments
    _check_column_map(column_map)
    try:
        is_file = Path(path).is_file()
    except (TypeError, ValueError, OSError):
        is_file = False
    if not is_file:
        raise ValueError(READ_NO_FILE_MESSAGE)
    if "instrument" in column_map.values() and "instrument" in keywords:
        raise ValueError(READ_INSTRUMENT_TWICE_MESSAGE)
    rv_unit = keywords.get("rv_unit", "km/s")
    try:
        wanted_unit = units.Unit(rv_unit)
    except (ValueError, TypeError):
        raise ValueError(RV_UNIT_MESSAGE) from None

    # step 2, read the file; the message of astropy may hold text of the file
    try:
        file_table = astropy_ascii.read(str(path))
    except Exception:
        raise ValueError(READ_UNREADABLE_MESSAGE) from None
    for file_name in column_map:
        if file_name not in file_table.colnames:
            raise ValueError(READ_COLUMN_MISSING_MESSAGE)

    # step 3, the columns, by their targets
    column_of_target = {target: file_name for file_name, target in column_map.items()}
    time_values = _numbers_of_column(file_table[column_of_target["time"]])
    rv_values = _velocity_in_unit(file_table[column_of_target["rv"]], wanted_unit)
    rv_error_values = _velocity_in_unit(file_table[column_of_target["rv_error"]], wanted_unit)
    if "instrument" in column_of_target:
        keywords["instrument"] = _instrument_of_column(file_table[column_of_target["instrument"]])

    # step 4, the table
    return rv_table(time_values, rv_values, rv_error_values, **keywords)


def _check_id(source_id, message: str) -> int:
    """Return a non-negative int, or raise ValueError with the given message."""
    if isinstance(source_id, bool) or not isinstance(source_id, (int, np.integer)) or source_id < 0:
        raise ValueError(message)
    return int(source_id)


def _text_of(value) -> str:
    """Return text, decoding bytes (FITS gives text columns back as bytes)."""
    if isinstance(value, bytes):
        return value.decode("ascii")
    return str(value)


def _in_spec_unit(column, record: ColumnRecord, message: str, error_class):
    """Return the numbers of a column, converted by astropy to the unit of the spec.

    Inputs: the column, its ColumnRecord, the message and the error class to raise.
    Returns: a 1-D float array.
    """
    spec_unit = units.Unit(record.unit)
    values = np.asarray(column, dtype=float)
    if column.unit is None:
        raise error_class(message)
    if column.unit == spec_unit:
        return values
    try:
        return units.Quantity(values, column.unit).to(spec_unit).value
    except (ValueError, TypeError, units.UnitsError):
        raise error_class(message) from None


def _spec_table(table, spec: FollowupSpecification, message: str, error_class) -> Table:
    """Return a new Table with the spec columns, in spec order, units and dtypes.

    Inputs: a Table, the specification, a message and an error class.
    Returns: a Table without metadata. Raises error_class if a column is
    missing, extra, masked, not convertible, or text that is not ASCII.
    """
    wanted = [record.name for record in spec.columns]
    if len(table.colnames) != len(wanted) or set(table.colnames) != set(wanted):
        raise error_class(message)
    result = Table()
    for record in spec.columns:
        column = table[record.name]
        # masked: True where the cell has no value.  FITS gives an empty text
        # cell back as a missing value, so in a text column that may be empty
        # a missing value is read as empty text; anywhere else it is refused.
        masked = np.ma.getmaskarray(column)
        empty_text_allowed = record.dtype == "str" and record.may_be_empty
        if np.any(masked) and not empty_text_allowed:
            raise error_class(message)
        try:
            if record.unit:
                data = _in_spec_unit(column, record, message, error_class)
            elif record.dtype == "str":
                texts = []
                for row_index in range(len(column)):  # row_index counts the rows
                    if masked[row_index]:
                        texts.append("")
                    else:
                        texts.append(_text_of(column[row_index]))
                data = np.asarray(texts, dtype="str")
                if not all(text.isascii() for text in data):
                    raise error_class(message)
                if not record.may_be_empty and not all(text != "" for text in data):
                    raise error_class(message)
            else:
                data = np.asarray(column, dtype=record.dtype)
        except (TypeError, ValueError, UnicodeDecodeError):
            raise error_class(message) from None
        result[record.name] = Column(data, name=record.name, unit=record.unit or None)
    return result


def _keys_of_level(spec: FollowupSpecification, level: str) -> list:
    """Return the metadata key names of one level, in spec order."""
    return [key for key, key_level in spec.metadata if key_level == level]


def _same_meta(first, second, keys) -> bool:
    """Return True if two metadata dicts agree on keys; text compares without trailing spaces."""
    for key in keys:
        left, right = first[key], second[key]
        if isinstance(left, str) and isinstance(right, str):
            left, right = left.rstrip(), right.rstrip()
        if left != right:
            return False
    return True


def _source_folder(store, spec: FollowupSpecification, source_id: int) -> Path:
    """Return the follow-up folder of a source; nothing is created.

    Inputs: the Store of the collection, the specification, the source id.
    Returns: ``<data_root>/<collection>/<folder>/<source_id>``.
    """
    return store.collection_directory / spec.folder / str(int(source_id))


def _read_dataset_file(path: Path, spec: FollowupSpecification, source_id: int):
    """Read one dataset file and check it against the specification.

    Inputs: the path of the file, the specification, the source id of the
    folder the file is in.
    Returns: (the Table with the spec columns in spec order and no metadata,
    the dict of its "source" metadata values). Raises StoreError (fixed
    message) if the file cannot be read, does not have the columns of the
    specification, holds rows of another dataset than its name says, or
    names another source than its folder.
    """
    # step 1, the file: ECSV keeps the units, the types and the metadata
    try:
        read_table = Table.read(path, format="ascii.ecsv")
    except Exception:
        raise StoreError(GET_FILE_MESSAGE) from None
    table = _spec_table(read_table, spec, GET_FILE_MESSAGE, StoreError)

    # step 2, the rows are those of the dataset the file name gives
    dataset_of_name = path.name[: -len(spec.file_suffix)]
    if len(table) == 0 or set(table["dataset"]) != {dataset_of_name}:
        raise StoreError(GET_FILE_MESSAGE)

    # step 3, the metadata that describes the source
    source_values = {}
    for key in _keys_of_level(spec, "source"):
        if key not in read_table.meta:
            raise StoreError(GET_FILE_MESSAGE)
        source_values[key] = read_table.meta[key]
    try:
        source_values["source_id"] = _check_id(source_values["source_id"], GET_FILE_MESSAGE)
    except ValueError:
        raise StoreError(GET_FILE_MESSAGE) from None
    if source_values["source_id"] != int(source_id):
        raise StoreError(GET_FILE_MESSAGE)
    return table, source_values


def get_rv(store, source_id):
    """Return the follow-up RVs of a source: the rows of all its dataset files, or None.

    Every file in the ``rv`` folder of the source counts: there is no
    manifest and no current version. The files are read in the order of
    their names. A read creates no folder and no file.

    Inputs:
        store     : the usual Store of the collection (any release); the
                    follow-up folder is beside its release folders
        source_id : the Gaia source identifier, a non-negative int

    Returns: an astropy Table with the columns of the specification, in its
    order and units, the rows of the datasets one after the other; ``meta``
    holds the keys that describe the source (source_id as int,
    source_id_release). None if the source has no dataset file. Raises
    ValueError for a source_id that is not a non-negative int, and StoreError
    (fixed message) if a file does not follow the specification or two files
    disagree on the source.
    """
    spec = specification()
    source_id_value = _check_id(source_id, ADD_SOURCE_ID_MESSAGE)

    # step 1, the dataset files, by name; no folder means no follow-up RVs
    rv_folder = _source_folder(store, spec, source_id_value) / spec.rv_folder
    if not rv_folder.is_dir():
        return None
    paths = sorted(path for path in rv_folder.iterdir() if path.name.endswith(spec.file_suffix))
    if not paths:
        return None

    # step 2, read each file; all must describe the same source
    tables = []
    source_values = None
    for path in paths:
        table, values_of_file = _read_dataset_file(path, spec, source_id_value)
        if source_values is None:
            source_values = values_of_file
        elif not _same_meta(source_values, values_of_file, list(source_values)):
            raise StoreError(GET_FILE_MESSAGE)
        tables.append(table)

    # step 3, one table, the datasets one after the other
    if len(tables) == 1:
        stacked = tables[0]
    else:
        stacked = vstack(tables)
    for key, value in source_values.items():
        stacked.meta[key] = value
    return stacked


def _write_new_file(target: Path, content: bytes) -> None:
    """Write a file that must not exist yet; an existing file is never overwritten.

    Inputs: the path and the bytes.
    Returns: nothing. Raises FileExistsError if the path exists.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as handle:  # "x": fail if the file exists
        handle.write(content)


def add_rv(store, table, original_file=None):
    """Write the follow-up RV table of one dataset as one file in the folder of its source.

    The file is ``rv/<dataset>.ecsv``. No other file is read or changed, so
    datasets are independent of each other. Nothing is overwritten: a dataset
    that already has a file is refused. To change a dataset, add it under a
    new dataset name and remove the old file yourself. The user's file, if
    given, is kept as ``original/<dataset>/<its name>``, after the table is
    written. The checks are all made before anything is written.

    Inputs:
        store         : the usual Store of the collection; the follow-up
                        folder is beside its release folders
        table         : the Table of ``rv_table``; columns of the
                        specification in any order (written in spec order); a
                        unit that differs is converted by astropy
        original_file : path of the user's file, kept byte for byte, or None

    Returns: the path of the written dataset file.

    Raises ValueError (fixed message) for: a table that is not a Table; a
    column set that is not the specification's, a unit that does not convert,
    a missing cell or text that is not ASCII; a missing metadata key; no row;
    more than one dataset; a dataset name that does not match the
    specification pattern; a source_id that is not a non-negative int; an
    original_file that is not an existing file. Raises StoreError (fixed
    message) for: a dataset that already has a file; an original file name
    already kept for the dataset; a source_id_release that differs from the
    files of the source.
    """
    spec = specification()

    # step 1, check the table and the file; nothing is written
    if not isinstance(table, Table):
        raise ValueError(ADD_NOT_TABLE_MESSAGE)
    new_rows = _spec_table(table, spec, ADD_COLUMNS_MESSAGE, ValueError)
    for key, _level in spec.metadata:
        value = table.meta.get(key)
        if isinstance(value, bool) or not isinstance(value, (str, int, float, np.integer, np.floating)):
            raise ValueError(ADD_META_MESSAGE)
    new_meta = {key: table.meta[key] for key, _level in spec.metadata}
    source_id = _check_id(new_meta["source_id"], ADD_SOURCE_ID_MESSAGE)
    new_meta["source_id"] = source_id
    if len(new_rows) == 0:
        raise ValueError(ADD_NO_ROW_MESSAGE)
    datasets = set(new_rows["dataset"])
    if len(datasets) != 1:
        raise ValueError(ADD_ONE_DATASET_MESSAGE)
    dataset = str(datasets.pop())
    if re.fullmatch(spec.dataset_pattern, dataset) is None:
        raise ValueError(ADD_DATASET_MESSAGE.format(pattern=spec.dataset_pattern))
    if original_file is not None:
        try:
            original_is_file = Path(original_file).is_file()
        except (TypeError, ValueError, OSError):
            original_is_file = False
        if not original_is_file:
            raise ValueError(ADD_ORIGINAL_MESSAGE)

    # step 2, the places; a file that exists is never overwritten
    source_folder = _source_folder(store, spec, source_id)
    dataset_path = source_folder / spec.rv_folder / f"{dataset}{spec.file_suffix}"
    if dataset_path.exists():
        raise StoreError(ADD_DATASET_STORED_MESSAGE)
    original_path = None
    if original_file is not None:
        original_path = source_folder / spec.original_folder / dataset / Path(original_file).name
        if original_path.exists():
            raise StoreError(ADD_ORIGINAL_STORED_MESSAGE)

    # step 3, the source must be the one the other files of the folder describe
    stored = get_rv(store, source_id)
    if stored is not None:
        source_keys = _keys_of_level(spec, "source")
        if not _same_meta(stored.meta, new_meta, source_keys):
            raise StoreError(ADD_SOURCE_LEVEL_MESSAGE)

    # step 4, the text of the file, made in the system temporary directory
    for key, value in new_meta.items():
        if isinstance(value, np.generic):
            value = value.item()  # a plain Python number or text in the file header
        new_rows.meta[key] = value
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_file = Path(temporary_directory) / dataset_path.name
        new_rows.write(temporary_file, format="ascii.ecsv")
        content = temporary_file.read_bytes()

    # step 5, the dataset file, then the user's file
    try:
        _write_new_file(dataset_path, content)
    except FileExistsError:
        raise StoreError(ADD_DATASET_STORED_MESSAGE) from None
    if original_path is not None:
        try:
            _write_new_file(original_path, Path(original_file).read_bytes())
        except FileExistsError:
            raise StoreError(ADD_ORIGINAL_STORED_MESSAGE) from None
    return dataset_path


def orblet_inputs(table):
    """Return the arrays of a fit with one zero point per group, for the kept rows.

    Only rows with ``keep`` true are used. The groups are the ``offset_group``
    values of those rows, numbered in the order of their first appearance:
    the group of the first kept row is index 0, the reference zero point.
    The arrays are what ``orblet.linear_solve_rv`` and ``orblet.loglike``
    take (one design column per extra zero point). orblet is not a
    dependency of this module, and this module fits nothing.

    The number of zero points is ``len(offset_groups)``. The number of
    instruments is ``len(set(instruments))``. A group with fewer than 3 rows
    carries almost no information on its zero point: the counts are reported
    in ``rows_per_group``, and the fit decides.

    Inputs:
        table : the Table of ``rv_table`` or ``get_rv`` (columns of the
                specification in any order, a unit that differs is converted
                by astropy)

    Returns: a dict with these keys, in this order:
        t_mjd          : float64 array, mid-exposure times, MJD, TDB scale (d)
        rv             : float64 array, radial velocities (km / s)
        rv_err         : float64 array, the 1-sigma errors (km / s)
        offset_index   : int64 array, the group of each row, 0 to n-1
        offset_groups  : list of str, the group names, in index order
        instruments    : list of str, the instrument of each group, in index order
        rows_per_group : list of int, the kept rows of each group, in index order

    Raises ValueError (fixed message) for: a table that is not a Table; a
    column set that is not the specification's, a unit that does not convert,
    a masked cell or text that is not ASCII; no row with ``keep`` true; a group
    whose kept rows have more than one instrument.
    """
    spec = specification()

    # step 1, the table in the units and columns of the specification
    if not isinstance(table, Table):
        raise ValueError(INPUTS_NOT_TABLE_MESSAGE)
    normal = _spec_table(table, spec, INPUTS_COLUMNS_MESSAGE, ValueError)

    # step 2, the kept rows
    kept = normal[np.asarray(normal["keep"], dtype=bool)]
    if len(kept) == 0:
        raise ValueError(INPUTS_NO_KEPT_ROW_MESSAGE)

    # step 3, the groups, numbered by first appearance
    group_names = [str(name) for name in kept["offset_group"]]
    instrument_names = [str(name) for name in kept["instrument"]]
    offset_groups = []
    instruments = []
    rows_per_group = []
    offset_index = np.zeros(len(kept), dtype=np.int64)
    for row_number, group_name in enumerate(group_names):
        if group_name not in offset_groups:
            offset_groups.append(group_name)
            instruments.append(instrument_names[row_number])
            rows_per_group.append(0)
        group_number = offset_groups.index(group_name)
        if instrument_names[row_number] != instruments[group_number]:
            raise ValueError(INPUTS_MIXED_INSTRUMENT_MESSAGE)
        rows_per_group[group_number] += 1
        offset_index[row_number] = group_number

    # step 4, the times in MJD, TDB, by astropy
    t_mjd = Time(np.asarray(kept["bjd_tdb"], dtype=float), format="jd", scale="tdb").mjd

    return {
        "t_mjd": np.asarray(t_mjd, dtype=np.float64),
        "rv": np.asarray(kept["rv"], dtype=np.float64),
        "rv_err": np.asarray(kept["rv_error"], dtype=np.float64),
        "offset_index": offset_index,
        "offset_groups": offset_groups,
        "instruments": instruments,
        "rows_per_group": rows_per_group,
    }


def _check_input_set(one_set) -> None:
    """Refuse a set that ``orblet_inputs`` could not have made.

    Inputs: the candidate set.
    Returns: nothing. Raises ValueError (fixed message).
    """
    if not isinstance(one_set, dict) or tuple(sorted(one_set)) != tuple(sorted(_INPUT_KEYS)):
        raise ValueError(STACK_BAD_SET_MESSAGE)
    try:
        arrays = {key: np.asarray(one_set[key]) for key in _INPUT_ARRAY_KEYS}
        lists = {key: list(one_set[key]) for key in _INPUT_LIST_KEYS}
    except (TypeError, ValueError):
        raise ValueError(STACK_BAD_SET_MESSAGE) from None
    row_counts = {len(array) for array in arrays.values()}
    group_counts = {len(items) for items in lists.values()}
    if any(array.ndim != 1 for array in arrays.values()):
        raise ValueError(STACK_BAD_SET_MESSAGE)
    if len(row_counts) != 1 or len(group_counts) != 1:
        raise ValueError(STACK_BAD_SET_MESSAGE)
    group_count = group_counts.pop()
    if len(set(lists["offset_groups"])) != group_count:
        raise ValueError(STACK_BAD_SET_MESSAGE)
    indices = arrays["offset_index"]
    if len(indices) > 0 and not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(STACK_BAD_SET_MESSAGE)
    if set(indices.tolist()) != set(range(group_count)):
        raise ValueError(STACK_BAD_SET_MESSAGE)


def stack_rv_sets(sets):
    """Join several dicts of ``orblet_inputs`` into one.

    The arrays are joined in the order of ``sets``. The groups are renumbered:
    the indices of each set are shifted by the number of groups of the sets
    before it, so the first set's first group stays index 0, the reference.
    A group name that appears in two sets is refused, not merged: to merge two
    zero points, give the same ``offset_group`` in ``rv_table``. The inputs
    are not modified.

    Inputs:
        sets : a non-empty list or tuple of dicts made by ``orblet_inputs``

    Returns: one dict with the same seven keys, in the same order.

    Raises ValueError (fixed message) for: ``sets`` that is not a non-empty
    list or tuple; a set that is not a dict with exactly the seven keys, whose
    arrays or lists differ in length, or whose offset_index values are not 0
    to n-1 of its own groups; a group name in two sets.
    """
    # step 1, the arguments
    if not isinstance(sets, (list, tuple)) or len(sets) == 0:
        raise ValueError(STACK_NOT_LIST_MESSAGE)
    for one_set in sets:
        _check_input_set(one_set)

    # step 2, join the sets, shifting the group numbers
    pieces = {key: [] for key in _INPUT_ARRAY_KEYS}
    offset_groups = []
    instruments = []
    rows_per_group = []
    for one_set in sets:
        for name in one_set["offset_groups"]:
            if name in offset_groups:
                raise ValueError(STACK_SHARED_GROUP_MESSAGE)
        shift = len(offset_groups)
        for key in ("t_mjd", "rv", "rv_err"):
            pieces[key].append(np.asarray(one_set[key], dtype=np.float64))
        pieces["offset_index"].append(np.asarray(one_set["offset_index"], dtype=np.int64) + shift)
        offset_groups.extend(one_set["offset_groups"])
        instruments.extend(one_set["instruments"])
        rows_per_group.extend(one_set["rows_per_group"])

    return {
        "t_mjd": np.concatenate(pieces["t_mjd"]),
        "rv": np.concatenate(pieces["rv"]),
        "rv_err": np.concatenate(pieces["rv_err"]),
        "offset_index": np.concatenate(pieces["offset_index"]),
        "offset_groups": offset_groups,
        "instruments": instruments,
        "rows_per_group": rows_per_group,
    }
