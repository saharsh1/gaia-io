"""The open-data examples: a collection that anyone can set up, with no account.

What is put in place, all from public sources (``specs/opendata.toml``):

- the epoch astrometry of the 12 sources of ESA's Gaia DR4 pre-release
  (June 2026).  ESA serves one zip with one VOTable of all the sources.  The
  zip is kept as served; one FITS file per source is written from the rows
  of that source and stored as the product ``epoch_astrometry``, so that
  ``store.get`` and ``tidy_product`` work as for an archive download;
- the follow-up RV tables of the examples.  Each has a recipe (the
  arguments of ``followup.read_rv_text``) and a text file: a public file
  that is downloaded and checked against a recorded checksum, or, where no
  public file exists, a small text file of this package.  The table goes
  into the follow-up folder of its source with ``followup.add_rv``.

Nothing is overwritten.  A second run stores nothing and says so.

Contract
--------
specification() -> OpenDataSpecification
load_specification(path) -> OpenDataSpecification
download_to_file(url, target_path) -> None
write_source_tables(votable_path, source_ids, target_directory) -> dict
setup_astrometry(store, source_ids=None, zip_file=None, download=None,
                 spec=None) -> tuple of (source_id, status)
setup_followup(store, source_ids=None, download=None, spec=None)
                 -> tuple of (source_id, dataset, status)
setup_open_data(store, source_ids=None, zip_file=None, download=None,
                spec=None) -> OpenDataReport

Symbols
-------
status   STORED ("stored"), ALREADY_THERE ("already there") or, for a
         follow-up table only, FAILED ("failed: the download failed or the
         file is not the recorded one")
recipe   one ``[[followup]]`` table of the specification file
"""

import hashlib
import importlib.resources
import tempfile
import tomllib
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.io import fits as astropy_fits
from astropy.io import votable as astropy_votable

from gaia_io import __version__, followup
from gaia_io.errors import ArchiveError, SpecificationError

# The two statuses of a report line.
STORED = "stored"
ALREADY_THERE = "already there"
FAILED = "failed: the download failed or the file is not the recorded one"

# The folder of the package that holds the text files of the recipes.
TABLES_FOLDER = "opendata_tables"

# numpy element type of each VOTable datatype (VOTable standard 1.4, table
# 1).  The element type of a column is the one its FIELD declares: astropy
# does not always keep it in the cells (an empty array cell, a text table).
_KIND_OF_VOTABLE_DATATYPE = {
    "short": "int16",
    "int": "int32",
    "long": "int64",
    "float": "float32",
    "double": "float64",
    "boolean": "bool",
}

# FITS binary-table letter of each numpy element type (FITS standard 4.0,
# table 18).  A fact of the FITS format, not of the Gaia data model.
_FITS_LETTER_OF_KIND = {
    "int16": "I",
    "int32": "J",
    "int64": "K",
    "float32": "E",
    "float64": "D",
    "bool": "L",
}

# The byte of a true and of a false logical in a FITS table: the letters.
_LETTER_TRUE = ord("T")
_LETTER_FALSE = ord("F")

_TOP_KEYS = {"collection", "release", "astrometry", "source", "followup"}
_ASTROMETRY_KEYS = {"product", "page", "url", "sha256", "member", "data_release"}
_SOURCE_KEYS = {"source_id", "name"}
# A recipe may also name one instrument for all the rows of its file.
_FOLLOWUP_OPTIONAL_KEYS = {"instrument"}
_FOLLOWUP_KEYS = {
    "file",
    "url",
    "sha256",
    "source_id",
    "dataset",
    "origin",
    "column_map",
    "time_reference",
    "time_format",
    "rv_unit",
    "rv_reference",
    "source_id_release",
    "reference",
    "notes",
}
# The keys of a recipe that are passed to followup.read_rv_text as they are.
_READ_KEYWORDS = (
    "time_reference",
    "time_format",
    "rv_unit",
    "rv_reference",
    "source_id_release",
    "reference",
    "notes",
    "dataset",
    "source_id",
)

# Messages.  Fixed text: no path and no text of a file.
BAD_SPECIFICATION_MESSAGE = "open-data specification: {what}"
UNKNOWN_SOURCE_MESSAGE = "open data: a source is not one of the open-data sources"
CHECKSUM_MESSAGE = (
    "open data: the downloaded file is not the recorded one (its checksum differs); "
    "nothing was stored"
)
NO_MEMBER_MESSAGE = "open data: the zip does not hold the expected table"
NO_ZIP_FILE_MESSAGE = "open data: zip_file is not an existing file"
DOWNLOAD_MESSAGE = "open data: the download failed"
UNREADABLE_MESSAGE = "open data: the table could not be read"
NO_SOURCE_COLUMN_MESSAGE = "open data: the table has no source_id column"
NO_ROW_MESSAGE = "open data: the table has no row of a source"
ELEMENT_TYPE_MESSAGE = "open data: a column has an element type that this writer does not handle"
MASKED_MESSAGE = "open data: a column of integers or booleans has an empty cell"


@dataclass(frozen=True)
class AstrometryRecord:
    """The public file of the epoch astrometry, as written in the specification.

    product      : the product name the files are stored under
    page         : the web page that describes the file
    url          : the address of the zip
    sha256       : the recorded SHA-256 of the zip (hex text)
    member       : the name of the VOTable inside the zip
    data_release : the text stored as ``data_release`` in the provenance
    """

    product: str
    page: str
    url: str
    sha256: str
    member: str
    data_release: str


@dataclass(frozen=True)
class FollowupRecipe:
    """One follow-up RV table of the examples and how to read it.

    file       : the name of the text file (in the package folder, or the
                 name the downloaded file gets)
    url        : the address the file is downloaded from; "" for a file of
                 the package
    sha256     : the recorded SHA-256 of the downloaded file (hex text); ""
                 for a file of the package
    source_id  : the source the RVs belong to (int)
    dataset    : the dataset name it is stored under
    origin     : where the numbers come from (free text)
    column_map : dict from a column of the file to its meaning
    keywords   : dict of the other arguments of ``followup.read_rv_text``
    """

    file: str
    url: str
    sha256: str
    source_id: int
    dataset: str
    origin: str
    column_map: dict
    keywords: dict


@dataclass(frozen=True)
class OpenDataSpecification:
    """The content of ``specs/opendata.toml``.

    collection : the default collection name
    release    : the release whose column specifications describe the files
    astrometry : the AstrometryRecord
    sources    : dict from source_id (int) to its name ("" if it has none),
                 in file order
    recipes    : tuple of FollowupRecipe, in file order
    """

    collection: str
    release: str
    astrometry: AstrometryRecord
    sources: dict
    recipes: tuple


@dataclass(frozen=True)
class OpenDataReport:
    """What one run of ``setup_open_data`` did.

    astrometry : tuple of (source_id, status)
    followup   : tuple of (source_id, dataset, status)
    """

    astrometry: tuple
    followup: tuple

    def counts(self) -> dict:
        """Return the number of files stored and already there, per kind.

        Returns: dict with the keys ``astrometry_stored``,
        ``astrometry_already_there``, ``followup_stored`` and
        ``followup_already_there`` and ``followup_failed`` (int each).
        """
        counts = {
            "astrometry_stored": 0,
            "astrometry_already_there": 0,
            "followup_stored": 0,
            "followup_already_there": 0,
            "followup_failed": 0,
        }
        for _source_id, status in self.astrometry:
            if status == STORED:
                counts["astrometry_stored"] += 1
            else:
                counts["astrometry_already_there"] += 1
        for _source_id, _dataset, status in self.followup:
            if status == STORED:
                counts["followup_stored"] += 1
            elif status == ALREADY_THERE:
                counts["followup_already_there"] += 1
            else:
                counts["followup_failed"] += 1
        return counts

    def changed_nothing(self) -> bool:
        """Say whether the run stored nothing and nothing failed (all was already there)."""
        counts = self.counts()
        nothing_stored = counts["astrometry_stored"] == 0 and counts["followup_stored"] == 0
        return nothing_stored and counts["followup_failed"] == 0


# ----- the specification -----


def _refuse(what: str):
    raise SpecificationError(BAD_SPECIFICATION_MESSAGE.format(what=what))


def _check_keys(table, expected: set, what: str) -> None:
    """Refuse a table of the file whose keys are not exactly the expected ones."""
    if not isinstance(table, dict) or set(table) != expected:
        _refuse(f"{what} has a missing or an unknown key")


def _check_text(value, what: str, may_be_empty: bool = False) -> str:
    """Refuse a value that is not text (or is empty when it may not be)."""
    if not isinstance(value, str) or (value == "" and not may_be_empty):
        _refuse(f"{what} is not text")
    return value


def _check_source_id(value) -> int:
    """Refuse a source_id that is not a non-negative int."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _refuse("a source_id is not a non-negative integer")
    return value


def load_specification(path) -> OpenDataSpecification:
    """Read an open-data specification file.

    Inputs: path of the TOML file.
    Returns: the OpenDataSpecification.  Raises SpecificationError (fixed
    message) for a file that cannot be read, a missing or unknown key, a
    value of the wrong kind, a source named twice, or a recipe for a source
    that is not listed.
    """
    try:
        with open(path, "rb") as handle:
            parsed = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        _refuse("the file cannot be read")
    _check_keys(parsed, _TOP_KEYS, "the file")

    # step 1, the astrometry file
    astrometry_table = parsed["astrometry"]
    _check_keys(astrometry_table, _ASTROMETRY_KEYS, "the astrometry table")
    for key in sorted(_ASTROMETRY_KEYS):
        _check_text(astrometry_table[key], f"astrometry.{key}")
    astrometry = AstrometryRecord(**astrometry_table)

    # step 2, the sources
    sources = {}
    for table in parsed["source"]:
        _check_keys(table, _SOURCE_KEYS, "a source")
        source_id = _check_source_id(table["source_id"])
        if source_id in sources:
            _refuse("a source is listed twice")
        sources[source_id] = _check_text(table["name"], "a source name", may_be_empty=True)
    if not sources:
        _refuse("there is no source")

    # step 3, the recipes of the follow-up tables
    recipes = []
    for table in parsed["followup"]:
        if not isinstance(table, dict):
            _refuse("a follow-up recipe is not a table")
        _check_keys(
            {key: table[key] for key in table if key not in _FOLLOWUP_OPTIONAL_KEYS},
            _FOLLOWUP_KEYS,
            "a follow-up recipe",
        )
        source_id = _check_source_id(table["source_id"])
        if source_id not in sources:
            _refuse("a follow-up recipe names a source that is not listed")
        file_name = _check_text(table["file"], "a recipe file name")
        if Path(file_name).name != file_name:
            _refuse("a recipe file name holds a folder")
        column_map = table["column_map"]
        if not isinstance(column_map, dict) or not column_map:
            _refuse("a column_map is not a table")
        keywords = {}
        for key in _READ_KEYWORDS:
            keywords[key] = table[key]
        if "instrument" in table:
            keywords["instrument"] = _check_text(table["instrument"], "a recipe instrument")
        url = _check_text(table["url"], "a recipe url", may_be_empty=True)
        checksum = _check_text(table["sha256"], "a recipe sha256", may_be_empty=True)
        if (url == "") != (checksum == ""):
            _refuse("a recipe has a url without a sha256, or a sha256 without a url")
        recipes.append(
            FollowupRecipe(
                file=file_name,
                url=url,
                sha256=checksum,
                source_id=source_id,
                dataset=_check_text(table["dataset"], "a dataset name"),
                origin=_check_text(table["origin"], "an origin"),
                column_map=dict(column_map),
                keywords=keywords,
            )
        )

    return OpenDataSpecification(
        collection=_check_text(parsed["collection"], "collection"),
        release=_check_text(parsed["release"], "release"),
        astrometry=astrometry,
        sources=sources,
        recipes=tuple(recipes),
    )


def specification() -> OpenDataSpecification:
    """Return the open-data specification of the package (``specs/opendata.toml``)."""
    spec_file = importlib.resources.files("gaia_io") / "specs" / "opendata.toml"
    with importlib.resources.as_file(spec_file) as path:
        return load_specification(path)


def _wanted_sources(source_ids, spec: OpenDataSpecification) -> list:
    """Return the sources of a run, in the order of the specification.

    Inputs: None (all the sources) or an iterable of source_ids; the
    specification.
    Returns: list of int.  Raises ValueError (fixed message) for a source
    that is not in the specification.
    """
    if source_ids is None:
        return list(spec.sources)
    asked = set()
    for raw_identifier in source_ids:
        identifier = int(raw_identifier)
        if identifier not in spec.sources:
            raise ValueError(UNKNOWN_SOURCE_MESSAGE)
        asked.add(identifier)
    return [source_id for source_id in spec.sources if source_id in asked]


# ----- the download -----


def download_to_file(url, target_path) -> None:
    """Download one public file.  Nothing is sent but the request for it.

    Inputs: the address (text); the path to write (it must not exist).
    Returns: nothing.  Raises ArchiveError (fixed message) on any failure.
    """
    try:
        with urllib.request.urlopen(url) as response:  # noqa: S310 (the address is from the specification)
            with open(target_path, "xb") as target_handle:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    target_handle.write(block)
    except (OSError, ValueError):
        raise ArchiveError(DOWNLOAD_MESSAGE) from None


def _sha256(path) -> str:
    """Return the SHA-256 of a file as hex text."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# ----- VOTable rows to one FITS file per source -----


def _plain_cell(cell, kind: str) -> np.ndarray:
    """One array cell of the VOTable as a plain numpy array.

    Inputs: the cell (a numpy array, masked or not); the name of its element
    type.
    Returns: the array.  An empty element of a float cell becomes NaN (the
    VOTable null of a float).  Raises SpecificationError for an empty element
    of an integer or boolean cell: FITS has no value to write for it here.
    """
    masked = np.ma.asarray(cell)
    if np.ma.is_masked(masked):
        if not kind.startswith("float"):
            raise SpecificationError(MASKED_MESSAGE)
        return np.asarray(masked.filled(np.nan), dtype=kind)
    return np.asarray(masked.data, dtype=kind)


def _fits_unit(unit):
    """The unit of a column as FITS text, or None for no unit."""
    if unit is None:
        return None
    return unit.to_string("fits")


def _fits_column(column, kind, rows_of_this_source) -> astropy_fits.Column:
    """Make the FITS column of the rows of one source.

    A column with one value per row keeps its element type.  A column with
    one array per row becomes a variable-length array column of the element
    type of its cells.

    Inputs: the astropy column of the whole table; the name of its element
    type, as its FIELD declares it; the True/False array of the rows to keep.
    Returns: the ``astropy.io.fits.Column``.
    """
    kept = column[rows_of_this_source]
    unit_text = _fits_unit(column.unit)

    if column.dtype != object:
        # one value per row
        values = _plain_cell(kept, kind)
        return astropy_fits.Column(
            name=column.name, format=_FITS_LETTER_OF_KIND[kind], unit=unit_text, array=values
        )

    # one array per row
    cells = np.empty(len(kept), dtype=object)
    longest = 0
    for row_index in range(len(kept)):
        cell = _plain_cell(kept[row_index], kind)
        if kind == "bool":
            # The FITS standard writes a logical as the letter T or F.
            # astropy would write the raw bytes 1 and 0, and a cell of zeros
            # alone then reads as FITS nulls.  The letters are written here.
            cell = np.where(cell, _LETTER_TRUE, _LETTER_FALSE).astype(np.int8)
        cells[row_index] = cell
        longest = max(longest, cell.size)
    return astropy_fits.Column(
        name=column.name,
        format=f"P{_FITS_LETTER_OF_KIND[kind]}({longest})",
        unit=unit_text,
        array=cells,
    )


def write_source_tables(votable_path, source_ids, target_directory) -> dict:
    """Write one FITS file per source from a VOTable of several sources.

    The values are copied, not changed: each file has the columns of the
    VOTable with the same names, units and declared element types.  A column of
    arrays becomes a variable-length array column, as the archive serves it.

    Inputs
    ------
    votable_path : path of the VOTable (rows of several sources).
    source_ids : the sources to write (iterable of int).
    target_directory : path of an existing directory for the new files.

    Returns
    -------
    A dict from source_id (int) to the Path of its file.

    Raises
    ------
    SpecificationError (fixed message) if the file cannot be read, the table
    has no ``source_id`` column or no row of a wanted source, or a column
    has an element type this writer does not handle (text, for example) or
    an empty cell of integers or booleans.
    """
    # step 1, read the table, and the element type each FIELD declares
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            votable_table = astropy_votable.parse_single_table(str(votable_path))
            table = votable_table.to_table()
    except Exception:
        raise SpecificationError(UNREADABLE_MESSAGE) from None
    kind_of_column = {}
    for field in votable_table.fields:
        if field.datatype not in _KIND_OF_VOTABLE_DATATYPE:
            raise SpecificationError(ELEMENT_TYPE_MESSAGE)
        kind_of_column[field.name] = _KIND_OF_VOTABLE_DATATYPE[field.datatype]
    if "source_id" not in table.colnames:
        raise SpecificationError(NO_SOURCE_COLUMN_MESSAGE)
    source_of_row = np.asarray(table["source_id"])

    # step 2, one file per source, holding the rows of that source

    written = {}
    for source_id in source_ids:
        rows_of_this_source = source_of_row == int(source_id)  # True/False per row
        if not np.any(rows_of_this_source):
            raise SpecificationError(NO_ROW_MESSAGE)
        fits_columns = []
        for name in table.colnames:
            fits_columns.append(_fits_column(table[name], kind_of_column[name], rows_of_this_source))
        table_hdu = astropy_fits.BinTableHDU.from_columns(fits_columns)
        target_path = Path(target_directory) / f"{Path(votable_path).stem}__{int(source_id)}.fits"
        astropy_fits.HDUList([astropy_fits.PrimaryHDU(), table_hdu]).writeto(target_path)
        written[int(source_id)] = target_path
    return written


# ----- the two parts of the setup -----


def setup_astrometry(store, source_ids=None, zip_file=None, download=None, spec=None) -> tuple:
    """Put the public epoch astrometry of the open-data sources into a store.

    A source the store already holds is left alone.  When every wanted
    source is held, nothing is downloaded.

    Inputs
    ------
    store : the Store of the open-data collection.
    source_ids : None (all the sources of the specification) or an iterable
        of source_ids from it.
    zip_file : None, or the path of a copy of the zip on this machine; it is
        then used and nothing is downloaded.  Its checksum is checked.
    download : None (``download_to_file``) or a function
        ``download(url, target_path)``; tests pass a stand-in.
    spec : None (the specification of the package) or an
        OpenDataSpecification.

    Returns
    -------
    A tuple of (source_id, status), in the order of the specification;
    status is STORED or ALREADY_THERE.

    Raises
    ------
    ValueError for a source that is not in the specification or a zip_file
    that does not exist; ArchiveError if the download fails, the checksum of
    the zip is not the recorded one, or the zip does not hold the table.
    When it raises, nothing of this run is stored.
    """
    if spec is None:
        spec = specification()
    if download is None:
        download = download_to_file
    record = spec.astrometry
    wanted = _wanted_sources(source_ids, spec)

    # step 1, what the store already holds
    missing = []
    for source_id in wanted:
        if not store.has(record.product, source_id):
            missing.append(source_id)
    if not missing:
        return tuple((source_id, ALREADY_THERE) for source_id in wanted)

    with tempfile.TemporaryDirectory() as temporary_name:
        work_directory = Path(temporary_name)

        # step 2, the zip: a local copy, or the download; then its checksum
        zip_name = record.url.rsplit("/", 1)[-1]
        zip_path = work_directory / zip_name
        if zip_file is not None:
            if not Path(zip_file).is_file():
                raise ValueError(NO_ZIP_FILE_MESSAGE)
            zip_path = Path(zip_file)
        else:
            download(record.url, zip_path)
        if _sha256(zip_path) != record.sha256:
            raise ArchiveError(CHECKSUM_MESSAGE)

        # step 3, the VOTable out of the zip
        try:
            with zipfile.ZipFile(zip_path) as archive:
                if record.member not in archive.namelist():
                    raise ArchiveError(NO_MEMBER_MESSAGE)
                votable_path = work_directory / record.member
                with archive.open(record.member) as member_handle:
                    votable_path.write_bytes(member_handle.read())
        except zipfile.BadZipFile:
            raise ArchiveError(NO_MEMBER_MESSAGE) from None

        # step 4, one FITS file per missing source, before anything is stored
        split_directory = work_directory / "split"
        split_directory.mkdir()
        file_of_source = write_source_tables(votable_path, missing, split_directory)

        # step 5, store them; the zip is kept once, as served
        provenance = {
            "release": spec.release,
            "data_release": record.data_release,
            "data_server": record.url,
            "data_page": record.page,
            "data_structure": "votable of all the sources; one FITS file per source written by gaia-io",
            "retrieval_type": "public download, no account",
            "request_size": len(spec.sources),
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "gaia_io_version": __version__,
        }
        for source_id in missing:
            store.put(
                record.product,
                source_id,
                file_of_source[source_id],
                served_zip=zip_path,
                provenance=provenance,
                served_member=record.member,
                zip_is_shared=True,
            )

    report = []
    for source_id in wanted:
        if source_id in missing:
            report.append((source_id, STORED))
        else:
            report.append((source_id, ALREADY_THERE))
    return tuple(report)


def _read_and_store(store, recipe: FollowupRecipe, text_file) -> None:
    """Read one text file with its recipe and store it as a follow-up dataset.

    Inputs: the Store; the recipe; the path of the text file.
    Returns: nothing.  The file is copied beside the table, byte for byte.
    """
    table = followup.read_rv_text(text_file, dict(recipe.column_map), **recipe.keywords)
    followup.add_rv(store, table, original_file=text_file)


def setup_followup(store, source_ids=None, download=None, spec=None) -> tuple:
    """Put the follow-up RV tables of the examples into the follow-up folders.

    Each recipe of the specification is run.  Its text file is downloaded
    and its checksum compared with the recorded one (a recipe with a url),
    or taken from the package (a recipe without).  ``followup.read_rv_text``
    reads the file, ``followup.add_rv`` stores the table as one dataset and
    keeps a copy of the file.  A dataset that is already there is left alone
    and nothing is downloaded for it.  A download that fails, or a file that
    is not the recorded one, is reported as FAILED and the other recipes go
    on; a later run tries it again.

    Inputs
    ------
    store : the Store of the open-data collection.
    source_ids : None (all the sources) or an iterable of source_ids; only
        the recipes of these sources are run.
    download : None (``download_to_file``) or a function
        ``download(url, target_path)``; tests pass a stand-in.
    spec : None (the specification of the package) or an
        OpenDataSpecification.

    Returns
    -------
    A tuple of (source_id, dataset, status), in the order of the recipes;
    status is STORED, ALREADY_THERE or FAILED.

    Raises
    ------
    ValueError for a source that is not in the specification, and what
    ``read_rv_text`` and ``add_rv`` raise.
    """
    if spec is None:
        spec = specification()
    if download is None:
        download = download_to_file
    wanted = set(_wanted_sources(source_ids, spec))
    tables_folder = importlib.resources.files("gaia_io") / TABLES_FOLDER

    report = []
    for recipe in spec.recipes:
        if recipe.source_id not in wanted:
            continue

        # step 1, is the dataset already in the follow-up folder?
        stored_table = followup.get_rv(store, recipe.source_id)
        stored_datasets = set()
        if stored_table is not None:
            stored_datasets = set(str(name) for name in stored_table["dataset"])
        if recipe.dataset in stored_datasets:
            report.append((recipe.source_id, recipe.dataset, ALREADY_THERE))
            continue

        # step 2, a file of the package: read it with its recipe, then store it
        if recipe.url == "":
            with importlib.resources.as_file(tables_folder / recipe.file) as text_file:
                _read_and_store(store, recipe, text_file)
            report.append((recipe.source_id, recipe.dataset, STORED))
            continue

        # step 3, a public file: download it, check it, then as step 2
        with tempfile.TemporaryDirectory() as temporary_name:
            text_file = Path(temporary_name) / recipe.file
            try:
                download(recipe.url, text_file)
            except ArchiveError:
                report.append((recipe.source_id, recipe.dataset, FAILED))
                continue
            if _sha256(text_file) != recipe.sha256:
                report.append((recipe.source_id, recipe.dataset, FAILED))
                continue
            _read_and_store(store, recipe, text_file)
        report.append((recipe.source_id, recipe.dataset, STORED))
    return tuple(report)


def setup_open_data(store, source_ids=None, zip_file=None, download=None, spec=None) -> OpenDataReport:
    """Set up the open-data examples in a store: the astrometry, then the follow-up RVs.

    Inputs: as ``setup_astrometry``.
    Returns: the OpenDataReport.  A second run stores nothing:
    ``report.changed_nothing()`` is then True.  A follow-up table whose
    download failed is in the report as FAILED; run again to try it again.
    Raises: as ``setup_astrometry`` and ``setup_followup``.
    """
    if spec is None:
        spec = specification()
    astrometry_report = setup_astrometry(
        store, source_ids=source_ids, zip_file=zip_file, download=download, spec=spec
    )
    followup_report = setup_followup(store, source_ids=source_ids, download=download, spec=spec)
    return OpenDataReport(astrometry=astrometry_report, followup=followup_report)
