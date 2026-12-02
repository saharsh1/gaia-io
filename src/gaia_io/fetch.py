"""Get products and catalogue rows from the archive.

Contract
--------
fetch(product, identifier, session, store=None) -> astropy Table | Absent
    One table product for one source.  The table is returned exactly as
    served: no reshaping, no unit change, no cut.  With a store, the served
    file is kept first and the table is read back from the store; a product
    already in the store is returned with no archive call.  A product the
    archive does not have for this identifier is the value ``Absent(reason)``
    ("no_file" or "empty_table"), not an exception.  A product that is not a
    table keyed on source_id raises ValueError.

fetch_group(product, identifiers, session, store) -> dict
    One table product for several sources, in ONE archive request.  For
    such a request the archive serves one table that holds the rows of all
    the sources.  The zip is kept once, as served.  Beside it, this function
    WRITES one FITS file per source with the rows of that source: same
    columns, formats, units and header as the served table.  These files are
    made by gaia-io, not served; the manifest marks them
    (``split_from_group``).  Their tables equal those of ``fetch``, except
    that a text column is as wide as the longest text of the whole group.
    Returns, for each source, "present" or "no_file".  A source with no row
    in the served table is recorded as absent ("no_file"): the archive does
    not say why a source is missing.

query(adql, session, **parameters) -> astropy Table
    Any ADQL.  The served file is read by ``votable.read_votable``, as a
    stored result is.  ``{schema}`` is filled from the release record; other
    ``{name}`` fields from the keyword parameters.  A parameter is an int, a
    finite float, or a non-empty list or tuple of ints (rendered as an ADQL
    list).  A string is refused: no free text can enter a query.

query_to_store(adql, session, store, name, **parameters) -> astropy Table
    The same query rules as ``query``.  The archive writes the result as a
    VOTable file; the file is kept unchanged in the store (as a catalogue
    entry named ``name``; its provenance holds the rendered query, the number
    of rows and whether the session was anonymous) and the table is read
    from it.  If the archive wrote no file, ArchiveError.

available(source_ids, session, table=None) -> astropy Table
    Which products each source has, from the catalogue's ``has_*`` columns.
    The table and the columns come from the product registry.  Call it before
    a batch: it tells "no product" from "download failed".

Rules
-----
- One function in this module makes every DataLink call:
  ``_datalink_download``.  The release string, the data structure and the
  server come from the release record; the retrieval type and linking
  parameter from the product record.
- Every archive call goes through ``gaia_io.session.guarded_call``.
- Error messages are fixed strings: never a path, an identifier or server text.
- No reshaping, no unit change, no cut.  That is ``tidy`` and ``mask``.
"""

import contextlib
import math
import numbers
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from astropy.io import fits as astropy_fits

from gaia_io import __version__, fitsread, products, votable
from gaia_io.absent import Absent
from gaia_io.errors import ArchiveError, SpecificationError
from gaia_io.session import guarded_call

_PLAIN_IDENTIFIER = re.compile(r"^[a-z0-9_]+$")
_UNSUPPORTED_PARAMETER = "unsupported query parameter type"
# An option of the archive client: the server returns the result as a plain
# VOTable (XML with TABLEDATA), and the client writes it to the file without
# parsing it.
_QUERY_OUTPUT_FORMAT = "votable_plain"


def _datalink_download(session, record, identifiers, work_directory):
    """Ask the archive for DataLink products and unpack the served zip.

    This is the ONLY place in the package that calls ``load_data``.

    The archive client writes ``datalink_output_<stamp>.zip`` into the current
    directory, so the process changes to ``work_directory`` for the length of
    the call and changes back afterwards, also after an error.

    Inputs
    ------
    session : the Session.
    record : the ProductRecord that says what to retrieve.
    identifiers : list of int, the keys to request.
    work_directory : Path of an existing, empty directory.

    Returns
    -------
    (zip_path, member_paths).  ``zip_path`` is the Path of the served zip, or
    None if the archive wrote no file.  ``member_paths`` is the sorted list of
    Paths of the extracted ``.fits`` members (empty if there is no zip).

    Raises
    ------
    ArchiveError for an archive failure, more than one zip, or two members with
    the same name once flattened.
    """
    work_directory = Path(work_directory)
    arguments = {
        "ids": identifiers,
        "data_release": session.release.data_release,
        "retrieval_type": record.retrieval_type,
        "data_structure": session.release.data_structure,
        "format": "fits",
        "verbose": False,
        "dump_to_file": True,
    }
    if record.linking_parameter:
        arguments["linking_parameter"] = record.linking_parameter

    def archive_request():
        return session.archive.load_data(**arguments)

    with contextlib.chdir(work_directory):
        guarded_call(archive_request)

    zip_paths = sorted(work_directory.glob("datalink_output_*.zip"))
    if len(zip_paths) == 0:
        return None, []
    if len(zip_paths) > 1:
        raise ArchiveError("unexpected number of output files")
    zip_path = zip_paths[0]

    members_directory = work_directory / "members"
    members_directory.mkdir()
    member_paths = []
    seen_names = set()
    with zipfile.ZipFile(zip_path) as served_zip:
        for member_info in served_zip.infolist():
            if member_info.is_dir():
                continue
            # Keep the final path component only, so a member such as
            # "../../x.fits" cannot be written outside members_directory.
            flat_name = PurePosixPath(member_info.filename.replace("\\", "/")).name
            if not flat_name.lower().endswith(".fits"):
                continue
            if flat_name in seen_names:
                raise ArchiveError("duplicate member names in the output file")
            seen_names.add(flat_name)
            target_path = members_directory / flat_name
            with served_zip.open(member_info) as source_handle:
                with open(target_path, "wb") as target_handle:
                    shutil.copyfileobj(source_handle, target_handle)
            member_paths.append(target_path)
    return zip_path, sorted(member_paths)


def _provenance(session, record) -> dict:
    """Return the provenance dict stored beside a fetched product.

    Inputs: the Session and the ProductRecord.
    Returns: dict with release, data_release, data_server, data_structure,
    retrieval_type and gaia_io_version.
    """
    return {
        "release": session.release.name,
        "data_release": session.release.data_release,
        "data_server": session.release.data_server,
        "data_structure": session.release.data_structure,
        "retrieval_type": record.retrieval_type,
        "gaia_io_version": __version__,
    }


def _refuse_release_without_products(session) -> None:
    """Refuse a product request on a release whose products are not described.

    Inputs: the Session.  Returns: nothing.  Raises SpecificationError (fixed
    message) when the release record names no set of specification files
    (the public DR3: catalogue queries only).
    """
    if session.release.specifications == "":
        raise SpecificationError(
            f"release {session.release.name} has no specification files: "
            "its products cannot be fetched or tidied here (catalogue queries only)"
        )


def fetch(product, identifier, session, store=None):
    """Fetch one table product for one source.

    Inputs
    ------
    product : product name, as in the product registry (str).
    identifier : the source_id (int or int-like).
    session : the Session.
    store : a Store, or None.  With a store, a product already there is
        returned with no archive call, and a new answer (table or absence) is
        kept before it is returned.

    Returns
    -------
    An astropy Table exactly as served, or ``Absent(product, reason)`` when
    the archive has no file ("no_file") or the table has no rows
    ("empty_table").

    Raises
    ------
    ValueError if the product is not a table keyed on source_id; ArchiveError
    on an archive failure or an unexpected number of tables.
    """
    _refuse_release_without_products(session)
    record = products.product(product)
    if record.kind != "table" or record.keyed_on != "source_id":
        raise ValueError("fetch handles table products keyed on source_id")
    identifier = int(identifier)

    if store is not None and store.has(product, identifier):
        return store.get(product, identifier)

    provenance = _provenance(session, record)
    result = None
    stored_member = False
    with tempfile.TemporaryDirectory() as temporary_name:
        work_directory = Path(temporary_name)
        zip_path, member_paths = _datalink_download(
            session, record, [identifier], work_directory
        )
        if len(member_paths) == 0:
            result = Absent(product, "no_file")
        elif len(member_paths) > 1:
            raise ArchiveError("unexpected number of tables")
        else:
            member_path = member_paths[0]
            table = fitsread.read_fits_table(member_path)
            if len(table) == 0:
                result = Absent(product, "empty_table")
            else:
                result = table
                if store is not None:
                    store.put(
                        product,
                        identifier,
                        member_path,
                        served_zip=zip_path,
                        provenance=provenance,
                    )
                    stored_member = True
        if isinstance(result, Absent) and store is not None:
            store.put_absent(product, identifier, result.reason, provenance=provenance)

    if stored_member:
        # Return what is on disk, so the caller sees exactly the stored file.
        return store.get(product, identifier)
    return result


def _split_table_by_source(member_path, wanted, target_directory) -> dict:
    """Write one FITS file per source from a served table of several sources.

    The rows are copied, not changed: each new file has the columns of the
    served table with the same names, formats, units, null values and array
    shapes, the same table header and the same primary header.

    Inputs
    ------
    member_path : Path of the served FITS table (rows of several sources).
    wanted : set of int, the sources of the request.
    target_directory : Path of an existing directory for the new files.

    Returns
    -------
    A dict from source_id (int) to the Path of the file written for it.  A
    source with no row in the table has no entry.  An empty table gives {}.

    Raises
    ------
    ArchiveError if the table has no ``source_id`` column, or names a source
    that was not requested.
    """
    written = {}
    with astropy_fits.open(member_path) as hdus:
        primary_hdu = hdus[0]   # the header-only first block of the file
        table_hdu = hdus[1]     # the table itself
        if "source_id" not in table_hdu.columns.names:
            raise ArchiveError("a served table has no source column")
        source_of_row = table_hdu.data["source_id"]

        # step 1: the sources this table names, in the order of first appearance.
        named_sources = []
        for value in source_of_row:
            source_id = int(value)
            if source_id not in named_sources:
                named_sources.append(source_id)
        for source_id in named_sources:
            if source_id not in wanted:
                raise ArchiveError("a served table names a source that was not requested")

        # step 2: one file per source, holding the rows of that source.
        for source_id in named_sources:
            rows_of_this_source = source_of_row == source_id   # True/False per row
            new_columns = []
            for column in table_hdu.columns:
                new_columns.append(
                    astropy_fits.Column(
                        name=column.name,
                        format=column.format,
                        unit=column.unit,
                        null=column.null,
                        dim=column.dim,
                        array=table_hdu.data[column.name][rows_of_this_source],
                    )
                )
            new_table_hdu = astropy_fits.BinTableHDU.from_columns(
                new_columns, header=table_hdu.header
            )
            new_primary_hdu = astropy_fits.PrimaryHDU(header=primary_hdu.header)
            target_path = Path(target_directory) / f"{Path(member_path).stem}__{source_id}.fits"
            astropy_fits.HDUList([new_primary_hdu, new_table_hdu]).writeto(target_path)
            written[source_id] = target_path
    return written


def fetch_group(product, identifiers, session, store):
    """Fetch one table product for several sources in one archive request.

    The archive answers with one table for all the sources.  The zip is
    stored as served; one file per source is written from its rows (see
    ``_split_table_by_source``) and stored like a fetched file.

    Inputs
    ------
    product : product name, as in the product registry (str).
    identifiers : iterable of source_ids (int or int-like).  A repeated
        identifier is requested once.
    session : the Session.
    store : a Store (required).  What it already holds is not requested.

    Returns
    -------
    A dict from source_id (int) to a status string, in the order given:
    "present" if the store now holds the table, else the reason of absence
    ("no_file": the served table has no row for the source, or the archive
    served nothing; for a source the store already held as absent, the
    stored reason).

    Raises
    ------
    ValueError if store is None or the product is not a table keyed on
    source_id; ArchiveError on an archive failure, on a table with no source
    column, on a row of a source that was not requested, or on two served
    tables with rows of the same source.  When it raises, nothing of this
    request is stored.
    """
    if store is None:
        raise ValueError("fetch_group needs a store")
    _refuse_release_without_products(session)
    record = products.product(product)
    if record.kind != "table" or record.keyed_on != "source_id":
        raise ValueError("fetch handles table products keyed on source_id")

    # step 1: the status of what the store already holds; the rest is wanted.
    status = {}
    wanted = []
    for raw_identifier in identifiers:
        identifier = int(raw_identifier)
        if identifier in status:
            continue
        entry = store.current_entry(product, identifier)
        if entry is None:
            wanted.append(identifier)
            # Reserve the place, so the returned order is the given order.
            status[identifier] = None
        elif entry["status"] == "present":
            status[identifier] = "present"
        else:
            status[identifier] = entry["reason"]
    if len(wanted) == 0:
        return status

    provenance = _provenance(session, record)
    # How many sources shared the request: it tells a later reader that an
    # absence was concluded from a group table, not from a request of its own.
    provenance["request_size"] = len(wanted)

    with tempfile.TemporaryDirectory() as temporary_name:
        work_directory = Path(temporary_name)
        # step 2: one request for all the wanted sources.
        zip_path, member_paths = _datalink_download(
            session, record, wanted, work_directory
        )

        # step 3: write the per-source files, before anything is stored.
        split_directory = work_directory / "split"
        split_directory.mkdir()
        wanted_set = set(wanted)
        file_of_source = {}
        member_of_source = {}
        for member_path in member_paths:
            written = _split_table_by_source(member_path, wanted_set, split_directory)
            for source_id, written_path in written.items():
                if source_id in file_of_source:
                    raise ArchiveError("unexpected number of tables")
                file_of_source[source_id] = written_path
                member_of_source[source_id] = member_path.name

        # step 4: store each source's file, or the record of its absence.
        for identifier in wanted:
            if identifier not in file_of_source:
                store.put_absent(product, identifier, "no_file", provenance=provenance)
                status[identifier] = "no_file"
                continue
            store.put(
                product,
                identifier,
                file_of_source[identifier],
                served_zip=zip_path,
                provenance=provenance,
                served_member=member_of_source[identifier],
                zip_is_shared=True,
            )
            status[identifier] = "present"
    return status


def _render_parameter(value) -> str:
    """Render one query parameter as ADQL text.

    Inputs: an int, a finite float, or a non-empty list or tuple of ints.
    Returns: the text.  A bool, a string, a non-finite float, an empty list or
    anything else raises ValueError: no free text can enter a query.
    """
    if isinstance(value, bool):
        raise ValueError(_UNSUPPORTED_PARAMETER)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(_UNSUPPORTED_PARAMETER)
        return repr(float(value))
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            raise ValueError(_UNSUPPORTED_PARAMETER)
        rendered_items = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, numbers.Integral):
                raise ValueError(_UNSUPPORTED_PARAMETER)
            rendered_items.append(str(int(item)))
        return "(" + ", ".join(rendered_items) + ")"
    raise ValueError(_UNSUPPORTED_PARAMETER)


def _render_query(adql, session, parameters) -> str:
    """Fill an ADQL text from the release record and the parameters.

    Inputs: the ADQL text with ``{schema}`` and ``{name}`` fields, the Session,
    the dict of parameters (each an int, a finite float or a non-empty list or
    tuple of ints).
    Returns: the query text.  Raises ValueError for a parameter named
    ``schema``, a refused parameter, or a field with no value.
    """
    if "schema" in parameters:
        raise ValueError("'schema' is filled from the release record")
    rendered_parameters = {}
    for name, value in parameters.items():
        rendered_parameters[name] = _render_parameter(value)
    try:
        text = adql.format(schema=session.release.schema, **rendered_parameters)
    except (KeyError, IndexError):
        raise ValueError("the query names a field that was not given") from None
    return text


# Fixed text: the archive stopped at its row limit.
RESULT_CUT_MESSAGE = (
    "the archive cut the result at its row limit (QUERY_STATUS OVERFLOW): "
    "nothing was stored; sign in (the limit of an anonymous user is lower), "
    "or split the query"
)


# Fixed text, added to the failure message of a query that an anonymous
# session sent and the archive answered with HTTP 500: the archive answers a
# query stopped at its time limit in this way (seen on 2026-11-23).
ANONYMOUS_FAILURE_HINT = (
    "; the session is anonymous, and the archive stops a long query of an "
    "anonymous user{limit}: this query may need sign-in (--login stored, or "
    'gio.login(how="stored"))'
)


def _anonymous_failure_hint(session) -> str:
    """Return the hint for a failed query of an anonymous session.

    Inputs: the Session.
    Returns: the fixed text, with the time limit of the release record when
    the record states one.
    """
    limit_s = session.release.anonymous_time_limit_s
    if limit_s > 0:
        return ANONYMOUS_FAILURE_HINT.format(limit=f" after {limit_s} s")
    return ANONYMOUS_FAILURE_HINT.format(limit="")


def _run_to_file(text, session, target):
    """Run one query; the archive writes the result to ``target``.

    Inputs: the rendered ADQL; the Session; the path of the file to write.
    Returns: the job of the archive client.  Raises ArchiveError on an
    archive failure, when the archive wrote no file, or when the result was
    cut at the row limit of the archive.  For an anonymous session, a
    failure with HTTP 500 carries the hint that the query may need sign-in.
    """

    def run_query():
        return session.archive.launch_job_async(
            text,
            dump_to_file=True,
            output_file=str(target),
            output_format=_QUERY_OUTPUT_FORMAT,
        )

    try:
        job = guarded_call(run_query)
    except ArchiveError as error:
        if session.anonymous and "[HTTP 500]" in str(error):
            raise ArchiveError(str(error) + _anonymous_failure_hint(session)) from None
        raise
    if not Path(target).is_file():
        raise ArchiveError("the archive wrote no query result")
    if votable.result_was_cut(target):
        raise ArchiveError(RESULT_CUT_MESSAGE)
    return job


def query(adql, session, **parameters):
    """Run an ADQL query on the archive.

    Inputs
    ------
    adql : query text with ``{schema}`` and ``{name}`` fields (str).
    session : the Session.
    parameters : values for the ``{name}`` fields: int, finite float, or a
        non-empty list or tuple of ints.  A parameter named ``schema`` is
        refused: the schema comes from the release record.

    Returns
    -------
    The result as an astropy Table, read from the served file by
    ``gaia_io.votable.read_votable``: the same table that ``query_to_store``
    returns for the same query (lower-case column names; a column of text
    arrays as one text value per row, with a note in
    ``table.meta["gaia_io_notes"]``).

    Raises
    ------
    ValueError for a refused parameter or a field with no value; ArchiveError
    on an archive failure, or when the archive cut the result at its row
    limit (an incomplete table is never returned); SpecificationError if
    the served file cannot be read.
    """
    text = _render_query(adql, session, parameters)
    with tempfile.TemporaryDirectory() as temporary_name:
        target = Path(temporary_name) / "query_result.vot"
        _run_to_file(text, session, target)
        # The served file is read by the reader of this package, as a stored
        # result is: it reads a column of text arrays (docs/errata.md E002),
        # which the reader of the archive client cannot.
        return votable.read_votable(target)


def query_to_store(adql, session, store, name, **parameters):
    """Run an ADQL query and keep the result as the archive served it.

    See ``_query_to_store``, which does the work.

    The archive writes the result as a VOTable file; the file is stored
    unchanged, and the table is read from that file.  The manifest
    entry records the query text, the number of rows (``rows``) and whether
    the session was anonymous (``anonymous``).

    Inputs
    ------
    adql : query text with ``{schema}`` and ``{name}`` fields (str).
    session : the Session.
    store : a Store.
    name : the name of the stored catalogue result (letters, digits, '_',
        '-', '.').
    parameters : as for ``query``.

    Returns
    -------
    The result as an astropy Table, read from the served file (the store
    keeps a byte copy of it).  A column of
    text arrays is read as one text value per row; a note in
    ``table.meta["gaia_io_notes"]`` says so.

    Raises
    ------
    ValueError for a refused parameter or a field with no value; ArchiveError
    on an archive failure, when the archive wrote no file, or when it cut the
    result at its row limit (then nothing is stored); StoreError from the
    store; SpecificationError if the stored file cannot be read.
    """
    return _query_to_store(adql, session, store, name, parameters, {})


def _query_to_store(adql, session, store, name, parameters, extra_provenance):
    """Do the work of ``query_to_store``, with more keys for the manifest entry.

    Inputs: as ``query_to_store``, with the parameters as a dict, and
    ``extra_provenance``, a dict of keys added to the provenance of the
    entry (``gaia_io.parts`` records the template of a query in parts).
    Returns: the astropy Table, as ``query_to_store``.
    """
    text = _render_query(adql, session, parameters)

    with tempfile.TemporaryDirectory() as temporary_name:
        target = Path(temporary_name) / "query_result.vot"
        _run_to_file(text, session, target)
        # the served file is read once, before it is stored: the store keeps
        # a byte copy of it, so this table is the table of the stored file
        table = votable.read_votable(target)
        provenance = {
            "adql": text,
            "rows": len(table),
            "anonymous": bool(session.anonymous),
            "release": session.release.name,
            "data_release": session.release.data_release,
            "tap_server": session.release.tap_server,
            "output_format": _QUERY_OUTPUT_FORMAT,
            "gaia_io_version": __version__,
        }
        provenance.update(extra_provenance)
        store.put_catalogue(name, target, provenance=provenance)
    return table


def _check_plain_identifier(name: str) -> str:
    """Return a registry name if it is a plain identifier, else raise."""
    if not isinstance(name, str) or not _PLAIN_IDENTIFIER.match(name):
        raise SpecificationError("registry name is not a plain identifier")
    return name


def available(source_ids, session, table=None):
    """Tell which products each source has, from the catalogue's flag columns.

    Inputs
    ------
    source_ids : iterable of int, the sources to ask about.
    session : the Session.
    table : the catalogue table to ask (str), or None.  None chooses the table
        shared by the largest number of registry products that name a column
        (a tie goes to the table seen first in the registry).

    Returns
    -------
    An astropy Table with ``source_id`` and one column per distinct registry
    ``has_column`` of that table.
    """
    _refuse_release_without_products(session)
    registry_records = [products.product(name) for name in products.product_names()]

    if table is None:
        table_counts = {}
        for record in registry_records:
            if record.has_column == "":
                continue
            table_counts[record.has_table] = table_counts.get(record.has_table, 0) + 1
        best_table = None
        best_count = 0
        for table_name, count in table_counts.items():
            if count > best_count:
                best_table = table_name
                best_count = count
        table = best_table

    column_names = []
    for record in registry_records:
        if record.has_table != table or record.has_column == "":
            continue
        if record.has_column not in column_names:
            column_names.append(record.has_column)

    _check_plain_identifier(table)
    for column_name in column_names:
        _check_plain_identifier(column_name)

    column_text = ", ".join(column_names)
    adql = (
        "SELECT source_id, " + column_text
        + " FROM {schema}." + table
        + " WHERE source_id IN {ids}"
    )
    return query(adql, session, ids=list(source_ids))
