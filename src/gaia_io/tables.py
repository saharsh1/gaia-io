"""A whole catalogue table with one call: the named table queries.

A user names a query (or a table of the archive) and gets the complete
result, stored.  This module hides three things that ``fetch`` and ``parts``
leave to the caller: whether the result must be asked in parts, into how
many parts, and the merge of the parts.

The named queries are data, in ``specs/table_queries_<release>.toml``.  A
query is written in pieces (the columns, the FROM text, the WHERE text and
the column of the split), so that the three texts this module sends (the
count of the rows, the whole query, one part) come from one source.

Contract
--------
query_names(release_name) -> list[str]
named_query(name, release_name) -> TableQuery
whole_table_query(table_name) -> TableQuery
    Every column of one archive table that has a ``source_id`` column; the
    result is stored under the name of the table.
stored_table(table_query, store, release_record=None) -> (Table, TableReport) | None
    The current stored result of the query's name, with no archive call.
    With a release record, a result that another query text made is refused
    (StoreError, OTHER_QUERY_MESSAGE).
made_by_this_query(entry, table_query, release_record) -> True | False | None
fetch_table_to_store(table_query, session, store, refresh=False,
                     pause_s=1.0, sleep=None) -> (Table, TableReport)
    1. A result already stored is returned with no archive call (unless
       ``refresh``).
    2. A query marked ``needs_sign_in`` is refused for an anonymous session,
       before any archive call (CredentialsError, NEEDS_SIGN_IN_MESSAGE).
    3. A signed-in session, or a release whose record states no row limit
       for an anonymous user: one query.
    4. An anonymous session: the rows are counted first.  Fewer rows than
       the limit: one query.  Else the smallest odd number of parts whose
       mean size is at most PART_FILL of the limit; the parts are stored and
       merged (``parts.query_in_parts_to_store``).  If the archive still
       cuts a part, the next odd number is tried.

TableReport
    name, status (STORED or HELD), rows, parts (0: one query), anonymous
    (True, False, or None when the manifest does not record it).

Symbols
-------
limit   the most rows the archive returns to an anonymous user for one query
        (``anonymous_row_limit`` of the release record)
parts   the number of parts of a split; odd, because the Gaia source
        identifiers seen so far are all even (docs/quickstart.md)
"""

import importlib.resources
import math
import re
import time
import tomllib
from dataclasses import dataclass

from gaia_io import fetch as fetch_module
from gaia_io import parts as parts_module
from gaia_io.errors import ArchiveError, CredentialsError, SpecificationError, StoreError

# The share of the limit that the mean part may hold.  A choice of this
# package: the parts of MOD(source_id, parts) are not exactly even (7 parts
# of the DR3 binary_masses held 27 603 to 28 368 rows, 2026-11-23).
PART_FILL = 0.8

# How many larger splits are tried after the archive cut a part.  A choice
# of this package.
MAX_SPLIT_ATTEMPTS = 3

# The two statuses of a TableReport.
STORED = "stored"
HELD = "already stored"

# Messages.  Fixed text: no identifier and no server text.
NEEDS_SIGN_IN_MESSAGE = (
    "this query needs sign-in (an anonymous query of this kind is stopped by the archive): "
    'run it again with --login stored, or gio.fetch_table(..., how="stored")'
)
NO_SPLIT_MESSAGE = (
    "the result has more rows than the archive returns to an anonymous user, "
    "and this query cannot be split: sign in (--login stored)"
)
TOO_MANY_PARTS_MESSAGE = (
    f"the result needs more than {parts_module.MAX_PARTS} parts for an anonymous user: "
    "sign in (--login stored)"
)
OTHER_QUERY_MESSAGE = (
    "the result stored under this name was made by another query text: "
    "ask again with refresh=True (--refresh), or read the stored result with store.get_catalogue"
)
STILL_CUT_MESSAGE = "the archive still cut a part after the splits tried: sign in (--login stored)"

_QUERY_KEYS = {"name", "columns", "from", "where", "split_column", "needs_sign_in", "meaning"}
_PLAIN_IDENTIFIER = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class TableQuery:
    """One whole-table query, in pieces.

    name          : the name of the stored result
    columns       : the text between SELECT and FROM ("*", or a column list)
    from_text     : the text after FROM; it names ``{schema}``
    where         : the text after WHERE, or "" for every row
    split_column  : the integer column of the split MOD(column, parts) = part,
                    or "": the query cannot be asked in parts
    needs_sign_in : True: the query is refused for an anonymous session
    meaning       : one line on what the result holds
    """

    name: str
    columns: str
    from_text: str
    where: str
    split_column: str
    needs_sign_in: bool
    meaning: str

    def whole_adql(self) -> str:
        """Return the query for every row, as one text."""
        text = f"SELECT {self.columns} FROM {self.from_text}"
        if self.where:
            text = f"{text} WHERE {self.where}"
        return text

    def count_adql(self) -> str:
        """Return the query that counts the rows of the result."""
        text = f"SELECT COUNT(*) AS number_of_rows FROM {self.from_text}"
        if self.where:
            text = f"{text} WHERE {self.where}"
        return text

    def part_adql(self) -> str:
        """Return the query of one part; it names the fields {part} and {parts}."""
        split = f"MOD({self.split_column}, {{parts}}) = {{part}}"
        if self.where:
            return f"SELECT {self.columns} FROM {self.from_text} WHERE {self.where} AND {split}"
        return f"SELECT {self.columns} FROM {self.from_text} WHERE {split}"


@dataclass(frozen=True)
class TableReport:
    """What one call for a whole table did.

    name      : the name of the stored result
    status    : STORED (asked now) or HELD (already in the store; no archive call)
    rows      : the number of rows of the table
    parts     : the number of parts it was asked in; 0: one query
    anonymous : True or False; None when the manifest does not record it
    """

    name: str
    status: str
    rows: int
    parts: int
    anonymous: object


_specification_cache: dict = {}


def _check_query_table(table: dict) -> TableQuery:
    """Validate one [[query]] table and return its record.

    Inputs: the table as parsed from TOML.
    Returns: a TableQuery.
    """
    if set(table.keys()) != _QUERY_KEYS:
        raise SpecificationError("table query has wrong keys")
    if not isinstance(table["needs_sign_in"], bool):
        raise SpecificationError("table query: needs_sign_in must be true or false")
    if table["split_column"] != "" and not _PLAIN_IDENTIFIER.match(table["split_column"]):
        raise SpecificationError("table query: split_column is not a plain column name")
    if "{schema}" not in table["from"]:
        raise SpecificationError("table query: the from text must name {schema}")
    for key in ("columns", "from", "where"):
        text = table[key].replace("{schema}", "")
        if "{" in text or "}" in text:
            raise SpecificationError("table query: only the field {schema} is allowed")
    return TableQuery(
        name=table["name"],
        columns=table["columns"],
        from_text=table["from"],
        where=table["where"],
        split_column=table["split_column"],
        needs_sign_in=table["needs_sign_in"],
        meaning=table["meaning"],
    )


def specification(release_name: str) -> dict:
    """Return the named table queries of a release, parsed on first use.

    Inputs: the release name ("DR3").
    Returns: dict from query name to TableQuery, in file order; empty for a
    release with no file ``table_queries_<release>.toml``.
    """
    if release_name not in _specification_cache:
        if not re.match(r"^[A-Za-z0-9_.-]+$", release_name):
            raise SpecificationError("the release name is not a plain name")
        file_name = f"table_queries_{release_name}.toml"
        packaged_file = importlib.resources.files("gaia_io") / "specs" / file_name
        queries = {}
        if packaged_file.is_file():
            with packaged_file.open("rb") as handle:
                parsed = tomllib.load(handle)
            for table in parsed.get("query", []):
                record = _check_query_table(table)
                if record.name in queries:
                    raise SpecificationError("duplicate table query name")
                queries[record.name] = record
        _specification_cache[release_name] = queries
    return _specification_cache[release_name]


def query_names(release_name: str) -> list[str]:
    """List the named table queries of a release.

    Inputs: the release name.
    Returns: the names in file order; empty if the release has none.
    """
    return list(specification(release_name).keys())


def named_query(name: str, release_name: str) -> TableQuery:
    """Return one named table query of a release.

    Inputs: the query name; the release name.
    Returns: a TableQuery.  Raises SpecificationError for an unknown name;
    the message lists the names of the release.
    """
    queries = specification(release_name)
    if name not in queries:
        known = ", ".join(queries.keys())
        if not known:
            known = "none"
        raise SpecificationError(
            f"unknown table query for release {release_name}: {name} (the named queries: {known})"
        )
    return queries[name]


def whole_table_query(table_name: str) -> TableQuery:
    """Return the query for every column and row of one archive table.

    The table must have a ``source_id`` column: the split uses it.

    Inputs: the name of the table in the release schema ("binary_masses").
    Returns: a TableQuery; the result is stored under the name of the table.
    Raises ValueError if the name is not a plain identifier (lower-case
    letters, digits, '_'): no free text can enter a query.
    """
    if not isinstance(table_name, str) or not _PLAIN_IDENTIFIER.match(table_name):
        raise ValueError("a table name holds lower-case letters, digits and '_' only")
    return TableQuery(
        name=table_name,
        columns="*",
        from_text="{schema}." + table_name,
        where="",
        split_column="source_id",
        needs_sign_in=False,
        meaning=f"every column and row of the table {table_name}",
    )


def _same_text(first: str, second: str) -> bool:
    """Say whether two query texts are equal but for their white space.

    Inputs: two texts.  Returns: True if their words, in order, are the same.
    """
    return first.split() == second.split()


def made_by_this_query(entry, table_query, release_record):
    """Say whether a stored result was made by this table query.

    The manifest entry of a result of one query records the query text
    (``adql``); the entry of a merged result records the template of its
    parts (``parts.TEMPLATE_KEY``).  Each is compared, but for white space,
    with the text this query sends on the release.

    Inputs: the manifest entry (dict); the TableQuery; the ReleaseRecord.
    Returns: True or False; None when the entry records neither text (a
    result merged before the template was recorded): then it is not known.
    """
    provenance = entry["provenance"]
    schema = release_record.schema
    recorded_template = provenance.get(parts_module.TEMPLATE_KEY)
    if recorded_template is not None:
        if table_query.split_column == "":
            return False
        expected_template = table_query.part_adql().format(schema=schema, part="{part}", parts="{parts}")
        return _same_text(recorded_template, expected_template)
    recorded_text = provenance.get("adql")
    if recorded_text is not None:
        return _same_text(recorded_text, table_query.whole_adql().format(schema=schema))
    return None


def stored_table(table_query, store, release_record=None):
    """Return the current stored result of a table query, with no archive call.

    Inputs: the TableQuery; the Store; the ReleaseRecord of the store's
    release, or None (then the stored query text is not compared).
    Returns: (astropy Table, TableReport with the status HELD), or None when
    the store holds no current result of that name.  A stored result that
    the archive cut at its row limit is refused by the store (StoreError).
    Raises StoreError (OTHER_QUERY_MESSAGE) when the stored result of the
    name was made by another query text: a table of another query is never
    returned as the table of this one.
    """
    entry = store.current_catalogue_entry(table_query.name)
    if entry is None:
        return None
    if release_record is not None:
        if made_by_this_query(entry, table_query, release_record) is False:
            raise StoreError(OTHER_QUERY_MESSAGE)
    table = store.get_catalogue(table_query.name)
    merged_from = entry["provenance"].get(parts_module.MERGED_FROM_KEY)
    number_of_parts = 0
    if merged_from:
        number_of_parts = len(merged_from)
    report = TableReport(
        name=table_query.name,
        status=HELD,
        rows=len(table),
        parts=number_of_parts,
        anonymous=entry["provenance"].get("anonymous"),
    )
    return table, report


def number_of_parts_for(number_of_rows: int, limit: int) -> int:
    """Return the number of parts for a result of this many rows.

    Inputs: the number of rows of the whole result; the row limit of an
    anonymous user (both positive integers).
    Returns: 0 when one query is enough (fewer rows than the limit); else
    the smallest odd number, 3 or more, whose mean part holds at most
    PART_FILL of the limit.  The number may exceed ``parts.MAX_PARTS``; the
    caller refuses it then.
    """
    if number_of_rows < limit:
        return 0
    wanted = math.ceil(number_of_rows / (PART_FILL * limit))
    if wanted < 3:
        wanted = 3
    if wanted % 2 == 0:
        wanted += 1
    return wanted


def _count_rows(table_query, session) -> int:
    """Ask the archive how many rows the whole result has.

    Inputs: the TableQuery; the Session.
    Returns: the number of rows (int).
    """
    count_table = fetch_module.query(table_query.count_adql(), session)
    first_column = count_table.colnames[0]   # the one column of the answer, whatever its case
    return int(count_table[first_column][0])


def fetch_table_to_store(table_query, session, store, refresh=False, pause_s=1.0, sleep=None):
    """Store the complete result of a table query and return it.

    Inputs
    ------
    table_query : a TableQuery (``named_query`` or ``whole_table_query``).
    session : an open Session.
    store : a Store.  Nothing is overwritten.
    refresh : False (the default): a result already stored is returned with
        no archive call.  True: the archive is asked again; the new result
        is kept beside the old one and becomes the current one.
    pause_s : seconds to wait after each part sent to the archive.
    sleep : the waiting function, or None for ``time.sleep``.

    Returns
    -------
    (astropy Table, TableReport).

    Raises
    ------
    CredentialsError (NEEDS_SIGN_IN_MESSAGE) for a query that needs sign-in
    and an anonymous session, before any archive call.  ArchiveError on an
    archive failure, or when an anonymous session cannot get the whole
    result (the query cannot be split, or needs too many parts): the
    message says to sign in.
    """
    if sleep is None:
        sleep = time.sleep

    # step 1, a result already stored: no archive call
    if not refresh:
        held = stored_table(table_query, store, session.release)
        if held is not None:
            return held

    # step 2, a query that needs sign-in is refused for an anonymous session
    if table_query.needs_sign_in and session.anonymous:
        raise CredentialsError(NEEDS_SIGN_IN_MESSAGE)

    # step 3, signed in, or no stated row limit: one query
    limit = session.release.anonymous_row_limit
    number_of_parts = 0
    if session.anonymous and limit > 0:
        # step 4, anonymous: count the rows, then choose the number of parts
        number_of_rows = _count_rows(table_query, session)
        number_of_parts = number_of_parts_for(number_of_rows, limit)
        if number_of_parts > 0 and table_query.split_column == "":
            raise ArchiveError(NO_SPLIT_MESSAGE)
    if number_of_parts == 0:
        table = fetch_module.query_to_store(table_query.whole_adql(), session, store, table_query.name)
        report = TableReport(table_query.name, STORED, len(table), 0, bool(session.anonymous))
        return table, report

    # step 5, the parts; a part that the archive still cut: the next odd number
    for _attempt in range(MAX_SPLIT_ATTEMPTS):   # _attempt counts the splits tried
        if number_of_parts > parts_module.MAX_PARTS:
            raise ArchiveError(TOO_MANY_PARTS_MESSAGE)
        parts_report = parts_module.query_in_parts_to_store(
            table_query.part_adql(),
            session,
            store,
            table_query.name,
            number_of_parts,
            pause_s=pause_s,
            sleep=sleep,
        )
        if parts_report.complete():
            table = store.get_catalogue(table_query.name)
            report = TableReport(table_query.name, STORED, len(table), number_of_parts, True)
            return table, report
        failure_message = parts_report.failed[0][1]   # the message of the part that failed
        if failure_message != fetch_module.RESULT_CUT_MESSAGE:
            raise ArchiveError(failure_message)
        number_of_parts += 2
    raise ArchiveError(STILL_CUT_MESSAGE)
