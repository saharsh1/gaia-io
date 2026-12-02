"""A query in parts: one ADQL text run once per part, each part stored as served.

The archive returns at most a fixed number of rows per query (50 000 for an
anonymous user of the public archive, 2026-11-23).  A larger table is asked
in parts.  The query names the split itself, with the two fields ``{part}``
and ``{parts}``, for example:

    SELECT * FROM {schema}.binary_masses WHERE MOD(source_id, {parts}) = {part}

gaia-io fills them with the integers 0 .. parts-1 and parts; it never edits
the ADQL text.  Use an odd number of parts with ``MOD(source_id, ...)``: the
Gaia source identifiers seen so far are all even, so an even number leaves
parts empty (docs/quickstart.md, section 10).  Each part is stored with ``fetch.query_to_store`` under the
name ``<name>.partKKofNN`` and is checked for the archive's mark of a cut
result.  ``read_parts`` joins the parts in memory and writes nothing.

Each part records the template of its query (TEMPLATE_KEY): the text with
``{part}`` and ``{parts}`` left as fields.  ``read_parts`` and ``merge_parts``
refuse parts whose templates differ: after a run of another query under the
same name that stopped half way, the parts of the two queries are never
joined.

Contract
--------
part_name(name, part, parts) -> str
query_in_parts_to_store(adql, session, store, name, parts, pause_s=1.0,
                        sleep=None, merge=True, **parameters) -> PartsReport
    When every part is stored and ``merge`` is True, the parts are merged
    (``merge_parts``); the report holds the MergeReport.
read_parts(store, name, parts=None) -> astropy Table
merge_parts(store, name, parts=None) -> MergeReport
    Writes the joined parts as one VOTable and stores it as the result
    ``<name>``, marked as written by gaia-io, with the names and checksums
    of its parts.  The parts stay as they are.  A second call with the same
    parts writes nothing.
    For both: ``parts`` names the split to use when parts of several splits
    are stored; None: the only split stored.

PartsReport
    stored, held: tuples of part names; failed: tuple of (part name, message)
    or empty; not_tried: tuple of part names; merge: the MergeReport, or
    None (not every part is stored, or ``merge`` was False).  ``complete()``
    is True when every part is stored or held.

Symbols
-------
part    the index of one part, 0 .. parts-1 in the query; 1 .. parts in names
parts   the number of parts
"""

import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from astropy.table import vstack

from gaia_io import __version__, fetch
from gaia_io.errors import ArchiveError, StoreError

# The most parts one query may be split into.  A choice of this package:
# the archive asks users to keep to "a few dozen" queries for one result
# (Gaia archive help, "Writing queries").
MAX_PARTS = 50

# The two fields a query in parts must name.
_PART_FIELD = re.compile(r"\{part\}")
_PARTS_FIELD = re.compile(r"\{parts\}")

# The name of a stored part: <name>.part<KK>of<NN>, KK counted from 1.
_PART_NAME = re.compile(r"^(?P<name>.+)\.part(?P<part>\d+)of(?P<parts>\d+)$")

# Messages.  Fixed text: no identifier and no server text.
NO_FIELDS_MESSAGE = (
    "a query in parts must name the fields {part} and {parts}, "
    "for example WHERE MOD(source_id, {parts}) = {part}"
)
PARTS_RANGE_MESSAGE = f"parts must be an integer from 2 to {MAX_PARTS}"
RESERVED_PARAMETER_MESSAGE = "part and parts are filled by gaia-io; do not give them"
NO_PARTS_MESSAGE = "the store holds no part of this query"
MIXED_PARTS_MESSAGE = (
    "the stored parts of this query come from different numbers of parts: "
    "name the split to use (parts=N; merge-parts --parts N)"
)
MISSING_PARTS_MESSAGE = "a part of this query is not stored: run the query in parts again"
COLUMNS_DIFFER_MESSAGE = "the stored parts of this query have different columns"
DIFFERENT_QUERIES_MESSAGE = (
    "the stored parts of this name were made by different query texts "
    "(a run in parts of another query stopped before its last part): "
    "run the query in parts again until every part is stored"
)
MERGE_CHECK_MESSAGE = "the merged table read back is not the joined parts"

# The two statuses of a MergeReport.
MERGED = "merged"
ALREADY_MERGED = "already merged"

# The provenance key that marks a result written by gaia-io from parts.
MERGED_FROM_KEY = "merged_from_parts"

# The provenance key of the template of a query in parts: the query text
# with the schema and the parameters filled in, and the fields {part} and
# {parts} left as they are.  Every part of one query has the same template,
# so the parts of two different queries can be told apart.
TEMPLATE_KEY = "adql_template"


@dataclass(frozen=True)
class PartsReport:
    """What one run of ``query_in_parts_to_store`` did.

    stored    : names of the parts stored by this run
    held      : names of the parts already stored by the same query text
    failed    : () or ((name of the part, message),): the run stops there
    not_tried : names of the parts after a failure
    merge     : the MergeReport of the merge that followed, or None
    """

    stored: tuple
    held: tuple
    failed: tuple
    not_tried: tuple
    merge: object = None

    def complete(self) -> bool:
        """Say whether every part is now in the store."""
        return len(self.failed) == 0 and len(self.not_tried) == 0


@dataclass(frozen=True)
class MergeReport:
    """What one call of ``merge_parts`` did.

    name   : the name of the merged result
    status : MERGED (a new file is stored) or ALREADY_MERGED (nothing written)
    rows   : the number of rows of the merged table
    parts  : the names of the parts, in order
    """

    name: str
    status: str
    rows: int
    parts: tuple


def part_name(name: str, part: int, parts: int) -> str:
    """Return the stored name of one part.

    Inputs: the name of the whole result; the part index (0 .. parts-1); the
    number of parts.
    Returns: ``<name>.partKKofNN``, with KK = part + 1, two digits at least.
    """
    return f"{name}.part{part + 1:02d}of{parts:02d}"


def query_template(adql, session, parameters) -> str:
    """Return the template of a query in parts.

    Inputs: the query text, which names {part} and {parts}; the Session; the
    dict of the other parameters.
    Returns: the text with the schema and the parameters filled in, and the
    two fields {part} and {parts} left as fields.
    """
    # the doubled braces come out of the rendering as single braces
    text_with_kept_fields = _PART_FIELD.sub("{{part}}", adql)
    text_with_kept_fields = _PARTS_FIELD.sub("{{parts}}", text_with_kept_fields)
    return fetch._render_query(text_with_kept_fields, session, parameters)


def _check_parts(parts) -> int:
    """Refuse a number of parts that is not an integer from 2 to MAX_PARTS."""
    if isinstance(parts, bool) or not isinstance(parts, int):
        raise ValueError(PARTS_RANGE_MESSAGE)
    if parts < 2 or parts > MAX_PARTS:
        raise ValueError(PARTS_RANGE_MESSAGE)
    return parts


def query_in_parts_to_store(adql, session, store, name, parts, pause_s=1.0, sleep=None, merge=True, **parameters):
    """Run one ADQL text once per part and store each part as served.

    A part whose current stored result was made by the same query text is
    not asked again, so a second run goes on where the first stopped.  The
    run stops at the first failure (an archive failure, or a part that the
    archive still cut at its row limit: then more parts are needed).

    Inputs
    ------
    adql : the query text; it names ``{part}`` and ``{parts}``, and may name
        ``{schema}`` and other fields as in ``fetch.query``.
    session : the Session.
    store : a Store.
    name : the name of the whole result; each part is stored under
        ``part_name(name, part, parts)``.
    parts : the number of parts, an integer from 2 to MAX_PARTS.
    pause_s : seconds to wait after each query sent to the archive.
    sleep : the waiting function, or None for ``time.sleep`` (looked up at
        call time).
    merge : True (the default): when every part is stored, merge them as
        the result ``name`` (``merge_parts``).  False: keep the parts only.
    parameters : the other fields, as for ``fetch.query``.

    Returns
    -------
    A PartsReport; its ``merge`` holds the MergeReport when a merge ran.

    Raises
    ------
    ValueError, before any call, for a query that does not name both fields,
    a number of parts out of range, a parameter named part or parts, or a
    refused parameter.
    """
    # step 1, the arguments, before any call
    if _PART_FIELD.search(adql) is None or _PARTS_FIELD.search(adql) is None:
        raise ValueError(NO_FIELDS_MESSAGE)
    _check_parts(parts)
    if "part" in parameters or "parts" in parameters:
        raise ValueError(RESERVED_PARAMETER_MESSAGE)
    if sleep is None:
        sleep = time.sleep
    rendered_texts = []
    for part in range(parts):
        rendered_texts.append(fetch._render_query(adql, session, dict(parameters, part=part, parts=parts)))
    template = query_template(adql, session, parameters)

    # step 2, one query per part; a part already stored by the same text is held
    stored = []
    held = []
    failed = []
    not_tried = []
    for part in range(parts):
        this_name = part_name(name, part, parts)
        if failed:
            not_tried.append(this_name)
            continue
        current_entry = store.current_catalogue_entry(this_name)
        if current_entry is not None and current_entry["provenance"].get("adql") == rendered_texts[part]:
            held.append(this_name)
            continue
        try:
            fetch._query_to_store(
                adql,
                session,
                store,
                this_name,
                dict(parameters, part=part, parts=parts),
                {TEMPLATE_KEY: template},
            )
        except ArchiveError as error:
            failed.append((this_name, str(error)))
            continue
        stored.append(this_name)
        sleep(pause_s)

    # step 3, every part stored: merge them as the result of the name
    merge_report = None
    if merge and not failed and not not_tried:
        merge_report = merge_parts(store, name, parts=parts)

    return PartsReport(
        stored=tuple(stored),
        held=tuple(held),
        failed=tuple(failed),
        not_tried=tuple(not_tried),
        merge=merge_report,
    )


def read_parts(store, name, parts=None):
    """Join the stored parts of a query in parts, in memory.

    The parts are read from the store in part order and stacked.  Nothing
    is written.

    Inputs: the Store; the name of the whole result; ``parts``, the number
    of parts of the split to read, or None when only one split is stored.
    Returns: an astropy Table with the rows of every part; ``meta["parts"]``
    holds the names of the parts, in order.
    Raises StoreError (fixed message) when no part is stored (of the split
    asked for), when parts of two different splits are stored and ``parts``
    is None, when a part is missing, when the parts were made by different
    query texts (their recorded templates differ), or when the parts have
    different columns.
    """
    # step 1, the current parts of this name, and the number of parts
    parts_of_split = {}
    for stored_name in store.catalogue_names():
        match = _PART_NAME.match(stored_name)
        if match is None or match.group("name") != name:
            continue
        number_of_parts = int(match.group("parts"))
        parts_of_split.setdefault(number_of_parts, []).append(stored_name)
    if parts is not None:
        if parts not in parts_of_split:
            raise StoreError(NO_PARTS_MESSAGE)
        number_of_parts = parts
    else:
        if not parts_of_split:
            raise StoreError(NO_PARTS_MESSAGE)
        if len(parts_of_split) != 1:
            raise StoreError(MIXED_PARTS_MESSAGE)
        number_of_parts = next(iter(parts_of_split))

    # step 2, every part is stored, and all were made by one query: the
    # template of each part is the same (None for a part stored before the
    # template was recorded; then every part must be such a part)
    templates = set()
    for part in range(number_of_parts):
        entry = store.current_catalogue_entry(part_name(name, part, number_of_parts))
        if entry is None:
            raise StoreError(MISSING_PARTS_MESSAGE)
        templates.add(entry["provenance"].get(TEMPLATE_KEY))
    if len(templates) != 1:
        raise StoreError(DIFFERENT_QUERIES_MESSAGE)

    # step 3, every part, in order
    tables = []
    names = []
    for part in range(number_of_parts):
        this_name = part_name(name, part, number_of_parts)
        table = store.get_catalogue(this_name)
        if table is None:
            raise StoreError(MISSING_PARTS_MESSAGE)
        if tables and table.colnames != tables[0].colnames:
            raise StoreError(COLUMNS_DIFFER_MESSAGE)
        tables.append(table)
        names.append(this_name)

    # step 4, one table
    joined = vstack(tables, join_type="exact", metadata_conflicts="silent")
    joined.meta["parts"] = names
    joined.meta["parts_template"] = templates.pop()
    return joined


def _anonymous_of_parts(store, part_names):
    """Say whether the parts were asked by an anonymous session.

    Inputs: the Store; the names of the parts.
    Returns: True or False when every part records the same answer; None
    when a part does not record it (stored before the key existed) or the
    parts differ.
    """
    answers = set()
    for this_name in part_names:
        entry = store.current_catalogue_entry(this_name)
        answers.add(entry["provenance"].get("anonymous"))
    if len(answers) == 1:
        return answers.pop()
    return None


def merge_parts(store, name, parts=None):
    """Store the joined parts of a query in parts as one result, ``<name>``.

    The joined table (``read_parts``) is written as one VOTable and stored
    with ``store.put_catalogue`` under ``name``; it becomes the current
    result of that name.  Its manifest entry says that gaia-io wrote it,
    lists each part with its checksum, and records the number of rows and
    whether the parts were asked anonymously.  The parts, and any earlier file of
    that name, stay in the store.  If the current result of ``name`` was
    already merged from the same parts (same checksums), nothing is written.

    Inputs: the Store; the name of the whole result; ``parts``, as for
    ``read_parts``.
    Returns: a MergeReport.
    Raises StoreError (fixed message) as ``read_parts``, or when the stored
    file read back does not have the rows and columns of the joined parts.
    """
    # step 1, the joined parts, and the checksum of each part as stored
    joined = read_parts(store, name, parts=parts)
    part_names = list(joined.meta["parts"])
    template = joined.meta["parts_template"]   # None for parts stored before it was recorded
    merged_from = []
    for this_name in part_names:
        entry = store.current_catalogue_entry(this_name)
        merged_from.append({"name": this_name, "sha256": entry["sha256"]})

    # step 2, already merged from the same parts: nothing to write
    current_entry = store.current_catalogue_entry(name)
    if current_entry is not None:
        if current_entry["provenance"].get(MERGED_FROM_KEY) == merged_from:
            return MergeReport(name, ALREADY_MERGED, len(joined), tuple(part_names))

    # step 3, write the joined table and store it under the name
    first_entry = store.current_catalogue_entry(part_names[0])
    provenance = {
        MERGED_FROM_KEY: merged_from,
        "written_by": "gaia-io: the rows of the parts, in part order, one file",
        "rows": len(joined),
        "anonymous": _anonymous_of_parts(store, part_names),
        "release": first_entry["provenance"].get("release"),
        "tap_server": first_entry["provenance"].get("tap_server"),
        "gaia_io_version": __version__,
    }
    if template is not None:
        provenance[TEMPLATE_KEY] = template
    table_to_write = joined.copy(copy_data=False)
    table_to_write.meta.clear()
    with tempfile.TemporaryDirectory() as temporary_name:
        merged_file = Path(temporary_name) / f"{name}.vot"
        table_to_write.write(merged_file, format="votable")
        store.put_catalogue(name, merged_file, provenance=provenance)

    # step 4, read it back: the same columns and rows as the joined parts
    stored_table = store.get_catalogue(name)
    if stored_table.colnames != joined.colnames or len(stored_table) != len(joined):
        raise StoreError(MERGE_CHECK_MESSAGE)
    return MergeReport(name, MERGED, len(joined), tuple(part_names))
