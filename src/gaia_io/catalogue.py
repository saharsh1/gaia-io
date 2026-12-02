"""Named catalogue queries: the catalogue rows of a list of sources, by group.

The queries are data, in ``specs/catalogue_queries_<release>.toml``. Each has
a name, a group, the kind of id it takes, and its ADQL text. This module
reads that file, runs the queries of the groups asked for, and stores each
result with ``fetch.query_to_store`` under the query's name.

Contract
--------
group_names(release_name) -> list[str]
default_group_names(release_name) -> list[str]
query_names(groups, release_name) -> list[str]
fetch_catalogue(source_ids, groups, session, store, pause_s=1.0,
                sleep=None) -> CatalogueReport
    Runs the "release" queries with the source ids of the list, then the
    "dr3" queries with the Gaia DR3 ids read from the stored result named in
    the file's ``[dr3_ids]`` table.  A query whose current stored result was
    made by the same query text is not asked again.  An archive failure is
    recorded and the loop goes on.

CatalogueReport
    Four tuples of ``(name, detail)``: stored, held, failed, skipped; with
    ``counts()``.

Symbols
-------
ids        the source ids put into a query: sorted, without repeats
dr3 ids    Gaia DR3 source ids, from the stored ``dr3_neighbourhood``
"""

import importlib.resources
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gaia_io import fetch as fetch_module
from gaia_io import products
from gaia_io.errors import ArchiveError, SpecificationError

# The most ids one query may carry.  A choice of this package: the archive
# limits the length of a query text, and that limit is not stated here.  A
# longer list is refused, not split.
MAX_IDS_PER_QUERY = 500

_QUERY_KEYS = {"name", "group", "id_kind", "adql"}
_DR3_IDS_KEYS = {"query", "key_column", "column"}
_ALLOWED_ID_KIND = ("release", "dr3")

# Detail texts of the report.  Fixed text: no id and no server text.
HELD_DETAIL = "already stored by the same query"
NO_DR3_TABLE_DETAIL = "the store holds no result to read DR3 ids from"
NO_DR3_IDS_DETAIL = "no DR3 neighbour for the sources of the list"
TOO_MANY_DR3_IDS_DETAIL = f"more than {MAX_IDS_PER_QUERY} DR3 ids"


@dataclass(frozen=True)
class QueryRecord:
    """One named catalogue query, as written in the specification file."""

    name: str
    group: str
    id_kind: str
    adql: str


@dataclass(frozen=True)
class CatalogueSpecification:
    """The catalogue queries of one release.

    queries        : dict from query name to QueryRecord, in file order
    default_groups : the groups run when the caller names none
    dr3_query      : name of the stored result that holds the DR3 ids
    dr3_key_column : its column of source ids of the list
    dr3_column     : its column of DR3 ids
    """

    queries: dict
    default_groups: tuple
    dr3_query: str
    dr3_key_column: str
    dr3_column: str


@dataclass(frozen=True)
class CatalogueReport:
    """The outcome of one fetch_catalogue call.

    stored  : (name, detail), detail "<n> rows"
    held    : (name, detail), detail HELD_DETAIL
    failed  : (name, detail), detail the ArchiveError text
    skipped : (name, detail), detail says why the query was not run
    """

    stored: tuple
    held: tuple
    failed: tuple
    skipped: tuple

    def counts(self) -> dict:
        """Count the entries of each list.

        Inputs: none.
        Returns: {"stored": n, "held": n, "failed": n, "skipped": n}.
        """
        return {
            "stored": len(self.stored),
            "held": len(self.held),
            "failed": len(self.failed),
            "skipped": len(self.skipped),
        }


_specification_cache: dict = {}


def _check_query_table(table: dict) -> QueryRecord:
    """Validate one [[query]] table and return its record.

    Inputs: the table as parsed from TOML.
    Returns: a QueryRecord.
    """
    if set(table.keys()) != _QUERY_KEYS:
        raise SpecificationError("catalogue query has wrong keys")
    if table["id_kind"] not in _ALLOWED_ID_KIND:
        raise SpecificationError("catalogue query id_kind is not allowed")
    if "{ids}" not in table["adql"]:
        raise SpecificationError("catalogue query has no {ids} field")
    return QueryRecord(**table)


def load_specification(path: str | Path) -> CatalogueSpecification:
    """Parse and validate a catalogue query file.

    Inputs: path of the TOML file.
    Returns: a CatalogueSpecification.  Raises SpecificationError for a
    malformed file.
    """
    # step 1, read the file
    with open(path, "rb") as handle:
        parsed = tomllib.load(handle)

    # step 2, the queries, in file order, each name once
    queries = {}
    for table in parsed.get("query", []):
        record = _check_query_table(table)
        if record.name in queries:
            raise SpecificationError("duplicate catalogue query name")
        queries[record.name] = record

    # step 3, the default groups: each must be the group of some query
    known_groups = set()
    for record in queries.values():
        known_groups.add(record.group)
    default_groups = tuple(parsed.get("default_groups", []))
    for group in default_groups:
        if group not in known_groups:
            raise SpecificationError("a default group has no query")

    # step 4, where the DR3 ids come from: a "release" query of this file
    dr3_ids = parsed.get("dr3_ids", {})
    if set(dr3_ids.keys()) != _DR3_IDS_KEYS:
        raise SpecificationError("the [dr3_ids] table has wrong keys")
    source_query = queries.get(dr3_ids["query"])
    if source_query is None or source_query.id_kind != "release":
        raise SpecificationError("[dr3_ids] must name a release query of the file")

    return CatalogueSpecification(
        queries=queries,
        default_groups=default_groups,
        dr3_query=dr3_ids["query"],
        dr3_key_column=dr3_ids["key_column"],
        dr3_column=dr3_ids["column"],
    )


def specification(release_name: str) -> CatalogueSpecification:
    """Return the packaged catalogue queries of a release, parsed on first use.

    Inputs: the release name ("DR4").
    Returns: a CatalogueSpecification.  Raises SpecificationError if the
    release has no catalogue query file.
    """
    if release_name not in _specification_cache:
        set_name = products.specification_set(release_name)
        file_name = f"catalogue_queries_{set_name}.toml"
        packaged_file = importlib.resources.files("gaia_io") / "specs" / file_name
        if not packaged_file.is_file():
            raise SpecificationError("this release has no catalogue query file")
        with importlib.resources.as_file(packaged_file) as path:
            _specification_cache[release_name] = load_specification(path)
    return _specification_cache[release_name]


def group_names(release_name: str) -> list[str]:
    """List the groups of a release's catalogue queries.

    Inputs: the release name.
    Returns: group names in the order of first appearance in the file.
    """
    names = []
    for record in specification(release_name).queries.values():
        if record.group not in names:
            names.append(record.group)
    return names


def default_group_names(release_name: str) -> list[str]:
    """List the groups run when the caller names none.

    Inputs: the release name.
    Returns: group names, as the file's ``default_groups`` gives them.
    """
    return list(specification(release_name).default_groups)


def query_names(groups, release_name: str) -> list[str]:
    """List the queries that a fetch of these groups runs, in run order.

    If a "dr3" query is among them, the query that holds the DR3 ids is
    added before it, whatever its group.

    Inputs: iterable of group names; the release name.
    Returns: query names: every "release" query first, then every "dr3"
    query, each part in file order.  Raises SpecificationError for an
    unknown group.
    """
    # step 1, check the groups
    catalogue_specification = specification(release_name)
    known_groups = group_names(release_name)
    wanted_groups = list(groups)
    for group in wanted_groups:
        if group not in known_groups:
            raise SpecificationError(f"unknown catalogue group: {group}")

    # step 2, the queries of those groups, split by the kind of id
    release_names = []
    dr3_names = []
    for record in catalogue_specification.queries.values():
        if record.group not in wanted_groups:
            continue
        if record.id_kind == "release":
            release_names.append(record.name)
        else:
            dr3_names.append(record.name)

    # step 3, a "dr3" query needs the stored result that holds the DR3 ids
    if dr3_names and catalogue_specification.dr3_query not in release_names:
        release_names.insert(0, catalogue_specification.dr3_query)
    return release_names + dr3_names


def _sorted_ids(source_ids) -> list[int]:
    """Return the ids as ints, sorted, without repeats.

    Sorting makes the query text the same for the same list in any order,
    so that a second call finds the result it already stored.

    Inputs: iterable of ids (int or int-like).
    Returns: list of int.
    """
    unique_ids = set()
    for value in source_ids:
        unique_ids.add(int(value))
    return sorted(unique_ids)


def _dr3_ids_from_store(catalogue_specification, source_ids, store):
    """Read the DR3 ids of the listed sources from the stored neighbour table.

    Inputs: the CatalogueSpecification; the source ids of the list (list of
    int); the Store.
    Returns: (list of int, sorted, without repeats; or None if the store
    holds no such result).  Every DR3 neighbour is kept, not only the
    probable match.
    """
    # step 1, the stored table
    table = store.get_catalogue(catalogue_specification.dr3_query)
    if table is None:
        return None

    # step 2, the rows of the listed sources; a masked (null) id is left out
    listed = set(source_ids)
    key_values = np.ma.asarray(table[catalogue_specification.dr3_key_column])
    dr3_values = np.ma.asarray(table[catalogue_specification.dr3_column])
    dr3_ids = set()
    for row_index in range(len(table)):  # row_index counts the rows of the table
        if np.ma.is_masked(key_values[row_index]) or np.ma.is_masked(dr3_values[row_index]):
            continue
        if int(key_values[row_index]) not in listed:
            continue
        dr3_ids.add(int(dr3_values[row_index]))
    return sorted(dr3_ids)


def fetch_catalogue(source_ids, groups, session, store, pause_s=1.0, sleep=None) -> CatalogueReport:
    """Store the catalogue rows of a list of sources, for the named groups.

    Inputs
    ------
    source_ids : iterable of Gaia source ids of the session's release.
    groups : iterable of group names of the release's catalogue query file
        ("basic", "sed").  ``default_group_names`` gives the default.
    session : an open Session.
    store : a Store.  Each result is stored under the query's name; nothing
        is overwritten (a new result is kept beside the old one).
    pause_s : seconds to wait after each query sent to the archive.
    sleep : the waiting function, or None for ``time.sleep`` (looked up at
        each call, so that a test can replace it); tests pass a recorder.

    Returns
    -------
    A CatalogueReport, in run order (see ``query_names``).

    Raises
    ------
    ValueError if the list is empty or holds more than MAX_IDS_PER_QUERY
    ids; SpecificationError for an unknown group; both before any archive
    call.
    """
    # step 1, the ids and the queries; every check before any archive call
    if sleep is None:
        sleep = time.sleep
    ids = _sorted_ids(source_ids)
    if not ids:
        raise ValueError("no source ids were given")
    if len(ids) > MAX_IDS_PER_QUERY:
        raise ValueError(f"more than {MAX_IDS_PER_QUERY} source ids: split the list")
    release_name = session.release.name
    catalogue_specification = specification(release_name)
    names = query_names(groups, release_name)

    stored = []
    held = []
    failed = []
    skipped = []
    dr3_ids = None  # read once, after the last "release" query has run

    for name in names:
        record = catalogue_specification.queries[name]

        # step 2, the ids of this query: the list, or the DR3 ids
        if record.id_kind == "release":
            query_ids = ids
        else:
            if dr3_ids is None:
                dr3_ids = _dr3_ids_from_store(catalogue_specification, ids, store)
            if dr3_ids is None:
                skipped.append((name, NO_DR3_TABLE_DETAIL))
                continue
            if not dr3_ids:
                skipped.append((name, NO_DR3_IDS_DETAIL))
                continue
            if len(dr3_ids) > MAX_IDS_PER_QUERY:
                skipped.append((name, TOO_MANY_DR3_IDS_DETAIL))
                continue
            query_ids = dr3_ids

        # step 3, a result made by the same query text is not asked again
        query_text = fetch_module._render_query(record.adql, session, {"ids": query_ids})
        current_entry = store.current_catalogue_entry(name)
        if current_entry is not None:
            if current_entry["provenance"].get("adql") == query_text:
                held.append((name, HELD_DETAIL))
                continue

        # step 4, ask the archive and store the served file
        try:
            table = fetch_module.query_to_store(record.adql, session, store, name, ids=query_ids)
            stored.append((name, f"{len(table)} rows"))
        except ArchiveError as error:
            failed.append((name, str(error)))
        sleep(pause_s)

    return CatalogueReport(
        stored=tuple(stored),
        held=tuple(held),
        failed=tuple(failed),
        skipped=tuple(skipped),
    )
