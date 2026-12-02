"""The command line of gaia-io: ``fetch``, ``catalogue``, ``status``, ``query``, ``table``,
``merge-parts``, ``find``, ``cleanup-report``, ``refresh-manifest`` and ``open-data``.

Contract
--------
main(argv=None, archive_factory=None) -> int
    Return code 0 on success, 1 if any fetch or catalogue query failed, 2 on a usage or
    configuration error (one fixed line on stderr).

Rules
-----
- A source identifier is printed only with ``--verbose``.
- ``--login`` names the way to log in: ``stored``, ``typed``, ``anonymous``,
  or ``auto`` (the default: the first of the three that applies).  One line
  tells an anonymous session.
- ``table`` stores a whole catalogue table with one call
  (``gaia_io.api.fetch_table``).  On a public release it is anonymous unless
  ``--login`` says otherwise: it never signs in by itself.
- No password and no server text is ever printed; the messages of the
  package's own exceptions are fixed text.
- ``fetch`` also stores the catalogue rows of the default groups of
  catalogue queries (``--catalogue``; the word ``none`` turns this off).
- ``find`` looks across every collection of the data root
  (``gaia_io.search``): no session, no ``--collection`` needed, nothing
  written.
- ``open-data`` sets up the open-data examples (``gaia_io.opendata``): public
  data, no session.
- This module parses arguments and calls ``batch``, ``catalogue``, ``fetch``,
  ``session`` and ``store``.  It holds no fact about the Gaia data model.
"""

import argparse
import sys
from pathlib import Path

from gaia_io import batch
from gaia_io import catalogue as catalogue_module
from gaia_io import cleanup as cleanup_module
from gaia_io import fetch as fetch_module
from gaia_io import opendata as opendata_module
from gaia_io import parts as parts_module
from gaia_io import api as api_module
from gaia_io import products, settings
from gaia_io import search as search_module
from gaia_io import tables as tables_module
from gaia_io.errors import GaiaIOError
from gaia_io.session import LOGIN_WAYS, login, logout
from gaia_io.store import Store


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with its sub-commands.

    Inputs: none.  Returns: the parser.
    """
    parser = argparse.ArgumentParser(prog="gaia-io")
    parser.add_argument(
        "--collection",
        default=None,
        help="name of the data collection (required, except for find: there it keeps one collection)",
    )
    parser.add_argument("--release", default=None, help="release name")
    parser.add_argument("--data-root", default=None, help="data root folder")
    parser.add_argument("--credentials-file", default=None, help="two-line credentials file")
    parser.add_argument("--verbose", action="store_true", help="print source identifiers")
    parser.add_argument(
        "--login",
        choices=LOGIN_WAYS,
        default=None,
        help="the way to log in: auto (stored, then typed, then anonymous), "
        "stored, typed, or anonymous (a public release only).  Not given: auto; "
        "for the sub-command table on a public release: anonymous",
    )
    sub_commands = parser.add_subparsers(dest="command", required=True)

    fetch_parser = sub_commands.add_parser("fetch", help="fetch products for sources")
    fetch_parser.add_argument("--sources", nargs="+", default=[], help="source identifiers")
    fetch_parser.add_argument("--sources-file", default=None, help="file with one identifier per line")
    fetch_parser.add_argument(
        "--products",
        nargs="+",
        required=True,
        help="product names; the word all stands for every product that is not optional",
    )
    fetch_parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="request this many sources per archive call (default: one call per source)",
    )
    fetch_parser.add_argument(
        "--catalogue",
        nargs="+",
        default=None,
        help="groups of catalogue queries to store after the products "
        "(default: the release's default groups; the word none: no query)",
    )

    catalogue_parser = sub_commands.add_parser("catalogue", help="store the catalogue rows of sources")
    catalogue_parser.add_argument("--sources", nargs="+", default=[], help="source identifiers")
    catalogue_parser.add_argument("--sources-file", default=None, help="file with one identifier per line")
    catalogue_parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="groups of catalogue queries (default: the release's default groups)",
    )

    status_parser = sub_commands.add_parser(
        "status",
        help="show what the store holds: products per source and catalogue results "
        "(no sources named: every stored source)",
    )
    status_parser.add_argument("--sources", nargs="+", default=[], help="source identifiers")
    status_parser.add_argument("--sources-file", default=None, help="file with one identifier per line")

    query_parser = sub_commands.add_parser("query", help="run an ADQL file and store the result")
    query_parser.add_argument("--file", required=True, help="file holding the ADQL text")
    query_parser.add_argument("--name", required=True, help="name of the stored catalogue result")
    query_parser.add_argument(
        "--parts",
        type=int,
        default=None,
        help="run the query in this many parts; the file names {part} and {parts}, "
        "for example WHERE MOD(source_id, {parts}) = {part}",
    )

    table_parser = sub_commands.add_parser(
        "table",
        help="store a whole catalogue table with one call: parts, merge and the "
        "kind of session are chosen for you (no name: list the named queries)",
    )
    table_parser.add_argument("name", nargs="?", default=None, help="the name of a table query of the release")
    table_parser.add_argument(
        "--table",
        default=None,
        help="in place of a name: one archive table with a source_id column, every column and row",
    )
    table_parser.add_argument(
        "--refresh", action="store_true", help="ask the archive again though a result is stored"
    )

    merge_parser = sub_commands.add_parser(
        "merge-parts", help="store the parts of a query in parts as one result (no login)"
    )
    merge_parser.add_argument("--name", required=True, help="the name given to query --parts")
    merge_parser.add_argument(
        "--parts",
        type=int,
        default=None,
        help="the number of parts of the split to merge, when parts of several splits are stored",
    )

    sub_commands.add_parser(
        "cleanup-report", help="list the stored files that may be removed (removes nothing)"
    )

    sub_commands.add_parser(
        "refresh-manifest",
        help="record catalogue files renamed by hand (by checksum) and parts removed by hand; "
        "touches no data file (no login)",
    )

    find_parser = sub_commands.add_parser(
        "find",
        help="look across every collection of the data root: where a source, a product "
        "or a catalogue result is stored (no login; reads the manifests only)",
    )
    find_parser.add_argument("--source", default=None, help="one source identifier: which collections hold it")
    find_parser.add_argument(
        "--sources-file", default=None, help="a list of sources: how many of them each collection holds"
    )
    find_parser.add_argument("--product", default=None, help="a product name: how many sources have it")
    find_parser.add_argument("--catalogue", default=None, help="a text: the catalogue results whose name holds it")

    open_data_parser = sub_commands.add_parser(
        "open-data", help="set up the open-data examples (public data, no account)"
    )
    open_data_parser.add_argument(
        "--zip-file", default=None, help="a copy of ESA's zip on this machine; nothing is downloaded"
    )
    return parser


def _parse_identifier(text: str) -> int:
    """Convert one identifier text to an int.

    Inputs: the text.  Returns: the int.
    The error message is fixed and does not repeat the text.
    """
    try:
        return int(text)
    except ValueError:
        raise ValueError("a source identifier is not an integer") from None


def _collect_sources(arguments) -> list[int]:
    """Gather the source identifiers from --sources and --sources-file.

    Inputs: the parsed arguments.
    Returns: list of ints, command-line ones first, then the file's, in order.
    The file has one identifier per line; blank lines and text after a ``#``
    are ignored.  A file that cannot be read (wrong path, a folder, no
    permission) raises ValueError with one line that names the path, so the
    command line prints that line and no traceback.
    """
    identifiers = [_parse_identifier(text) for text in arguments.sources]
    if arguments.sources_file is not None:
        try:
            with open(arguments.sources_file, encoding="utf-8") as handle:
                file_lines = handle.readlines()
        except OSError as error:
            raise ValueError(
                f"the sources file cannot be read ({error.strerror}): {arguments.sources_file}"
            ) from None
        for line in file_lines:
            content = line.split("#", 1)[0].strip()
            if content == "":
                continue
            identifiers.append(_parse_identifier(content))
    if not identifiers:
        raise ValueError("no source identifiers were given")
    return identifiers


def _choose_release_name(arguments) -> str:
    """Return the release name from --release, or the release of the settings.

    Inputs: the parsed arguments.  Returns: the release name: --release, else
    ``settings.release_name()`` (GAIA_IO_RELEASE, the settings file, the only
    release, or the release marked default).
    """
    if arguments.release is not None:
        return arguments.release
    return settings.release_name()


def _data_root(arguments) -> Path:
    """Return --data-root, or this machine's data root from the settings.

    Inputs: the parsed arguments.  Returns: a Path.
    """
    if arguments.data_root is not None:
        return Path(arguments.data_root)
    return settings.data_root()


def _credentials_file(arguments):
    """Return --credentials-file, or the credentials file from the settings.

    Inputs: the parsed arguments.
    Returns: a path, or None (the login then uses the environment or a prompt).
    """
    if arguments.credentials_file is not None:
        return arguments.credentials_file
    return settings.credentials_file()


def _open_session(arguments, release_record, archive_factory):
    """Open the archive session of a sub-command and say if it is anonymous.

    Inputs: the parsed arguments, the release record, the archive factory.
    Returns: the Session.  One line on stdout tells an anonymous session.
    """
    session = login(
        release_record,
        credentials_file=_credentials_file(arguments),
        archive_factory=archive_factory,
        how=arguments.login or "auto",
    )
    if session.anonymous:
        print("anonymous session: no credentials were sent")
    return session


def _catalogue_groups(words, release_name) -> list[str]:
    """Return the catalogue groups named on the command line.

    Inputs: the words given to --catalogue or --groups (None if the option
    was not given); the release name.
    Returns: list of group names; the release's default groups for None, and
    an empty list for the word ``none``.  Every name is checked, and a list
    that is too long for one query is refused later, both before any login.
    """
    if words is None:
        return catalogue_module.default_group_names(release_name)
    if words == ["none"]:
        return []
    catalogue_module.query_names(words, release_name)
    return list(words)


def _check_catalogue_list_length(source_ids, groups) -> None:
    """Refuse, before any login, a list too long for one catalogue query.

    Inputs: the source ids (list of int); the catalogue groups (list).
    Returns: nothing.  Raises ValueError with a fixed message.
    """
    if not groups:
        return
    if len(set(source_ids)) > catalogue_module.MAX_IDS_PER_QUERY:
        raise ValueError(
            f"more than {catalogue_module.MAX_IDS_PER_QUERY} sources for the catalogue queries: "
            "split the list, or give --catalogue none"
        )


def _print_catalogue_report(report, verbose) -> None:
    """Print the counts of a CatalogueReport, and with verbose each query.

    Inputs: the CatalogueReport; the --verbose flag.
    Returns: nothing.  No source id is printed: the details are fixed text
    or row counts.
    """
    counts = report.counts()
    print(
        f"catalogue: stored {counts['stored']}, held {counts['held']}, "
        f"failed {counts['failed']}, skipped {counts['skipped']}"
    )
    if verbose:
        for label, entries in (
            ("stored", report.stored),
            ("held", report.held),
            ("failed", report.failed),
            ("skipped", report.skipped),
        ):
            for name, detail in entries:
                print(f"catalogue {name} {label}: {detail}")


def _print_held_elsewhere(source_ids, store, data_root) -> None:
    """Say, before a fetch, which other collections already hold sources of the list.

    Collections are independent: a fetch into one collection asks the
    archive also for a source that another collection holds.  The lines tell
    the user so; nothing is skipped because of them.

    Inputs: the source ids of the fetch; the Store of the fetch; the data root.
    Returns: nothing.  One line per other collection of the same release
    that holds at least one of the sources.  No identifier is printed.
    """
    other_stores = []
    for other_store in search_module.stores_of(data_root, release=store.release_name):
        if other_store.collection_name != store.collection_name:
            other_stores.append(other_store)
    counts, _held_nowhere = search_module.count_sources(source_ids, other_stores)
    for other_store, number_held in counts:
        if number_held:
            print(
                f"note: {number_held} of the {len(set(source_ids))} sources are already stored in the "
                f"collection {other_store.collection_name}; this fetch asks the archive for them again "
                "(gaia-io find --sources-file ... shows where sources are stored)"
            )


def _run_find(arguments) -> int:
    """Run the ``find`` sub-command: no session, only manifests are read.  Returns 0.

    With no option, one line per collection and release.  A source
    identifier is printed only where the user gave it: never.
    """
    # step 1, the stores to look at: every collection, or the one named; every release, or the one named
    collections = None
    if arguments.collection is not None:
        collections = [arguments.collection]
    stores = search_module.stores_of(_data_root(arguments), collections=collections, release=arguments.release)
    options_given = 0
    for value in (arguments.source, arguments.sources_file, arguments.product, arguments.catalogue):
        if value is not None:
            options_given += 1
    if options_given > 1:
        raise ValueError("find takes one of --source, --sources-file, --product, --catalogue")

    # step 2, one source: the collections that hold it, and its products there
    if arguments.source is not None:
        hits = search_module.find_source(_parse_identifier(arguments.source), stores)
        for hit in hits:
            label = f"{hit.collection}/{hit.release}"
            print(f"{label}: present {len(hit.present)}: {', '.join(hit.present)}")
            print(f"{label}: absent {len(hit.absent)}: {', '.join(hit.absent)}")
        print(f"stored in {len(hits)} of {len(stores)} collections and releases")
        return 0

    # step 3, a list of sources: how many of them each collection holds
    if arguments.sources_file is not None:
        arguments.sources = []
        source_ids = _collect_sources(arguments)
        counts, held_nowhere = search_module.count_sources(source_ids, stores)
        for store, number_held in counts:
            if number_held:
                print(f"{store.collection_name}/{store.release_name}: holds {number_held} of the {len(set(source_ids))} sources")
        print(f"stored nowhere: {held_nowhere} of the {len(set(source_ids))} sources")
        return 0

    # step 4, a product: how many sources of each collection have it
    if arguments.product is not None:
        products.product(arguments.product)
        for count in search_module.find_product(arguments.product, stores):
            print(
                f"{count.collection}/{count.release}: {arguments.product}: present {count.present}, "
                f"absent {count.absent}, of {count.sources} sources"
            )
        return 0

    # step 5, a text: the catalogue results whose name holds it
    if arguments.catalogue is not None:
        hits = search_module.find_catalogue(arguments.catalogue, stores)
        for hit in hits:
            if hit.rows is None:
                rows_text = "rows not recorded"
            else:
                rows_text = f"{hit.rows} rows"
            print(
                f"{hit.collection}/{hit.release}: {hit.name}  "
                f"({hit.fetched_utc[:10]}, {rows_text}, {hit.size_bytes / 1e6:.1f} MB)"
            )
        print(f"catalogue results found: {len(hits)}")
        return 0

    # step 6, no option: the summary
    for line in search_module.summary(stores):
        parts_text = ""
        if line.catalogue_parts:
            parts_text = f", {line.catalogue_parts} parts"
        print(
            f"{line.collection}/{line.release}: {line.sources} sources, "
            f"{line.catalogue_results} catalogue results{parts_text}"
        )
    return 0


def _run_fetch(arguments, archive_factory) -> int:
    """Run the ``fetch`` sub-command.  Returns the return code."""
    source_ids = _collect_sources(arguments)
    # The word "all" stands for the products that are not optional.  Other
    # names beside it are added, so "all mcmc_gsp_phot" adds an optional one.
    product_names = []
    for word in arguments.products:
        if word == "all":
            added_names = products.default_product_names()
        else:
            added_names = [word]
        for name in added_names:
            if name not in product_names:
                product_names.append(name)
    for name in product_names:
        products.product(name)

    release_name = _choose_release_name(arguments)
    release_record = products.release(release_name)
    # a release whose products are not described is refused before any login
    products.specification_set(release_name)
    groups = _catalogue_groups(arguments.catalogue, release_name)
    _check_catalogue_list_length(source_ids, groups)
    store = Store(_data_root(arguments), arguments.collection, release_name)
    _print_held_elsewhere(source_ids, store, _data_root(arguments))

    session = _open_session(arguments, release_record, archive_factory)
    catalogue_report = None
    try:
        if arguments.group_size is None:
            report = batch.fetch_many(source_ids, product_names, session, store)
        else:
            report = batch.fetch_many_grouped(
                source_ids,
                product_names,
                session,
                store,
                group_size=arguments.group_size,
            )
        if groups:
            catalogue_report = catalogue_module.fetch_catalogue(source_ids, groups, session, store)
    finally:
        logout(session)

    counts = report.counts()
    print(
        f"done {counts['done']}, absent {counts['absent']}, "
        f"failed {counts['failed']}, skipped {counts['skipped']}"
    )
    if report.failed:
        print("failures by cause:")
        for cause, number in report.failures_by_cause().items():
            print(f"  {cause}: {number}")
    if arguments.verbose:
        for label, entries in (
            ("done", report.done),
            ("absent", report.absent),
            ("failed", report.failed),
            ("skipped", report.skipped),
        ):
            for source_id, product_name, detail in entries:
                print(f"{source_id} {product_name} {label}: {detail}")
    if catalogue_report is not None:
        _print_catalogue_report(catalogue_report, arguments.verbose)

    if report.failed:
        return 1
    if catalogue_report is not None and catalogue_report.failed:
        return 1
    return 0


def _run_catalogue(arguments, archive_factory) -> int:
    """Run the ``catalogue`` sub-command.  Returns the return code."""
    source_ids = _collect_sources(arguments)
    release_name = _choose_release_name(arguments)
    release_record = products.release(release_name)
    groups = _catalogue_groups(arguments.groups, release_name)
    if not groups:
        raise ValueError("no catalogue group was given")
    _check_catalogue_list_length(source_ids, groups)
    store = Store(_data_root(arguments), arguments.collection, release_name)

    session = _open_session(arguments, release_record, archive_factory)
    try:
        report = catalogue_module.fetch_catalogue(source_ids, groups, session, store)
    finally:
        logout(session)

    _print_catalogue_report(report, arguments.verbose)
    if report.failed:
        return 1
    return 0


def _run_open_data(arguments) -> int:
    """Run the ``open-data`` sub-command.  Returns the return code.

    No session is opened: the data are public.  The source identifiers it
    prints are the public ones of the pre-release.
    """
    spec = opendata_module.specification()
    store = Store(_data_root(arguments), arguments.collection, spec.release)
    report = opendata_module.setup_open_data(store, zip_file=arguments.zip_file, spec=spec)
    counts = report.counts()
    print(
        f"astrometry: stored {counts['astrometry_stored']}, "
        f"already there {counts['astrometry_already_there']}"
    )
    print(
        f"follow-up RVs: stored {counts['followup_stored']}, "
        f"already there {counts['followup_already_there']}"
    )
    if counts["followup_failed"]:
        print(f"follow-up RVs: failed {counts['followup_failed']} (a download); run again to try again")
    if report.changed_nothing():
        print("everything was already there: nothing was stored")
    if arguments.verbose:
        for source_id, status in report.astrometry:
            print(f"astrometry {source_id}: {status}")
        for source_id, dataset, status in report.followup:
            print(f"follow-up RVs {source_id} {dataset}: {status}")
    if counts["followup_failed"]:
        return 1
    return 0


def _catalogue_status_lines(store) -> list[str]:
    """Return the lines of ``status`` about the catalogue results of a store.

    Inputs: the Store.
    Returns: a list of text lines: the number of current results; one line
    per current result that is not a part, with its number of rows and the
    kind of session when the manifest records them; one line that counts
    the stored parts.  A catalogue name is no source identifier, so the
    lines are printed without --verbose.
    """
    lines = []
    number_of_parts = 0
    result_lines = []
    for name in store.catalogue_names():
        if parts_module._PART_NAME.match(name) is not None:
            number_of_parts += 1
            continue
        provenance = store.current_catalogue_entry(name)["provenance"]
        rows = provenance.get("rows")
        if rows is None:
            rows_text = "rows not recorded"
        else:
            rows_text = f"{rows} rows"
        anonymous = provenance.get("anonymous")
        if anonymous is True:
            session_text = ", anonymous"
        elif anonymous is False:
            session_text = ", signed in"
        else:
            session_text = ""
        merged_text = ""
        if provenance.get(parts_module.MERGED_FROM_KEY):
            merged_text = f", merged from {len(provenance[parts_module.MERGED_FROM_KEY])} parts"
        result_lines.append(f"catalogue {name}: {rows_text}{session_text}{merged_text}")
    lines.append(f"catalogue results: {len(result_lines)}")
    lines.extend(result_lines)
    if number_of_parts:
        lines.append(f"catalogue parts (of queries in parts): {number_of_parts}")
    return lines


def _run_status(arguments) -> int:
    """Run the ``status`` sub-command (no login).  Returns the return code.

    With no source named, every source that the store holds is counted.
    """
    release_name = _choose_release_name(arguments)
    store = Store(_data_root(arguments), arguments.collection, release_name)
    if arguments.sources or arguments.sources_file is not None:
        source_ids = _collect_sources(arguments)
    else:
        source_ids = store.stored_source_ids()

    present_counts: dict = {}
    absent_counts: dict = {}
    sources_without_manifest = 0
    verbose_lines = []
    for source_id in source_ids:
        entries = store.manifest(source_id)["entries"]
        if not entries:
            sources_without_manifest += 1
            verbose_lines.append(f"{source_id}: no manifest")
            continue
        for entry in entries:
            if not entry["current"]:
                continue
            name = entry["product"]
            present_counts.setdefault(name, 0)
            absent_counts.setdefault(name, 0)
            if entry["status"] == "present":
                present_counts[name] += 1
            else:
                absent_counts[name] += 1
            verbose_lines.append(f"{source_id} {name}: {entry['status']}")

    for name in sorted(present_counts):
        print(f"{name}: present {present_counts[name]}, absent {absent_counts[name]}")
    print(f"sources: {len(source_ids)}; with no manifest: {sources_without_manifest}")
    for line in _catalogue_status_lines(store):
        print(line)
    if arguments.verbose:
        for line in verbose_lines:
            print(line)
    return 0


def _run_query(arguments, archive_factory) -> int:
    """Run the ``query`` sub-command.  Returns the return code."""
    with open(arguments.file, encoding="utf-8") as handle:
        text = handle.read()

    release_name = _choose_release_name(arguments)
    release_record = products.release(release_name)
    store = Store(_data_root(arguments), arguments.collection, release_name)

    if arguments.parts is not None:
        return _run_query_in_parts(arguments, text, release_record, store, archive_factory)

    session = _open_session(arguments, release_record, archive_factory)
    try:
        result = fetch_module.query_to_store(text, session, store, arguments.name)
    finally:
        logout(session)

    print(f"stored catalogue result: {len(result)} rows")
    return 0


def _run_query_in_parts(arguments, text, release_record, store, archive_factory) -> int:
    """Run ``query --parts N``.  Returns 0 when every part is stored, else 1.

    The query text is checked before the login.
    """
    if "{part}" not in text or "{parts}" not in text:
        raise ValueError(parts_module.NO_FIELDS_MESSAGE)
    parts_module._check_parts(arguments.parts)

    session = _open_session(arguments, release_record, archive_factory)
    try:
        report = parts_module.query_in_parts_to_store(text, session, store, arguments.name, arguments.parts)
    finally:
        logout(session)

    print(
        f"parts: stored {len(report.stored)}, held {len(report.held)}, "
        f"failed {len(report.failed)}, not tried {len(report.not_tried)}"
    )
    for failed_name, message in report.failed:
        print(f"part {failed_name} failed: {message}")
    if not report.complete():
        return 1
    print(
        f"all {arguments.parts} parts stored; merged as {arguments.name}: "
        f"{report.merge.rows} rows ({report.merge.status})"
    )
    return 0


def _run_table(arguments, archive_factory) -> int:
    """Run the ``table`` sub-command.  Returns the return code.

    With no name and no --table, the named queries of the release are
    listed and nothing is asked.
    """
    release_name = _choose_release_name(arguments)

    # step 1, no query named: list the named queries of the release
    if arguments.name is None and arguments.table is None:
        names = tables_module.query_names(release_name)
        if not names:
            print(f"release {release_name} has no named table query; use --table TABLE")
            return 0
        print(f"the named table queries of release {release_name}:")
        for name in names:
            record = tables_module.named_query(name, release_name)
            sign_in_text = ""
            if record.needs_sign_in:
                sign_in_text = "  [needs sign-in: --login stored]"
            print(f"  {name}: {record.meaning}{sign_in_text}")
        return 0

    # step 2, the one call
    _table, report = api_module.fetch_table(
        name=arguments.name,
        collection=arguments.collection,
        release=release_name,
        how=arguments.login,
        table=arguments.table,
        refresh=arguments.refresh,
        data_root=_data_root(arguments),
        credentials_file=_credentials_file(arguments),
        archive_factory=archive_factory,
    )

    # step 3, one line on what was done
    if report.status == tables_module.HELD:
        print(f"table {report.name}: {report.rows} rows, already stored; the archive was not asked")
        return 0
    if report.anonymous:
        session_text = "anonymous session"
    else:
        session_text = "signed in"
    if report.parts:
        how_text = f"asked in {report.parts} parts and merged"
    else:
        how_text = "one query"
    print(f"table {report.name}: {report.rows} rows stored ({how_text}; {session_text})")
    return 0


def _run_cleanup_report(arguments) -> int:
    """Run the ``cleanup-report`` sub-command: no session, nothing removed.  Returns 0.

    The catalogue files are listed by name.  A product file's path holds a
    source identifier, so product files are listed one by one only with
    --verbose; without it, their number and size are printed.
    """
    release_name = _choose_release_name(arguments)
    store = Store(_data_root(arguments), arguments.collection, release_name)
    report = cleanup_module.removable_files(store)

    product_count = 0
    product_bytes = 0
    for removable in report.files:
        is_product = removable.reason == cleanup_module.REASON_REPLACED_PRODUCT
        if is_product:
            product_count += 1
            product_bytes += removable.size_bytes
        if is_product and not arguments.verbose:
            continue
        print(f"{removable.size_bytes / 1e6:8.1f} MB  {removable.path}  ({removable.reason})")
    if product_count and not arguments.verbose:
        print(f"{product_bytes / 1e6:8.1f} MB  {product_count} product files replaced by later files (--verbose lists them)")
    print(f"may be removed: {len(report.files)} files, {report.total_bytes() / 1e6:.1f} MB; nothing was removed")
    if report.missing:
        print(f"named in a manifest but already removed: {len(report.missing)} files")
    hidden_changed = 0
    for changed_path in report.changed:
        if changed_path.startswith("catalogue/") or arguments.verbose:
            print(f"not the file the manifest recorded (renamed or replaced by hand; not listed): {changed_path}")
        else:
            hidden_changed += 1
    if hidden_changed:
        print(f"product files that are not the recorded ones: {hidden_changed} (--verbose lists them)")
    for catalogue_name, state in report.unreadable:
        print(f"WARNING: the current result {catalogue_name} cannot be read: its file is {state}")
    return 0


def _run_refresh_manifest(arguments) -> int:
    """Run the ``refresh-manifest`` sub-command: no session, no data file touched.  Returns 0."""
    release_name = _choose_release_name(arguments)
    store = Store(_data_root(arguments), arguments.collection, release_name)
    report = cleanup_module.refresh_manifest(store)
    for catalogue_name, old_file, new_file in report.renamed:
        print(f"recorded by checksum: {catalogue_name}: {old_file} is now {new_file}")
    for part_name in report.retired:
        print(f"no longer current (file removed; the merged result holds its rows): {part_name}")
    for file_name in report.copies:
        print(f"a copy of a recorded file (nothing recorded): {file_name}")
    for file_name in report.unknown:
        print(f"not a file this store recorded (no entry has its checksum): {file_name}")
    if report.changed_nothing():
        print("the manifest was already in step: nothing was written")
    else:
        print(f"manifest refreshed: {len(report.renamed)} renamed, {len(report.retired)} parts no longer current")
    return 0


def _run_merge_parts(arguments) -> int:
    """Run the ``merge-parts`` sub-command: no session.  Returns 0."""
    release_name = _choose_release_name(arguments)
    store = Store(_data_root(arguments), arguments.collection, release_name)
    report = parts_module.merge_parts(store, arguments.name, parts=arguments.parts)
    print(f"merged {len(report.parts)} parts as {report.name}: {report.rows} rows ({report.status})")
    return 0


def main(argv=None, archive_factory=None) -> int:
    """Run the command line.

    Inputs
    ------
    argv : list of argument strings, or None for ``sys.argv[1:]``.
    archive_factory : passed to ``gaia_io.session.login``; None builds the
        real archive client.  Tests pass a fake.

    Returns
    -------
    0 on success, 1 if any fetch or catalogue query failed, 2 on a usage or configuration
    error.  On code 2 one fixed line goes to stderr.
    """
    parser = _build_parser()
    try:
        arguments = parser.parse_args(argv)
    except SystemExit as exit_request:
        code = exit_request.code
        return code if isinstance(code, int) else 2

    try:
        if arguments.command == "find":
            return _run_find(arguments)
        if arguments.collection is None:
            raise ValueError("the option --collection is required for this sub-command")
        if arguments.command == "fetch":
            return _run_fetch(arguments, archive_factory)
        if arguments.command == "catalogue":
            return _run_catalogue(arguments, archive_factory)
        if arguments.command == "cleanup-report":
            return _run_cleanup_report(arguments)
        if arguments.command == "refresh-manifest":
            return _run_refresh_manifest(arguments)
        if arguments.command == "table":
            return _run_table(arguments, archive_factory)
        if arguments.command == "merge-parts":
            return _run_merge_parts(arguments)
        if arguments.command == "open-data":
            return _run_open_data(arguments)
        if arguments.command == "status":
            return _run_status(arguments)
        return _run_query(arguments, archive_factory)
    except (GaiaIOError, ValueError) as error:
        print(f"gaia-io: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
