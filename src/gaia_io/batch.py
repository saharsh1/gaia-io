"""A loop over sources and products.  No logic of its own.

Contract
--------
fetch_many(source_ids, products, session, store, pause_s=1.0,
           sleep=time.sleep) -> BatchReport
    Calls ``gaia_io.fetch.fetch`` for each source and product, in the given
    order, one at a time.  Every product name is checked against the registry
    before any archive call.  What the store already holds is returned from
    the store (no archive call, no pause).  A product that ``fetch`` does not
    handle yet (not a table, or not keyed on source_id) is listed as skipped.
    An archive failure is recorded and the loop goes on.

fetch_many_grouped(source_ids, products, session, store, group_size=50,
                   pause_s=1.0, sleep=time.sleep) -> BatchReport
    The same result in far fewer archive requests: for each product, the
    sources go to ``gaia_io.fetch.fetch_group`` in groups of ``group_size``,
    one request per group.  The archive serves one table per group; the
    file of each source is written from its rows, and its table equals that
    of ``fetch_many`` (see ``fetch_group``).  If the request of a group fails, every source of the
    group that was not yet stored is listed as failed for that product.

BatchReport
    Four tuples of ``(source_id, product, detail)``: done, absent, failed,
    skipped; with ``counts()`` and ``failures_by_cause()``.

The command line (``gaia_io.cli``) parses arguments and calls this.
"""

import time
from dataclasses import dataclass

from gaia_io import fetch as fetch_module
from gaia_io import products as products_module
from gaia_io.absent import Absent
from gaia_io.errors import ArchiveError

SKIPPED_DETAIL = "not supported by fetch yet"
# Sources per archive request in fetch_many_grouped.  A choice of this
# package, small enough that one served zip stays a modest file.  The limit
# of the archive itself is not stated here.
DEFAULT_GROUP_SIZE = 50


@dataclass(frozen=True)
class BatchReport:
    """The outcome of one batch.

    done    : (source_id, product, detail), detail "fetched" or "already stored"
    absent  : (source_id, product, reason)
    failed  : (source_id, product, detail), detail the ArchiveError text
    skipped : (source_id, product, detail), detail "not supported by fetch yet"
    """

    done: tuple
    absent: tuple
    failed: tuple
    skipped: tuple

    def counts(self) -> dict:
        """Count the entries of each list.

        Inputs: none.
        Returns: {"done": n, "absent": n, "failed": n, "skipped": n}.
        """
        return {
            "done": len(self.done),
            "absent": len(self.absent),
            "failed": len(self.failed),
            "skipped": len(self.skipped),
        }

    def failures_by_cause(self) -> dict:
        """Group the failures by their detail text.

        Inputs: none.
        Returns: dict from detail text to number of failures, most frequent
        first (equal counts keep the order of first appearance).
        """
        tally: dict = {}
        for _source_id, _product, detail in self.failed:
            tally[detail] = tally.get(detail, 0) + 1
        ordered = sorted(tally.items(), key=lambda item: -item[1])
        return dict(ordered)


def fetch_many(
    source_ids,
    products,
    session,
    store,
    pause_s=1.0,
    sleep=None,
) -> BatchReport:
    """Fetch several products for several sources, one call at a time.

    Inputs
    ------
    source_ids : iterable of Gaia source identifiers (each converted with int).
    products : list of product names (str).
    session : an open gaia_io.session.Session.
    store : a gaia_io.store.Store (required).
    pause_s : seconds to wait after each pair that called the archive.
    sleep : the waiting function; tests pass a recorder.

    Returns
    -------
    A BatchReport.

    Raises
    ------
    ValueError if store is None; SpecificationError for an unknown product
    name, before any archive call.
    """
    if store is None:
        raise ValueError("fetch_many needs a store")
    if sleep is None:
        sleep = time.sleep

    product_records = {}
    for name in products:
        product_records[name] = products_module.product(name)

    done = []
    absent = []
    failed = []
    skipped = []

    for raw_source_id in source_ids:
        source_id = int(raw_source_id)
        for name in products:
            record = product_records[name]
            if record.kind != "table" or record.keyed_on != "source_id":
                skipped.append((source_id, name, SKIPPED_DETAIL))
                continue

            already = store.has(name, source_id)
            try:
                result = fetch_module.fetch(name, source_id, session, store=store)
            except ArchiveError as error:
                failed.append((source_id, name, str(error)))
            else:
                if isinstance(result, Absent):
                    absent.append((source_id, name, result.reason))
                elif already:
                    done.append((source_id, name, "already stored"))
                else:
                    done.append((source_id, name, "fetched"))

            if not already:
                sleep(pause_s)

    return BatchReport(
        done=tuple(done),
        absent=tuple(absent),
        failed=tuple(failed),
        skipped=tuple(skipped),
    )


def fetch_many_grouped(
    source_ids,
    products,
    session,
    store,
    group_size=DEFAULT_GROUP_SIZE,
    pause_s=1.0,
    sleep=None,
) -> BatchReport:
    """Fetch several products for several sources, one request per group of sources.

    Inputs
    ------
    source_ids : iterable of Gaia source identifiers (each converted with
        int).  A repeated identifier is used once.
    products : list of product names (str).
    session : an open gaia_io.session.Session.
    store : a gaia_io.store.Store (required).
    group_size : number of sources per archive request (int, at least 1).
    pause_s : seconds to wait after each request to the archive.
    sleep : the waiting function; tests pass a recorder.

    Returns
    -------
    A BatchReport, ordered by product, then by source.

    Raises
    ------
    ValueError if store is None or group_size is below 1; SpecificationError
    for an unknown product name, before any archive call.
    """
    if store is None:
        raise ValueError("fetch_many_grouped needs a store")
    if int(group_size) < 1:
        raise ValueError("group_size must be at least 1")
    group_size = int(group_size)
    if sleep is None:
        sleep = time.sleep

    product_records = {}
    for name in products:
        product_records[name] = products_module.product(name)

    # step 1: the sources as ints, each once, in the given order.
    all_sources = []
    for raw_source_id in source_ids:
        source_id = int(raw_source_id)
        if source_id not in all_sources:
            all_sources.append(source_id)

    done = []
    absent = []
    failed = []
    skipped = []

    for name in products:
        record = product_records[name]
        if record.kind != "table" or record.keyed_on != "source_id":
            for source_id in all_sources:
                skipped.append((source_id, name, SKIPPED_DETAIL))
            continue

        # step 2: one request per group of group_size sources.
        for group_start in range(0, len(all_sources), group_size):
            group = all_sources[group_start : group_start + group_size]
            already = {}
            for source_id in group:
                already[source_id] = store.has(name, source_id)
            request_is_needed = not all(already.values())

            try:
                status = fetch_module.fetch_group(name, group, session, store)
            except ArchiveError as error:
                # The request failed as a whole.  What the store already held
                # is still reported from the store; the rest of the group failed.
                for source_id in group:
                    if not already[source_id]:
                        failed.append((source_id, name, str(error)))
                        continue
                    entry = store.current_entry(name, source_id)
                    if entry["status"] == "present":
                        done.append((source_id, name, "already stored"))
                    else:
                        absent.append((source_id, name, entry["reason"]))
            else:
                for source_id in group:
                    if status[source_id] != "present":
                        absent.append((source_id, name, status[source_id]))
                    elif already[source_id]:
                        done.append((source_id, name, "already stored"))
                    else:
                        done.append((source_id, name, "fetched"))

            if request_is_needed:
                sleep(pause_s)

    return BatchReport(
        done=tuple(done),
        absent=tuple(absent),
        failed=tuple(failed),
        skipped=tuple(skipped),
    )
