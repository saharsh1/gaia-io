"""Look across the collections of a data root: what is stored, and where.

A Store is one collection and one release.  A source may be stored in
several collections, and nothing links them.  This module reads the
manifests of every collection and answers four questions.  It opens no data
file and writes nothing: no folder is created and no manifest is changed.

Contract
--------
stores_of(data_root, collections=None, release=None) -> list of Store
    One Store per (collection, release) folder that exists, in name order.
    ``collections`` names the collections to look at, in the order given
    (None: every collection of the data root); ``release`` keeps one
    release (None: every release folder).
summary(stores) -> list of StoreSummary
find_source(source_id, stores) -> list of SourceHit
    One hit per store that has a manifest of the source.
count_sources(source_ids, stores) -> (list of (Store, number held), number held nowhere)
find_product(product, stores) -> list of ProductCount
find_catalogue(text, stores) -> list of CatalogueHit
    The current catalogue results whose name holds the text.

get_product(product, source_id, stores) -> (Table | Absent | None, Store | None)
    The product of one source, read from the first store of the list that
    holds it as present.  If no store has it as present, the Absent of the
    first store that records an absence.  If no store has an entry at all,
    (None, None).  The order of ``stores`` is the order of preference.

Symbols
-------
store   a ``gaia_io.store.Store``: one collection and one release
held    a source is held by a store when the store has a manifest of it
"""

from dataclasses import dataclass
from pathlib import Path

from gaia_io import parts as parts_module
from gaia_io.errors import StoreError
from gaia_io.store import Store

# Folders of a collection that are not release folders: the follow-up data
# that the user gives (gaia_io.followup) sits beside the releases.
_NOT_A_RELEASE = ("followup",)

NO_DATA_ROOT_MESSAGE = "the data root is not a folder"
NO_COLLECTION_MESSAGE = "the data root holds no such collection: {name}"


@dataclass(frozen=True)
class StoreSummary:
    """What one store holds, in three numbers.

    collection, release : the names of the store
    sources             : the number of sources with a manifest
    catalogue_results   : the number of current catalogue results that are
                          not parts of a query in parts
    catalogue_parts     : the number of current parts of queries in parts
    """

    collection: str
    release: str
    sources: int
    catalogue_results: int
    catalogue_parts: int


@dataclass(frozen=True)
class SourceHit:
    """One store that holds a source.

    collection, release : the names of the store
    present             : the products the store holds for the source, sorted
    absent              : the products the archive did not have, sorted
    """

    collection: str
    release: str
    present: tuple
    absent: tuple


@dataclass(frozen=True)
class ProductCount:
    """How many sources of one store have a product.

    collection, release : the names of the store
    present             : sources whose current entry of the product is a file
    absent              : sources whose current entry records an absence
    sources             : all the sources of the store
    """

    collection: str
    release: str
    present: int
    absent: int
    sources: int


@dataclass(frozen=True)
class CatalogueHit:
    """One current catalogue result.

    collection, release : the names of the store
    name                : the name of the result
    fetched_utc         : the time of the fetch, as the manifest records it
    size_bytes          : the size of the stored file
    rows                : the number of rows, or None if the manifest does
                          not record it (a result stored before 2026-11-24)
    """

    collection: str
    release: str
    name: str
    fetched_utc: str
    size_bytes: int
    rows: object


def _is_release_folder(folder: Path) -> bool:
    """Say whether a folder of a collection is a release folder.

    Inputs: the folder.  Returns: True for a folder that is not the
    follow-up folder and whose name does not start with '.' or '_'.
    """
    if not folder.is_dir():
        return False
    if folder.name in _NOT_A_RELEASE:
        return False
    return not folder.name.startswith((".", "_"))


def stores_of(data_root, collections=None, release=None) -> list:
    """Open the stores that exist in a data root.  Nothing is created.

    Inputs
    ------
    data_root : the data root (str or Path).
    collections : None for every collection of the data root, in name
        order; or a list of collection names, kept in the order given.
    release : None for every release folder of each collection, in name
        order; or one release name.

    Returns
    -------
    A list of Store, one per (collection, release) folder that exists.

    Raises
    ------
    StoreError if the data root is not a folder, or if a named collection
    is not in it.
    """
    # step 1, the collection folders
    root = Path(data_root).expanduser()
    if not root.is_dir():
        raise StoreError(NO_DATA_ROOT_MESSAGE)
    if collections is None:
        collection_names = []
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and not folder.name.startswith((".", "_")):
                collection_names.append(folder.name)
    else:
        collection_names = list(collections)
        for name in collection_names:
            if not (root / name).is_dir():
                raise StoreError(NO_COLLECTION_MESSAGE.format(name=name))

    # step 2, the release folders of each collection that exist
    stores = []
    for collection_name in collection_names:
        for folder in sorted((root / collection_name).iterdir()):
            if not _is_release_folder(folder):
                continue
            if release is not None and folder.name != release:
                continue
            # the folder exists, so opening the Store creates nothing
            stores.append(Store(root, collection_name, folder.name))
    return stores


def _is_part(catalogue_name: str) -> bool:
    """Say whether a catalogue name is a part of a query in parts."""
    return parts_module._PART_NAME.match(catalogue_name) is not None


def summary(stores) -> list:
    """Count the sources and the catalogue results of each store.

    Inputs: a list of Store.  Returns: a list of StoreSummary, in the order
    of the stores.
    """
    summaries = []
    for store in stores:
        number_of_results = 0
        number_of_parts = 0
        for name in store.catalogue_names():
            if _is_part(name):
                number_of_parts += 1
            else:
                number_of_results += 1
        summaries.append(
            StoreSummary(
                collection=store.collection_name,
                release=store.release_name,
                sources=len(store.stored_source_ids()),
                catalogue_results=number_of_results,
                catalogue_parts=number_of_parts,
            )
        )
    return summaries


def find_source(source_id, stores) -> list:
    """Say which stores hold a source, and which products each has for it.

    Inputs: the source id (int or int-like); a list of Store.
    Returns: a list of SourceHit, one per store that has a manifest of the
    source, in the order of the stores; empty if none has.
    """
    hits = []
    for store in stores:
        present = []
        absent = []
        for entry in store.manifest(int(source_id))["entries"]:
            if not entry["current"]:
                continue
            if entry["status"] == "present":
                present.append(entry["product"])
            else:
                absent.append(entry["product"])
        if not present and not absent:
            continue
        hits.append(
            SourceHit(
                collection=store.collection_name,
                release=store.release_name,
                present=tuple(sorted(set(present))),
                absent=tuple(sorted(set(absent))),
            )
        )
    return hits


def count_sources(source_ids, stores):
    """Count, for each store, the sources of a list that it holds.

    Inputs: an iterable of source ids; a list of Store.
    Returns: (counts, held_nowhere).  ``counts`` is a list of
    (Store, number of the listed sources that the store holds), in the
    order of the stores, for every store, also those that hold none.
    ``held_nowhere`` is the number of listed sources that no store holds.
    A source id given twice counts once.
    """
    listed = set()
    for value in source_ids:
        listed.add(int(value))
    held_somewhere = set()
    counts = []
    for store in stores:
        held_here = listed.intersection(store.stored_source_ids())
        held_somewhere.update(held_here)
        counts.append((store, len(held_here)))
    return counts, len(listed) - len(held_somewhere)


def find_product(product, stores) -> list:
    """Count, for each store, the sources that have a product.

    Inputs: the product name; a list of Store.
    Returns: a list of ProductCount, in the order of the stores.
    """
    counts = []
    for store in stores:
        present = 0
        absent = 0
        source_ids = store.stored_source_ids()
        for source_id in source_ids:
            entry = store.current_entry(product, source_id)
            if entry is None:
                continue
            if entry["status"] == "present":
                present += 1
            else:
                absent += 1
        counts.append(
            ProductCount(
                collection=store.collection_name,
                release=store.release_name,
                present=present,
                absent=absent,
                sources=len(source_ids),
            )
        )
    return counts


def find_catalogue(text, stores) -> list:
    """Find the current catalogue results whose name holds a text.

    Inputs: the text to look for in the names ("" finds every result); a
    list of Store.
    Returns: a list of CatalogueHit, in the order of the stores and then of
    each manifest.
    """
    hits = []
    for store in stores:
        for name in store.catalogue_names():
            if text not in name:
                continue
            entry = store.current_catalogue_entry(name)
            hits.append(
                CatalogueHit(
                    collection=store.collection_name,
                    release=store.release_name,
                    name=name,
                    fetched_utc=entry["fetched_utc"],
                    size_bytes=entry["size_bytes"],
                    rows=entry["provenance"].get("rows"),
                )
            )
    return hits


def get_product(product, source_id, stores):
    """Read the product of one source from the first store that holds it.

    The stores are asked in the order given: that order is the order of
    preference.  A store that holds the product as a file wins over a store
    that records an absence, wherever it is in the list.

    Inputs: the product name; the source id; a list of Store.
    Returns: (value, store).  ``value`` is the astropy Table as served, read
    from the first store that holds the product as present; else the
    ``Absent`` of the first store that records an absence; else None.
    ``store`` is the Store the value came from, or None with None.
    """
    first_absent_store = None
    for store in stores:
        entry = store.current_entry(product, int(source_id))
        if entry is None:
            continue
        if entry["status"] == "present":
            return store.get(product, int(source_id)), store
        if first_absent_store is None:
            first_absent_store = store
    if first_absent_store is not None:
        return first_absent_store.get(product, int(source_id)), first_absent_store
    return None, None
