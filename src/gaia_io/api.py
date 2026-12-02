"""The front door: the few names a user needs, with the machine's settings filled in.

    import gaia_io as gio

    session = gio.login()                    # release and credentials file from the settings
    store = gio.open_store("my_sources")     # data root and release from the settings
    report = gio.fetch_many(source_ids, ["epoch_astrometry"], session, store)
    table = store.get("epoch_astrometry", source_id)
    tidy_table, record = gio.tidy_product("epoch_astrometry", table)
    keep, mask_report = gio.mask.apply_preset(
        tidy_table, "epoch_astrometry", gio.release_name(), "all_valid_measurements"
    )
    catalogue = gio.query(
        "SELECT source_id FROM {schema}.gaia_source WHERE source_id IN {ids}",
        session,
        ids=source_ids,
    )
    gio.logout(session)

The eight names:

    login          open an archive session (release and credentials from the settings)
    logout         close it
    open_store     open the local store (data root and release from the settings)
    release_name   the release of this machine (environment, settings file, or the only one)
    fetch_product  one product for one source, kept in the store
    fetch_many     a loop of fetches over sources and products, with resume
    query          any ADQL, with the schema of the release filled in
    tidy_product   archive table -> tidy table, for any product

For many sources there is also ``fetch_many_grouped``: the same tables as
``fetch_many``, with one archive request per group of sources.

A whole catalogue table needs one call, with no session and no store of
your own:

    table, report = gio.fetch_table("dr3_binary_masses", "gams_triage", release="DR3")

A source may be stored in several collections.  To read across them:

    stores = gio.open_stores(["bh_candidates", "public_prerelease"])
    table, store = gio.get_product("epoch_astrometry", source_id, stores)

This module holds the settings-aware wrappers (``open_stores``, ``login``, ``open_store``,
``release_name``, ``tidy_product``, ``setup_open_data``, ``fetch_table``).  The other names are re-exported
unchanged by ``gaia_io``.
"""

import importlib.resources

from gaia_io import columns, flagbits, opendata, products, settings, tidy, transitid, windows
from gaia_io import search as search_module
from gaia_io import session as session_module
from gaia_io import tables as tables_module
from gaia_io.errors import CredentialsError
from gaia_io.products import ReleaseRecord
from gaia_io.session import Session
from gaia_io.store import Store


def release_name() -> str:
    """Return the release name of this machine.

    Inputs: none.
    Returns: the name, such as "DR4"; see ``gaia_io.settings.release_name``.
    """
    return settings.release_name()


def _name_of_release(release) -> str:
    """Return a release name from None, a name, or a ReleaseRecord.

    Inputs: None (use the settings), a str, or a ReleaseRecord.
    Returns: the release name.
    """
    if release is None:
        return settings.release_name()
    if isinstance(release, ReleaseRecord):
        return release.name
    return release


def login(
    release=None,
    user=None,
    credentials_file=None,
    ask=True,
    archive_factory=None,
    how="auto",
) -> Session:
    """Open an archive session, taking missing choices from the settings.

    Inputs
    ------
    release : None (the release of the settings), a release name (str), or a
        ReleaseRecord.
    user : the archive user name, or None.
    credentials_file : path of the two-line credentials file, or None (the
        file named in the settings, if any).
    ask : if True, the login may put a question (user name, password).
    archive_factory : a test double builder, or None for the real client.
    how : the way to log in:
        "auto" (default)  stored, then typed, then anonymous: the first that
                          applies; at the question, an empty user name asks
                          for an anonymous session;
        "stored"          only the environment variables or the credentials
                          file; an error if nothing is stored;
        "typed"           always a question, whatever is stored;
        "anonymous"       no credentials are sent (a public release only).

    Returns
    -------
    A Session; ``session.anonymous`` says whether credentials were sent.
    See ``gaia_io.session.login`` for how the password is found and when
    the session is anonymous.
    """
    if release is None:
        release_record = products.release(settings.release_name())
    elif isinstance(release, ReleaseRecord):
        release_record = release
    else:
        release_record = products.release(release)

    if credentials_file is None:
        credentials_file = settings.credentials_file()

    return session_module.login(
        release_record,
        user=user,
        credentials_file=credentials_file,
        ask=ask,
        archive_factory=archive_factory,
        how=how,
    )


def open_store(collection, release=None, data_root=None) -> Store:
    """Open the local store of one collection.

    Inputs
    ------
    collection : the collection (folder) name.
    release : None (the release of the settings), a release name, or a
        ReleaseRecord.
    data_root : the data root, or None (the data root of the settings).

    Returns
    -------
    A Store.
    """
    store_release_name = _name_of_release(release)
    if data_root is None:
        data_root = settings.data_root()
    return Store(data_root, collection, store_release_name)


def open_stores(collections=None, release=None, data_root=None) -> list:
    """Open the stores of several collections, to look across them.

    Nothing is created: only the (collection, release) folders that exist
    are opened.  Use the list with ``gio.search`` and ``gio.get_product``.

    Inputs
    ------
    collections : None for every collection of the data root, in name
        order; or a list of collection names.  Their order is kept: for
        ``gio.get_product`` it is the order of preference.
    release : None (the release of the settings), a release name, a
        ReleaseRecord, or the word "all" for every release folder.
    data_root : the data root, or None (the data root of the settings).

    Returns
    -------
    A list of Store.
    """
    if release == "all":
        wanted_release = None
    else:
        wanted_release = _name_of_release(release)
    if data_root is None:
        data_root = settings.data_root()
    return search_module.stores_of(data_root, collections=collections, release=wanted_release)


def fetch_table(
    name=None,
    collection=None,
    release=None,
    how=None,
    table=None,
    refresh=False,
    data_root=None,
    credentials_file=None,
    archive_factory=None,
):
    """Get a whole catalogue table with one call: stored, complete, and returned.

    The call opens the store, and returns a result that is already there
    with no archive call.  Otherwise it opens a session, asks the archive
    (in parts and merged, when an anonymous session needs that), stores the
    result, and closes the session.  See ``gaia_io.tables``.

    Inputs
    ------
    name : the name of a table query of the release
        (``gio.tables.query_names(release)`` lists them), or None with
        ``table``.
    collection : the collection (folder) name of the store.  Required.
    release : None (the release of the settings), a release name, or a
        ReleaseRecord.
    how : the way to log in, or None.  None: an anonymous session on a
        public release, and the ways of ``login(how="auto")`` on a release
        that needs an account.  The call never signs in to a public release
        by itself: give "stored" or "typed" to sign in.
    table : in place of ``name``: the name of one archive table with a
        ``source_id`` column ("binary_masses"); every column and row, stored
        under the name of the table.
    refresh : True asks the archive again though a result is stored.
    data_root : the data root, or None (the data root of the settings).
    credentials_file : as for ``login``.
    archive_factory : a test double builder, or None for the real client.

    Returns
    -------
    (astropy Table, TableReport).  ``report.status`` is "stored" or "already
    stored"; ``report.parts`` is the number of parts (0: one query).

    Raises
    ------
    ValueError unless exactly one of ``name`` and ``table`` is given, or if
    ``collection`` is missing.  CredentialsError, before any archive call,
    for a query that needs sign-in when the session would be anonymous.
    StoreError when the result stored under the name was made by another
    query text.  ArchiveError and StoreError as
    ``gaia_io.tables.fetch_table_to_store``.
    """
    # step 1, the arguments and the query record; no file and no network yet
    if (name is None) == (table is None):
        raise ValueError("give the name of a table query, or table=..., and not both")
    if collection is None:
        raise ValueError("give the collection of the store")
    if release is None:
        release_record = products.release(settings.release_name())
    elif isinstance(release, ReleaseRecord):
        release_record = release
    else:
        release_record = products.release(release)
    if table is not None:
        table_query = tables_module.whole_table_query(table)
    else:
        table_query = tables_module.named_query(name, release_record.name)

    # step 2, the store; a result already there is returned with no session
    if data_root is None:
        data_root = settings.data_root()
    store = Store(data_root, collection, release_record.name)
    if not refresh:
        held = tables_module.stored_table(table_query, store, release_record)
        if held is not None:
            return held

    # step 3, the way to log in; a public release is never signed in to by itself
    if how is None:
        if release_record.public:
            how = "anonymous"
        else:
            how = "auto"
    if how == "anonymous" and table_query.needs_sign_in:
        raise CredentialsError(tables_module.NEEDS_SIGN_IN_MESSAGE)

    # step 4, one session for the call
    if credentials_file is None:
        credentials_file = settings.credentials_file()
    session = session_module.login(
        release_record,
        credentials_file=credentials_file,
        archive_factory=archive_factory,
        how=how,
    )
    try:
        return tables_module.fetch_table_to_store(table_query, session, store, refresh=refresh)
    finally:
        session_module.logout(session)


def setup_open_data(collection=None, source_ids=None, data_root=None, zip_file=None):
    """Set up the open-data examples: public data only, no archive account.

    It downloads ESA's public Gaia DR4 pre-release epoch astrometry (12
    sources) into a collection of the data root, and puts the follow-up RV
    tables of the examples into the follow-up folders.  A second call stores
    nothing.  See ``gaia_io.opendata``.

    Inputs
    ------
    collection : the collection name, or None (the name in
        ``specs/opendata.toml``: ``open_prerelease``).
    source_ids : None (all the sources) or a list of the open-data sources.
    data_root : the data root, or None (the data root of the settings).
    zip_file : None, or the path of a copy of ESA's zip on this machine;
        then nothing is downloaded.

    Returns
    -------
    (store, report): the Store of the collection and the OpenDataReport.
    """
    spec = opendata.specification()
    if collection is None:
        collection = spec.collection
    if data_root is None:
        data_root = settings.data_root()
    store = Store(data_root, collection, spec.release)
    report = opendata.setup_open_data(store, source_ids=source_ids, zip_file=zip_file, spec=spec)
    return store, report


def _has_windows_specification(product_name: str, release: str) -> bool:
    """Say whether the package holds a windows file for the product and release.

    Inputs: a product name and a release name, both already checked as plain
    names.  Returns: True if the packaged file exists.
    """
    set_name = products.specification_set(release)
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    packaged = specs_directory / f"windows_{set_name}" / f"{product_name}.toml"
    return packaged.is_file()


def tidy_product(product, table, release=None):
    """Tidy the table of any product, choosing the method from the specifications.

    The choice is made from data, not from a list of names:
      1. the product has a windows specification: one line per (transit,
         slot) plus the windows (``gaia_io.windows.add_windows``);
      2. else a column of the product is per CCD: one line per (transit,
         slot) (``gaia_io.tidy.unpack_per_slot``);
      3. else one line per row, with converted, decoded and coded columns
         (``gaia_io.tidy.per_row_product``).

    Inputs
    ------
    product : a product name of the registry (str).
    table : the astropy Table as served; it is not changed.
    release : None (the release of the settings), a release name, or a
        ReleaseRecord.

    Returns
    -------
    (tidy astropy Table, TidyRecord).

    Raises
    ------
    SpecificationError for an unknown product or a product with no column
    specification for the release.
    """
    products.product(product)
    tidy_release_name = _name_of_release(release)
    column_records = columns.columns(product, tidy_release_name)

    product_flag_specs = flagbits.flag_specs(product, tidy_release_name)
    release_transit_spec = transitid.transit_id_spec(tidy_release_name)

    if _has_windows_specification(product, tidy_release_name):
        spec = windows.window_spec(product, tidy_release_name)
        return windows.add_windows(
            table,
            spec,
            column_records,
            product,
            tidy_release_name,
            flag_specs=product_flag_specs,
            transit_spec=release_transit_spec,
        )

    has_per_ccd_column = any(record.kind == "per_ccd" for record in column_records)
    if has_per_ccd_column:
        return tidy.unpack_per_slot(
            table,
            column_records,
            product,
            tidy_release_name,
            flag_specs=product_flag_specs,
            transit_spec=release_transit_spec,
        )

    return tidy.per_row_product(table, product, tidy_release_name)
