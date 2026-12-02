"""gaia-io: retrieve, store and tidy Gaia DR4 products.

It returns what was measured (the Gaia products, and follow-up measurements
that the user gives) and fits nothing.  The usual way in:

    import gaia_io as gio

    session = gio.login()                    # release and credentials from the settings
    store = gio.open_store("my_sources")     # data root and release from the settings
    report = gio.fetch_many(source_ids, ["epoch_astrometry"], session, store)
    table = store.get("epoch_astrometry", source_id)
    tidy_table, record = gio.tidy_product("epoch_astrometry", table)

A whole catalogue table, complete and stored, is one call:

    table, report = gio.fetch_table("dr3_binary_masses", "gams_triage", release="DR3")

The modules (also reachable as attributes): ``session``, ``products``,
``fetch``, ``store``, ``tidy``, ``windows``, ``mask``, ``combine``, ``batch``,
``catalogue``, ``followup``, ``opendata``, ``parts``, ``tables``, ``search``, ``cleanup``, ``columns``.  ``gio.fetch`` and ``gio.tidy`` are the modules; the front-door
functions are ``gio.fetch_product`` and ``gio.tidy_product``.  The guide to
the eight main names is in ``gaia_io.api``.

``import gaia_io`` reads no file and does not import ``astroquery``.
"""

__version__ = "0.1.0"

# __version__ must exist before these imports: gaia_io.fetch reads it.
from gaia_io import cleanup, columns, combine, fetch, followup, mask, opendata, parts, products, search, tables, tidy, windows
from gaia_io.absent import Absent
from gaia_io.api import fetch_table, login, open_store, open_stores, release_name, setup_open_data, tidy_product
from gaia_io.batch import fetch_many, fetch_many_grouped
from gaia_io.catalogue import fetch_catalogue
from gaia_io.errors import (
    ArchiveError,
    CredentialsError,
    GaiaIOError,
    SpecificationError,
    StoreError,
)
from gaia_io.fetch import available, query, query_to_store
from gaia_io.fetch import fetch as fetch_product
from gaia_io.search import get_product
from gaia_io.session import Session, logout
from gaia_io.store import Store

__all__ = [
    "__version__",
    "login",
    "logout",
    "open_store",
    "open_stores",
    "get_product",
    "release_name",
    "tidy_product",
    "setup_open_data",
    "fetch_product",
    "fetch_many",
    "fetch_many_grouped",
    "fetch_catalogue",
    "fetch_table",
    "query",
    "query_to_store",
    "available",
    "Absent",
    "Session",
    "Store",
    "GaiaIOError",
    "ArchiveError",
    "SpecificationError",
    "StoreError",
    "CredentialsError",
    "fetch",
    "tidy",
    "mask",
    "combine",
    "products",
    "columns",
    "windows",
    "followup",
    "opendata",
    "parts",
    "tables",
    "search",
    "cleanup",
]
