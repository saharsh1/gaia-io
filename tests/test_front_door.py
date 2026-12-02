"""Offline tests of the front door: the names importable from ``gaia_io``."""

import os
import subprocess
import sys
import types
from pathlib import Path

import astropy.table
import numpy
import pytest

import gaia_io as gio
import gaia_io.tidy
from fake_archive import FakeArchive
from gaia_io import products, settings
from gaia_io.batch import BatchReport
from test_api import synthetic_table

_EXPECTED_NAMES = {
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
}


def test_all_is_exactly_the_agreed_list():
    assert set(gio.__all__) == _EXPECTED_NAMES
    assert len(gio.__all__) == len(_EXPECTED_NAMES)
    for name in gio.__all__:
        assert hasattr(gio, name)


def test_clashing_names_stay_modules():
    for name in ("fetch", "tidy", "mask", "combine", "windows", "products", "columns"):
        assert isinstance(getattr(gio, name), types.ModuleType)
    assert gio.fetch_product is gio.fetch.fetch
    assert gio.query is gio.fetch.query


def test_import_does_not_import_astroquery():
    source_directory = Path(gio.__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(source_directory)
    result = subprocess.run(
        [sys.executable, "-c", "import sys, gaia_io; print('astroquery' in sys.modules)"],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False"


def test_the_readme_example_runs(monkeypatch, tmp_path):
    for name in (
        "GAIA_IO_DATA_ROOT",
        "GAIA_IO_RELEASE",
        "GAIA_IO_CREDENTIALS_FILE",
        "GAIA_USER",
        "GAIA_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)
    data_root = tmp_path / "data"
    credentials = tmp_path / "credentials.txt"
    credentials.write_text("someone\npw\n", encoding="utf-8")
    os.chmod(credentials, 0o600)
    settings_file = tmp_path / "gaia_io.local.toml"
    settings_file.write_text(
        f'[store]\ndata_root = "{data_root}"\n'
        '[archive]\nrelease = "DR4_RC3"\n'
        f'[credentials]\nfile = "{credentials}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [settings_file])

    source_id = 1234
    served = astropy.table.Table({"source_id": [source_id], "value": [1.5]})
    product_names = ["epoch_astrometry", "epoch_rv_single"]
    served_products = {}
    for product_name in product_names:
        retrieval_type = products.product(product_name).retrieval_type
        served_products[(retrieval_type, source_id)] = served
    fake = FakeArchive(products=served_products, chatter=False)
    factory = lambda tap_server, data_server: fake

    session = gio.login(archive_factory=factory)
    # Compared by name: test_session reloads gaia_io.session, which makes a new class.
    assert type(session).__name__ == "Session"
    assert fake.logged_in

    store = gio.open_store("my_sources")
    assert isinstance(store, gio.Store)
    assert (data_root / "my_sources" / "DR4_RC3").is_dir()

    report = gio.fetch_many([source_id], product_names, session, store, pause_s=0.0)
    assert isinstance(report, BatchReport)
    assert report.counts() == {"done": 2, "absent": 0, "failed": 0, "skipped": 0}

    table = store.get("epoch_astrometry", source_id)
    assert isinstance(table, astropy.table.Table)
    assert len(table) == 1

    column_records = gio.columns.columns("epoch_astrometry", gio.release_name())
    synthetic = synthetic_table(column_records, 4, numpy.random.default_rng(20261122))
    tidy_table, record = gio.tidy_product("epoch_astrometry", synthetic)
    assert len(tidy_table) == 40
    assert record.product == "epoch_astrometry"

    keep, mask_report = gio.mask.apply_preset(
        tidy_table, "epoch_astrometry", gio.release_name(), "all_valid_measurements"
    )
    assert keep.shape == (len(tidy_table),)
    assert mask_report.lines == len(tidy_table)

    visits, combine_report = gio.combine.per_transit_from_table(
        tidy_table,
        keep,
        transit_column="transit_index",
        time_column="time",
        angle_column="scan_angle",
        position_column="centroid_pos_al",
        error_column="centroid_pos_error_al",
    )
    assert isinstance(visits, astropy.table.Table)
    assert combine_report.measurements_in == int(keep.sum())

    tidy_calls = []

    def recorder(table_in, product_name, release_name):
        tidy_calls.append(product_name)
        return table_in, "record"

    monkeypatch.setattr(gaia_io.tidy, "per_row_product", recorder, raising=False)
    same_table, _ = gio.tidy_product("epoch_rv_single", table)
    assert same_table is table
    assert tidy_calls == ["epoch_rv_single"]

    catalogue_table = astropy.table.Table({"source_id": [source_id], "ref_epoch": [2017.5]})
    query_fake = FakeArchive(query_results=[catalogue_table], chatter=False)
    query_session = gio.Session(query_fake, session.release)
    catalogue = gio.query(
        "SELECT source_id, ref_epoch FROM {schema}.gaia_source WHERE source_id IN {ids}",
        query_session,
        ids=[source_id],
    )
    assert len(catalogue) == 1
    assert "gaiadr4" in query_fake.calls[0]["query"]

    gio.logout(session)
    assert not fake.logged_in
