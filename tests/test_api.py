"""Offline tests of gaia_io.api: settings-aware wrappers and the tidy dispatcher."""

import os

import astropy.table
import numpy
import pytest

import gaia_io.api as api
import gaia_io.tidy
import gaia_io.windows
from fake_archive import FakeArchive
from gaia_io import products, settings, units
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError, StoreError

_RELEASE = "DR4_RC3"
_SEED = 20261122
_ROWS = 3


@pytest.fixture
def clean_environment(monkeypatch):
    """Remove every variable that can steer the settings or the login."""
    for name in (
        "GAIA_IO_DATA_ROOT",
        "GAIA_IO_RELEASE",
        "GAIA_IO_CREDENTIALS_FILE",
        "GAIA_USER",
        "GAIA_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings_folder(monkeypatch, tmp_path, clean_environment):
    """A folder with a settings file: data root, release, credentials file."""
    folder = tmp_path / "config"
    folder.mkdir()
    credentials = folder / "credentials.txt"
    credentials.write_text("someone\npw\n", encoding="utf-8")
    os.chmod(credentials, 0o600)
    settings_file = folder / "gaia_io.local.toml"
    settings_file.write_text(
        f'[store]\ndata_root = "{tmp_path / "data"}"\n'
        f'[archive]\nrelease = "{_RELEASE}"\n'
        '[credentials]\nfile = "credentials.txt"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [settings_file])
    return folder


def _factory_for(fake):
    return lambda tap_server, data_server: fake


def test_release_name_from_environment(monkeypatch, settings_folder):
    monkeypatch.setenv("GAIA_IO_RELEASE", "FROM_ENVIRONMENT")
    assert api.release_name() == "FROM_ENVIRONMENT"


def test_release_name_from_settings_file(settings_folder):
    assert api.release_name() == _RELEASE


def test_release_name_from_the_single_packaged_release(monkeypatch, tmp_path, clean_environment):
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [tmp_path / "none.toml"])
    monkeypatch.setattr(products, "release_names", lambda: ["ONLY_ONE"])
    assert api.release_name() == "ONLY_ONE"


def test_login_uses_the_settings(settings_folder):
    fake = FakeArchive()
    session = api.login(archive_factory=_factory_for(fake))
    assert session.release.name == _RELEASE
    assert fake.logged_in
    assert fake.calls[0]["user"] == "someone"


def test_login_with_a_release_name(settings_folder):
    fake = FakeArchive()
    session = api.login(release="DR4_RC3", archive_factory=_factory_for(fake))
    assert session.release == products.release("DR4_RC3")


def test_login_with_a_release_record(settings_folder):
    fake = FakeArchive()
    record = products.release("DR4_RC3")
    session = api.login(release=record, archive_factory=_factory_for(fake))
    assert session.release is record


def test_open_store_uses_the_settings(settings_folder, tmp_path):
    store = api.open_store("c")
    expected = (tmp_path / "data" / "c" / _RELEASE).resolve()
    assert store.source_directory(1).parent == expected
    assert expected.is_dir()


def test_open_store_with_a_release_record_and_a_data_root(settings_folder, tmp_path):
    other_root = tmp_path / "other_root"
    store = api.open_store("c", release=products.release("DR4_RC3"), data_root=other_root)
    assert store.source_directory(1).parent == (other_root / "c" / _RELEASE).resolve()


def _random_values(dtype_name, size, rng):
    dtype = numpy.dtype(dtype_name)
    if dtype.kind == "b":
        return rng.integers(0, 2, size=size).astype(dtype)
    if dtype.kind in "iu":
        return rng.integers(0, 5, size=size).astype(dtype)
    return (numpy.abs(rng.normal(size=size)) + 0.5).astype(dtype)


def synthetic_table(column_records, rows, rng):
    """A table with the columns, kinds and dtypes of the records (per_ccd cells have length_max)."""
    table = astropy.table.Table()
    for record in column_records:
        if record.kind == "per_transit":
            column_data = _random_values(record.element_type, rows, rng)
        elif record.kind == "per_ccd":
            column_data = numpy.empty(rows, dtype=object)
            for row in range(rows):
                column_data[row] = _random_values(record.element_type, record.length_max, rng)
        else:
            column_data = numpy.empty(rows, dtype=object)
            for row in range(rows):
                column_data[row] = numpy.array([])
        table[record.name] = column_data
        file_unit = units.parse_file_unit(record.unit_in_file)
        if file_unit is not None:
            table[record.name].unit = file_unit
    return table


def test_tidy_product_per_ccd_branch(settings_folder):
    records = columns("epoch_astrometry", _RELEASE)
    table = synthetic_table(records, _ROWS, numpy.random.default_rng(_SEED))
    tidy_table, record = api.tidy_product("epoch_astrometry", table)
    assert len(tidy_table) == _ROWS * 10
    assert record.product == "epoch_astrometry"
    assert record.slots_per_row == 10


def test_tidy_product_per_row_branch(monkeypatch, settings_folder):
    calls = []

    def recorder(table, product_name, release_name):
        calls.append((table, product_name, release_name))
        return "tidy_result", "record_result"

    monkeypatch.setattr(gaia_io.tidy, "per_row_product", recorder, raising=False)
    table = astropy.table.Table({"x": [1]})
    result = api.tidy_product("epoch_rv_single", table)
    assert result == ("tidy_result", "record_result")
    assert calls == [(table, "epoch_rv_single", _RELEASE)]


def test_tidy_product_windows_branch(monkeypatch, settings_folder):
    calls = []

    def recorder(table, spec, column_records, product_name, release_name, flag_specs, transit_spec):
        flag_columns = [flag_spec.column for flag_spec in flag_specs]
        calls.append((table, spec.product, product_name, release_name, flag_columns))
        calls.append(product_name in transit_spec.products)
        return "tidy_result", "record_result"

    monkeypatch.setattr(gaia_io.windows, "add_windows", recorder)
    table = astropy.table.Table({"x": [1]})
    result = api.tidy_product("epoch_image", table, release=_RELEASE)
    assert result == ("tidy_result", "record_result")
    flag_columns = ["ccd_acq_flags", "gates"]
    assert calls == [(table, "epoch_image", "epoch_image", _RELEASE, flag_columns), True]


def test_tidy_product_unknown_product(settings_folder):
    with pytest.raises(SpecificationError):
        api.tidy_product("no_such_product", astropy.table.Table())


def test_tidy_product_without_column_specification(monkeypatch, settings_folder):
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [])
    with pytest.raises(SpecificationError, match="no column specification"):
        api.tidy_product("epoch_astrometry", astropy.table.Table(), release="NO_SUCH_RELEASE")


def test_release_name_is_missing_when_several_releases_exist(monkeypatch, tmp_path, clean_environment):
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [tmp_path / "none.toml"])
    monkeypatch.setattr(products, "release_names", lambda: ["A", "B"])

    def no_default():
        raise SpecificationError("exactly one release record must be marked default")

    monkeypatch.setattr(products, "default_release_name", no_default)
    with pytest.raises(StoreError):
        api.release_name()
