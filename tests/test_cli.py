"""Tests of gaia_io.cli against the fake archive."""

import numpy as np
import pytest
from astropy.table import Table
from fake_archive import SECRET_MARKER, FakeArchive

from gaia_io import products, settings
from gaia_io.cli import main
from gaia_io.store import Store

SOURCE_ID = 987654321012345678
PASSWORD = "hunter2-unique"


@pytest.fixture(autouse=True)
def _credentials(monkeypatch):
    monkeypatch.setenv("GAIA_PASSWORD", PASSWORD)
    monkeypatch.setenv("GAIA_USER", "someone")


@pytest.fixture(autouse=True)
def _no_real_settings_file(monkeypatch):
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [])
    monkeypatch.delenv("GAIA_IO_CREDENTIALS_FILE", raising=False)


def _table(n_rows: int) -> Table:
    return Table(
        {
            "transit_id": np.arange(n_rows, dtype=np.int64),
            "value": np.linspace(0.0, 1.0, n_rows).astype(np.float64),
        }
    )


def _source_table_names() -> list[str]:
    names = []
    for name in products.product_names():
        record = products.product(name)
        if record.kind == "table" and record.keyed_on == "source_id":
            names.append(name)
    return names


def _retrieval_type(name: str) -> str:
    return products.product(name).retrieval_type


def _factory(fake):
    return lambda tap_server, data_server: fake


def _common(tmp_path) -> list[str]:
    return [
        "--collection",
        "c",
        "--release",
        "DR4_RC3",
        "--data-root",
        str(tmp_path / "root"),
    ]


def _run(arguments, fake, capsys):
    code = main(arguments, archive_factory=_factory(fake))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _plant(names, source_id=SOURCE_ID):
    return {(_retrieval_type(name), source_id): _table(3) for name in names}


def _fetch_arguments(tmp_path, names, source_id=SOURCE_ID, extra=()):
    return (
        _common(tmp_path)
        + list(extra)
        + ["fetch", "--sources", str(source_id), "--products"]
        + list(names)
    )


def test_fetch_prints_counts_without_the_source_id(tmp_path, capsys):
    names = _source_table_names()[:2]
    fake = FakeArchive(products=_plant(names))
    code, out, err = _run(_fetch_arguments(tmp_path, names), fake, capsys)
    assert code == 0
    assert "done 2, absent 0, failed 0, skipped 0" in out
    assert str(SOURCE_ID) not in out + err
    assert PASSWORD not in out + err


def test_verbose_prints_the_source_id(tmp_path, capsys):
    names = _source_table_names()[:2]
    fake = FakeArchive(products=_plant(names))
    code, out, err = _run(_fetch_arguments(tmp_path, names, extra=["--verbose"]), fake, capsys)
    assert code == 0
    assert str(SOURCE_ID) in out
    assert PASSWORD not in out + err


def test_a_failing_product_gives_code_one(tmp_path, capsys):
    names = _source_table_names()[:2]
    planted = _plant(names)
    planted[(_retrieval_type(names[0]), SOURCE_ID)] = ConnectionError(SECRET_MARKER)
    fake = FakeArchive(products=planted)
    code, out, err = _run(_fetch_arguments(tmp_path, names), fake, capsys)
    assert code == 1
    assert "failures by cause:" in out
    assert SECRET_MARKER not in out + err
    assert str(SOURCE_ID) not in out + err
    assert PASSWORD not in out + err


def test_all_products_counts_non_table_products_as_skipped(tmp_path, capsys):
    # "all" stands for the products that are not optional.
    default_names = products.default_product_names()
    table_names = [name for name in _source_table_names() if name in default_names]
    skipped_expected = len(default_names) - len(table_names)
    assert skipped_expected > 0
    fake = FakeArchive(products=_plant(_source_table_names()))
    arguments = _common(tmp_path) + [
        "fetch",
        "--sources",
        str(SOURCE_ID),
        "--products",
        "all",
    ]
    code, out, err = _run(arguments, fake, capsys)
    assert code == 0
    assert f"done {len(table_names)}, absent 0, failed 0, skipped {skipped_expected}" in out
    assert PASSWORD not in out + err


def _requested_retrieval_types(fake) -> set:
    return {call["retrieval_type"] for call in fake.calls if call["method"] == "load_data"}


def test_all_leaves_an_optional_product_out_and_naming_it_adds_it(tmp_path, capsys):
    optional_names = [
        name for name in products.product_names() if products.product(name).optional
    ]
    assert optional_names == ["mcmc_gsp_phot"]
    optional_type = _retrieval_type("mcmc_gsp_phot")

    fake = FakeArchive(products=_plant(_source_table_names()))
    arguments = _common(tmp_path) + ["fetch", "--sources", str(SOURCE_ID), "--products", "all"]
    code, _out, _err = _run(arguments, fake, capsys)
    assert code == 0
    assert optional_type not in _requested_retrieval_types(fake)

    arguments = arguments + ["mcmc_gsp_phot"]
    code, _out, _err = _run(arguments, fake, capsys)
    assert code == 0
    assert optional_type in _requested_retrieval_types(fake)


def test_sources_file_with_comments_and_blank_lines(tmp_path, capsys):
    names = _source_table_names()[:1]
    other_source = 123456789012345678
    sources_file = tmp_path / "sources.txt"
    sources_file.write_text(
        f"# a comment\n\n{SOURCE_ID}  # trailing comment\n   \n{other_source}\n",
        encoding="utf-8",
    )
    planted = _plant(names, SOURCE_ID)
    planted.update(_plant(names, other_source))
    fake = FakeArchive(products=planted)
    arguments = _common(tmp_path) + [
        "fetch",
        "--sources-file",
        str(sources_file),
        "--products",
        names[0],
    ]
    code, out, err = _run(arguments, fake, capsys)
    assert code == 0
    assert "done 2, absent 0, failed 0, skipped 0" in out
    assert PASSWORD not in out + err


def test_a_sources_file_that_cannot_be_read_gives_one_line_and_no_login(tmp_path, capsys):
    names = _source_table_names()[:1]
    fake = FakeArchive()
    missing_file = tmp_path / "no_such_list.txt"
    arguments = _common(tmp_path) + ["fetch", "--sources-file", str(missing_file), "--products", names[0]]
    code, out, err = _run(arguments, fake, capsys)
    assert code == 2
    assert err.strip() == f"gaia-io: the sources file cannot be read (No such file or directory): {missing_file}"
    assert "Traceback" not in out + err
    assert fake.calls == []


def test_status_needs_no_login(tmp_path, capsys):
    names = _source_table_names()[:1]
    fetch_fake = FakeArchive(products=_plant(names))
    code, _out, _err = _run(_fetch_arguments(tmp_path, names), fetch_fake, capsys)
    assert code == 0

    fresh_fake = FakeArchive()
    arguments = _common(tmp_path) + ["status", "--sources", str(SOURCE_ID)]
    code, out, err = _run(arguments, fresh_fake, capsys)
    assert code == 0
    assert f"{names[0]}: present 1, absent 0" in out
    assert "sources: 1; with no manifest: 0" in out
    assert str(SOURCE_ID) not in out + err
    assert fresh_fake.logged_in is False
    assert fresh_fake.calls == []
    assert PASSWORD not in out + err


def test_query_stores_a_catalogue_result(tmp_path, capsys):
    planted_rows = Table({"source_id": np.array([1, 2, 3], dtype=np.int64)})
    fake = FakeArchive(query_results=[planted_rows])
    query_file = tmp_path / "query.adql"
    query_file.write_text("SELECT source_id FROM {schema}.gaia_source", encoding="utf-8")
    arguments = _common(tmp_path) + [
        "query",
        "--file",
        str(query_file),
        "--name",
        "my_result",
    ]
    code, out, err = _run(arguments, fake, capsys)
    assert code == 0
    assert "stored catalogue result: 3 rows" in out
    store = Store(tmp_path / "root", "c", "DR4_RC3")
    assert store.catalogue_path("my_result").is_file()
    stored = store.get_catalogue("my_result")
    assert stored is not None
    assert list(stored["source_id"]) == [1, 2, 3]
    assert PASSWORD not in out + err


def test_an_unknown_product_gives_code_two(tmp_path, capsys):
    fake = FakeArchive()
    arguments = _common(tmp_path) + [
        "fetch",
        "--sources",
        str(SOURCE_ID),
        "--products",
        "no_such_product",
    ]
    code, out, err = _run(arguments, fake, capsys)
    assert code == 2
    assert len(err.strip().splitlines()) == 1
    assert str(SOURCE_ID) not in out + err
    assert PASSWORD not in out + err
    assert fake.calls == []


def _write_credentials(path, user):
    path.write_text(f"{user}\nsome-password\n", encoding="utf-8")
    path.chmod(0o600)


def _login_users(fake):
    return [call["user"] for call in fake.calls if call["method"] == "login"]


def _settings_pointing_at(tmp_path, monkeypatch):
    settings_file = tmp_path / "gaia_io.local.toml"
    settings_file.write_text(
        '[credentials]\nfile = "settings_credentials.txt"\n', encoding="utf-8"
    )
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [settings_file])


def test_fetch_uses_the_credentials_file_of_the_settings(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GAIA_PASSWORD", raising=False)
    monkeypatch.delenv("GAIA_USER", raising=False)
    _write_credentials(tmp_path / "settings_credentials.txt", "user_from_settings")
    _settings_pointing_at(tmp_path, monkeypatch)

    names = _source_table_names()[:1]
    fake = FakeArchive(products=_plant(names))
    code, out, err = _run(_fetch_arguments(tmp_path, names), fake, capsys)

    assert code == 0
    assert _login_users(fake) == ["user_from_settings"]
    assert "some-password" not in out + err


def test_credentials_file_option_overrides_the_settings(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GAIA_PASSWORD", raising=False)
    monkeypatch.delenv("GAIA_USER", raising=False)
    _write_credentials(tmp_path / "settings_credentials.txt", "user_from_settings")
    _write_credentials(tmp_path / "option_credentials.txt", "user_from_option")
    _settings_pointing_at(tmp_path, monkeypatch)

    names = _source_table_names()[:1]
    fake = FakeArchive(products=_plant(names))
    extra = ["--credentials-file", str(tmp_path / "option_credentials.txt")]
    code, out, err = _run(_fetch_arguments(tmp_path, names, extra=extra), fake, capsys)

    assert code == 0
    assert _login_users(fake) == ["user_from_option"]
    assert "some-password" not in out + err


def test_fetch_with_group_size_uses_one_request_per_product(tmp_path, capsys):
    names = _source_table_names()[:2]
    other_source = SOURCE_ID + 1
    # A group request is answered with one table; its source_id column says
    # which rows belong to which source.
    planted = {}
    for name in names:
        for source_id in (SOURCE_ID, other_source):
            table = _table(3)
            table["source_id"] = np.full(3, source_id, dtype=np.int64)
            planted[(_retrieval_type(name), source_id)] = table
    fake = FakeArchive(products=planted)
    arguments = (
        _common(tmp_path)
        + ["fetch", "--sources", str(SOURCE_ID), str(other_source), "--products"]
        + names
        + ["--group-size", "10"]
    )
    code, out, _err = _run(arguments, fake, capsys)
    assert code == 0
    assert "done 4, absent 0, failed 0, skipped 0" in out
    load_calls = [call for call in fake.calls if call["method"] == "load_data"]
    assert len(load_calls) == 2
    assert load_calls[0]["ids"] == [SOURCE_ID, other_source]


def test_login_anonymous_is_refused_before_any_login_on_a_release_that_is_not_public(tmp_path, capsys):
    fake = FakeArchive()
    arguments = _common(tmp_path) + ["--login", "anonymous", "fetch", "--sources", str(SOURCE_ID), "--products", "epoch_astrometry"]
    code, out, err = _run(arguments, fake, capsys)
    assert code == 2
    assert "not public" in err
    assert [call for call in fake.calls if call["method"] in ("login", "load_data", "launch_job_async")] == []


def test_an_unknown_login_way_is_a_usage_error(tmp_path, capsys):
    fake = FakeArchive()
    arguments = _common(tmp_path) + ["--login", "cred", "fetch", "--sources", str(SOURCE_ID), "--products", "epoch_astrometry"]
    code, out, err = _run(arguments, fake, capsys)
    assert code == 2
    assert fake.calls == []


def test_login_anonymous_on_a_public_release_sends_no_login_and_says_so(tmp_path, capsys, monkeypatch):
    import dataclasses

    public_record = dataclasses.replace(products.release("DR4_RC3"), public=True)
    monkeypatch.setattr(products, "release", lambda name: public_record)
    names = _source_table_names()[:1]
    fake = FakeArchive(products=_plant(names))
    code, out, err = _run(_fetch_arguments(tmp_path, names, extra=["--login", "anonymous"]), fake, capsys)
    assert code == 0
    assert "anonymous session: no credentials were sent" in out
    assert [call for call in fake.calls if call["method"] in ("login", "logout")] == []
    assert str(SOURCE_ID) not in out


def test_status_lists_the_catalogue_results_and_needs_no_source(tmp_path, capsys):
    names = _source_table_names()[:1]
    fetch_fake = FakeArchive(products=_plant(names))
    code, _out, _err = _run(_fetch_arguments(tmp_path, names), fetch_fake, capsys)
    assert code == 0

    # no source is named: every stored source is counted
    code, out, err = _run(_common(tmp_path) + ["status"], FakeArchive(), capsys)
    assert code == 0
    assert f"{names[0]}: present 1, absent 0" in out
    assert "sources: 1; with no manifest: 0" in out
    # the fetch stored the three results of the default catalogue group
    assert "catalogue results: 3" in out
    assert "catalogue gaia_source: 0 rows, signed in" in out
    assert str(SOURCE_ID) not in out + err
