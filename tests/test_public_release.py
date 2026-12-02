"""Offline tests of the release records: the public DR3, the default release,
the set of specification files, and the HTTP status of a failure.

The archive is the fake of ``fake_archive``.  No network.
"""

import dataclasses

import astropy.table
import numpy as np
import pytest
from astropy.table import Table
from fake_archive import FakeArchive, FakeHttpError

import gaia_io
from gaia_io import api, columns, fetch, mask, products
from gaia_io.cli import main
from gaia_io.errors import ArchiveError, SpecificationError
from gaia_io.session import Session, _failure_message
from gaia_io.store import Store

SOURCE_ID = 4318465066420528000  # Gaia BH3, a public source (tests/PUBLIC_SOURCES.md)


# ----- the records -----


def test_the_public_dr3_record():
    record = products.release("DR3")
    assert record.public is True
    assert record.schema == "gaiadr3"
    assert record.tap_server == "https://gea.esac.esa.int/"
    assert record.specifications == ""
    assert record.default is False


def test_exactly_one_release_is_the_default_and_it_is_the_public_dr4():
    assert products.default_release_name() == "DR4"
    marked = [name for name in products.release_names() if products.release(name).default]
    assert marked == ["DR4"]


def test_the_set_of_specification_files():
    assert products.release("DR4_RC3").specifications == "DR4_RC3"
    assert products.specification_set("DR4_RC3") == "DR4_RC3"
    # a name that is not a release of the package is looked for as it is
    assert products.specification_set("NO_SUCH_RELEASE") == "NO_SUCH_RELEASE"
    with pytest.raises(SpecificationError, match="catalogue queries only"):
        products.specification_set("DR3")


def test_a_release_can_use_the_specification_files_of_another(monkeypatch):
    # the public DR4 of 2 December may start with the files of the pre-release
    pre_release = products.release("DR4_RC3")
    public_dr4 = dataclasses.replace(pre_release, name="DR4", specifications="DR4_RC3", default=False)
    real_release = products.release
    real_names = products.release_names

    def release_with_dr4(name):
        if name == "DR4":
            return public_dr4
        return real_release(name)

    monkeypatch.setattr(products, "release", release_with_dr4)
    monkeypatch.setattr(products, "release_names", lambda: real_names() + ["DR4"])
    assert columns.columns("epoch_astrometry", "DR4") == columns.columns("epoch_astrometry", "DR4_RC3")
    assert mask.preset_names("epoch_astrometry", "DR4") == mask.preset_names("epoch_astrometry", "DR4_RC3")


# ----- DR3: catalogue queries only -----


def test_tidy_on_dr3_is_refused():
    with pytest.raises(SpecificationError, match="catalogue queries only"):
        api.tidy_product("epoch_astrometry", astropy.table.Table(), release="DR3")


def test_product_fetch_on_dr3_is_refused_before_any_call(tmp_path):
    fake = FakeArchive()
    session = Session(fake, products.release("DR3"), anonymous=True)
    store = Store(tmp_path / "root", "c", "DR3")
    with pytest.raises(SpecificationError, match="catalogue queries only"):
        fetch.fetch("epoch_astrometry", SOURCE_ID, session, store)
    with pytest.raises(SpecificationError, match="catalogue queries only"):
        fetch.fetch_group("epoch_astrometry", [SOURCE_ID], session, store)
    with pytest.raises(SpecificationError, match="catalogue queries only"):
        fetch.available([SOURCE_ID], session)
    assert fake.calls == []


def test_a_query_on_dr3_fills_in_its_schema(tmp_path):
    planted_rows = Table({"source_id": np.array([7], dtype=np.int64)})
    fake = FakeArchive(query_results=[planted_rows])
    session = Session(fake, products.release("DR3"), anonymous=True)
    store = Store(tmp_path / "root", "c", "DR3")
    gaia_io.query_to_store("SELECT TOP 1 source_id FROM {schema}.gaia_source", session, store, "one_row")
    sent = [call for call in fake.calls if call["method"] == "launch_job_async"]
    assert "gaiadr3.gaia_source" in sent[0]["query"]
    assert list(store.get_catalogue("one_row")["source_id"]) == [7]
    assert (tmp_path / "root" / "c" / "DR3" / "catalogue").is_dir()


# ----- the command line -----


def _factory(fake):
    return lambda tap_server, data_server: fake


def _dr3_arguments(tmp_path, *rest):
    return ["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), *rest]


def test_command_line_query_on_dr3_anonymous(tmp_path, capsys):
    planted_rows = Table({"source_id": np.array([1, 2], dtype=np.int64)})
    fake = FakeArchive(query_results=[planted_rows])
    query_file = tmp_path / "query.adql"
    query_file.write_text("SELECT source_id FROM {schema}.binary_masses", encoding="utf-8")
    arguments = _dr3_arguments(tmp_path, "--login", "anonymous", "query", "--file", str(query_file), "--name", "masses")
    code = main(arguments, archive_factory=_factory(fake))
    output = capsys.readouterr().out
    assert code == 0
    assert "anonymous session: no credentials were sent" in output
    assert [call for call in fake.calls if call["method"] in ("login", "logout")] == []
    assert Store(tmp_path / "root", "c", "DR3").catalogue_path("masses").is_file()


def test_command_line_fetch_on_dr3_is_refused_before_any_login(tmp_path, capsys):
    fake = FakeArchive()
    arguments = _dr3_arguments(tmp_path, "--login", "anonymous", "fetch", "--sources", str(SOURCE_ID),
                               "--products", "epoch_astrometry", "--catalogue", "none")
    code = main(arguments, archive_factory=_factory(fake))
    error_text = capsys.readouterr().err
    assert code == 2
    assert "catalogue queries only" in error_text
    assert fake.calls == []


# ----- the HTTP status of a failure -----


class _ErrorWithCode(Exception):
    def __init__(self, code):
        super().__init__("some text that is not shown")
        self.code = code


@pytest.mark.parametrize(
    "error, expected",
    [
        (Exception("401"), "archive call failed: Exception [HTTP 401]"),
        (Exception(" 503 "), "archive call failed: Exception [HTTP 503]"),
        (_ErrorWithCode(404), "archive call failed: _ErrorWithCode [HTTP 404]"),
        (Exception("401 for user someone"), "archive call failed: Exception"),
        (Exception("Error 500:\nnull"), "archive call failed: Exception [HTTP 500]"),
        (Exception("Error 401: someone at 1.2.3.4"), "archive call failed: Exception [HTTP 401]"),
        (Exception("An Error 500 happened"), "archive call failed: Exception"),
        (Exception("Error 5000"), "archive call failed: Exception"),
        (Exception("1234"), "archive call failed: Exception"),
        (Exception("700"), "archive call failed: Exception"),
    ],
)
def test_the_http_status_and_no_other_text(error, expected):
    assert _failure_message(error) == expected


# ----- a result cut at the row limit of the archive -----


def test_a_cut_result_is_not_stored_and_not_returned(tmp_path):
    from gaia_io.errors import ArchiveError

    planted_rows = Table({"source_id": np.array([1, 2], dtype=np.int64)})
    fake = FakeArchive(query_results=lambda query: planted_rows, cut_results=True)
    session = Session(fake, products.release("DR3"), anonymous=True)
    store = Store(tmp_path / "root", "c", "DR3")
    with pytest.raises(ArchiveError, match="OVERFLOW"):
        gaia_io.query_to_store("SELECT * FROM {schema}.binary_masses", session, store, "masses")
    assert store.current_catalogue_entry("masses") is None
    assert not store.catalogue_path("masses").exists()
    with pytest.raises(ArchiveError, match="OVERFLOW"):
        gaia_io.query("SELECT * FROM {schema}.binary_masses", session)


def test_a_whole_result_is_stored():
    fake_rows = Table({"source_id": np.array([1, 2], dtype=np.int64)})
    fake = FakeArchive(query_results=lambda query: fake_rows)
    session = Session(fake, products.release("DR3"), anonymous=True)
    assert list(gaia_io.query("SELECT 1 FROM {schema}.x", session)["source_id"]) == [1, 2]


def test_command_line_query_of_a_cut_result_fails(tmp_path, capsys):
    fake = FakeArchive(query_results=lambda query: Table({"a": [1]}), cut_results=True)
    query_file = tmp_path / "query.adql"
    query_file.write_text("SELECT * FROM {schema}.binary_masses", encoding="utf-8")
    arguments = _dr3_arguments(tmp_path, "--login", "anonymous", "query", "--file", str(query_file), "--name", "masses")
    code = main(arguments, archive_factory=_factory(fake))
    captured = capsys.readouterr()
    assert code == 2
    assert "OVERFLOW" in captured.err
    assert "stored catalogue result" not in captured.out


@pytest.mark.parametrize(
    "tag, cut",
    [
        (b'<INFO name="QUERY_STATUS" value="OVERFLOW"/>', True),
        (b"<INFO value='OVERFLOW' name='QUERY_STATUS'></INFO>", True),
        (b'<INFO name="QUERY_STATUS" value="OK"/>', False),
        (b'<INFO name="OTHER" value="OVERFLOW"/>', False),
    ],
)
def test_result_was_cut_reads_the_mark(tmp_path, tag, cut):
    from gaia_io import votable

    path = tmp_path / "result.vot"
    path.write_bytes(b"<VOTABLE><RESOURCE><TABLE></TABLE>" + tag + b"</RESOURCE></VOTABLE>")
    assert votable.result_was_cut(path) is cut


def test_result_was_cut_sees_a_mark_across_a_block_boundary(tmp_path, monkeypatch):
    from gaia_io import votable

    monkeypatch.setattr(votable, "_SCAN_BLOCK_BYTES", 64)
    monkeypatch.setattr(votable, "_SCAN_OVERLAP_BYTES", 64)
    path = tmp_path / "result.vot"
    filler = b"<TR><TD>1</TD></TR>" * 20
    path.write_bytes(b"<VOTABLE><RESOURCE><TABLE>" + filler + b'</TABLE><INFO name="QUERY_STATUS" value="OVERFLOW"/></RESOURCE></VOTABLE>')
    assert votable.result_was_cut(path) is True


def test_a_cut_file_already_in_a_store_is_refused_on_reading(tmp_path):
    from gaia_io.errors import StoreError

    cut_file = tmp_path / "old.vot"
    Table({"source_id": np.array([1], dtype=np.int64)}).write(cut_file, format="votable")
    text = cut_file.read_text(encoding="utf-8").replace(
        "</RESOURCE>", '<INFO name="QUERY_STATUS" value="OVERFLOW"/>\n</RESOURCE>', 1
    )
    cut_file.write_text(text, encoding="utf-8")
    store = Store(tmp_path / "root", "c", "DR3")
    store.put_catalogue("old", cut_file, provenance={"adql": "SELECT"})
    with pytest.raises(StoreError, match="incomplete"):
        store.get_catalogue("old")
    assert store.catalogue_path("old").is_file()  # the file stays


# ----- a failed query of an anonymous session: the hint that it may need sign-in -----


class _FailingArchive:
    """An archive client whose query fails with HTTP 500, as a query stopped at the time limit."""

    def launch_job_async(self, query, **kwargs):
        raise FakeHttpError("server text that must not be shown", 500)


def test_an_anonymous_http_500_carries_the_sign_in_hint(tmp_path):
    session = Session(_FailingArchive(), products.release("DR3"), anonymous=True)
    with pytest.raises(ArchiveError) as raised:
        gaia_io.query("SELECT source_id FROM {schema}.gaia_source", session)
    message = str(raised.value)
    assert "[HTTP 500]" in message
    assert "may need sign-in" in message
    assert "after 60 s" in message
    assert "server text" not in message


def test_a_signed_in_http_500_carries_no_hint(tmp_path):
    session = Session(_FailingArchive(), products.release("DR3"), anonymous=False)
    with pytest.raises(ArchiveError) as raised:
        gaia_io.query("SELECT source_id FROM {schema}.gaia_source", session)
    assert "sign-in" not in str(raised.value)


def test_the_anonymous_limits_of_the_releases():
    assert products.release("DR3").anonymous_row_limit == 50000
    assert products.release("DR3").anonymous_time_limit_s == 60
    assert products.release("DR4_RC3").anonymous_row_limit == 0


def test_the_public_dr4_record_is_prepared_and_is_the_default():
    record = products.release("DR4")
    assert record.public is True
    assert record.default is True
    assert products.specification_set("DR4") == "DR4_RC3"
    assert record.tap_server == products.release("DR3").tap_server
