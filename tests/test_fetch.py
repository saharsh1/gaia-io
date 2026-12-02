"""Tests of gaia_io.fetch, with the fake archive.  No network."""

import functools
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from fake_archive import SECRET_MARKER, FakeArchive
from gaia_io import fetch as fetch_module
from gaia_io import products
from gaia_io.absent import Absent
from gaia_io.errors import ArchiveError
from gaia_io.session import Session
from gaia_io.store import Store

PRODUCT_NAME = "epoch_astrometry"
SOURCE_IDENTIFIER = 1000001


def _table(n_rows):
    """Return a small table: int64 ``transit_id`` and float64 ``value``."""
    return Table(
        {
            "transit_id": np.arange(n_rows, dtype=np.int64),
            "value": np.linspace(0.0, 1.0, n_rows).astype(np.float64),
        }
    )


def _session(fake):
    return Session(fake, products.release("DR4_RC3"))


def _retrieval_type():
    return products.product(PRODUCT_NAME).retrieval_type


def _load_data_calls(fake):
    return [call for call in fake.calls if call["method"] == "load_data"]


def _write_zip(zip_path, member_names, directory):
    """Write a zip whose members (any names) all hold one small FITS table."""
    table_file = directory / "source.fits"
    _table(2).write(table_file, format="fits")
    data = table_file.read_bytes()
    with zipfile.ZipFile(zip_path, "w") as served_zip:
        for member_name in member_names:
            served_zip.writestr(member_name, data)


class _ZipArchive(FakeArchive):
    """A fake that writes a zip with chosen member names, whatever is asked."""

    def __init__(self, member_names):
        super().__init__()
        self.member_names = member_names

    def load_data(self, ids, **kwargs):
        self.calls.append({"method": "load_data", "ids": list(ids)})
        with tempfile.TemporaryDirectory() as temporary_name:
            _write_zip(
                Path.cwd() / "datalink_output_test.zip",
                self.member_names,
                Path(temporary_name),
            )
        return None


@pytest.fixture
def no_retries(monkeypatch):
    """Make guarded_call fail at once, so error tests do not wait."""
    monkeypatch.setattr(
        fetch_module,
        "guarded_call",
        functools.partial(fetch_module.guarded_call, retries=0),
    )


# ----- fetch -----


def test_fetch_without_store_returns_planted_table():
    planted = _table(3)
    fake = FakeArchive(products={(_retrieval_type(), SOURCE_IDENTIFIER): planted})
    session = _session(fake)
    directory_before = Path.cwd()

    result = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, session)

    assert Path.cwd() == directory_before
    assert np.array_equal(result["transit_id"], planted["transit_id"])
    assert np.allclose(result["value"], planted["value"])
    calls = _load_data_calls(fake)
    assert len(calls) == 1
    release = products.release("DR4_RC3")
    assert calls[0]["dump_to_file"] is True
    assert calls[0]["format"] == "fits"
    assert calls[0]["data_structure"] == release.data_structure
    assert calls[0]["data_release"] == release.data_release
    assert calls[0]["retrieval_type"] == _retrieval_type()
    assert calls[0].get("linking_parameter") is None


def test_fetch_empty_table_is_absent():
    fake = FakeArchive(products={(_retrieval_type(), SOURCE_IDENTIFIER): "empty"})
    result = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, _session(fake))
    assert isinstance(result, Absent)
    assert result.reason == "empty_table"


def test_fetch_no_zip_is_absent():
    fake = FakeArchive(products={(_retrieval_type(), SOURCE_IDENTIFIER): "no_zip"})
    result = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, _session(fake))
    assert isinstance(result, Absent)
    assert result.reason == "no_file"


def test_fetch_with_store_keeps_file_and_skips_second_call(tmp_path):
    planted = _table(3)
    fake = FakeArchive(products={(_retrieval_type(), SOURCE_IDENTIFIER): planted})
    session = _session(fake)
    store = Store(tmp_path / "root", "c", "r")

    first = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, session, store=store)

    assert np.array_equal(first["transit_id"], planted["transit_id"])
    assert store.product_path(PRODUCT_NAME, SOURCE_IDENTIFIER).is_file()
    served_directory = store.source_directory(SOURCE_IDENTIFIER) / "_served"
    assert len(list(served_directory.glob("*.zip"))) == 1
    entry = store.current_entry(PRODUCT_NAME, SOURCE_IDENTIFIER)
    assert set(entry["provenance"].keys()) == {
        "release",
        "data_release",
        "data_server",
        "data_structure",
        "retrieval_type",
        "gaia_io_version",
    }

    second = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, session, store=store)

    assert np.array_equal(second["transit_id"], first["transit_id"])
    assert np.allclose(second["value"], first["value"])
    assert len(_load_data_calls(fake)) == 1


def test_fetch_with_store_remembers_absent(tmp_path):
    fake = FakeArchive(products={(_retrieval_type(), SOURCE_IDENTIFIER): "empty"})
    session = _session(fake)
    store = Store(tmp_path / "root", "c", "r")

    first = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, session, store=store)
    second = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, session, store=store)

    assert isinstance(first, Absent)
    assert isinstance(second, Absent)
    assert second.reason == "empty_table"
    assert len(_load_data_calls(fake)) == 1


def test_fetch_archive_error_is_fixed_text_and_restores_directory(no_retries, capsys):
    failure = Exception(SECRET_MARKER)
    fake = FakeArchive(products={(_retrieval_type(), SOURCE_IDENTIFIER): failure})
    directory_before = Path.cwd()

    with pytest.raises(ArchiveError) as error_info:
        fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, _session(fake))

    assert SECRET_MARKER not in str(error_info.value)
    captured = capsys.readouterr()
    assert SECRET_MARKER not in captured.out
    assert SECRET_MARKER not in captured.err
    assert Path.cwd() == directory_before


@pytest.mark.parametrize("name", ["crowded_field_image", "residual_image"])
def test_fetch_refuses_products_that_are_not_source_tables(name):
    fake = FakeArchive()
    with pytest.raises(ValueError):
        fetch_module.fetch(name, SOURCE_IDENTIFIER, _session(fake))
    assert fake.calls == []


class _LogicalArchive(FakeArchive):
    """A fake that serves a zip holding one FITS table with a PL column."""

    def load_data(self, ids, **kwargs):
        from astropy.io import fits

        self.calls.append({"method": "load_data", "ids": list(ids)})
        flag_cells = np.empty(2, dtype=object)
        flag_cells[0] = np.array([True, False, True])
        flag_cells[1] = np.array([False, False])
        column = fits.Column(name="flags", format="PL()", array=flag_cells)
        with tempfile.TemporaryDirectory() as temporary_name:
            table_file = Path(temporary_name) / "logical.fits"
            fits.BinTableHDU.from_columns([column]).writeto(table_file)
            with zipfile.ZipFile(Path.cwd() / "datalink_output_test.zip", "w") as served_zip:
                served_zip.write(table_file, "logical.fits")
        return None


def test_fetch_returns_boolean_cells_for_a_variable_length_logical_column():
    result = fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, _session(_LogicalArchive()))

    first_cell = np.asarray(result["flags"][0])
    second_cell = np.asarray(result["flags"][1])
    assert first_cell.dtype == bool
    assert first_cell.tolist() == [True, False, True]
    assert second_cell.tolist() == [False, False]


def test_fetch_two_members_is_an_error():
    fake = _ZipArchive(["a.fits", "b.fits"])
    with pytest.raises(ArchiveError, match="unexpected number of tables"):
        fetch_module.fetch(PRODUCT_NAME, SOURCE_IDENTIFIER, _session(fake))


# ----- _datalink_download -----


def test_zip_slip_member_is_extracted_inside_work_directory(tmp_path):
    work_directory = tmp_path / "a" / "b" / "work"
    work_directory.mkdir(parents=True)
    fake = _ZipArchive(["../../evil.fits"])
    record = products.product(PRODUCT_NAME)

    zip_path, member_paths = fetch_module._datalink_download(
        _session(fake), record, [SOURCE_IDENTIFIER], work_directory
    )

    assert zip_path is not None
    assert member_paths == [work_directory / "members" / "evil.fits"]
    assert member_paths[0].is_file()
    assert not (work_directory / "evil.fits").exists()
    assert not (work_directory.parent / "evil.fits").exists()
    assert not (work_directory.parent.parent / "evil.fits").exists()


def test_duplicate_flattened_member_names_are_an_error(tmp_path):
    work_directory = tmp_path / "work"
    work_directory.mkdir()
    fake = _ZipArchive(["x/a.fits", "y/a.fits"])
    record = products.product(PRODUCT_NAME)

    with pytest.raises(ArchiveError, match="duplicate member names"):
        fetch_module._datalink_download(
            _session(fake), record, [SOURCE_IDENTIFIER], work_directory
        )


# ----- query -----


def _query_session():
    fake = FakeArchive(query_results=lambda text: _table(1))
    return fake, _session(fake)


def test_query_fills_schema_and_parameters():
    fake, session = _query_session()
    schema = products.release("DR4_RC3").schema

    result = fetch_module.query(
        "SELECT * FROM {schema}.t WHERE id IN {ids} AND a > {low} AND b < {high}",
        session,
        ids=[1, 2, 3],
        low=5,
        high=2.5,
    )

    assert len(result) == 1
    text = fake.calls[-1]["query"]
    assert text == (
        f"SELECT * FROM {schema}.t WHERE id IN (1, 2, 3) AND a > 5 AND b < 2.5"
    )


def test_query_accepts_numpy_integers():
    fake, session = _query_session()
    fetch_module.query("SELECT {ids} {one}", session, ids=(np.int64(4), 5), one=np.int64(7))
    assert fake.calls[-1]["query"] == "SELECT (4, 5) 7"


@pytest.mark.parametrize(
    "bad_value",
    [
        "1; DROP TABLE x",
        True,
        [],
        (),
        [1, True],
        [1, "2"],
        float("nan"),
        float("inf"),
        None,
    ],
)
def test_query_refuses_unsupported_parameters(bad_value):
    fake, session = _query_session()
    with pytest.raises(ValueError, match="unsupported query parameter type"):
        fetch_module.query("SELECT {value}", session, value=bad_value)
    assert fake.calls == []


def test_query_refuses_a_schema_parameter():
    fake, session = _query_session()
    with pytest.raises(ValueError, match="filled from the release record"):
        fetch_module.query("SELECT * FROM {schema}.t", session, schema=3)
    assert fake.calls == []


def test_query_refuses_a_missing_field():
    fake, session = _query_session()
    with pytest.raises(ValueError, match="was not given"):
        fetch_module.query("SELECT {missing}", session)
    assert fake.calls == []


# ----- query_to_store -----


def _catalogue_manifest(store, name):
    manifest_path = store.catalogue_path(name).parent / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def test_query_to_store_keeps_the_served_votable(tmp_path):
    planted = _table(3)
    fake = FakeArchive(query_results=[planted])
    session = _session(fake)
    store = Store(tmp_path / "root", "c", "r")
    release = products.release("DR4_RC3")

    result = fetch_module.query_to_store(
        "SELECT * FROM {schema}.t WHERE id IN {ids}", session, store, "my_query", ids=[1, 2]
    )

    stored_path = store.catalogue_path("my_query")
    assert stored_path.name == "my_query.vot"
    assert stored_path.is_file()
    assert np.array_equal(result["transit_id"], planted["transit_id"])
    assert np.allclose(result["value"], planted["value"])

    call = fake.calls[-1]
    assert call["method"] == "launch_job_async"
    assert call["dump_to_file"] is True
    assert call["output_format"] == "votable_plain"

    entry = _catalogue_manifest(store, "my_query")["entries"][0]
    assert entry["format"] == "votable"
    expected_text = f"SELECT * FROM {release.schema}.t WHERE id IN (1, 2)"
    assert call["query"] == expected_text
    assert entry["provenance"]["rows"] == 3
    assert entry["provenance"]["anonymous"] is False
    assert set(entry["provenance"].keys()) == {
        "adql",
        "rows",
        "anonymous",
        "release",
        "data_release",
        "tap_server",
        "output_format",
        "gaia_io_version",
    }
    assert entry["provenance"]["adql"] == expected_text
    assert entry["provenance"]["release"] == release.name
    assert entry["provenance"]["output_format"] == "votable_plain"


def test_query_to_store_raises_when_the_archive_wrote_no_file(tmp_path):
    fake = FakeArchive(query_results=[_table(2)], write_query_file=False)
    store = Store(tmp_path / "root", "c", "r")

    with pytest.raises(ArchiveError, match="the archive wrote no query result"):
        fetch_module.query_to_store("SELECT 1", _session(fake), store, "my_query")

    assert store.get_catalogue("my_query") is None


def test_query_to_store_round_trips_an_object_text_column(tmp_path):
    designations = np.array(["Gaia DR4 1", "Gaia DR4 22"], dtype=object)
    planted = Table({"source_id": np.array([1, 22], dtype=np.int64)})
    planted["designation"] = designations
    fake = FakeArchive(query_results=[planted])
    store = Store(tmp_path / "root", "c", "r")

    result = fetch_module.query_to_store("SELECT 1", _session(fake), store, "my_query")

    assert [str(value) for value in result["designation"]] == ["Gaia DR4 1", "Gaia DR4 22"]
    assert list(result["source_id"]) == [1, 22]


def test_query_to_store_still_refuses_string_parameters(tmp_path):
    fake = FakeArchive(query_results=[_table(1)])
    store = Store(tmp_path / "root", "c", "r")

    with pytest.raises(ValueError, match="unsupported query parameter type"):
        fetch_module.query_to_store(
            "SELECT {value}", _session(fake), store, "my_query", value="1; DROP TABLE x"
        )

    assert fake.calls == []
    assert store.get_catalogue("my_query") is None


# ----- available -----


def test_available_asks_the_most_shared_table():
    fake, session = _query_session()
    release = products.release("DR4_RC3")

    fetch_module.available([11, 22], session)

    text = fake.calls[-1]["query"]

    table_counts = {}
    for name in products.product_names():
        record = products.product(name)
        if record.has_column:
            table_counts[record.has_table] = table_counts.get(record.has_table, 0) + 1
    best_count = max(table_counts.values())
    chosen_table = [table for table, count in table_counts.items() if count == best_count][0]
    expected_columns = set()
    for name in products.product_names():
        record = products.product(name)
        if record.has_table == chosen_table and record.has_column:
            expected_columns.add(record.has_column)

    select_part, from_part = text.split(" FROM ")
    assert select_part.startswith("SELECT source_id, ")
    asked_columns = select_part[len("SELECT source_id, "):].split(", ")
    assert set(asked_columns) == expected_columns
    assert from_part.startswith(f"{release.schema}.{chosen_table} ")
    assert text.endswith("WHERE source_id IN (11, 22)")


# ----- source text -----


@pytest.mark.parametrize(
    "forbidden", ["EPOCH_", "all_source", "DATAMODEL", "DR4_RC3", "user_dr4"]
)
def test_fetch_source_holds_no_data_model_facts(forbidden):
    source_text = Path(fetch_module.__file__).read_text(encoding="utf-8")
    assert forbidden not in source_text


# ----- GitHub issue 3: query() reads the served file with the reader of the package -----


class _TextArrayArchive:
    """An archive client that serves a VOTable with a column of text arrays.

    Its job cannot give the table back: the reader of the real archive
    client stops on such a column (astropy error E01, docs/errata.md E002).
    """

    def launch_job_async(self, query, dump_to_file=False, output_file=None, output_format=None, **kwargs):
        from test_votable import _TEXT_ARRAY_VOTABLE

        with open(output_file, "w", encoding="utf-8") as handle:
            handle.write(_TEXT_ARRAY_VOTABLE)

        class _Job:
            def get_results(self):
                raise RuntimeError("the reader of the archive client cannot read a text-array column")

        return _Job()


def test_query_reads_a_text_array_column_as_query_to_store_does(tmp_path):
    from gaia_io.votable import NOTES_KEY

    session = Session(_TextArrayArchive(), products.release("DR3"), anonymous=True)
    adql = "SELECT source_id, original_solution_types FROM {schema}.nss_two_body_orbit"

    in_memory = fetch_module.query(adql, session)

    assert list(in_memory["source_id"]) == [11, 22]
    assert list(in_memory["original_solution_types"]) == ["OrbitalTargetedSearch", "SB1"]
    expected_note = "text-array column read as one text value per row: original_solution_types"
    assert in_memory.meta[NOTES_KEY] == [expected_note]

    stored = fetch_module.query_to_store(adql, session, Store(tmp_path / "root", "c", "DR3"), "orbits")
    assert stored.colnames == in_memory.colnames
    assert list(stored["original_solution_types"]) == list(in_memory["original_solution_types"])
    assert stored.meta[NOTES_KEY] == in_memory.meta[NOTES_KEY]


def test_query_returns_lower_case_column_names(tmp_path):
    planted = Table({"SOURCE_ID": np.array([7], dtype=np.int64)})
    session = Session(FakeArchive(query_results=[planted]), products.release("DR3"), anonymous=True)
    table = fetch_module.query("SELECT TOP 1 source_id FROM {schema}.gaia_source", session)
    assert table.colnames == ["source_id"]
