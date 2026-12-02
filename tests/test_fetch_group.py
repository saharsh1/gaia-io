"""Tests of the grouped fetch (one request for several sources) against the fake archive."""

import hashlib
import zipfile

import numpy as np
import pytest
from astropy.table import Table
from fake_archive import FakeArchive

from gaia_io import products
from gaia_io.batch import fetch_many, fetch_many_grouped
from gaia_io.cli import main
from gaia_io.errors import ArchiveError
from gaia_io.fetch import fetch_group
from gaia_io.session import Session
from gaia_io.store import Store

FIRST_SOURCE = 111111111111111111
SECOND_SOURCE = 222222222222222222
THIRD_SOURCE = 333333333333333333
ALL_SOURCES = [FIRST_SOURCE, SECOND_SOURCE, THIRD_SOURCE]
PRODUCT = "epoch_astrometry"
OTHER_PRODUCT = "epoch_photometry"


def _table(source_id: int, n_rows: int) -> Table:
    """Return a table with a ``source_id`` column, as the archive's tables have."""
    return Table(
        {
            "source_id": np.full(n_rows, source_id, dtype=np.int64),
            "transit_id": np.arange(n_rows, dtype=np.int64),
            "value": np.linspace(0.0, 1.0, n_rows).astype(np.float64),
        }
    )


def _retrieval_type(name: str) -> str:
    return products.product(name).retrieval_type


def _plant(names, sources, n_rows=3) -> dict:
    planted = {}
    for name in names:
        for source_id in sources:
            planted[(_retrieval_type(name), source_id)] = _table(source_id, n_rows)
    return planted


def _setup(tmp_path, planted, folder="root"):
    """Return (fake, session, store)."""
    fake = FakeArchive(products=planted)
    session = Session(fake, products.release("DR4_RC3"))
    store = Store(tmp_path / folder, "c", "r")
    return fake, session, store


def _load_data_calls(fake) -> list:
    return [call for call in fake.calls if call["method"] == "load_data"]


class _Recorder:
    """A sleep replacement that records its arguments."""

    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_one_request_stores_every_source(tmp_path):
    fake, session, store = _setup(tmp_path, _plant([PRODUCT], ALL_SOURCES))
    status = fetch_group(PRODUCT, ALL_SOURCES, session, store)
    assert status == {FIRST_SOURCE: "present", SECOND_SOURCE: "present", THIRD_SOURCE: "present"}
    calls = _load_data_calls(fake)
    assert len(calls) == 1
    assert calls[0]["ids"] == ALL_SOURCES
    for source_id in ALL_SOURCES:
        table = store.get(PRODUCT, source_id)
        assert len(table) == 3
        assert set(table["source_id"]) == {source_id}


def test_the_archive_serves_one_table_and_each_source_gets_its_rows(tmp_path):
    planted = {
        (_retrieval_type(PRODUCT), FIRST_SOURCE): _table(FIRST_SOURCE, 2),
        (_retrieval_type(PRODUCT), SECOND_SOURCE): _table(SECOND_SOURCE, 5),
        (_retrieval_type(PRODUCT), THIRD_SOURCE): _table(THIRD_SOURCE, 3),
    }
    _fake, session, store = _setup(tmp_path, planted)
    fetch_group(PRODUCT, ALL_SOURCES, session, store)
    release_directory = store.source_directory(FIRST_SOURCE).parent
    zip_path = sorted((release_directory / "_served_groups").glob("*.zip"))[0]
    with zipfile.ZipFile(zip_path) as served_zip:
        assert len(served_zip.namelist()) == 1
    assert len(store.get(PRODUCT, FIRST_SOURCE)) == 2
    assert len(store.get(PRODUCT, SECOND_SOURCE)) == 5
    assert len(store.get(PRODUCT, THIRD_SOURCE)) == 3


def test_the_zip_is_kept_once_and_every_manifest_points_to_it(tmp_path):
    _fake, session, store = _setup(tmp_path, _plant([PRODUCT], ALL_SOURCES))
    fetch_group(PRODUCT, ALL_SOURCES, session, store)
    release_directory = store.source_directory(FIRST_SOURCE).parent
    zips = sorted((release_directory / "_served_groups").glob("*.zip"))
    assert len(zips) == 1
    for source_id in ALL_SOURCES:
        entry = store.current_entry(PRODUCT, source_id)
        source_directory = store.source_directory(source_id)
        assert not (source_directory / "_served").exists()
        zip_path = (source_directory / entry["served_zip"]).resolve()
        assert zip_path == zips[0].resolve()
        assert entry["served_sha256"] == _sha256(zips[0])
        assert entry["provenance"]["request_size"] == 3
        # The file is marked as written by gaia-io, and names its member.
        assert entry["split_from_group"] is True
        with zipfile.ZipFile(zip_path) as served_zip:
            assert entry["served_member"] in served_zip.namelist()


def test_the_one_source_route_does_not_mark_its_entries(tmp_path):
    _fake, session, store = _setup(tmp_path, _plant([PRODUCT], [FIRST_SOURCE]))
    fetch_many([FIRST_SOURCE], [PRODUCT], session, store, sleep=_Recorder())
    entry = store.current_entry(PRODUCT, FIRST_SOURCE)
    assert "split_from_group" not in entry
    assert "served_member" not in entry


def test_variable_length_cells_units_and_header_survive_the_split(tmp_path):
    def table_with_lists(source_id, lengths):
        cells = np.empty(len(lengths), dtype=object)
        for row, length in enumerate(lengths):
            cells[row] = np.arange(length, dtype=np.float32) + source_id % 7
        table = Table(
            {
                "source_id": np.full(len(lengths), source_id, dtype=np.int64),
                "samples": cells,
                "time": np.arange(len(lengths), dtype=np.float64),
            }
        )
        table["time"].unit = "d"
        return table

    planted = {
        (_retrieval_type(PRODUCT), FIRST_SOURCE): table_with_lists(FIRST_SOURCE, [3, 0, 5]),
        (_retrieval_type(PRODUCT), SECOND_SOURCE): table_with_lists(SECOND_SOURCE, [2, 4]),
    }
    _fake_a, session_a, store_a = _setup(tmp_path, planted, folder="single")
    _fake_b, session_b, store_b = _setup(tmp_path, planted, folder="grouped")
    sources = [FIRST_SOURCE, SECOND_SOURCE]
    fetch_many(sources, [PRODUCT], session_a, store_a, sleep=_Recorder())
    fetch_group(PRODUCT, sources, session_b, store_b)
    for source_id in sources:
        single = store_a.get(PRODUCT, source_id)
        grouped = store_b.get(PRODUCT, source_id)
        assert single.colnames == grouped.colnames
        assert str(grouped["time"].unit) == str(single["time"].unit) == "d"
        assert len(single) == len(grouped)
        for row in range(len(single)):
            assert np.array_equal(np.asarray(single["samples"][row]), np.asarray(grouped["samples"][row]))
        assert np.array_equal(single["time"], grouped["time"])


def test_the_stored_table_equals_that_of_the_one_source_route(tmp_path):
    planted = _plant([PRODUCT, OTHER_PRODUCT], ALL_SOURCES)
    _fake_a, session_a, store_a = _setup(tmp_path, planted, folder="single")
    _fake_b, session_b, store_b = _setup(tmp_path, planted, folder="grouped")
    names = [PRODUCT, OTHER_PRODUCT]
    report_single = fetch_many(ALL_SOURCES, names, session_a, store_a, sleep=_Recorder())
    report_grouped = fetch_many_grouped(ALL_SOURCES, names, session_b, store_b, sleep=_Recorder())
    assert sorted(report_single.done) == sorted(report_grouped.done)
    for name in names:
        for source_id in ALL_SOURCES:
            single = store_a.get(name, source_id)
            grouped = store_b.get(name, source_id)
            assert single.colnames == grouped.colnames
            for column in single.colnames:
                assert np.array_equal(single[column], grouped[column])


def test_a_source_with_no_row_in_the_served_table_is_absent(tmp_path):
    planted = {
        (_retrieval_type(PRODUCT), FIRST_SOURCE): _table(FIRST_SOURCE, 2),
        (_retrieval_type(PRODUCT), SECOND_SOURCE): "no_zip",
        (_retrieval_type(PRODUCT), THIRD_SOURCE): "empty",
    }
    _fake, session, store = _setup(tmp_path, planted)
    status = fetch_group(PRODUCT, ALL_SOURCES, session, store)
    assert status == {
        FIRST_SOURCE: "present",
        SECOND_SOURCE: "no_file",
        THIRD_SOURCE: "no_file",
    }
    assert store.current_entry(PRODUCT, SECOND_SOURCE)["status"] == "absent"
    assert store.current_entry(PRODUCT, THIRD_SOURCE)["provenance"]["request_size"] == 3


def test_nothing_served_for_the_group_makes_every_source_absent(tmp_path):
    _fake, session, store = _setup(tmp_path, {})
    status = fetch_group(PRODUCT, ALL_SOURCES, session, store)
    assert set(status.values()) == {"no_file"}


def test_a_table_without_a_source_column_stores_nothing(tmp_path):
    plain = Table({"transit_id": np.arange(3, dtype=np.int64)})
    planted = {
        (_retrieval_type(PRODUCT), FIRST_SOURCE): plain,
        (_retrieval_type(PRODUCT), SECOND_SOURCE): plain,
    }
    _fake, session, store = _setup(tmp_path, planted)
    with pytest.raises(ArchiveError):
        fetch_group(PRODUCT, [FIRST_SOURCE, SECOND_SOURCE], session, store)
    assert not store.has(PRODUCT, FIRST_SOURCE)


def test_what_the_store_holds_is_not_requested_again(tmp_path):
    fake, session, store = _setup(tmp_path, _plant([PRODUCT], ALL_SOURCES))
    fetch_group(PRODUCT, [FIRST_SOURCE], session, store)
    fetch_group(PRODUCT, ALL_SOURCES, session, store)
    calls = _load_data_calls(fake)
    assert calls[1]["ids"] == [SECOND_SOURCE, THIRD_SOURCE]
    fetch_group(PRODUCT, ALL_SOURCES, session, store)
    assert len(_load_data_calls(fake)) == 2


def test_a_table_of_a_source_that_was_not_requested_stores_nothing(tmp_path):
    stranger = 999999999999999999
    planted = _plant([PRODUCT], [FIRST_SOURCE])
    planted[(_retrieval_type(PRODUCT), SECOND_SOURCE)] = _table(stranger, 2)
    _fake, session, store = _setup(tmp_path, planted)
    with pytest.raises(ArchiveError):
        fetch_group(PRODUCT, [FIRST_SOURCE, SECOND_SOURCE], session, store)
    assert not store.has(PRODUCT, FIRST_SOURCE)
    assert not store.has(PRODUCT, SECOND_SOURCE)


def test_no_store_raises_value_error(tmp_path):
    _fake, session, _store = _setup(tmp_path, {})
    with pytest.raises(ValueError):
        fetch_group(PRODUCT, ALL_SOURCES, session, None)
    with pytest.raises(ValueError):
        fetch_many_grouped(ALL_SOURCES, [PRODUCT], session, None)


def test_grouped_loop_makes_one_request_per_group_and_product(tmp_path):
    names = [PRODUCT, OTHER_PRODUCT]
    fake, session, store = _setup(tmp_path, _plant(names, ALL_SOURCES))
    recorder = _Recorder()
    report = fetch_many_grouped(
        ALL_SOURCES, names, session, store, group_size=2, pause_s=0.25, sleep=recorder
    )
    # 3 sources in groups of 2 are 2 requests per product.
    assert len(_load_data_calls(fake)) == 4
    assert recorder.calls == [0.25, 0.25, 0.25, 0.25]
    assert report.counts() == {"done": 6, "absent": 0, "failed": 0, "skipped": 0}

    rerun = fetch_many_grouped(ALL_SOURCES, names, session, store, group_size=2, sleep=recorder)
    assert len(_load_data_calls(fake)) == 4
    assert len(recorder.calls) == 4
    assert all(detail == "already stored" for _source, _name, detail in rerun.done)


def test_a_failed_request_fails_its_group_only_and_a_rerun_completes(tmp_path):
    fake, session, store = _setup(tmp_path, _plant([PRODUCT], ALL_SOURCES))
    # guarded_call tries three times; all three fail for the first group.
    fake.fail_next = 3
    report = fetch_many_grouped(
        ALL_SOURCES, [PRODUCT], session, store, group_size=2, sleep=_Recorder()
    )
    failed_sources = [source for source, _name, _detail in report.failed]
    assert failed_sources == [FIRST_SOURCE, SECOND_SOURCE]
    assert [source for source, _name, _detail in report.done] == [THIRD_SOURCE]
    rerun = fetch_many_grouped(
        ALL_SOURCES, [PRODUCT], session, store, group_size=2, sleep=_Recorder()
    )
    assert rerun.counts()["done"] == 3
    assert rerun.counts()["failed"] == 0


def test_group_size_below_one_is_refused(tmp_path):
    _fake, session, store = _setup(tmp_path, {})
    with pytest.raises(ValueError):
        fetch_many_grouped(ALL_SOURCES, [PRODUCT], session, store, group_size=0)
