import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone

import numpy as np
import pytest
from astropy.table import Table

from gaia_io.absent import Absent
from gaia_io.errors import StoreError
from gaia_io.store import Store

SOURCE_ID = 987654321012345678


def _write_fits(path, n_rows, offset=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = Table()
    table["transit_id"] = np.arange(n_rows, dtype=np.int64)
    table["value"] = np.arange(n_rows, dtype=float) + offset
    table.write(path, format="fits")
    return path


def _fixed_clock(*moments):
    """Give the moments in turn; repeat the last one when they run out."""
    remaining = list(moments)

    def clock():
        if len(remaining) > 1:
            return remaining.pop(0)
        return remaining[0]

    return clock


def _utc(second):
    return datetime(2026, 12, 2, 10, 0, second, tzinfo=timezone.utc)


def _store(tmp_path, clock=None):
    return Store(tmp_path / "root", "coll", "rel", now=clock or _fixed_clock(_utc(1)))


def test_put_then_get_round_trips(tmp_path):
    store = _store(tmp_path)
    source = _write_fits(tmp_path / "in" / "a.fits", 4)
    store.put("epoch_rv", SOURCE_ID, source)
    table = store.get("epoch_rv", SOURCE_ID)
    assert np.array_equal(table["transit_id"], np.arange(4))
    assert np.array_equal(table["value"], np.arange(4, dtype=float))


def test_get_returns_boolean_cells_for_a_variable_length_logical_column(tmp_path):
    from astropy.io import fits

    flag_cells = np.empty(2, dtype=object)
    flag_cells[0] = np.array([True, False, True])
    flag_cells[1] = np.array([False, False])
    source = tmp_path / "in" / "logical.fits"
    source.parent.mkdir(parents=True)
    column = fits.Column(name="flags", format="PL()", array=flag_cells)
    fits.BinTableHDU.from_columns([column]).writeto(source)

    store = _store(tmp_path)
    store.put("epoch_rv", SOURCE_ID, source)
    table = store.get("epoch_rv", SOURCE_ID)

    first_cell = np.asarray(table["flags"][0])
    second_cell = np.asarray(table["flags"][1])
    assert first_cell.dtype == bool
    assert first_cell.tolist() == [True, False, True]
    assert second_cell.tolist() == [False, False]


def test_product_path_layout(tmp_path):
    store = _store(tmp_path)
    root = (tmp_path / "root").resolve()
    expected = root / "coll" / "rel" / str(SOURCE_ID) / "epoch_rv.fits"
    assert store.product_path("epoch_rv", SOURCE_ID) == expected
    expected_transit = root / "coll" / "rel" / str(SOURCE_ID) / "epoch_image" / "77.fits"
    assert store.product_path("epoch_image", SOURCE_ID, transit_id=77) == expected_transit


def test_second_put_keeps_both_files(tmp_path):
    store = _store(tmp_path, _fixed_clock(_utc(1), _utc(2)))
    first = store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "a.fits", 3))
    first_bytes = first.read_bytes()
    second = store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "b.fits", 5))
    assert first != second
    assert first.exists()
    assert second.exists()
    assert first.read_bytes() == first_bytes
    entries = store.manifest(SOURCE_ID)["entries"]
    assert len(entries) == 2
    assert [entry["current"] for entry in entries] == [False, True]
    assert len(store.get("epoch_rv", SOURCE_ID)) == 5


def test_put_absent_and_never_fetched(tmp_path):
    store = _store(tmp_path)
    store.put_absent("epoch_rv", SOURCE_ID, "no_file")
    result = store.get("epoch_rv", SOURCE_ID)
    assert isinstance(result, Absent)
    assert result.reason == "no_file"
    assert not result
    assert store.has("epoch_rv", SOURCE_ID)
    assert store.get("epoch_astrometry", SOURCE_ID) is None
    assert not store.has("epoch_astrometry", SOURCE_ID)


def test_manifest_checksum_and_size(tmp_path):
    store = _store(tmp_path)
    stored = store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "a.fits", 6))
    entry = store.current_entry("epoch_rv", SOURCE_ID)
    assert entry["sha256"] == hashlib.sha256(stored.read_bytes()).hexdigest()
    assert entry["size_bytes"] == stored.stat().st_size
    assert entry["status"] == "present"
    assert entry["file"] == "epoch_rv.fits"


def test_served_zip_stored_once_and_conflict_raises(tmp_path):
    store = _store(tmp_path)
    zip_one = tmp_path / "in" / "served.zip"
    zip_one.parent.mkdir(parents=True, exist_ok=True)
    zip_one.write_bytes(b"first zip bytes")
    store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "a.fits", 2), served_zip=zip_one)
    store.put("epoch_astrometry", SOURCE_ID, _write_fits(tmp_path / "in" / "b.fits", 2), served_zip=zip_one)
    served_directory = store.source_directory(SOURCE_ID) / "_served"
    assert [path.name for path in served_directory.iterdir()] == ["served.zip"]

    other_directory = tmp_path / "other"
    other_directory.mkdir()
    zip_two = other_directory / "served.zip"
    zip_two.write_bytes(b"different bytes")
    with pytest.raises(StoreError):
        store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "c.fits", 2), served_zip=zip_two)


def test_leftover_temporary_manifest_is_ignored(tmp_path):
    store = _store(tmp_path, _fixed_clock(_utc(1), _utc(2)))
    store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "a.fits", 2))
    leftover = store.source_directory(SOURCE_ID) / "manifest.json.tmp"
    leftover.write_text("{{{ garbage", encoding="utf-8")
    assert len(store.manifest(SOURCE_ID)["entries"]) == 1
    store.put("epoch_astrometry", SOURCE_ID, _write_fits(tmp_path / "in" / "b.fits", 2))
    assert len(store.manifest(SOURCE_ID)["entries"]) == 2


def test_git_guard(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    probe = subprocess.run(
        ["git", "-C", str(tmp_path), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        pytest.skip("tmp_path is inside a git work tree")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(StoreError):
        Store(repo / "data", "c", "r")
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    Store(repo / "data", "c", "r")
    outside = tmp_path / "outside"
    Store(outside, "c", "r")


def test_bad_collection_name_raises(tmp_path):
    with pytest.raises(StoreError):
        Store(tmp_path / "root", "a/b", "rel")


def _write_votable(path, n_rows, offset=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = Table()
    table["source_id"] = np.arange(n_rows, dtype=np.int64)
    table["value"] = np.arange(n_rows, dtype=float) + offset
    table.write(path, format="votable")
    return path


def test_catalogue_round_trip_and_keeps_both(tmp_path):
    store = _store(tmp_path, _fixed_clock(_utc(1), _utc(2)))
    first = store.put_catalogue("query_one", _write_votable(tmp_path / "in" / "a.vot", 3))
    first_bytes = first.read_bytes()
    second = store.put_catalogue("query_one", _write_votable(tmp_path / "in" / "b.vot", 7))
    assert first.exists()
    assert second.exists()
    assert first != second
    assert first.suffix == ".vot"
    assert second.suffix == ".vot"
    assert first.name == "query_one.vot"
    assert second.name == "query_one.20261202T100002Z.vot"
    assert first.read_bytes() == first_bytes
    assert len(store.get_catalogue("query_one")) == 7
    assert store.get_catalogue("never_asked") is None
    entries = json.loads(
        (first.parent / "manifest.json").read_text(encoding="utf-8")
    )["entries"]
    assert [entry["format"] for entry in entries] == ["votable", "votable"]
    assert [entry["current"] for entry in entries] == [False, True]


def test_a_fits_catalogue_file_still_round_trips(tmp_path):
    store = _store(tmp_path)
    stored = store.put_catalogue("query_fits", _write_fits(tmp_path / "in" / "a.fits", 4))
    assert stored.name == "query_fits.fits"
    entry = json.loads((stored.parent / "manifest.json").read_text(encoding="utf-8"))["entries"][0]
    assert entry["format"] == "fits"
    table = store.get_catalogue("query_fits")
    assert np.array_equal(table["transit_id"], np.arange(4))


def test_a_catalogue_entry_without_a_format_key_is_read_as_fits(tmp_path):
    store = _store(tmp_path)
    stored = store.put_catalogue("query_old", _write_fits(tmp_path / "in" / "a.fits", 5))
    manifest_path = stored.parent / "manifest.json"
    content = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in content["entries"]:
        del entry["format"]
    manifest_path.write_text(json.dumps(content, indent=2), encoding="utf-8")
    table = store.get_catalogue("query_old")
    assert len(table) == 5
    assert np.array_equal(table["transit_id"], np.arange(5))


def test_an_unknown_catalogue_suffix_raises(tmp_path):
    store = _store(tmp_path)
    odd_file = tmp_path / "in" / "result.csv"
    odd_file.parent.mkdir(parents=True, exist_ok=True)
    odd_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(StoreError, match="unknown catalogue file type"):
        store.put_catalogue("query_odd", odd_file)
    with pytest.raises(StoreError, match="unknown catalogue file type"):
        store.catalogue_path("query_odd", ".csv")
    assert store.get_catalogue("query_odd") is None


def test_catalogue_path_layout(tmp_path):
    store = _store(tmp_path)
    root = (tmp_path / "root").resolve()
    assert store.catalogue_path("q") == root / "coll" / "rel" / "catalogue" / "q.vot"
    assert store.catalogue_path("q", ".fits") == root / "coll" / "rel" / "catalogue" / "q.fits"


def test_error_messages_hold_no_path_or_identifier(tmp_path):
    store = _store(tmp_path)
    messages = []

    try:
        Store(tmp_path / "root", "a/b", "rel")
    except StoreError as error:
        messages.append(str(error))

    other_directory = tmp_path / "other"
    other_directory.mkdir()
    zip_one = other_directory / "served.zip"
    zip_one.write_bytes(b"one")
    store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "a.fits", 2), served_zip=zip_one)
    zip_one.write_bytes(b"two")
    try:
        store.put("epoch_rv", SOURCE_ID, _write_fits(tmp_path / "in" / "b.fits", 2), served_zip=zip_one)
    except StoreError as error:
        messages.append(str(error))

    stored = store.product_path("epoch_rv", SOURCE_ID)
    stored.unlink()
    try:
        store.get("epoch_rv", SOURCE_ID)
    except StoreError as error:
        messages.append(str(error))

    assert len(messages) == 3
    for message in messages:
        assert str(tmp_path) not in message
        assert str(SOURCE_ID) not in message


def test_store_has_no_delete_or_remove_method():
    public_names = [name for name in dir(Store) if not name.startswith("_")]
    forbidden = [name for name in public_names if "delete" in name or "remove" in name]
    assert forbidden == []


def test_collection_directory_is_the_parent_of_the_release_and_creates_nothing(tmp_path):
    store = Store(tmp_path / "root", "c", "r")
    assert store.collection_directory == (tmp_path / "root" / "c").resolve()
    assert sorted(path.name for path in store.collection_directory.iterdir()) == ["r"]
