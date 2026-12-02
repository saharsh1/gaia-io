"""Offline tests of gaia_io.cleanup (the report of removable files) and ``cleanup-report``.

The stores are synthetic, in a temporary folder.  Every test also checks
that nothing was removed.
"""

import re

import numpy as np
from astropy.io import fits
from astropy.table import Table
from fake_archive import FakeArchive

from gaia_io import cleanup, parts, products
from gaia_io import store as store_module
from gaia_io.cli import main
from gaia_io.errors import StoreError
from gaia_io.session import Session
from gaia_io.store import Store

ALL_ROWS = np.arange(1, 24, dtype=np.int64)  # 23 synthetic ids
QUERY = "SELECT source_id FROM {schema}.binary_masses WHERE MOD(source_id, {parts}) = {part}"
_PART_IN_QUERY = re.compile(r"MOD\(source_id, (\d+)\) = (\d+)")
SOURCE_ID = 1001  # a synthetic source


def _answer(query):
    """The rows of one part, read from the rendered query."""
    match = _PART_IN_QUERY.search(query)
    number_of_parts = int(match.group(1))
    part = int(match.group(2))
    return Table({"source_id": ALL_ROWS[ALL_ROWS % number_of_parts == part]})


def _store(tmp_path):
    return Store(tmp_path / "root", "c", "DR3")


def _session():
    return Session(FakeArchive(query_results=_answer), products.release("DR3"), anonymous=True)


def _no_wait(seconds):
    pass


def _votable(tmp_path, file_name, values):
    path = tmp_path / file_name
    Table({"source_id": np.array(values, dtype=np.int64)}).write(path, format="votable")
    return path


def _all_files(tmp_path):
    return sorted(str(path.relative_to(tmp_path)) for path in (tmp_path / "root").rglob("*") if path.is_file())


def _reasons(report):
    found = {}
    for removable in report.files:
        found[removable.path] = removable.reason
    return found


def test_an_empty_store_has_nothing_to_remove(tmp_path):
    report = cleanup.removable_files(_store(tmp_path))
    assert report.files == ()
    assert report.missing == ()
    assert report.total_bytes() == 0


def test_a_replaced_catalogue_result_is_listed(tmp_path):
    store = _store(tmp_path)
    store.put_catalogue("masses", _votable(tmp_path, "first.vot", [1]), provenance={"adql": "A"})
    store.put_catalogue("masses", _votable(tmp_path, "second.vot", [1, 2]), provenance={"adql": "B"})
    before = _all_files(tmp_path)
    report = cleanup.removable_files(store)
    assert _reasons(report) == {"catalogue/masses.vot": cleanup.REASON_REPLACED_CATALOGUE}
    assert report.total_bytes() == (store.catalogue_directory() / "masses.vot").stat().st_size
    assert _all_files(tmp_path) == before


def test_merged_parts_are_listed_and_the_merged_result_is_not(tmp_path):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(), store, "masses", 3, sleep=_no_wait)
    report = cleanup.removable_files(store)
    assert _reasons(report) == {
        "catalogue/masses.part01of03.vot": cleanup.REASON_MERGED_PART,
        "catalogue/masses.part02of03.vot": cleanup.REASON_MERGED_PART,
        "catalogue/masses.part03of03.vot": cleanup.REASON_MERGED_PART,
    }


def test_a_part_stored_again_after_the_merge_is_not_listed(tmp_path):
    # the merged result names the checksum of each part; a part with another
    # file than the one merged is not held by the merged result
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(), store, "masses", 3, sleep=_no_wait)
    store.put_catalogue("masses.part02of03", _votable(tmp_path, "other.vot", [99]), provenance={"adql": "X"})
    reasons = _reasons(cleanup.removable_files(store))
    assert "catalogue/masses.part02of03.vot" in reasons  # the earlier file, replaced
    assert reasons["catalogue/masses.part02of03.vot"] == cleanup.REASON_REPLACED_CATALOGUE
    newer = [path for path in reasons if path.startswith("catalogue/masses.part02of03.") and path != "catalogue/masses.part02of03.vot"]
    assert newer == []


def test_a_stray_part_beside_a_whole_result_is_listed(tmp_path):
    store = _store(tmp_path)
    store.put_catalogue("orbits.part01of07", _votable(tmp_path, "p1.vot", [1]), provenance={"adql": "P"})
    store.put_catalogue("orbits", _votable(tmp_path, "whole.vot", [1, 2, 3]), provenance={"adql": "W"})
    assert _reasons(cleanup.removable_files(store)) == {"catalogue/orbits.part01of07.vot": cleanup.REASON_UNFINISHED_PART}


def test_a_stray_part_without_a_whole_result_is_not_listed(tmp_path):
    # the split may still be finished later: its part stays off the list
    store = _store(tmp_path)
    store.put_catalogue("orbits.part01of07", _votable(tmp_path, "p1.vot", [1]), provenance={"adql": "P"})
    assert cleanup.removable_files(store).files == ()


def test_a_replaced_product_file_is_listed(tmp_path):
    store = _store(tmp_path)
    for value in (1, 2):
        path = tmp_path / f"product{value}.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(Table({"x": [value]}))]).writeto(path)
        store.put("epoch_astrometry", SOURCE_ID, path)
    assert _reasons(cleanup.removable_files(store)) == {
        f"{SOURCE_ID}/epoch_astrometry.fits": cleanup.REASON_REPLACED_PRODUCT
    }


def test_a_file_already_removed_is_counted_and_not_listed(tmp_path):
    store = _store(tmp_path)
    store.put_catalogue("masses", _votable(tmp_path, "first.vot", [1]), provenance={"adql": "A"})
    store.put_catalogue("masses", _votable(tmp_path, "second.vot", [1, 2]), provenance={"adql": "B"})
    (store.catalogue_directory() / "masses.vot").unlink()  # the user removed it
    report = cleanup.removable_files(store)
    assert report.files == ()
    assert report.missing == ("catalogue/masses.vot",)


def test_command_line_lists_and_removes_nothing(tmp_path, capsys):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(), store, "masses", 3, sleep=_no_wait)
    for value in (1, 2):
        path = tmp_path / f"product{value}.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(Table({"x": [value]}))]).writeto(path)
        store.put("epoch_astrometry", SOURCE_ID, path)
    before = _all_files(tmp_path)
    arguments = ["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), "cleanup-report"]

    def no_archive(tap_server, data_server):
        raise AssertionError("a session was opened")

    assert main(arguments, archive_factory=no_archive) == 0
    output = capsys.readouterr().out
    assert "catalogue/masses.part01of03.vot" in output
    assert "1 product files replaced by later files" in output
    assert str(SOURCE_ID) not in output
    assert "may be removed: 4 files" in output
    assert "nothing was removed" in output

    assert main(["--verbose"] + arguments, archive_factory=no_archive) == 0
    assert f"{SOURCE_ID}/epoch_astrometry.fits" in capsys.readouterr().out
    assert _all_files(tmp_path) == before


def test_a_file_renamed_by_hand_onto_a_recorded_name_is_never_listed(tmp_path):
    # 2026-11-23: the cut file was removed and the merged file was renamed to
    # the plain name; the report then listed the complete table as removable
    store = _store(tmp_path)
    store.put_catalogue("masses", _votable(tmp_path, "cut.vot", [1]), provenance={"adql": "A"})
    store.put_catalogue("masses", _votable(tmp_path, "whole.vot", [1, 2, 3]), provenance={"adql": "B"})
    catalogue_directory = store.catalogue_directory()
    stamped = [path for path in catalogue_directory.iterdir() if path.name.startswith("masses.") and path.name != "masses.vot"]
    (catalogue_directory / "masses.vot").unlink()
    stamped[0].rename(catalogue_directory / "masses.vot")
    report = cleanup.removable_files(store)
    assert report.files == ()
    assert report.changed == ("catalogue/masses.vot",)
    assert report.unreadable == (("masses", "missing"),)


def test_a_current_result_edited_by_hand_is_reported(tmp_path):
    store = _store(tmp_path)
    store.put_catalogue("masses", _votable(tmp_path, "whole.vot", [1, 2, 3]), provenance={"adql": "B"})
    with open(store.catalogue_directory() / "masses.vot", "a") as handle:
        handle.write("<!-- an edit -->")
    report = cleanup.removable_files(store)
    assert report.files == ()
    assert report.unreadable == (("masses", "changed"),)


# ----- files renamed or removed by hand: the manifest is refreshed -----


def test_a_renamed_file_is_recorded_by_its_checksum_and_read_again(tmp_path):
    store = _store(tmp_path)
    stored_path = store.put_catalogue("masses", _votable(tmp_path, "a.vot", [1, 2, 3]), provenance={"adql": "Q"})
    renamed_path = stored_path.with_name("masses_renamed_by_hand.vot")
    stored_path.rename(renamed_path)   # the hand rename, on the synthetic store
    try:
        store.get_catalogue("masses")
    except StoreError:
        pass
    else:
        raise AssertionError("a renamed file must not be found by its old name")
    files_before = _all_files(tmp_path)

    outcomes = store.record_renamed_catalogue_files()

    assert outcomes == [
        {
            "file": "masses_renamed_by_hand.vot",
            "status": store_module.RENAMED_RECORDED,
            "name": "masses",
            "renamed_from": "masses.vot",
            "current": True,
        }
    ]
    assert list(store.get_catalogue("masses")["source_id"]) == [1, 2, 3]
    entries = store.catalogue_entries()
    assert [entry["current"] for entry in entries] == [False, True]
    assert entries[1]["provenance"] == {"adql": "Q"}
    assert entries[1]["sha256"] == entries[0]["sha256"]
    assert entries[1]["fetched_utc"] == entries[0]["fetched_utc"]
    assert entries[1]["renamed_from"] == "masses.vot"
    assert "renamed by hand" in entries[1]["note"]
    assert _all_files(tmp_path) == files_before        # no data file was touched
    assert store.record_renamed_catalogue_files() == []   # a second call finds nothing


def test_a_renamed_file_of_an_earlier_result_is_recorded_and_not_made_current(tmp_path):
    store = _store(tmp_path)
    old_path = store.put_catalogue("masses", _votable(tmp_path, "a.vot", [1]))
    store.put_catalogue("masses", _votable(tmp_path, "b.vot", [1, 2]))
    old_path.rename(old_path.with_name("old_masses.vot"))

    outcomes = store.record_renamed_catalogue_files()

    assert outcomes[0]["status"] == store_module.RENAMED_RECORDED
    assert outcomes[0]["current"] is False
    assert list(store.get_catalogue("masses")["source_id"]) == [1, 2]


def test_a_copy_and_a_foreign_file_are_reported_and_not_recorded(tmp_path):
    store = _store(tmp_path)
    stored_path = store.put_catalogue("masses", _votable(tmp_path, "a.vot", [1]))
    (stored_path.parent / "copy.vot").write_bytes(stored_path.read_bytes())
    _votable(stored_path.parent, "foreign.vot", [9, 9])
    manifest_before = (stored_path.parent / "manifest.json").read_bytes()

    statuses = {outcome["file"]: outcome["status"] for outcome in store.record_renamed_catalogue_files()}

    assert statuses == {"copy.vot": store_module.RENAMED_IS_A_COPY, "foreign.vot": store_module.RENAMED_UNKNOWN}
    assert (stored_path.parent / "manifest.json").read_bytes() == manifest_before


def test_a_file_renamed_onto_the_name_of_a_removed_file_is_recorded(tmp_path):
    """The case of 2026-11-23: the merged result takes the file name of a removed earlier file."""
    store = _store(tmp_path)
    first_path = store.put_catalogue("masses", _votable(tmp_path, "cut.vot", [1]))
    second_path = store.put_catalogue("masses", _votable(tmp_path, "whole.vot", [1, 2, 3]))
    assert second_path != first_path
    first_path.unlink()                # the user removed the earlier file (synthetic store)
    second_path.rename(first_path)     # and gave its name to the later one

    outcomes = store.record_renamed_catalogue_files()

    assert outcomes[0]["status"] == store_module.RENAMED_RECORDED
    assert outcomes[0]["current"] is True
    assert list(store.get_catalogue("masses")["source_id"]) == [1, 2, 3]


def test_refresh_retires_removed_parts_that_the_merged_result_holds(tmp_path, capsys):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(), store, "masses", 3, sleep=_no_wait)
    for part in range(3):
        store.catalogue_path(parts.part_name("masses", part, 3)).unlink()   # removed by hand (synthetic store)
    assert len(cleanup.removable_files(store).missing) == 3

    report = cleanup.refresh_manifest(store)

    assert report.retired == tuple(parts.part_name("masses", part, 3) for part in range(3))
    assert report.renamed == ()
    assert store.catalogue_names() == ["masses"]
    assert sorted(store.get_catalogue("masses")["source_id"]) == list(ALL_ROWS)
    retired_entry = store.catalogue_entries()[0]
    assert retired_entry["current"] is False
    assert "merged result masses" in retired_entry["retired"]
    assert cleanup.refresh_manifest(store).changed_nothing()

    code = main(["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), "cleanup-report"])
    output = capsys.readouterr().out
    assert code == 0
    assert "WARNING" not in output


def test_refresh_keeps_a_removed_part_current_when_no_merged_result_holds_it(tmp_path):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(), store, "masses", 3, sleep=_no_wait, merge=False)
    store.catalogue_path(parts.part_name("masses", 0, 3)).unlink()

    report = cleanup.refresh_manifest(store)

    assert report.retired == ()
    assert len(store.catalogue_names()) == 3


def test_a_merged_entry_records_the_rows_and_the_kind_of_session(tmp_path):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(), store, "masses", 3, sleep=_no_wait)
    provenance = store.current_catalogue_entry("masses")["provenance"]
    assert provenance["rows"] == len(ALL_ROWS)
    assert provenance["anonymous"] is True
    part_provenance = store.current_catalogue_entry(parts.part_name("masses", 0, 3))["provenance"]
    assert part_provenance["anonymous"] is True
    assert part_provenance["rows"] == int(np.sum(ALL_ROWS % 3 == 0))


def test_command_line_refresh_manifest(tmp_path, capsys):
    store = _store(tmp_path)
    stored_path = store.put_catalogue("masses", _votable(tmp_path, "a.vot", [1, 2]))
    stored_path.rename(stored_path.with_name("renamed.vot"))
    arguments = ["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), "refresh-manifest"]

    code = main(arguments)
    output = capsys.readouterr().out
    assert code == 0
    assert "recorded by checksum: masses: masses.vot is now renamed.vot" in output
    assert "manifest refreshed: 1 renamed, 0 parts no longer current" in output

    code = main(arguments)
    assert "nothing was written" in capsys.readouterr().out


def test_refresh_retires_a_removed_stray_part_beside_a_complete_result(tmp_path):
    """The case of the GAMS store: one part of a split that failed, then the whole result signed in."""
    store = _store(tmp_path)
    store.put_catalogue("joined.part01of07", _votable(tmp_path, "p.vot", [1]))
    store.put_catalogue("joined", _votable(tmp_path, "w.vot", [1, 2, 3]))
    store.catalogue_path("joined.part01of07").unlink()     # removed by hand (synthetic store)

    report = cleanup.refresh_manifest(store)

    assert report.retired == ("joined.part01of07",)
    assert store.catalogue_names() == ["joined"]
    assert "unfinished split" in store.catalogue_entries()[0]["retired"]
