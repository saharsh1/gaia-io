"""Tests of tools/compare_releases.py on small synthetic stores."""

import hashlib
import importlib.util
from pathlib import Path

import numpy
from astropy.table import MaskedColumn, Table

from gaia_io.store import Store

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "compare_releases.py"
_SPEC = importlib.util.spec_from_file_location("compare_releases", _TOOL_PATH)
compare_releases = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare_releases)

SOURCE_ID = 987654321012345678  # an invented identifier
OTHER_SOURCE_ID = 987654321012345680  # a second invented identifier
PRODUCT = "epoch_astrometry"


def _example_table():
    """Return a four-row table with an integer, a float with a NaN, a unit and an array column."""
    table = Table()
    table["transit_id"] = numpy.array([40, 10, 30, 20], dtype=numpy.int64)
    table["value"] = numpy.array([4.0, 1.0, numpy.nan, 2.0])
    table["value"].unit = "mas"
    table["samples"] = numpy.arange(12, dtype=numpy.float64).reshape(4, 3)
    return table


def _put_table(store, table, source_id, tmp_path, label):
    """Write a table as FITS and store it as the product of one source."""
    fits_path = tmp_path / f"{label}_{source_id}.fits"
    table.write(fits_path, format="fits")
    store.put(PRODUCT, source_id, fits_path, provenance={"data_structure": "DATAMODEL_GAIA"})


def _two_stores(tmp_path, old_table, new_table):
    """Return (data_root, old store, new store) of one collection, each with one source."""
    data_root = tmp_path / "root"
    old_store = Store(data_root, "targets", "DR4_RC3")
    new_store = Store(data_root, "targets", "DR4")
    _put_table(old_store, old_table, SOURCE_ID, tmp_path, "old")
    _put_table(new_store, new_table, SOURCE_ID, tmp_path, "new")
    return data_root, old_store, new_store


def _checksums_of_tree(folder):
    """Return a table from each file path under a folder to its SHA-256."""
    checksum_of_path = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file():
            checksum_of_path[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return checksum_of_path


# ----- compare_tables -----


def test_equal_tables_are_identical_and_a_nan_equals_a_nan():
    report = compare_releases.compare_tables(_example_table(), _example_table())
    assert report["identical"] is True
    assert report["cells_compared"] == 12  # 3 columns times 4 rows
    assert report["cells_different"] == 0
    assert compare_releases.report_lines(report) == ["identical (rows 4 and 4, cells compared 12)"]


def test_one_changed_value_is_counted_in_its_column():
    new_table = _example_table()
    new_table["value"][1] = 1.5
    report = compare_releases.compare_tables(_example_table(), new_table)
    assert report["identical"] is False
    assert report["different_per_column"] == {"value": 1}
    assert report["same_rows_in_another_order"] is False
    assert "different cells in value: 1" in compare_releases.report_lines(report)


def test_a_changed_element_of_an_array_cell_is_one_different_cell():
    new_table = _example_table()
    new_table["samples"][2, 1] = -1.0
    report = compare_releases.compare_tables(_example_table(), new_table)
    assert report["different_per_column"] == {"samples": 1}


def test_a_number_against_a_nan_is_a_difference():
    new_table = _example_table()
    new_table["value"][2] = 3.0  # the old cell is NaN
    report = compare_releases.compare_tables(_example_table(), new_table)
    assert report["different_per_column"] == {"value": 1}


def test_columns_added_and_removed_are_named():
    new_table = _example_table()
    new_table.remove_column("samples")
    new_table["extra"] = numpy.zeros(4)
    report = compare_releases.compare_tables(_example_table(), new_table)
    assert report["columns_only_in_old"] == ["samples"]
    assert report["columns_only_in_new"] == ["extra"]
    assert report["identical"] is False
    assert report["cells_compared"] == 8  # the 2 common columns times 4 rows
    assert report["cells_different"] == 0


def test_another_type_and_another_unit_are_reported():
    new_table = _example_table()
    new_table["transit_id"] = new_table["transit_id"].astype(numpy.int32)
    new_table["value"].unit = "arcsec"
    report = compare_releases.compare_tables(_example_table(), new_table)
    assert report["other_type"] == [("transit_id", "int64", "int32")]
    assert report["other_unit"] == [("value", "mas", "arcsec")]
    assert report["identical"] is False
    assert report["cells_different"] == 0


def test_another_number_of_rows_stops_the_cell_comparison():
    new_table = _example_table()[:3]
    report = compare_releases.compare_tables(_example_table(), new_table)
    assert report["rows_old"] == 4
    assert report["rows_new"] == 3
    assert report["cells_compared"] == 0
    assert report["identical"] is False
    assert "the numbers of rows differ: the cells were not compared" in compare_releases.report_lines(report)


def test_the_same_rows_in_another_order_are_recognised():
    new_table = _example_table()[[3, 2, 1, 0]]
    report = compare_releases.compare_tables(_example_table(), new_table)
    assert report["identical"] is False
    assert report["cells_different"] > 0
    assert report["same_rows_in_another_order"] is True


def test_a_masked_cell_differs_from_a_value_and_equals_a_masked_cell():
    old_table = Table()
    old_table["flag"] = MaskedColumn([1, 2, 3], mask=[False, True, False])
    same_table = Table()
    same_table["flag"] = MaskedColumn([1, 99, 3], mask=[False, True, False])  # the hidden value is not compared
    other_table = Table()
    other_table["flag"] = MaskedColumn([1, 2, 3], mask=[False, False, False])
    assert compare_releases.compare_tables(old_table, same_table)["identical"] is True
    assert compare_releases.compare_tables(old_table, other_table)["different_per_column"] == {"flag": 1}


def test_variable_length_cells_are_compared_element_by_element():
    old_cell = numpy.empty(2, dtype=object)
    old_cell[0] = numpy.array([True, False])
    old_cell[1] = numpy.array([True])
    same_cell = numpy.empty(2, dtype=object)
    same_cell[0] = numpy.array([True, False])
    same_cell[1] = numpy.array([True])
    other_cell = numpy.empty(2, dtype=object)
    other_cell[0] = numpy.array([True, False])
    other_cell[1] = numpy.array([True, True])  # another length
    assert compare_releases.cells_are_equal(old_cell, same_cell) is True
    assert compare_releases.cells_are_equal(old_cell, other_cell) is False


# ----- the stores -----


def test_main_on_two_equal_stores_finds_no_difference_and_writes_nothing(tmp_path, capsys):
    data_root, _old_store, _new_store = _two_stores(tmp_path, _example_table(), _example_table())
    checksums_before = _checksums_of_tree(data_root)

    return_code = compare_releases.main(["--data-root", str(data_root)])

    printed = capsys.readouterr().out
    assert return_code == 0
    assert "targets: DR4_RC3 against DR4" in printed
    assert "files of DR4_RC3 checked against their recorded SHA-256: 1, missing 0, changed 0" in printed
    assert f"source {SOURCE_ID}: identical (rows 4 and 4, cells compared 12)" in printed
    assert printed.rstrip().endswith("no difference in 1 compared tables")
    assert _checksums_of_tree(data_root) == checksums_before


def test_main_reports_a_changed_value_with_exit_code_1(tmp_path, capsys):
    new_table = _example_table()
    new_table["value"][0] = 5.0
    data_root, _old_store, _new_store = _two_stores(tmp_path, _example_table(), new_table)

    return_code = compare_releases.main(["targets", "--data-root", str(data_root)])

    printed = capsys.readouterr().out
    assert return_code == 1
    assert "DIFFERENT (rows 4 and 4, cells compared 12, cells different 1)" in printed
    assert "different cells in value: 1" in printed


def test_main_compares_one_source_by_default_and_all_with_every_source(tmp_path, capsys):
    data_root, old_store, new_store = _two_stores(tmp_path, _example_table(), _example_table())
    changed_table = _example_table()
    changed_table["value"][0] = 5.0
    _put_table(old_store, _example_table(), OTHER_SOURCE_ID, tmp_path, "old")
    _put_table(new_store, changed_table, OTHER_SOURCE_ID, tmp_path, "new")

    # the lowest identifier only: its tables are equal
    assert compare_releases.main(["--data-root", str(data_root)]) == 0
    printed = capsys.readouterr().out
    assert "present in both for 2 sources" in printed
    assert str(OTHER_SOURCE_ID) not in printed

    # every source: the second one differs
    assert compare_releases.main(["--data-root", str(data_root), "--every-source"]) == 1
    assert f"source {OTHER_SOURCE_ID}: DIFFERENT" in capsys.readouterr().out


def test_a_product_absent_in_one_release_and_present_in_the_other_is_a_difference(tmp_path, capsys):
    data_root, _old_store, new_store = _two_stores(tmp_path, _example_table(), _example_table())
    new_store.put_absent("epoch_rv_single", SOURCE_ID, "no_file")

    return_code = compare_releases.main(["--data-root", str(data_root)])

    printed = capsys.readouterr().out
    assert return_code == 1
    assert "epoch_rv_single: present in both for 0 sources; another status in the two releases for 1" in printed


def test_a_changed_old_file_is_found_by_its_checksum(tmp_path, capsys):
    data_root, old_store, _new_store = _two_stores(tmp_path, _example_table(), _example_table())
    entry = old_store.current_entry(PRODUCT, SOURCE_ID)
    stored_path = old_store.source_directory(SOURCE_ID) / entry["file"]
    with open(stored_path, "ab") as handle:
        handle.write(b"x")

    checksums = compare_releases.check_recorded_checksums(old_store)

    assert checksums["checked"] == 1
    assert checksums["missing"] == []
    assert checksums["changed"] == [stored_path.resolve()]


def test_a_missing_old_file_is_reported(tmp_path):
    _data_root, old_store, _new_store = _two_stores(tmp_path, _example_table(), _example_table())
    entry = old_store.current_entry(PRODUCT, SOURCE_ID)
    stored_path = old_store.source_directory(SOURCE_ID) / entry["file"]
    stored_path.unlink()

    checksums = compare_releases.check_recorded_checksums(old_store)

    assert checksums["missing"] == [stored_path.resolve()]
    assert checksums["changed"] == []


def test_a_collection_without_the_new_folder_is_not_compared(tmp_path, capsys):
    data_root = tmp_path / "root"
    old_store = Store(data_root, "targets", "DR4_RC3")
    _put_table(old_store, _example_table(), SOURCE_ID, tmp_path, "old")

    return_code = compare_releases.main(["--data-root", str(data_root)])

    printed = capsys.readouterr().out
    assert return_code == 2
    assert "targets: no folder DR4: not compared" in printed
    assert "nothing to compare" in printed


def test_catalogue_results_of_the_same_name_are_compared(tmp_path, capsys):
    data_root, old_store, new_store = _two_stores(tmp_path, _example_table(), _example_table())
    old_file = tmp_path / "old_catalogue.fits"
    new_file = tmp_path / "new_catalogue.fits"
    _example_table().write(old_file, format="fits")
    changed_table = _example_table()
    changed_table["value"][3] = 9.0
    changed_table.write(new_file, format="fits")
    old_store.put_catalogue("gaia_source", old_file)
    new_store.put_catalogue("gaia_source", new_file)
    old_store.put_catalogue("only_old", old_file)

    return_code = compare_releases.main(["--data-root", str(data_root)])

    printed = capsys.readouterr().out
    assert return_code == 1
    assert "catalogue results: 2 old, 1 new, 1 under the same name" in printed
    assert "gaia_source: DIFFERENT (rows 4 and 4, cells compared 12, cells different 1)" in printed


def test_two_folders_with_nothing_in_common_are_not_called_equal(tmp_path, capsys):
    data_root = tmp_path / "root"
    old_store = Store(data_root, "targets", "DR4_RC3")
    new_store = Store(data_root, "targets", "DR4")
    _put_table(old_store, _example_table(), SOURCE_ID, tmp_path, "old")
    _put_table(new_store, _example_table(), OTHER_SOURCE_ID, tmp_path, "new")

    return_code = compare_releases.main(["--data-root", str(data_root)])

    printed = capsys.readouterr().out
    assert return_code == 2
    assert "no table is in both releases: nothing was compared" in printed
    assert "no difference" not in printed
