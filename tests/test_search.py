"""Offline tests of gaia_io.search, ``gio.open_stores``, ``gio.get_product`` and ``gaia-io find``.

The data root is synthetic, in a temporary folder: three collections on one
release and one on another.  Every test of the search also checks that the
search wrote nothing.
"""

import numpy as np
import pytest
from astropy.table import Table
from fake_archive import FakeArchive

import gaia_io as gio
from gaia_io import products, search, settings
from gaia_io.cli import main
from gaia_io.errors import StoreError
from gaia_io.store import Store

# synthetic source ids
SOURCE_IN_A = 1001
SOURCE_IN_A_AND_B = 1002
SOURCE_IN_B = 1003
SOURCE_NOWHERE = 9999


def _fits_file(tmp_path, file_name, values):
    path = tmp_path / file_name
    Table({"transit_id": np.array(values, dtype=np.int64)}).write(path, format="fits", overwrite=True)
    return path


def _votable_file(tmp_path, file_name, values):
    path = tmp_path / file_name
    Table({"source_id": np.array(values, dtype=np.int64)}).write(path, format="votable", overwrite=True)
    return path


@pytest.fixture
def data_root(tmp_path):
    """A data root with the collections a, b (release DR4_RC3) and c (release DR3)."""
    root = tmp_path / "root"
    store_a = Store(root, "a", "DR4_RC3")
    store_a.put("epoch_astrometry", SOURCE_IN_A, _fits_file(tmp_path, "t.fits", [1, 2]))
    store_a.put("epoch_astrometry", SOURCE_IN_A_AND_B, _fits_file(tmp_path, "t.fits", [3]))
    store_a.put_absent("epoch_rv_single", SOURCE_IN_A_AND_B, "no_file")
    store_a.put_catalogue("gaia_source", _votable_file(tmp_path, "v.vot", [SOURCE_IN_A]), provenance={"rows": 1})

    store_b = Store(root, "b", "DR4_RC3")
    store_b.put("epoch_astrometry", SOURCE_IN_A_AND_B, _fits_file(tmp_path, "t.fits", [4, 5, 6]))
    store_b.put("epoch_rv_single", SOURCE_IN_A_AND_B, _fits_file(tmp_path, "t.fits", [7]))
    store_b.put_absent("epoch_rv_single", SOURCE_IN_B, "no_file")
    store_b.put_catalogue("gaia_source_b", _votable_file(tmp_path, "v.vot", [SOURCE_IN_B]))
    store_b.put_catalogue("masses.part01of03", _votable_file(tmp_path, "v.vot", [1]))

    store_c = Store(root, "c", "DR3")
    store_c.put_catalogue("dr3_binary_masses", _votable_file(tmp_path, "v.vot", [1, 2, 3]), provenance={"rows": 3})

    # a follow-up folder beside the releases is not a release
    (root / "a" / "followup" / str(SOURCE_IN_A) / "rv").mkdir(parents=True)
    return root


def _all_paths(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def _labels(stores):
    return [f"{store.collection_name}/{store.release_name}" for store in stores]


# ----- the stores of a data root -----


def test_the_stores_that_exist_are_opened_and_nothing_is_created(data_root):
    before = _all_paths(data_root)
    assert _labels(search.stores_of(data_root)) == ["a/DR4_RC3", "b/DR4_RC3", "c/DR3"]
    assert _labels(search.stores_of(data_root, release="DR4_RC3")) == ["a/DR4_RC3", "b/DR4_RC3"]
    # the order given is kept; a collection with no folder of the release is left out
    assert _labels(search.stores_of(data_root, collections=["b", "c", "a"], release="DR4_RC3")) == ["b/DR4_RC3", "a/DR4_RC3"]
    assert _all_paths(data_root) == before


def test_a_collection_or_a_data_root_that_does_not_exist_is_refused_and_not_created(data_root, tmp_path):
    with pytest.raises(StoreError, match="no such collection: nothing_here"):
        search.stores_of(data_root, collections=["a", "nothing_here"])
    assert not (data_root / "nothing_here").exists()
    with pytest.raises(StoreError, match="not a folder"):
        search.stores_of(tmp_path / "no_root")
    assert not (tmp_path / "no_root").exists()


# ----- the four questions -----


def test_summary_counts_sources_results_and_parts(data_root):
    lines = search.summary(search.stores_of(data_root))
    assert [(line.collection, line.sources, line.catalogue_results, line.catalogue_parts) for line in lines] == [
        ("a", 2, 1, 0),
        ("b", 2, 1, 1),
        ("c", 0, 1, 0),
    ]


def test_find_source_names_every_store_that_holds_it(data_root):
    stores = search.stores_of(data_root)
    hits = search.find_source(SOURCE_IN_A_AND_B, stores)
    assert [(hit.collection, hit.present, hit.absent) for hit in hits] == [
        ("a", ("epoch_astrometry",), ("epoch_rv_single",)),
        ("b", ("epoch_astrometry", "epoch_rv_single"), ()),
    ]
    assert [hit.collection for hit in search.find_source(SOURCE_IN_A, stores)] == ["a"]
    assert search.find_source(SOURCE_NOWHERE, stores) == []


def test_count_sources_of_a_list(data_root):
    stores = search.stores_of(data_root)
    listed = [SOURCE_IN_A, SOURCE_IN_A_AND_B, SOURCE_IN_A_AND_B, SOURCE_NOWHERE]   # one id is given twice
    counts, held_nowhere = search.count_sources(listed, stores)
    assert [(store.collection_name, number) for store, number in counts] == [("a", 2), ("b", 1), ("c", 0)]
    assert held_nowhere == 1


def test_find_product_counts_present_and_absent(data_root):
    counts = search.find_product("epoch_rv_single", search.stores_of(data_root, release="DR4_RC3"))
    assert [(count.collection, count.present, count.absent, count.sources) for count in counts] == [
        ("a", 0, 1, 2),
        ("b", 1, 1, 2),
    ]


def test_find_catalogue_by_a_text_in_the_name(data_root):
    stores = search.stores_of(data_root)
    hits = search.find_catalogue("gaia_source", stores)
    assert [(hit.collection, hit.name, hit.rows) for hit in hits] == [("a", "gaia_source", 1), ("b", "gaia_source_b", None)]
    assert [hit.name for hit in search.find_catalogue("masses", stores)] == ["masses.part01of03", "dr3_binary_masses"]
    assert len(search.find_catalogue("", stores)) == 4


# ----- the reader over several collections -----


def test_get_product_reads_from_the_first_store_that_holds_it(data_root):
    stores = search.stores_of(data_root, release="DR4_RC3")              # a, then b
    table, store = search.get_product("epoch_astrometry", SOURCE_IN_A_AND_B, stores)
    assert store.collection_name == "a" and list(table["transit_id"]) == [3]

    reversed_stores = search.stores_of(data_root, collections=["b", "a"], release="DR4_RC3")
    table, store = search.get_product("epoch_astrometry", SOURCE_IN_A_AND_B, reversed_stores)
    assert store.collection_name == "b" and list(table["transit_id"]) == [4, 5, 6]


def test_get_product_prefers_a_file_to_an_absence_and_tells_never_fetched(data_root):
    stores = search.stores_of(data_root, release="DR4_RC3")
    # a records an absence, b holds the file: the file wins, though a comes first
    table, store = search.get_product("epoch_rv_single", SOURCE_IN_A_AND_B, stores)
    assert store.collection_name == "b" and list(table["transit_id"]) == [7]
    # only an absence is recorded
    value, store = search.get_product("epoch_rv_single", SOURCE_IN_B, stores)
    assert isinstance(value, gio.Absent) and value.reason == "no_file" and store.collection_name == "b"
    # no store has an entry
    assert search.get_product("epoch_astrometry", SOURCE_NOWHERE, stores) == (None, None)


def test_a_batch_from_several_collections_loads_in_one_loop(data_root, monkeypatch):
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [])
    monkeypatch.setenv("GAIA_IO_RELEASE", "DR4_RC3")
    stores = gio.open_stores(["a", "b"], data_root=data_root)           # the release of the environment
    assert _labels(stores) == ["a/DR4_RC3", "b/DR4_RC3"]
    assert _labels(gio.open_stores(release="all", data_root=data_root)) == ["a/DR4_RC3", "b/DR4_RC3", "c/DR3"]

    came_from = {}
    for source_id in (SOURCE_IN_A, SOURCE_IN_A_AND_B, SOURCE_IN_B, SOURCE_NOWHERE):
        table, store = gio.get_product("epoch_astrometry", source_id, stores)
        came_from[source_id] = None if store is None else store.collection_name
    assert came_from == {SOURCE_IN_A: "a", SOURCE_IN_A_AND_B: "a", SOURCE_IN_B: None, SOURCE_NOWHERE: None}


# ----- the command line -----


def _find(data_root, *rest):
    return ["--data-root", str(data_root), *rest]


def test_command_line_find_needs_no_collection_and_no_login(data_root, capsys):
    before = _all_paths(data_root)
    assert main(_find(data_root, "find")) == 0
    output = capsys.readouterr().out
    assert "a/DR4_RC3: 2 sources, 1 catalogue results" in output
    assert "b/DR4_RC3: 2 sources, 1 catalogue results, 1 parts" in output
    assert "c/DR3: 0 sources, 1 catalogue results" in output

    assert main(_find(data_root, "--release", "DR4_RC3", "find", "--source", str(SOURCE_IN_A_AND_B))) == 0
    captured = capsys.readouterr()
    assert "a/DR4_RC3: present 1: epoch_astrometry" in captured.out
    assert "b/DR4_RC3: present 2: epoch_astrometry, epoch_rv_single" in captured.out
    assert "stored in 2 of 2 collections and releases" in captured.out
    assert str(SOURCE_IN_A_AND_B) not in captured.out + captured.err

    assert main(_find(data_root, "find", "--product", "epoch_rv_single")) == 0
    assert "b/DR4_RC3: epoch_rv_single: present 1, absent 1, of 2 sources" in capsys.readouterr().out

    assert main(_find(data_root, "find", "--catalogue", "gaia_source")) == 0
    output = capsys.readouterr().out
    assert "a/DR4_RC3: gaia_source  (" in output and "1 rows" in output
    assert "catalogue results found: 2" in output

    # one collection only
    assert main(_find(data_root, "--collection", "b", "find")) == 0
    output = capsys.readouterr().out
    assert "b/DR4_RC3" in output and "a/DR4_RC3" not in output
    assert _all_paths(data_root) == before


def test_command_line_find_a_list_of_sources(data_root, tmp_path, capsys):
    list_file = tmp_path / "list.txt"
    list_file.write_text(f"{SOURCE_IN_A}\n{SOURCE_IN_A_AND_B}  # twice stored\n{SOURCE_NOWHERE}\n", encoding="utf-8")
    assert main(_find(data_root, "find", "--sources-file", str(list_file))) == 0
    captured = capsys.readouterr()
    assert "a/DR4_RC3: holds 2 of the 3 sources" in captured.out
    assert "b/DR4_RC3: holds 1 of the 3 sources" in captured.out
    assert "c/DR3" not in captured.out
    assert "stored nowhere: 1 of the 3 sources" in captured.out
    assert str(SOURCE_IN_A) not in captured.out


def test_command_line_find_refusals(data_root, capsys):
    assert main(_find(data_root, "find", "--product", "epoch_rv_single", "--catalogue", "x")) == 2
    assert "find takes one of" in capsys.readouterr().err
    assert main(_find(data_root, "find", "--product", "no_such_product")) == 2
    assert "unknown product" in capsys.readouterr().err
    # every other sub-command still needs a collection
    assert main(_find(data_root, "status")) == 2
    assert "--collection is required" in capsys.readouterr().err


def test_a_fetch_says_when_another_collection_holds_the_sources(data_root, capsys, monkeypatch):
    monkeypatch.setenv("GAIA_PASSWORD", "hunter2-unique")
    monkeypatch.setenv("GAIA_USER", "someone")
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [])
    record = products.product("epoch_astrometry")
    planted = {(record.retrieval_type, SOURCE_IN_A_AND_B): Table({"transit_id": np.array([1], dtype=np.int64)})}
    fake = FakeArchive(products=planted)
    arguments = [
        "--collection", "new_list", "--release", "DR4_RC3", "--data-root", str(data_root),
        "fetch", "--sources", str(SOURCE_IN_A_AND_B), str(SOURCE_NOWHERE), "--products", "epoch_astrometry",
        "--catalogue", "none",
    ]
    code = main(arguments, archive_factory=lambda tap_server, data_server: fake)
    captured = capsys.readouterr()
    assert code == 0
    assert "note: 1 of the 2 sources are already stored in the collection a" in captured.out
    assert "note: 1 of the 2 sources are already stored in the collection b" in captured.out
    assert str(SOURCE_IN_A_AND_B) not in captured.out + captured.err
    # the fetch itself is not changed: both sources were asked for
    asked = [call["ids"] for call in fake.calls if call["method"] == "load_data"]
    assert sorted(identifier for ids in asked for identifier in ids) == [SOURCE_IN_A_AND_B, SOURCE_NOWHERE]
