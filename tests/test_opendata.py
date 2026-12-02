"""Offline tests of gaia_io.opendata (the open-data examples).

The zip is synthetic: a small VOTable of two made-up sources, written here.
The packaged specification and the packaged text files are checked without
any download.
"""

import hashlib
import importlib.resources
import zipfile

import numpy as np
import pytest
from astropy.time import Time

from gaia_io import followup, opendata
from gaia_io.cli import main
from gaia_io.errors import ArchiveError, SpecificationError
from gaia_io.store import Store

RELEASE = "DR4_RC3"
MEMBER = "table.xml"
ZIP_NAME = "open.zip"
FIRST_SOURCE = 1001
SECOND_SOURCE = 1002

# Two rows of source 1001 and one row of source 1002.  The cells of
# used_flags of the second row are all false: the case that a writer of raw
# 1/0 bytes loses.  The last cell of offsets has an empty element.
VOTABLE_TEXT = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<RESOURCE>
<TABLE>
<FIELD name="source_id" datatype="long"/>
<FIELD name="transit_id" datatype="long"/>
<FIELD name="ra0" datatype="double" unit="deg"/>
<FIELD name="multipeak" datatype="boolean"/>
<FIELD name="obs_time" datatype="long" arraysize="*" unit="ns"/>
<FIELD name="offsets" datatype="float" arraysize="*" unit="mas"/>
<FIELD name="used_flags" datatype="boolean" arraysize="*"/>
<FIELD name="nothing" datatype="double" arraysize="*" unit="mas"/>
<DATA>
<TABLEDATA>
<TR><TD>1001</TD><TD>11</TD><TD>10.5</TD><TD>T</TD><TD>100 200 300</TD><TD>1.5 2.5 3.5</TD><TD>F T T</TD><TD></TD></TR>
<TR><TD>1002</TD><TD>21</TD><TD>20.5</TD><TD>F</TD><TD>700 800 900</TD><TD>7.5 8.5 9.5</TD><TD>T T F</TD><TD></TD></TR>
<TR><TD>1001</TD><TD>12</TD><TD>10.5</TD><TD>F</TD><TD>400 500 600</TD><TD>4.5 5.5 NaN</TD><TD>F F F</TD><TD></TD></TR>
</TABLEDATA>
</DATA>
</TABLE>
</RESOURCE>
</VOTABLE>
"""


# ----- helpers -----


def _make_zip(folder, text=VOTABLE_TEXT):
    """Write the synthetic zip; return (path, sha256)."""
    zip_path = folder / ZIP_NAME
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(MEMBER, text)
    return zip_path, hashlib.sha256(zip_path.read_bytes()).hexdigest()


def _spec(sha256, recipes=()):
    """A specification of the two made-up sources and the synthetic zip."""
    astrometry = opendata.AstrometryRecord(
        product="epoch_astrometry",
        page="https://example.invalid/page",
        url="https://example.invalid/" + ZIP_NAME,
        sha256=sha256,
        member=MEMBER,
        data_release="synthetic",
    )
    return opendata.OpenDataSpecification(
        collection="c",
        release=RELEASE,
        astrometry=astrometry,
        sources={FIRST_SOURCE: "first", SECOND_SOURCE: ""},
        recipes=tuple(recipes),
    )


def _store(tmp_path):
    return Store(tmp_path / "root", "c", RELEASE)


def _refuse_download(url, target_path):
    raise AssertionError("a download was tried")


# ----- the astrometry -----


def test_setup_astrometry_stores_one_table_per_source(tmp_path):
    zip_path, checksum = _make_zip(tmp_path)
    store = _store(tmp_path)
    report = opendata.setup_astrometry(store, zip_file=zip_path, download=_refuse_download, spec=_spec(checksum))
    assert report == ((FIRST_SOURCE, opendata.STORED), (SECOND_SOURCE, opendata.STORED))

    first = store.get("epoch_astrometry", FIRST_SOURCE)
    assert list(first["transit_id"]) == [11, 12]
    assert first["ra0"].unit == "deg"
    assert first["offsets"].unit == "mas"
    assert first["obs_time"].unit == "ns"
    assert list(first["multipeak"]) == [True, False]
    assert list(first["obs_time"][1]) == [400, 500, 600]
    assert np.asarray(first["obs_time"][0]).dtype == np.int64
    assert np.asarray(first["offsets"][0]).dtype == np.float32
    np.testing.assert_array_equal(first["offsets"][0], [1.5, 2.5, 3.5])
    assert np.isnan(first["offsets"][1][2])
    assert len(first["nothing"][0]) == 0

    second = store.get("epoch_astrometry", SECOND_SOURCE)
    assert list(second["transit_id"]) == [21]
    assert list(second["obs_time"][0]) == [700, 800, 900]


def test_logical_cells_keep_their_values_also_when_all_false(tmp_path):
    zip_path, checksum = _make_zip(tmp_path)
    store = _store(tmp_path)
    opendata.setup_astrometry(store, zip_file=zip_path, spec=_spec(checksum))
    first = store.get("epoch_astrometry", FIRST_SOURCE)
    for cell, expected in zip(first["used_flags"], ([False, True, True], [False, False, False])):
        assert not np.ma.is_masked(cell)
        assert list(np.asarray(cell)) == expected


def test_the_zip_is_kept_once_and_the_manifest_tells_the_origin(tmp_path):
    zip_path, checksum = _make_zip(tmp_path)
    store = _store(tmp_path)
    opendata.setup_astrometry(store, zip_file=zip_path, spec=_spec(checksum))
    kept = list((tmp_path / "root" / "c" / RELEASE / "_served_groups").iterdir())
    assert [path.name for path in kept] == [ZIP_NAME]
    assert kept[0].read_bytes() == zip_path.read_bytes()
    for source_id in (FIRST_SOURCE, SECOND_SOURCE):
        entry = store.current_entry("epoch_astrometry", source_id)
        assert entry["served_sha256"] == checksum
        assert entry["served_member"] == MEMBER
        assert entry["split_from_group"] is True
        assert entry["provenance"]["data_server"].endswith(ZIP_NAME)
        assert entry["provenance"]["data_release"] == "synthetic"


def test_second_run_downloads_nothing_and_stores_nothing(tmp_path):
    zip_path, checksum = _make_zip(tmp_path)
    store = _store(tmp_path)
    spec = _spec(checksum)
    opendata.setup_astrometry(store, zip_file=zip_path, spec=spec)
    before = sorted(path.name for path in store.source_directory(FIRST_SOURCE).iterdir())
    report = opendata.setup_astrometry(store, download=_refuse_download, spec=spec)
    assert report == ((FIRST_SOURCE, opendata.ALREADY_THERE), (SECOND_SOURCE, opendata.ALREADY_THERE))
    assert sorted(path.name for path in store.source_directory(FIRST_SOURCE).iterdir()) == before


def test_one_source_first_then_the_rest(tmp_path):
    zip_path, checksum = _make_zip(tmp_path)
    store = _store(tmp_path)
    spec = _spec(checksum)
    assert opendata.setup_astrometry(store, [SECOND_SOURCE], zip_file=zip_path, spec=spec) == (
        (SECOND_SOURCE, opendata.STORED),
    )
    assert store.get("epoch_astrometry", FIRST_SOURCE) is None
    assert opendata.setup_astrometry(store, zip_file=zip_path, spec=spec) == (
        (FIRST_SOURCE, opendata.STORED),
        (SECOND_SOURCE, opendata.ALREADY_THERE),
    )


def test_the_download_function_is_called_with_the_address(tmp_path):
    zip_path, checksum = _make_zip(tmp_path)
    calls = []

    def copy_as_download(url, target_path):
        calls.append(url)
        target_path.write_bytes(zip_path.read_bytes())

    store = _store(tmp_path)
    opendata.setup_astrometry(store, download=copy_as_download, spec=_spec(checksum))
    assert calls == ["https://example.invalid/" + ZIP_NAME]
    assert store.has("epoch_astrometry", FIRST_SOURCE)


def test_wrong_checksum_stores_nothing(tmp_path):
    zip_path, _checksum = _make_zip(tmp_path)
    store = _store(tmp_path)
    with pytest.raises(ArchiveError, match="checksum"):
        opendata.setup_astrometry(store, zip_file=zip_path, spec=_spec("0" * 64))
    assert not store.has("epoch_astrometry", FIRST_SOURCE)
    assert not (tmp_path / "root" / "c" / RELEASE / "_served_groups").exists()


def test_refusals(tmp_path):
    zip_path, checksum = _make_zip(tmp_path)
    store = _store(tmp_path)
    spec = _spec(checksum)
    with pytest.raises(ValueError, match="not one of the open-data sources"):
        opendata.setup_astrometry(store, [9999], zip_file=zip_path, spec=spec)
    with pytest.raises(ValueError, match="zip_file"):
        opendata.setup_astrometry(store, zip_file=tmp_path / "absent.zip", spec=spec)
    other_member = opendata.AstrometryRecord(
        product="epoch_astrometry", page="p", url="https://example.invalid/" + ZIP_NAME,
        sha256=checksum, member="other.xml", data_release="synthetic",
    )
    other_spec = opendata.OpenDataSpecification("c", RELEASE, other_member, spec.sources, ())
    with pytest.raises(ArchiveError, match="expected table"):
        opendata.setup_astrometry(store, zip_file=zip_path, spec=other_spec)
    assert not store.has("epoch_astrometry", FIRST_SOURCE)
    assert not (tmp_path / "root" / "c" / RELEASE / "_served_groups").exists()


def test_empty_integer_cell_is_refused(tmp_path):
    text = VOTABLE_TEXT.replace("<TD>100 200 300</TD>", "<TD>100 200 300</TD>".replace("11", "11")).replace(
        '<FIELD name="transit_id" datatype="long"/>', '<FIELD name="transit_id" datatype="long"><VALUES null="-1"/></FIELD>'
    ).replace("<TD>11</TD>", "<TD>-1</TD>")
    zip_path, checksum = _make_zip(tmp_path, text)
    with pytest.raises(SpecificationError, match="empty cell"):
        opendata.setup_astrometry(_store(tmp_path), zip_file=zip_path, spec=_spec(checksum))


# ----- the packaged specification and its recipes -----


def test_packaged_specification_names_the_public_sources_only():
    spec = opendata.specification()
    public_text = (importlib.resources.files("gaia_io").parent.parent / "tests" / "PUBLIC_SOURCES.md").read_text()
    assert len(spec.sources) == 12
    for source_id in spec.sources:
        assert f"`{source_id}`" in public_text
    assert spec.collection == "open_prerelease"
    assert len(spec.astrometry.sha256) == 64


def _failing_download(url, target_path):
    raise ArchiveError(opendata.DOWNLOAD_MESSAGE)


def test_every_packaged_file_reads_with_its_recipe_and_stores_once(tmp_path):
    spec = opendata.specification()
    store = _store(tmp_path)
    report = opendata.setup_followup(store, download=_failing_download, spec=spec)
    assert len(report) == len(spec.recipes) > 0
    packaged_recipes = [recipe for recipe in spec.recipes if recipe.url == ""]
    assert packaged_recipes
    for recipe, (_source, _dataset, status) in zip(spec.recipes, report):
        if recipe.url == "":
            assert status == opendata.STORED
        else:
            assert status == opendata.FAILED
    for recipe in packaged_recipes:
        table = followup.get_rv(store, recipe.source_id)
        rows = table[table["dataset"] == recipe.dataset]
        assert len(rows) > 0
        assert set(rows["time_reference"]) == {recipe.keywords["time_reference"]}
        original = tmp_path / "root" / "c" / "followup" / str(recipe.source_id) / "original" / recipe.dataset
        packaged = importlib.resources.files("gaia_io") / opendata.TABLES_FOLDER / recipe.file
        assert (original / recipe.file).read_bytes() == packaged.read_bytes()

    second = opendata.setup_followup(store, download=_failing_download, spec=spec)
    for recipe, (_source, _dataset, status) in zip(spec.recipes, second):
        if recipe.url == "":
            assert status == opendata.ALREADY_THERE


# A file as a journal would serve it: m/s, one instrument per row.
DOWNLOADED_TEXT = "time rv rv_error instrument\n2460000.5 1500.0 10.0 A\n2460001.5 -500.0 20.0 B\n"


def _download_recipe(sha256):
    return opendata.FollowupRecipe(
        file="served.txt",
        url="https://example.invalid/served.txt",
        sha256=sha256,
        source_id=FIRST_SOURCE,
        dataset="paper2025",
        origin="synthetic",
        column_map={"time": "time", "rv": "rv", "rv_error": "rv_error", "instrument": "instrument"},
        keywords={
            "time_reference": "bjd_tdb", "time_format": "jd", "rv_unit": "m/s", "rv_reference": "barycentric",
            "source_id_release": "DR4", "reference": "", "notes": "", "dataset": "paper2025", "source_id": FIRST_SOURCE,
        },
    )


def _serve_text(url, target_path):
    target_path.write_text(DOWNLOADED_TEXT)


def test_downloaded_recipe_is_checked_stored_and_not_downloaded_again(tmp_path):
    checksum = hashlib.sha256(DOWNLOADED_TEXT.encode()).hexdigest()
    spec = _spec("0" * 64, [_download_recipe(checksum)])
    store = _store(tmp_path)
    assert opendata.setup_followup(store, download=_serve_text, spec=spec) == (
        (FIRST_SOURCE, "paper2025", opendata.STORED),
    )
    table = followup.get_rv(store, FIRST_SOURCE)
    np.testing.assert_allclose(np.asarray(table["rv"]), [1.5, -0.5])  # m/s -> km/s by astropy
    assert table["rv"].unit == "km / s"
    original = tmp_path / "root" / "c" / "followup" / str(FIRST_SOURCE) / "original" / "paper2025" / "served.txt"
    assert original.read_text() == DOWNLOADED_TEXT
    assert opendata.setup_followup(store, download=_refuse_download, spec=spec) == (
        (FIRST_SOURCE, "paper2025", opendata.ALREADY_THERE),
    )


def test_failed_download_or_wrong_file_is_reported_and_tried_again(tmp_path):
    checksum = hashlib.sha256(DOWNLOADED_TEXT.encode()).hexdigest()
    store = _store(tmp_path)
    failed = ((FIRST_SOURCE, "paper2025", opendata.FAILED),)
    # the download fails
    spec = _spec("0" * 64, [_download_recipe(checksum)])
    assert opendata.setup_followup(store, download=_failing_download, spec=spec) == failed
    # the served file is not the recorded one
    wrong_spec = _spec("0" * 64, [_download_recipe("1" * 64)])
    assert opendata.setup_followup(store, download=_serve_text, spec=wrong_spec) == failed
    assert followup.get_rv(store, FIRST_SOURCE) is None
    # a later run stores it
    assert opendata.setup_followup(store, download=_serve_text, spec=spec)[0][2] == opendata.STORED


def test_recipes_of_one_source_only(tmp_path):
    spec = opendata.specification()
    without_recipe = [source_id for source_id in spec.sources if source_id not in {r.source_id for r in spec.recipes}]
    assert opendata.setup_followup(_store(tmp_path), [without_recipe[0]], spec=spec) == ()


def test_load_specification_refusals(tmp_path):
    packaged = importlib.resources.files("gaia_io") / "specs" / "opendata.toml"
    good_text = packaged.read_text()
    path = tmp_path / "spec.toml"
    for old, new in (
        ('release = "DR4"', 'release = "DR4"\nextra = 1'),
        ('member = "GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml"\n', ""),
        ("source_id = 2309425390592896", "source_id = 2237987199365376"),
        ('file = "bh3_ground_rvs_panuzzo2024_table6.txt"', 'file = "../x.txt"'),
        ('file = "bh3_ground_rvs_panuzzo2024_table6.txt"\nurl = ""', 'file = "bh3_ground_rvs_panuzzo2024_table6.txt"\nurl = "https://example.invalid/x"'),
    ):
        assert old in good_text
        path.write_text(good_text.replace(old, new, 1))
        with pytest.raises(SpecificationError, match="open-data specification"):
            opendata.load_specification(path)
    with pytest.raises(SpecificationError, match="cannot be read"):
        opendata.load_specification(tmp_path / "absent.toml")


def test_report_counts():
    report = opendata.OpenDataReport(
        astrometry=((1, opendata.STORED), (2, opendata.ALREADY_THERE)),
        followup=((1, "d", opendata.ALREADY_THERE), (2, "e", opendata.FAILED)),
    )
    assert report.counts() == {
        "astrometry_stored": 1,
        "astrometry_already_there": 1,
        "followup_stored": 0,
        "followup_already_there": 1,
        "followup_failed": 1,
    }
    assert not report.changed_nothing()
    held = opendata.OpenDataReport(astrometry=((1, opendata.ALREADY_THERE),), followup=((1, "d", opendata.FAILED),))
    assert not held.changed_nothing()


# ----- the time reference of Gaia's observation times -----


def test_jd_tcb_is_changed_to_tdb_by_astropy():
    given = np.array([2457010.096166, 2458000.5])
    table = followup.rv_table(
        given, [1.0, 2.0], [0.1, 0.1], time_reference="jd_tcb", instrument="Gaia_RVS",
        dataset="d", source_id=1, source_id_release="DR4",
    )
    expected = Time(given, format="jd", scale="tcb").tdb.jd
    np.testing.assert_allclose(np.asarray(table["bjd_tdb"]), expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(np.asarray(table["time_given"]), given)
    # TCB runs ahead of TDB: about 19 s in 2015
    difference_s = (given - np.asarray(table["bjd_tdb"])) * 86400.0
    assert np.all((difference_s > 15.0) & (difference_s < 25.0))


# ----- the command line -----


def test_command_line_needs_no_session(tmp_path, capsys, monkeypatch):
    zip_path, checksum = _make_zip(tmp_path)
    recipes = opendata.specification().recipes
    monkeypatch.setattr(opendata, "specification", lambda: _spec(checksum, ()))
    arguments = ["--collection", "c", "--data-root", str(tmp_path / "root"), "open-data", "--zip-file", str(zip_path)]

    def no_archive():
        raise AssertionError("a session was opened")

    assert main(arguments, archive_factory=no_archive) == 0
    first_output = capsys.readouterr().out
    assert "astrometry: stored 2, already there 0" in first_output
    assert str(FIRST_SOURCE) not in first_output

    assert main(["--verbose"] + arguments, archive_factory=no_archive) == 0
    second_output = capsys.readouterr().out
    assert "astrometry: stored 0, already there 2" in second_output
    assert "nothing was stored" in second_output
    assert f"astrometry {FIRST_SOURCE}: already there" in second_output
    assert recipes  # the packaged recipes exist; they are not run with the synthetic sources


def test_the_packaged_open_data_release_is_the_default_release():
    # a call with no release name must find the data that `open-data` stores
    from gaia_io import products

    assert opendata.specification().release == products.default_release_name()
