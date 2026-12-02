"""Offline tests of gaia_io.followup.rv_table: synthetic data, source id 0."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from astropy import units
from astropy.table import Column, Table, vstack
from astropy.time import Time

import gaia_io
from gaia_io import followup
from gaia_io.errors import SpecificationError, StoreError
from gaia_io.store import Store

BASE_JD = 2460700.0


def make_table(**changes):
    """Call rv_table with good arguments; each test changes some of them."""
    arguments = {
        "time": BASE_JD + np.array([0.0, 1.5, 3.25]),
        "rv": np.array([1000.0, -2500.0, 400.0]),
        "rv_error": np.array([10.0, 12.0, 8.0]),
        "time_reference": "bjd_utc",
        "instrument": "spec_a",
        "dataset": "run1",
        "source_id": 0,
        "source_id_release": "DR3",
        "rv_unit": "m/s",
    }
    arguments.update(changes)
    return followup.rv_table(**arguments)


def test_acceptance_ms_and_bjd_utc():
    given_rv = np.array([1000.0, -2500.0, 400.0])
    table = make_table(rv=given_rv)
    expected = units.Quantity(given_rv, "m/s").to("km/s").value
    assert np.allclose(table["rv"], expected, rtol=0, atol=1e-12)
    assert table["rv"].unit == units.Unit("km/s")
    difference = units.Quantity(table["bjd_tdb"] - table["time_given"], "d").to("s")
    assert np.allclose(difference.value, 69.184, atol=0.01)
    expected_tdb = Time(table["time_given"], format="jd", scale="utc").tdb.jd
    assert np.allclose(table["bjd_tdb"], expected_tdb, rtol=0, atol=1e-9)


def test_rv_error_converted_with_rv():
    table = make_table()
    assert np.allclose(table["rv_error"], [0.010, 0.012, 0.008])


def test_bjd_tdb_input_is_kept():
    times = BASE_JD + np.array([0.0, 1.0, 2.0])
    table = make_table(time=times, time_reference="bjd_tdb")
    assert np.allclose(table["bjd_tdb"], times, rtol=0, atol=1e-9)
    assert np.allclose(table["time_given"], times, rtol=0, atol=1e-9)


def test_hjd_utc_same_scale_change_as_bjd_utc():
    first = make_table(time_reference="hjd_utc")
    second = make_table(time_reference="bjd_utc")
    assert np.array_equal(first["bjd_tdb"], second["bjd_tdb"])


def test_mjd_format():
    mjd = np.array([60700.0, 60701.5])
    table = make_table(
        time=mjd, rv=[1.0, 2.0], rv_error=[1.0, 1.0], time_format="mjd", instrument="x"
    )
    expected = Time(mjd, format="mjd", scale="utc").jd
    assert np.allclose(table["time_given"], expected, rtol=0, atol=1e-9)


def test_columns_follow_the_specification():
    spec = followup.specification()
    table = make_table()
    assert isinstance(table, Table)
    assert table.colnames == [record.name for record in spec.columns]
    for record in spec.columns:
        column = table[record.name]
        expected_unit = units.Unit(record.unit) if record.unit else None
        assert column.unit == expected_unit
        if record.dtype == "float64":
            assert column.dtype == np.float64
        elif record.dtype == "bool":
            assert column.dtype == np.bool_
        else:
            assert column.dtype.kind == "U"
            assert all(isinstance(value, str) for value in column)
    assert np.all(table["keep"])


def test_meta_follows_the_specification():
    spec = followup.specification()
    table = make_table(
        rv_reference="heliocentric", reference="Someone 2025", notes="a note",
        source_id=np.int64(0), source_id_release="DR4",
    )
    assert list(table.meta.keys()) == [key for key, _level in spec.metadata]
    assert table.meta["source_id"] == 0
    assert type(table.meta["source_id"]) is int
    assert table.meta["source_id_release"] == "DR4"
    assert table.meta["converter_version"] == gaia_io.__version__
    # what describes the dataset is a column, the same value on every row
    assert list(table["time_reference"]) == ["bjd_utc"] * 3
    assert list(table["rv_reference"]) == ["heliocentric"] * 3
    assert list(table["reference"]) == ["Someone 2025"] * 3
    assert list(table["notes"]) == ["a note"] * 3
    for key in ("time_reference", "rv_reference", "reference", "notes"):
        assert key not in table.meta
    written = datetime.fromisoformat(table.meta["written_utc"])
    assert written.tzinfo is not None


def test_default_offset_group():
    table = make_table()
    assert list(table["offset_group"]) == ["spec_a.run1"] * 3
    assert list(table["dataset"]) == ["run1"] * 3


def test_offset_group_string_and_sequence():
    assert list(make_table(offset_group="shared")["offset_group"]) == ["shared"] * 3
    names = ["g1", "g2", "g1"]
    assert list(make_table(offset_group=names)["offset_group"]) == names


def test_instrument_sequence_with_default_offset_group():
    table = make_table(instrument=["a", "b", "a"])
    assert list(table["instrument"]) == ["a", "b", "a"]
    assert list(table["offset_group"]) == ["a.run1", "b.run1", "a.run1"]


def test_inputs_are_not_modified():
    time = BASE_JD + np.array([0.0, 1.0])
    rv = np.array([5.0, 6.0])
    rv_error = np.array([1.0, 1.0])
    copies = [array.copy() for array in (time, rv, rv_error)]
    make_table(time=time, rv=rv, rv_error=rv_error, instrument=["a", "b"])
    for array, copy in zip((time, rv, rv_error), copies):
        assert np.array_equal(array, copy)


def test_no_time_reference():
    for value in (None, ""):
        with pytest.raises(ValueError, match="time_reference is required"):
            make_table(time_reference=value)


def test_geocentric_or_unknown_time_reference():
    for value in ("jd_utc", "mjd_tdb", "nonsense"):
        with pytest.raises(ValueError, match="geocentric or unknown") as caught:
            make_table(time_reference=value)
        if value != "jd_utc":  # "jd_utc" is a part of the accepted name "bjd_utc"
            assert value not in str(caught.value)
    with pytest.raises(ValueError, match="bjd_tdb, bjd_utc, hjd_utc"):
        make_table(time_reference="jd_utc")


def test_time_format_refused():
    with pytest.raises(ValueError, match="time_format"):
        make_table(time_format="unix")


def test_not_numbers():
    with pytest.raises(ValueError, match="one-dimensional numbers") as caught:
        make_table(rv=["abc", "def", "ghi"])
    assert "abc" not in str(caught.value)
    with pytest.raises(ValueError, match="one-dimensional numbers"):
        make_table(time=[[1.0, 2.0], [3.0, 4.0]])


def test_unequal_lengths():
    with pytest.raises(ValueError, match="same length"):
        make_table(rv=[1.0, 2.0])
    with pytest.raises(ValueError, match="same length"):
        make_table(instrument=["a", "b"])
    with pytest.raises(ValueError, match="same length"):
        make_table(offset_group=["a", "b"])


def test_no_row():
    with pytest.raises(ValueError, match="no row"):
        make_table(time=[], rv=[], rv_error=[])


def test_not_finite():
    for argument in ("time", "rv", "rv_error"):
        values = [BASE_JD, BASE_JD + 1.0, np.nan]
        if argument != "time":
            values = [1.0, 2.0, np.inf]
        with pytest.raises(ValueError, match="finite"):
            make_table(**{argument: values})


def test_not_positive_error():
    for bad in (0.0, -3.0):
        with pytest.raises(ValueError, match="positive") as caught:
            make_table(rv_error=[10.0, bad, 8.0])
        assert "3.0" not in str(caught.value)


def test_time_out_of_range():
    spec = followup.specification()
    bad_time = 1000000.0
    with pytest.raises(ValueError, match="plausible range") as caught:
        make_table(time=[BASE_JD, bad_time, BASE_JD])
    assert str(bad_time) not in str(caught.value)
    assert spec.earliest_time in str(caught.value)
    with pytest.raises(ValueError, match="plausible range"):
        make_table(time=[BASE_JD, 9000000.0, BASE_JD])


def test_bad_dataset():
    with pytest.raises(ValueError, match="dataset must be a plain name") as caught:
        make_table(dataset="bad name!")
    assert "bad name!" not in str(caught.value)
    with pytest.raises(ValueError, match="dataset must be a plain name"):
        make_table(dataset=5)
    with pytest.raises(ValueError, match="dataset must be a plain name"):
        make_table(dataset="run1\n")


def test_bad_rv_unit():
    with pytest.raises(ValueError, match="unit of velocity") as caught:
        make_table(rv_unit="furlongs_per_zzz")
    assert "furlongs" not in str(caught.value)
    with pytest.raises(ValueError, match="unit of velocity"):
        make_table(rv_unit="kg")


def test_bad_references():
    with pytest.raises(ValueError, match="rv_reference") as caught:
        make_table(rv_reference="geocentric")
    assert "geocentric" not in str(caught.value)
    with pytest.raises(ValueError, match="source_id_release") as caught:
        make_table(source_id_release="DR9")
    assert "DR9" not in str(caught.value)


def test_bad_source_id():
    for bad in (-1, True, 1.5, "0", None):
        with pytest.raises(ValueError, match="source_id must be"):
            make_table(source_id=bad)


def test_bad_instrument_and_offset_group():
    for bad in ("", 3, ["a", "", "c"], ["a", 1, "c"]):
        with pytest.raises(ValueError, match="non-empty text"):
            make_table(instrument=bad)
    with pytest.raises(ValueError, match="non-empty text"):
        make_table(offset_group="")
    with pytest.raises(ValueError, match="non-empty text"):
        make_table(offset_group=["a", "", "c"])


def test_non_ascii_text():
    for argument in ("instrument", "offset_group", "reference", "notes"):
        with pytest.raises(ValueError, match="ASCII") as caught:
            make_table(**{argument: "café"})
        assert "caf" not in str(caught.value)
    with pytest.raises(ValueError, match="ASCII"):
        make_table(notes=5)


def write_specification(path: Path, replacements: dict) -> Path:
    """Copy the packaged specification with text replaced; return the new path."""
    packaged = Path(followup.__file__).parent / "specs" / "followup_rv.toml"
    text = packaged.read_text()
    for old, new in replacements.items():
        assert old in text
        text = text.replace(old, new)
    path.write_text(text)
    return path


def test_load_specification_reads_the_packaged_file(tmp_path):
    path = write_specification(tmp_path / "ok.toml", {})
    assert followup.load_specification(path) == followup.specification()


def test_load_specification_refuses_bad_files(tmp_path):
    bad_files = {
        "dtype": {'dtype = "bool"': 'dtype = "complex"'},
        "level": {'level = "version"': 'level = "forever"'},
        "scale": {'scale = "tdb"': 'scale = "nosuchscale"'},
        "format": {'time_formats = ["jd", "mjd"]': 'time_formats = ["jd", "nosuchformat"]'},
        "key": {'folder = "followup"': ""},
        "unit": {'unit = "km / s"': 'unit = "not a unit ??"'},
    }
    for label, replacements in bad_files.items():
        path = write_specification(tmp_path / f"{label}.toml", replacements)
        with pytest.raises(SpecificationError):
            followup.load_specification(path)


def test_no_orblet_import():
    source = Path(followup.__file__).read_text()
    for line in source.splitlines():
        assert not line.strip().startswith(("import orblet", "from orblet"))


# ----- read_rv_text -----

GOOD_MAP = {"BJD": "time", "RV": "rv", "eRV": "rv_error"}


def read_keywords(**changes):
    keywords = {
        "time_reference": "bjd_utc",
        "instrument": "spec_a",
        "dataset": "run1",
        "source_id": 0,
        "source_id_release": "DR3",
    }
    keywords.update(changes)
    return keywords


def write_text(path, text):
    path.write_text(text)
    return path


def assert_fixed_message(error, path):
    message = str(error.value)
    assert str(path) not in message
    assert path.name not in message
    for file_column_name in ("BJD", "RV", "eRV", "INST"):
        assert file_column_name not in message


def test_read_csv(tmp_path):
    path = write_text(
        tmp_path / "rv.csv",
        "BJD,RV,eRV\n2460700.0,1.5,0.1\n2460701.5,-2.5,0.2\n",
    )
    table = followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert np.array_equal(table["rv"], [1.5, -2.5])
    assert np.array_equal(table["rv_error"], [0.1, 0.2])
    assert set(table["instrument"]) == {"spec_a"}
    assert table.colnames == [record.name for record in followup.specification().columns]


def test_read_whitespace(tmp_path):
    path = write_text(
        tmp_path / "rv.txt",
        "BJD RV eRV\n2460700.0 1.5 0.1\n2460701.5 -2.5 0.2\n",
    )
    table = followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert np.array_equal(table["rv"], [1.5, -2.5])


def test_read_ecsv_converts_the_file_unit(tmp_path):
    file_table = Table()
    file_table["BJD"] = [2460700.0, 2460701.5]
    file_table["RV"] = units.Quantity([1000.0, -2500.0], "m/s")
    file_table["eRV"] = units.Quantity([10.0, 20.0], "m/s")
    path = tmp_path / "rv.ecsv"
    file_table.write(path, format="ascii.ecsv")
    table = followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert np.allclose(table["rv"], [1.0, -2.5])
    assert np.allclose(table["rv_error"], [0.01, 0.02])
    assert table["rv"].unit == units.Unit("km/s")


def test_read_ecsv_converts_to_the_given_rv_unit(tmp_path):
    file_table = Table()
    file_table["BJD"] = [2460700.0]
    file_table["RV"] = units.Quantity([1.0], "km/s")
    file_table["eRV"] = units.Quantity([0.5], "km/s")
    path = tmp_path / "rv.ecsv"
    file_table.write(path, format="ascii.ecsv")
    table = followup.read_rv_text(path, GOOD_MAP, **read_keywords(rv_unit="m/s"))
    assert np.allclose(table["rv"], [1.0])


def test_read_ecsv_ignores_the_time_unit(tmp_path):
    file_table = Table()
    file_table["BJD"] = units.Quantity([2460700.0], "s")
    file_table["RV"] = [1.0]
    file_table["eRV"] = [0.5]
    path = tmp_path / "rv.ecsv"
    file_table.write(path, format="ascii.ecsv")
    table = followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert np.allclose(table["time_given"], [2460700.0])


def test_read_instrument_column(tmp_path):
    path = write_text(
        tmp_path / "rv.csv",
        "BJD,RV,eRV,INST\n2460700.0,1.5,0.1,aaa\n2460701.5,-2.5,0.2,bbb\n",
    )
    column_map = {**GOOD_MAP, "INST": "instrument"}
    keywords = read_keywords()
    del keywords["instrument"]
    table = followup.read_rv_text(path, column_map, **keywords)
    assert list(table["instrument"]) == ["aaa", "bbb"]
    assert list(table["offset_group"]) == ["aaa.run1", "bbb.run1"]


def test_read_refuses_a_missing_file(tmp_path):
    path = tmp_path / "nothing.csv"
    with pytest.raises(ValueError) as error:
        followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert str(error.value) == followup.READ_NO_FILE_MESSAGE
    assert_fixed_message(error, path)
    with pytest.raises(ValueError, match="not a file"):
        followup.read_rv_text(tmp_path, GOOD_MAP, **read_keywords())


def test_read_refuses_an_unreadable_file(tmp_path):
    path = tmp_path / "rv.bin"
    path.write_bytes(bytes(range(256)) * 4)
    with pytest.raises(ValueError) as error:
        followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert str(error.value) in (
        followup.READ_UNREADABLE_MESSAGE,
        followup.READ_COLUMN_MISSING_MESSAGE,
    )
    assert_fixed_message(error, path)


def test_read_refuses_a_bad_column_map(tmp_path):
    path = write_text(tmp_path / "rv.csv", "BJD,RV,eRV\n2460700.0,1.5,0.1\n")
    cases = [
        (["time"], followup.READ_MAP_NOT_DICT_MESSAGE),
        ({**GOOD_MAP, "BJD": "epoch"}, followup.READ_TARGET_MESSAGE.format(
            accepted=", ".join(("time", "rv", "rv_error", "instrument")))),
        ({"BJD": "time", "RV": "rv", "eRV": "rv"}, followup.READ_TARGET_TWICE_MESSAGE),
        ({"BJD": "time", "RV": "rv"}, followup.READ_TARGET_MISSING_MESSAGE.format(
            required="time, rv, rv_error")),
        ({**GOOD_MAP, "nope": "instrument"}, followup.READ_COLUMN_MISSING_MESSAGE),
    ]
    keywords = read_keywords()
    del keywords["instrument"]
    for column_map, message in cases:
        with pytest.raises(ValueError) as error:
            followup.read_rv_text(path, column_map, **keywords)
        assert str(error.value) == message
        assert_fixed_message(error, path)


def test_read_refuses_instrument_mapped_and_given(tmp_path):
    path = write_text(
        tmp_path / "rv.csv", "BJD,RV,eRV,INST\n2460700.0,1.5,0.1,aaa\n"
    )
    with pytest.raises(ValueError) as error:
        followup.read_rv_text(path, {**GOOD_MAP, "INST": "instrument"}, **read_keywords())
    assert str(error.value) == followup.READ_INSTRUMENT_TWICE_MESSAGE
    assert_fixed_message(error, path)


def test_read_refuses_a_unit_that_is_not_a_velocity(tmp_path):
    file_table = Table()
    file_table["BJD"] = [2460700.0]
    file_table["RV"] = units.Quantity([1.0], "m")
    file_table["eRV"] = [0.5]
    path = tmp_path / "rv.ecsv"
    file_table.write(path, format="ascii.ecsv")
    with pytest.raises(ValueError) as error:
        followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert str(error.value) == followup.READ_UNIT_MESSAGE
    assert_fixed_message(error, path)


def test_read_refuses_text_in_a_number_column(tmp_path):
    path = write_text(tmp_path / "rv.csv", "BJD,RV,eRV\n2460700.0,abc,0.1\n")
    with pytest.raises(ValueError) as error:
        followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert str(error.value) == followup.READ_NOT_NUMBERS_MESSAGE
    assert_fixed_message(error, path)


def test_read_masked_number_is_refused_as_not_finite(tmp_path):
    path = write_text(tmp_path / "rv.csv", "BJD,RV,eRV\n2460700.0,,0.1\n2460701.0,2.0,0.1\n")
    with pytest.raises(ValueError) as error:
        followup.read_rv_text(path, GOOD_MAP, **read_keywords())
    assert str(error.value) == followup.NOT_FINITE_MESSAGE


def test_read_refuses_an_empty_instrument_cell(tmp_path):
    path = write_text(
        tmp_path / "rv.csv", "BJD,RV,eRV,INST\n2460700.0,1.5,0.1,aaa\n2460701.0,1.5,0.1,\n"
    )
    keywords = read_keywords()
    del keywords["instrument"]
    with pytest.raises(ValueError) as error:
        followup.read_rv_text(path, {**GOOD_MAP, "INST": "instrument"}, **keywords)
    assert str(error.value) == followup.READ_INSTRUMENT_CELL_MESSAGE
    assert_fixed_message(error, path)


def test_read_passes_the_rv_table_refusals_on(tmp_path):
    path = write_text(tmp_path / "rv.csv", "BJD,RV,eRV\n2460700.0,1.5,0.1\n")
    with pytest.raises(ValueError, match="time_reference"):
        followup.read_rv_text(path, GOOD_MAP, **read_keywords(time_reference="nope"))


# ----- add_rv and get_rv -----


def make_store(tmp_path):
    return Store(tmp_path / "root", "coll", "DR4_RC3")


def followup_directory(tmp_path):
    spec = followup.specification()
    return tmp_path / "root" / "coll" / spec.folder / "0"


def dataset_path(tmp_path, dataset="run1"):
    spec = followup.specification()
    return followup_directory(tmp_path) / spec.rv_folder / f"{dataset}{spec.file_suffix}"


def table_of(dataset, instrument, **changes):
    return make_table(dataset=dataset, instrument=instrument, **changes)


def files_under(folder):
    """Return the relative paths of every file under a folder, sorted."""
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def test_round_trip_keeps_values_units_and_source_meta(tmp_path):
    store = make_store(tmp_path)
    table = make_table(reference="someone", notes="a note")
    path = followup.add_rv(store, table)
    assert path == dataset_path(tmp_path)
    back = followup.get_rv(store, 0)
    spec = followup.specification()
    assert back.colnames == [record.name for record in spec.columns]
    for record in spec.columns:
        if record.dtype == "float64":
            assert np.array_equal(back[record.name], table[record.name])  # bit for bit
        if record.dtype == "str":
            assert back[record.name].dtype.kind == "U"
            assert list(back[record.name]) == list(table[record.name])
        assert back[record.name].unit == table[record.name].unit
    assert back["keep"].dtype == bool
    assert back.meta["source_id"] == 0
    assert type(back.meta["source_id"]) is int
    assert back.meta["source_id_release"] == table.meta["source_id_release"]


def test_the_dataset_file_is_plain_text_with_units_and_the_writing_record(tmp_path):
    followup.add_rv(make_store(tmp_path), make_table())
    text = dataset_path(tmp_path).read_text(encoding="ascii")
    assert text.startswith("# %ECSV")
    assert "unit: km / s" in text
    header = Table.read(dataset_path(tmp_path), format="ascii.ecsv").meta
    assert header["converter_version"] == gaia_io.__version__
    assert datetime.fromisoformat(header["written_utc"]).tzinfo is not None


def test_round_trip_with_empty_reference_and_notes(tmp_path):
    store = make_store(tmp_path)
    followup.add_rv(store, make_table(reference="", notes=""))
    back = followup.get_rv(store, 0)
    assert list(back["reference"]) == [""] * 3
    assert list(back["notes"]) == [""] * 3


def test_two_datasets_are_two_files_and_both_come_back(tmp_path):
    store = make_store(tmp_path)
    followup.add_rv(store, table_of("run1", "spec_a"))
    first_bytes = dataset_path(tmp_path, "run1").read_bytes()
    followup.add_rv(store, table_of("run2", "spec_b"))
    spec = followup.specification()
    assert files_under(followup_directory(tmp_path)) == [
        f"{spec.rv_folder}/run1{spec.file_suffix}",
        f"{spec.rv_folder}/run2{spec.file_suffix}",
    ]
    # the first file is not touched by the second add
    assert dataset_path(tmp_path, "run1").read_bytes() == first_bytes
    back = followup.get_rv(store, 0)
    assert len(back) == 6
    assert list(back["dataset"]) == ["run1"] * 3 + ["run2"] * 3
    assert list(back["instrument"]) == ["spec_a"] * 3 + ["spec_b"] * 3
    assert list(back["offset_group"]) == ["spec_a.run1"] * 3 + ["spec_b.run2"] * 3


def test_many_adds_one_after_the_other_all_succeed(tmp_path):
    # no time stamp and no version: nothing depends on the clock
    store = make_store(tmp_path)
    for number in range(5):   # number counts the datasets
        followup.add_rv(store, table_of(f"run{number}", "spec_a"))
    assert len(followup.get_rv(store, 0)) == 15


def test_add_rv_does_not_make_the_release_folder_of_the_source(tmp_path):
    store = make_store(tmp_path)
    followup.add_rv(store, make_table())
    assert not store.source_directory(0).exists()


def test_columns_in_any_order_are_written_in_spec_order(tmp_path):
    store = make_store(tmp_path)
    table = make_table()
    shuffled = table[list(reversed(table.colnames))]
    shuffled.meta.update(table.meta)
    followup.add_rv(store, shuffled)
    spec = followup.specification()
    assert followup.get_rv(store, 0).colnames == [record.name for record in spec.columns]


def test_a_changed_unit_is_converted(tmp_path):
    store = make_store(tmp_path)
    table = make_table()
    in_metres = table["rv"].quantity.to("m/s")
    table["rv"] = Column(in_metres.value, unit=in_metres.unit)
    followup.add_rv(store, table)
    back = followup.get_rv(store, 0)
    assert back["rv"].unit == units.Unit("km / s")
    assert np.allclose(back["rv"], make_table()["rv"], rtol=0, atol=1e-12)


def test_a_dataset_that_has_a_file_is_refused_and_the_file_is_unchanged(tmp_path):
    store = make_store(tmp_path)
    followup.add_rv(store, table_of("run1", "spec_a", reference="one"))
    before = dataset_path(tmp_path).read_bytes()
    with pytest.raises(StoreError) as error:
        followup.add_rv(store, table_of("run1", "spec_a", reference="two"))
    assert str(error.value) == followup.ADD_DATASET_STORED_MESSAGE
    assert "run1" not in str(error.value)
    assert dataset_path(tmp_path).read_bytes() == before


def test_a_dataset_is_changed_by_a_new_name_and_the_removal_of_the_old_file(tmp_path):
    # the module never deletes: the user removes the old file
    store = make_store(tmp_path)
    followup.add_rv(store, table_of("run1", "spec_a", reference="one"))
    followup.add_rv(store, table_of("run1_v2", "spec_a", reference="two"))
    dataset_path(tmp_path, "run1").unlink()
    back = followup.get_rv(store, 0)
    assert list(back["dataset"]) == ["run1_v2"] * 3
    assert list(back["reference"]) == ["two"] * 3


def test_keep_edited_by_hand_in_the_file_is_read(tmp_path):
    store = make_store(tmp_path)
    followup.add_rv(store, make_table())
    path = dataset_path(tmp_path)
    lines = path.read_text(encoding="ascii").splitlines()
    assert lines[-1].endswith("True")
    lines[-1] = lines[-1][: -len("True")] + "False"   # the last row: keep set to False
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    assert list(followup.get_rv(store, 0)["keep"]) == [True, True, False]


def test_original_file_is_kept_byte_for_byte(tmp_path):
    store = make_store(tmp_path)
    original = tmp_path / "given" / "my_rvs.txt"
    original.parent.mkdir()
    original.write_bytes(b"BJD RV\r\n1 2\n\x00\xff")
    followup.add_rv(store, table_of("run1", "spec_a"), original_file=original)
    spec = followup.specification()
    kept = followup_directory(tmp_path) / spec.original_folder / "run1" / "my_rvs.txt"
    assert kept.read_bytes() == original.read_bytes()
    assert original.read_bytes() == b"BJD RV\r\n1 2\n\x00\xff"


def test_missing_original_file_writes_nothing(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(ValueError) as error:
        followup.add_rv(store, make_table(), original_file=tmp_path / "no_such_file.txt")
    assert str(error.value) == followup.ADD_ORIGINAL_MESSAGE
    assert not followup_directory(tmp_path).exists()
    assert followup.get_rv(store, 0) is None


def test_datasets_of_different_origin_come_back_as_one_table(tmp_path):
    # A paper's table and an own reduction differ in time reference, RV
    # reference, reference and notes; each row keeps its own values.
    store = make_store(tmp_path)
    first = table_of("run1", "spec_a", time_reference="bjd_utc", reference="one", notes="")
    second = table_of(
        "run2", "spec_b", time_reference="bjd_tdb", rv_reference="heliocentric",
        reference="two", notes="a note",
    )
    followup.add_rv(store, first)
    followup.add_rv(store, second)
    back = followup.get_rv(store, 0)
    assert len(back) == 6
    rows_of_first = back[np.asarray(back["dataset"]) == "run1"]
    rows_of_second = back[np.asarray(back["dataset"]) == "run2"]
    assert list(rows_of_first["time_reference"]) == ["bjd_utc"] * 3
    assert list(rows_of_first["reference"]) == ["one"] * 3
    assert list(rows_of_first["notes"]) == [""] * 3
    assert list(rows_of_second["time_reference"]) == ["bjd_tdb"] * 3
    assert list(rows_of_second["rv_reference"]) == ["heliocentric"] * 3
    assert list(rows_of_second["reference"]) == ["two"] * 3
    assert list(rows_of_second["notes"]) == ["a note"] * 3


def test_an_empty_text_cell_is_refused_where_the_specification_forbids_it(tmp_path):
    table = table_of("run1", "spec_a")
    table["instrument"] = np.array(["", "", ""], dtype="str")
    with pytest.raises(ValueError):
        followup.add_rv(make_store(tmp_path), table)


def test_a_different_source_id_release_is_refused(tmp_path):
    store = make_store(tmp_path)
    followup.add_rv(store, table_of("run1", "spec_a"))
    with pytest.raises(StoreError) as error:
        followup.add_rv(store, table_of("run2", "spec_b", source_id_release="DR4"))
    assert str(error.value) == followup.ADD_SOURCE_LEVEL_MESSAGE
    assert not dataset_path(tmp_path, "run2").exists()


def test_a_table_of_two_datasets_is_refused(tmp_path):
    store = make_store(tmp_path)
    table = make_table()
    table["dataset"] = ["run1", "run1", "run2"]
    with pytest.raises(ValueError) as error:
        followup.add_rv(store, table)
    assert str(error.value) == followup.ADD_ONE_DATASET_MESSAGE
    assert not followup_directory(tmp_path).exists()


def test_a_table_with_a_missing_column_or_meta_key_is_refused(tmp_path):
    store = make_store(tmp_path)
    table = make_table()
    table.remove_column("keep")
    with pytest.raises(ValueError) as error:
        followup.add_rv(store, table)
    assert str(error.value) == followup.ADD_COLUMNS_MESSAGE
    extra = make_table()
    extra["more"] = 1.0
    with pytest.raises(ValueError):
        followup.add_rv(store, extra)
    for key, _level in followup.specification().metadata:
        table = make_table()
        del table.meta[key]
        with pytest.raises(ValueError) as error:
            followup.add_rv(store, table)
        assert str(error.value) == followup.ADD_META_MESSAGE
    assert not followup_directory(tmp_path).exists()


def test_other_table_refusals(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(ValueError, match="astropy Table"):
        followup.add_rv(store, {"rv": [1.0]})
    table = make_table()
    table["rv"].unit = units.m
    with pytest.raises(ValueError) as error:
        followup.add_rv(store, table)
    assert str(error.value) == followup.ADD_COLUMNS_MESSAGE
    table = make_table()
    table.meta["source_id"] = -1
    with pytest.raises(ValueError) as error:
        followup.add_rv(store, table)
    assert str(error.value) == followup.ADD_SOURCE_ID_MESSAGE
    table = make_table()
    table["dataset"] = ["bad name!"] * 3
    with pytest.raises(ValueError, match="plain name"):
        followup.add_rv(store, table)
    with pytest.raises(ValueError) as error:
        followup.add_rv(store, make_table()[:0])
    assert str(error.value) == followup.ADD_NO_ROW_MESSAGE
    assert not followup_directory(tmp_path).exists()


def test_add_rv_leaves_only_the_dataset_file(tmp_path):
    followup.add_rv(make_store(tmp_path), make_table())
    spec = followup.specification()
    assert files_under(followup_directory(tmp_path)) == [f"{spec.rv_folder}/run1{spec.file_suffix}"]


def test_get_rv_returns_none_and_creates_nothing(tmp_path):
    store = make_store(tmp_path)
    before = files_under(tmp_path) + sorted(path.as_posix() for path in tmp_path.rglob("*") if path.is_dir())
    assert followup.get_rv(store, 0) is None
    assert followup.get_rv(store, 7) is None
    after = files_under(tmp_path) + sorted(path.as_posix() for path in tmp_path.rglob("*") if path.is_dir())
    assert after == before
    with pytest.raises(ValueError):
        followup.get_rv(store, -1)


def test_a_file_that_does_not_follow_the_specification_is_refused_on_read(tmp_path):
    store = make_store(tmp_path)
    followup.add_rv(store, make_table())
    # a file whose name says another dataset than its rows
    wrong_name = dataset_path(tmp_path, "other")
    wrong_name.write_bytes(dataset_path(tmp_path).read_bytes())
    with pytest.raises(StoreError) as error:
        followup.get_rv(store, 0)
    assert str(error.value) == followup.GET_FILE_MESSAGE
    wrong_name.unlink()
    # a file that is not a table
    broken = dataset_path(tmp_path, "broken")
    broken.write_text("not a table\n", encoding="ascii")
    with pytest.raises(StoreError):
        followup.get_rv(store, 0)


# ---- orblet_inputs and stack_rv_sets ----

INPUT_KEYS = [
    "t_mjd",
    "rv",
    "rv_err",
    "offset_index",
    "offset_groups",
    "instruments",
    "rows_per_group",
]


def three_group_table():
    """Three datasets of two instruments: spec_a.run1 (3 rows), spec_a.run2 (2), spec_b.run3 (1)."""
    first = make_table(dataset="run1", instrument="spec_a")
    second = make_table(
        dataset="run2",
        instrument="spec_a",
        time=BASE_JD + np.array([10.0, 11.0]),
        rv=np.array([5.0, 6.0]),
        rv_error=np.array([1.0, 2.0]),
    )
    third = make_table(
        dataset="run3",
        instrument="spec_b",
        time=BASE_JD + np.array([20.0]),
        rv=np.array([7.0]),
        rv_error=np.array([3.0]),
    )
    return vstack([first, second, third], metadata_conflicts="silent")


def test_orblet_inputs_three_groups():
    inputs = followup.orblet_inputs(three_group_table())
    assert list(inputs.keys()) == INPUT_KEYS
    assert inputs["offset_index"].tolist() == [0, 0, 0, 1, 1, 2]
    assert inputs["offset_index"].dtype == np.int64
    assert inputs["offset_groups"] == ["spec_a.run1", "spec_a.run2", "spec_b.run3"]
    assert inputs["instruments"] == ["spec_a", "spec_a", "spec_b"]
    assert inputs["rows_per_group"] == [3, 2, 1]
    assert len(set(inputs["instruments"])) == 2


def test_orblet_inputs_keep_false_rows_are_left_out():
    table = three_group_table()
    table["keep"][1] = False
    inputs = followup.orblet_inputs(table)
    assert len(inputs["rv"]) == 5
    assert inputs["rows_per_group"] == [2, 2, 1]


def test_orblet_inputs_a_group_without_kept_rows_disappears():
    table = three_group_table()
    table["keep"][3:5] = False
    inputs = followup.orblet_inputs(table)
    assert inputs["offset_groups"] == ["spec_a.run1", "spec_b.run3"]
    assert inputs["instruments"] == ["spec_a", "spec_b"]
    assert inputs["offset_index"].tolist() == [0, 0, 0, 1]
    assert inputs["rows_per_group"] == [3, 1]


def test_orblet_inputs_first_kept_row_is_the_reference():
    table = three_group_table()
    table["keep"][0:3] = False
    inputs = followup.orblet_inputs(table)
    assert inputs["offset_groups"][0] == "spec_a.run2"
    assert inputs["offset_index"][0] == 0


def test_orblet_inputs_time_and_units():
    table = make_table()
    inputs = followup.orblet_inputs(table)
    expected = Time(np.array(table["bjd_tdb"]), format="jd", scale="tdb").mjd
    assert np.allclose(inputs["t_mjd"], expected, rtol=0, atol=1e-9)
    assert inputs["t_mjd"].dtype == np.float64
    assert np.allclose(inputs["rv"], [1.0, -2.5, 0.4])
    assert np.allclose(inputs["rv_err"], [0.010, 0.012, 0.008])
    changed = Table(table)
    changed["rv"] = units.Quantity(np.array(table["rv"]), "km/s").to("m/s")
    changed["rv"].unit = "m/s"
    assert np.allclose(followup.orblet_inputs(changed)["rv"], inputs["rv"])


def test_orblet_inputs_refuses_mixed_instruments_in_a_group():
    table = make_table(instrument=["spec_a", "spec_b", "spec_a"], offset_group="one")
    with pytest.raises(ValueError, match="one instrument"):
        followup.orblet_inputs(table)


def test_orblet_inputs_refuses_no_kept_row():
    table = make_table()
    table["keep"][:] = False
    with pytest.raises(ValueError, match="no row has keep true"):
        followup.orblet_inputs(table)


def test_orblet_inputs_refuses_a_non_table_and_a_missing_column():
    with pytest.raises(ValueError, match="must be an astropy Table"):
        followup.orblet_inputs({"rv": [1.0]})
    table = make_table()
    table.remove_column("rv")
    with pytest.raises(ValueError, match="columns must be those"):
        followup.orblet_inputs(table)


def two_sets():
    first = followup.orblet_inputs(three_group_table())
    second = followup.orblet_inputs(
        make_table(instrument="spec_c", dataset="run9", time=BASE_JD + np.array([30.0, 31.0, 32.0]))
    )
    return first, second


def test_stack_two_sets():
    first, second = two_sets()
    stacked = followup.stack_rv_sets([first, second])
    assert list(stacked.keys()) == INPUT_KEYS
    assert stacked["offset_index"].tolist() == [0, 0, 0, 1, 1, 2, 3, 3, 3]
    assert stacked["offset_groups"] == ["spec_a.run1", "spec_a.run2", "spec_b.run3", "spec_c.run9"]
    assert stacked["instruments"] == ["spec_a", "spec_a", "spec_b", "spec_c"]
    assert stacked["rows_per_group"] == [3, 2, 1, 3]
    assert np.array_equal(stacked["t_mjd"], np.concatenate([first["t_mjd"], second["t_mjd"]]))
    assert np.array_equal(stacked["rv"], np.concatenate([first["rv"], second["rv"]]))
    assert np.array_equal(stacked["rv_err"], np.concatenate([first["rv_err"], second["rv_err"]]))
    assert stacked["offset_index"][0] == 0


def test_stack_does_not_modify_the_inputs():
    first, second = two_sets()
    before = [{key: np.array(value, copy=True) if isinstance(value, np.ndarray) else list(value)
               for key, value in one.items()} for one in (first, second)]
    followup.stack_rv_sets((first, second))
    for one, copy in zip((first, second), before):
        for key in INPUT_KEYS:
            assert np.array_equal(np.asarray(one[key]), np.asarray(copy[key]))


def test_stack_refuses_a_shared_group_name():
    first, _second = two_sets()
    with pytest.raises(ValueError, match="appears in two sets"):
        followup.stack_rv_sets([first, first])


def test_stack_refuses_bad_arguments():
    first, _second = two_sets()
    for bad in ([], (), None, "abc", first):
        with pytest.raises(ValueError, match="non-empty list or tuple"):
            followup.stack_rv_sets(bad)
    missing = {key: value for key, value in first.items() if key != "rv_err"}
    with pytest.raises(ValueError, match="each set must be a dict"):
        followup.stack_rv_sets([missing])
    with pytest.raises(ValueError, match="each set must be a dict"):
        followup.stack_rv_sets([[1, 2]])
    short = dict(first, rv=first["rv"][:-1])
    with pytest.raises(ValueError, match="each set must be a dict"):
        followup.stack_rv_sets([short])
    short_lists = dict(first, instruments=first["instruments"][:-1])
    with pytest.raises(ValueError, match="each set must be a dict"):
        followup.stack_rv_sets([short_lists])
    out_of_range = dict(first, offset_index=first["offset_index"] + 1)
    with pytest.raises(ValueError, match="each set must be a dict"):
        followup.stack_rv_sets([out_of_range])
