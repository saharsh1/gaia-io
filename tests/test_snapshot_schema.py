"""Tests of tools/snapshot_schema.py on small synthetic FITS files."""

import dataclasses
import importlib.util
import tomllib
from pathlib import Path

import numpy
import pytest

from gaia_io import products
from gaia_io.columns import _load_column_file
from gaia_io.store import Store

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "snapshot_schema.py"
_SPEC = importlib.util.spec_from_file_location("snapshot_schema", _TOOL_PATH)
snapshot_schema = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(snapshot_schema)

_ODD_UNIT = "'electron'.s**-1"


def _write_example_fits(path, variable_lengths=(3, 5)):
    """Write a two-row binary table with six kinds of column."""
    from astropy.io import fits

    variable_values = numpy.empty(2, dtype=object)
    variable_values[0] = numpy.arange(variable_lengths[0], dtype="float64")
    variable_values[1] = numpy.arange(variable_lengths[1], dtype="float64")
    column_list = [
        fits.Column(name="a_int", format="K", array=numpy.array([1, 2], dtype="int64")),
        fits.Column(name="b_float", format="E", unit="mas", array=numpy.array([1.0, 2.0], dtype="float32")),
        fits.Column(name="c_fixed", format="10D", array=numpy.zeros((2, 10))),
        fits.Column(name="d_var", format="PD()", array=variable_values),
        fits.Column(name="e_text", format="12A", array=numpy.array(["abc", "defgh"])),
        fits.Column(name="f_unit", format="D", unit=_ODD_UNIT, array=numpy.array([1.0, 2.0])),
    ]
    fits.BinTableHDU.from_columns(column_list).writeto(path)
    return path


def _entry(name, position, unit="", element_type="float64", cell="scalar", length_min=0, length_max=0):
    """Return one column description dict."""
    return {
        "name": name,
        "position": position,
        "unit_in_file": unit,
        "element_type": element_type,
        "cell": cell,
        "length_min": length_min,
        "length_max": length_max,
    }


def test_describe_table_file_reports_variable_length_logical_as_bool(tmp_path):
    from astropy.io import fits

    flag_cells = numpy.empty(2, dtype=object)
    flag_cells[0] = numpy.array([True, False, True])
    flag_cells[1] = numpy.array([False, False])
    fits_path = tmp_path / "logical.fits"
    column = fits.Column(name="flags", format="PL()", array=flag_cells)
    fits.BinTableHDU.from_columns([column]).writeto(fits_path)

    description = snapshot_schema.describe_table_file(fits_path)[0]

    assert description["element_type"] == "bool"
    assert description["cell"] == "array"
    assert description["length_min"] == 2
    assert description["length_max"] == 3


def test_describe_table_file(tmp_path):
    fits_path = _write_example_fits(tmp_path / "example.fits")
    descriptions = snapshot_schema.describe_table_file(fits_path)
    by_name = {item["name"]: item for item in descriptions}

    assert [item["position"] for item in descriptions] == [1, 2, 3, 4, 5, 6]
    assert [item["name"] for item in descriptions] == ["a_int", "b_float", "c_fixed", "d_var", "e_text", "f_unit"]

    assert by_name["a_int"]["cell"] == "scalar"
    assert by_name["a_int"]["element_type"] == "int64"
    assert by_name["a_int"]["unit_in_file"] == ""

    assert by_name["b_float"]["element_type"] == "float32"
    assert by_name["b_float"]["unit_in_file"] == "mas"

    assert by_name["c_fixed"]["cell"] == "array"
    assert by_name["c_fixed"]["element_type"] == "float64"
    assert by_name["c_fixed"]["length_min"] == 10
    assert by_name["c_fixed"]["length_max"] == 10

    assert by_name["d_var"]["cell"] == "array"
    assert by_name["d_var"]["element_type"] == "float64"
    assert by_name["d_var"]["length_min"] == 3
    assert by_name["d_var"]["length_max"] == 5

    assert by_name["e_text"]["cell"] == "text"
    assert by_name["e_text"]["element_type"] == "str"
    assert by_name["e_text"]["length_max"] == 0

    assert by_name["f_unit"]["unit_in_file"] == _ODD_UNIT


def test_merge_widens_lengths(tmp_path):
    first = snapshot_schema.describe_table_file(_write_example_fits(tmp_path / "one.fits", (3, 5)))
    second = snapshot_schema.describe_table_file(_write_example_fits(tmp_path / "two.fits", (2, 7)))
    merged = snapshot_schema.merge_descriptions([first, second])
    variable = [item for item in merged if item["name"] == "d_var"][0]
    assert variable["length_min"] == 2
    assert variable["length_max"] == 7


def test_merge_refuses_different_columns():
    first = [_entry("a", 1), _entry("b", 2)]
    second = [_entry("a", 1), _entry("c", 2)]
    with pytest.raises(ValueError, match="the files do not have the same columns: b"):
        snapshot_schema.merge_descriptions([first, second])


def test_merge_refuses_different_units():
    first = [_entry("a", 1, unit="mas")]
    second = [_entry("a", 1, unit="deg")]
    with pytest.raises(ValueError, match="the files disagree on a column: a"):
        snapshot_schema.merge_descriptions([first, second])


def test_merge_unknown_type_yields_to_known():
    first = [_entry("v", 1, element_type="unknown", cell="array")]
    second = [_entry("v", 1, element_type="float64", cell="array", length_min=2, length_max=4)]
    merged = snapshot_schema.merge_descriptions([first, second])
    assert merged[0]["element_type"] == "float64"
    assert merged[0]["length_min"] == 2
    assert merged[0]["length_max"] == 4


def test_merge_refuses_two_known_types():
    first = [_entry("a", 1, element_type="float64")]
    second = [_entry("a", 1, element_type="float32")]
    with pytest.raises(ValueError, match="the files disagree on a column: a"):
        snapshot_schema.merge_descriptions([first, second])


def _example_merged():
    return [
        _entry("alpha", 1, unit="mas", element_type="float64"),
        _entry("beta", 2, element_type="int64", cell="array", length_min=1, length_max=4),
    ]


def test_render_parses_and_round_trips(tmp_path):
    text = snapshot_schema.render_column_file(
        "epoch_astrometry", "DR4_RC3", _example_merged(), 12, "2026-11-21T22:00:00+00:00"
    )
    parsed = tomllib.loads(text)
    assert parsed["product"] == "epoch_astrometry"
    assert parsed["generated_from_sources"] == 12
    assert len(parsed["column"]) == 2

    path = tmp_path / "epoch_astrometry.toml"
    path.write_text(text, encoding="utf-8")
    records = _load_column_file(path, "epoch_astrometry", "DR4_RC3")
    assert [record.name for record in records] == ["alpha", "beta"]
    assert records[0].unit_in_file == "mas"
    assert records[1].length_max == 4
    assert records[0].kind == ""


def test_render_keeps_hand_values_and_reports_dropped(tmp_path):
    first_text = snapshot_schema.render_column_file(
        "epoch_astrometry", "DR4_RC3", _example_merged(), 1, "2026-11-21T22:00:00+00:00"
    )
    path = tmp_path / "first.toml"
    path.write_text(first_text, encoding="utf-8")
    records = _load_column_file(path)
    edited_alpha = dataclasses.replace(records[0], kind="per_transit", meaning="the alpha note")
    gone = dataclasses.replace(records[1], name="gone", meaning="an old note")
    existing = (edited_alpha, gone)

    second_text = snapshot_schema.render_column_file(
        "epoch_astrometry", "DR4_RC3", _example_merged(), 1, "2026-11-21T23:00:00+00:00", existing=existing
    )
    second_path = tmp_path / "second.toml"
    second_path.write_text(second_text, encoding="utf-8")
    second_records = _load_column_file(second_path)
    assert second_records[0].kind == "per_transit"
    assert second_records[0].meaning == "the alpha note"
    assert second_records[1].meaning == ""
    assert "# dropped: gone" in second_text
    assert "an old note" in second_text


def test_main_end_to_end(tmp_path, capsys):
    table_names = [name for name in products.product_names() if products.product(name).kind == "table"]
    product_name = table_names[0]
    first_id = 4000000000000000001
    second_id = 4000000000000000002

    store = Store(tmp_path / "root", "collection", "DR4_RC3")
    store.put(product_name, first_id, _write_example_fits(tmp_path / "one.fits", (3, 5)))
    store.put(product_name, second_id, _write_example_fits(tmp_path / "two.fits", (2, 7)))

    output_directory = tmp_path / "out"
    code = snapshot_schema.main(
        [
            "--data-root", str(tmp_path / "root"),
            "--collection", "collection",
            "--release", "DR4_RC3",
            "--sources", str(first_id), str(second_id),
            "--products", product_name,
            "--output-directory", str(output_directory),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert f"{product_name}: 6 columns from 2 sources" in captured.out
    assert str(first_id) not in captured.out
    assert str(second_id) not in captured.out

    written = output_directory / "columns_DR4_RC3" / f"{product_name}.toml"
    assert written.is_file()
    parsed = tomllib.loads(written.read_text(encoding="utf-8"))
    assert parsed["generated_from_sources"] == 2
    records = _load_column_file(written, product_name, "DR4_RC3")
    variable = [record for record in records if record.name == "d_var"][0]
    assert variable.length_min == 2
    assert variable.length_max == 7
