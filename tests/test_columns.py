"""Tests of gaia_io.columns: validation rules and the packaged files."""

import importlib.resources

import pytest

from gaia_io import products
from gaia_io.columns import _load_column_file, columns, has_columns
from gaia_io.errors import SpecificationError


def _column_block(name, position, cell="scalar", kind="", extra_line="", drop_key=""):
    """Return the text of one [[column]] table."""
    pairs = [
        ("name", f'"{name}"'),
        ("position", str(position)),
        ("unit_in_file", '""'),
        ("element_type", '"float64"'),
        ("cell", f'"{cell}"'),
        ("length_min", "0"),
        ("length_max", "0"),
        ("kind", f'"{kind}"'),
        ("unit", '""'),
        ("meaning", '""'),
        ("page", '""'),
        ("tidy_name", '""'),
        ("tidy_unit", '""'),
        ("erratum", '""'),
    ]
    lines = ["[[column]]"]
    for key, value in pairs:
        if key != drop_key:
            lines.append(f"{key} = {value}")
    if extra_line:
        lines.append(extra_line)
    return "\n".join(lines) + "\n"


def _file_text(blocks, product="epoch_astrometry", release="DR4_RC3"):
    header = f'product = "{product}"\nrelease = "{release}"\n\n'
    return header + "\n".join(blocks)


def _write(tmp_path, blocks, **header):
    path = tmp_path / "columns.toml"
    path.write_text(_file_text(blocks, **header), encoding="utf-8")
    return path


def test_valid_file_loads_in_order(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1), _column_block("b", 2, cell="array", kind="per_ccd")])
    records = _load_column_file(path, "epoch_astrometry", "DR4_RC3")
    assert [record.name for record in records] == ["a", "b"]
    assert records[1].cell == "array"
    assert records[1].kind == "per_ccd"
    assert records[0].position == 1


def test_product_mismatch_raises(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1)])
    with pytest.raises(SpecificationError, match="another product"):
        _load_column_file(path, "other_product", "DR4_RC3")


def test_release_mismatch_raises(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1)])
    with pytest.raises(SpecificationError, match="another release"):
        _load_column_file(path, "epoch_astrometry", "OTHER")


def test_missing_key_raises(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1, drop_key="page")])
    with pytest.raises(SpecificationError, match="wrong keys"):
        _load_column_file(path)


def test_extra_key_raises(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1, extra_line='surprise = "x"')])
    with pytest.raises(SpecificationError, match="wrong keys"):
        _load_column_file(path)


def test_duplicate_name_raises(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1), _column_block("a", 2)])
    with pytest.raises(SpecificationError, match="duplicate column name"):
        _load_column_file(path)


def test_bad_cell_raises(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1, cell="matrix")])
    with pytest.raises(SpecificationError, match="cell is not allowed"):
        _load_column_file(path)


def test_bad_kind_raises(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1, kind="per_galaxy")])
    with pytest.raises(SpecificationError, match="kind is not allowed"):
        _load_column_file(path)


def test_bad_positions_raise(tmp_path):
    path = _write(tmp_path, [_column_block("a", 1), _column_block("b", 3)])
    with pytest.raises(SpecificationError, match="positions"):
        _load_column_file(path)


def test_positions_out_of_order_raise(tmp_path):
    path = _write(tmp_path, [_column_block("a", 2), _column_block("b", 1)])
    with pytest.raises(SpecificationError, match="positions"):
        _load_column_file(path)


def test_missing_file_raises():
    with pytest.raises(SpecificationError, match="no column specification: no_such_product"):
        columns("no_such_product", "DR4_RC3")


def test_has_columns_false_for_no_file():
    assert has_columns("no_such_product", "DR4_RC3") is False


def test_path_like_names_raise():
    with pytest.raises(SpecificationError, match="not a plain name"):
        columns("../x", "DR4_RC3")
    with pytest.raises(SpecificationError, match="not a plain name"):
        has_columns("epoch_astrometry", "../x")


def test_every_packaged_column_file_loads():
    specs_directory = importlib.resources.files("gaia_io") / "specs"
    registry_names = products.product_names()
    for folder in specs_directory.iterdir():
        if not folder.name.startswith("columns_") or not folder.is_dir():
            continue
        release_name = folder.name[len("columns_"):]
        for entry in folder.iterdir():
            if not entry.name.endswith(".toml"):
                continue
            product_name = entry.name[: -len(".toml")]
            assert product_name in registry_names
            assert len(columns(product_name, release_name)) >= 0
