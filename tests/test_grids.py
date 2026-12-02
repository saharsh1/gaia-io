"""Tests of gaia_io.grids: reading grid files, validating them, computing values."""

import dataclasses

import numpy
import pytest

from gaia_io.errors import SpecificationError
from gaia_io.grids import GridSpec, _load_grid_file, grid_specs, grid_values

_PRODUCT = "epoch_spectrum_rvs"
_RELEASE = "DR4_RC3"

_GOOD_FILE = """
product = "p"
release = "r"

[[grid]]
name = "coordinate"
for_columns = ["a", "b"]
start = 10.0
step = 0.5
count = 4
unit = "nm"
medium = "air"
meaning = "m"
page = "pg"
"""


def _write(tmp_path, text):
    path = tmp_path / "grid.toml"
    path.write_text(text)
    return path


def test_a_good_file_loads(tmp_path):
    specs = _load_grid_file(_write(tmp_path, _GOOD_FILE), "p", "r")
    assert len(specs) == 1
    grid_spec = specs[0]
    assert grid_spec.name == "coordinate"
    assert grid_spec.for_columns == ("a", "b")
    assert grid_spec.start == 10.0
    assert grid_spec.step == 0.5
    assert grid_spec.count == 4
    assert grid_spec.unit == "nm"
    assert grid_spec.medium == "air"
    numpy.testing.assert_array_equal(grid_values(grid_spec), [10.0, 10.5, 11.0, 11.5])


@pytest.mark.parametrize(
    "old_text, new_text",
    [
        ("count = 4", "count = 0"),
        ("step = 0.5", "step = 0.0"),
        ('medium = "air"', 'medium = "water"'),
        ('unit = "nm"', 'unit = "not_a_unit_at_all"'),
        ("count = 4", 'count = "4"'),
        ("count = 4", "count = true"),
        ('name = "coordinate"', 'name = "Not Snake"'),
        ('for_columns = ["a", "b"]', "for_columns = []"),
        ("page = \"pg\"", "page = 3"),
        ('meaning = "m"', 'meaning = "m"\nextra = 1'),
    ],
)
def test_a_wrong_grid_is_refused(tmp_path, old_text, new_text):
    path = _write(tmp_path, _GOOD_FILE.replace(old_text, new_text))
    with pytest.raises(SpecificationError):
        _load_grid_file(path, "p", "r")


def test_a_wrong_product_or_release_is_refused(tmp_path):
    path = _write(tmp_path, _GOOD_FILE)
    with pytest.raises(SpecificationError, match="another product"):
        _load_grid_file(path, "other", "r")
    with pytest.raises(SpecificationError, match="another release"):
        _load_grid_file(path, "p", "other")


def test_a_wrong_file_key_is_refused(tmp_path):
    path = _write(tmp_path, _GOOD_FILE + "\nsurprise = 1\n")
    with pytest.raises(SpecificationError, match="wrong keys"):
        _load_grid_file(path)


def test_a_duplicate_grid_name_is_refused(tmp_path):
    grid_text = _GOOD_FILE.split("[[grid]]")[1]
    path = _write(tmp_path, _GOOD_FILE + "\n[[grid]]" + grid_text)
    with pytest.raises(SpecificationError, match="duplicate grid name"):
        _load_grid_file(path)


def test_text_that_is_not_toml_is_refused(tmp_path):
    with pytest.raises(SpecificationError, match="not valid TOML"):
        _load_grid_file(_write(tmp_path, "this is = = not toml"))


def test_a_product_without_a_file_has_no_grids():
    assert grid_specs("a_product_with_no_grid_file", _RELEASE) == ()


def test_a_name_that_is_not_plain_is_refused():
    with pytest.raises(SpecificationError, match="not a plain name"):
        grid_specs("../escape", _RELEASE)


def test_the_packaged_file_loads():
    specs = grid_specs(_PRODUCT, _RELEASE)
    assert len(specs) == 1
    grid_spec = specs[0]
    assert isinstance(grid_spec, GridSpec)
    assert grid_spec.for_columns == ("flux", "flux_error")
    assert grid_spec.medium == ""


def test_the_packaged_grid_values():
    grid_spec = grid_specs(_PRODUCT, _RELEASE)[0]
    values = grid_values(grid_spec)
    assert values.dtype == numpy.float64
    assert values.shape == (961,)
    assert values[0] == 846.0
    # The same expression as the one in grid_values, spelled out here.
    assert values[-1] == 846.0 + 0.025 * 960
    assert values[-1] == grid_spec.start + grid_spec.step * (grid_spec.count - 1)


def test_the_values_do_not_accumulate_rounding():
    grid_spec = dataclasses.replace(grid_specs(_PRODUCT, _RELEASE)[0], count=100001, step=0.1)
    values = grid_values(grid_spec)
    assert values[-1] == grid_spec.start + 0.1 * 100000
