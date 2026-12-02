"""Tests of gaia_io.codes: reading code files, validating them, naming values."""

import numpy
import pytest

from gaia_io.codes import CodeSpec, _load_code_file, code_specs, names_for
from gaia_io.errors import SpecificationError

_PRODUCT = "epoch_spectrum_rvs"
_RELEASE = "DR4_RC3"

_GOOD_FILE = """
product = "p"
release = "r"

[[code]]
column = "kind_code"
added_column = "kind_code_name"
page = "pg"

[[code.value]]
value = 1
name = "one"
meaning = "first"

[[code.value]]
value = 5
name = "five"
meaning = "second"
"""


def _write(tmp_path, text):
    path = tmp_path / "code.toml"
    path.write_text(text)
    return path


def test_a_good_file_loads(tmp_path):
    specs = _load_code_file(_write(tmp_path, _GOOD_FILE), "p", "r")
    assert len(specs) == 1
    code_spec = specs[0]
    assert code_spec.column == "kind_code"
    assert code_spec.added_column == "kind_code_name"
    assert [code_value.value for code_value in code_spec.values] == [1, 5]
    assert [code_value.name for code_value in code_spec.values] == ["one", "five"]


@pytest.mark.parametrize(
    "old_text, new_text",
    [
        ("value = 5", "value = 1"),
        ('name = "five"', 'name = "one"'),
        ('name = "five"', 'name = "Five Is Not Snake"'),
        ("value = 5", 'value = "5"'),
        ("value = 5", "value = true"),
        ('meaning = "second"', "meaning = 2"),
        ('added_column = "kind_code_name"', 'added_column = "Not Snake"'),
        ('page = "pg"', 'page = "pg"\nextra = 1'),
    ],
)
def test_a_wrong_code_is_refused(tmp_path, old_text, new_text):
    path = _write(tmp_path, _GOOD_FILE.replace(old_text, new_text))
    with pytest.raises(SpecificationError):
        _load_code_file(path, "p", "r")


def test_a_wrong_product_or_release_is_refused(tmp_path):
    path = _write(tmp_path, _GOOD_FILE)
    with pytest.raises(SpecificationError, match="another product"):
        _load_code_file(path, "other", "r")
    with pytest.raises(SpecificationError, match="another release"):
        _load_code_file(path, "p", "other")


def test_a_wrong_file_key_is_refused(tmp_path):
    path = _write(tmp_path, _GOOD_FILE + "\nsurprise = 1\n")
    with pytest.raises(SpecificationError, match="wrong keys"):
        _load_code_file(path)


def test_text_that_is_not_toml_is_refused(tmp_path):
    with pytest.raises(SpecificationError, match="not valid TOML"):
        _load_code_file(_write(tmp_path, "this is = = not toml"))


def test_a_product_without_a_file_has_no_codes():
    assert code_specs("a_product_with_no_code_file", _RELEASE) == ()


def test_the_packaged_file_loads():
    specs = code_specs(_PRODUCT, _RELEASE)
    assert len(specs) == 1
    code_spec = specs[0]
    assert isinstance(code_spec, CodeSpec)
    assert code_spec.column == "normalisation_method"
    values_and_names = [(code_value.value, code_value.name) for code_value in code_spec.values]
    assert values_and_names == [
        (0, "not_normalised"),
        (2, "spurious_flux"),
        (3, "divided_by_median"),
        (4, "negative_median_not_normalised"),
    ]


def test_names_for_known_unknown_and_masked_values(tmp_path):
    code_spec = _load_code_file(_write(tmp_path, _GOOD_FILE))[0]
    values = numpy.ma.MaskedArray(
        data=numpy.array([1, 5, 7, 1, 5], dtype=numpy.int16),
        mask=[False, False, False, True, False],
    )
    names = names_for(values, code_spec)
    assert names.tolist() == ["one", "five", "unknown", "masked", "five"]
    assert names_for(values, code_spec, unknown_name="other").tolist() == [
        "one",
        "five",
        "other",
        "masked",
        "five",
    ]


def test_names_for_a_plain_array_and_an_empty_one(tmp_path):
    code_spec = _load_code_file(_write(tmp_path, _GOOD_FILE))[0]
    assert names_for(numpy.array([5, 1]), code_spec).tolist() == ["five", "one"]
    assert names_for(numpy.array([], dtype=numpy.int16), code_spec).shape == (0,)
