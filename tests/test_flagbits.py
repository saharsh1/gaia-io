"""Tests of gaia_io.flagbits: decoding of bit-mask columns, and the flag file rules."""

import numpy
import pytest

from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.flagbits import (
    FlagBit,
    FlagSpec,
    _load_flag_file,
    decode,
    flag_specs,
    unknown_bits,
)

_PRODUCT = "epoch_rv_single"
_RELEASE = "DR4_RC3"
_FLAG_COLUMN = "rv_invalid_reason"


def _spec(bit_offset, numbers=(1, 3, 5)):
    """Return a FlagSpec with prefix 'p' and bits named b<number>."""
    bits = tuple(FlagBit(bit=number, name=f"b{number}", meaning="m") for number in numbers)
    return FlagSpec(column="c", prefix="p", page="", bit_offset=bit_offset, bits=bits)


def _flag_file_text(flag_lines="", bit_blocks=None, product=_PRODUCT, release=_RELEASE):
    """Return the text of a flag file; bit_blocks is a list of (bit, name) pairs."""
    if bit_blocks is None:
        bit_blocks = [(1, "first"), (2, "second")]
    text = f'product = "{product}"\nrelease = "{release}"\n\n[[flag]]\n'
    text += 'column = "c"\nprefix = "p"\nbit_offset = 0\npage = ""\n' + flag_lines
    for bit, name in bit_blocks:
        text += f'\n[[flag.bit]]\nbit = {bit}\nname = "{name}"\nmeaning = "m"\n'
    return text


def _load_text(tmp_path, text, **kwargs):
    path = tmp_path / "flags.toml"
    path.write_text(text)
    return _load_flag_file(path, **kwargs)


def test_decode_offset_zero():
    spec = _spec(bit_offset=0)
    values = numpy.array([0, 1 << 1, 1 << 3, (1 << 1) | (1 << 5)], dtype=numpy.int64)
    decoded = decode(values, spec)
    assert list(decoded) == ["p_b1", "p_b3", "p_b5"]
    assert decoded["p_b1"].tolist() == [False, True, False, True]
    assert decoded["p_b3"].tolist() == [False, False, True, False]
    assert decoded["p_b5"].tolist() == [False, False, False, True]
    assert decoded["p_b1"].dtype == bool


def test_decode_offset_one():
    spec = _spec(bit_offset=1)
    values = numpy.array([1 << 0, 1 << 2, 1 << 4, 1 << 1], dtype=numpy.int64)
    decoded = decode(values, spec)
    assert decoded["p_b1"].tolist() == [True, False, False, False]
    assert decoded["p_b3"].tolist() == [False, True, False, False]
    assert decoded["p_b5"].tolist() == [False, False, True, False]


def test_decode_high_bit_of_signed_and_unsigned_values():
    spec = _spec(bit_offset=0, numbers=(63, 7))
    signed_values = numpy.array([numpy.iinfo(numpy.int64).min, 1 << 7], dtype=numpy.int64)
    decoded = decode(signed_values, spec)
    assert decoded["p_b63"].tolist() == [True, False]
    assert decoded["p_b7"].tolist() == [False, True]
    small_values = numpy.array([0, 128], dtype=numpy.uint8)
    assert decode(small_values, spec)["p_b7"].tolist() == [False, True]


def test_unknown_bits():
    spec = _spec(bit_offset=0)
    values = numpy.array([0, 1 << 1, 1 << 2, (1 << 1) | (1 << 40)], dtype=numpy.int64)
    assert unknown_bits(values, spec).tolist() == [False, False, True, True]
    negative_value = numpy.array([numpy.iinfo(numpy.int64).min], dtype=numpy.int64)
    assert unknown_bits(negative_value, spec).tolist() == [True]


def test_masked_value_decodes_as_false_and_has_no_unknown_bit():
    spec = _spec(bit_offset=0)
    values = numpy.ma.array([1 << 1, (1 << 1) | (1 << 9)], mask=[False, True])
    decoded = decode(values, spec)
    assert decoded["p_b1"].tolist() == [True, False]
    assert unknown_bits(values, spec).tolist() == [False, False]


@pytest.mark.parametrize("dtype", [numpy.float64, bool])
def test_non_integer_column_raises(dtype):
    spec = _spec(bit_offset=0)
    values = numpy.array([0, 1], dtype=dtype)
    with pytest.raises(SpecificationError, match="not an integer column: c"):
        decode(values, spec)
    with pytest.raises(SpecificationError, match="not an integer column: c"):
        unknown_bits(values, spec)


def test_a_valid_file_loads(tmp_path):
    specs = _load_text(tmp_path, _flag_file_text())
    assert len(specs) == 1
    assert specs[0].column == "c"
    assert [flag_bit.name for flag_bit in specs[0].bits] == ["first", "second"]


def test_file_with_wrong_top_level_keys_raises(tmp_path):
    with pytest.raises(SpecificationError, match="wrong keys"):
        _load_text(tmp_path, 'product = "a"\nrelease = "b"\n')
    with pytest.raises(SpecificationError, match="wrong keys"):
        _load_text(tmp_path, 'extra = "x"\n' + _flag_file_text())


def test_flag_with_wrong_keys_raises(tmp_path):
    with pytest.raises(SpecificationError):
        _load_text(tmp_path, _flag_file_text(flag_lines='extra = "x"\n'))


def test_bit_with_wrong_keys_raises(tmp_path):
    text = _flag_file_text() + 'extra = "x"\n'
    with pytest.raises(SpecificationError):
        _load_text(tmp_path, text)


def test_duplicate_bit_numbers_raise(tmp_path):
    with pytest.raises(SpecificationError, match="duplicate bit number"):
        _load_text(tmp_path, _flag_file_text(bit_blocks=[(1, "a"), (1, "b")]))


def test_duplicate_bit_names_raise(tmp_path):
    with pytest.raises(SpecificationError, match="duplicate bit name"):
        _load_text(tmp_path, _flag_file_text(bit_blocks=[(1, "a"), (2, "a")]))


@pytest.mark.parametrize("bit_number", [-1, 64])
def test_bit_number_outside_range_raises(tmp_path, bit_number):
    with pytest.raises(SpecificationError, match="outside 0..63"):
        _load_text(tmp_path, _flag_file_text(bit_blocks=[(bit_number, "a")]))


def test_bit_number_range_depends_on_the_offset(tmp_path):
    text = _flag_file_text(bit_blocks=[(64, "a")]).replace("bit_offset = 0", "bit_offset = 1")
    specs = _load_text(tmp_path, text)
    assert specs[0].bits[0].bit == 64
    with pytest.raises(SpecificationError, match="outside 0..63"):
        _load_text(tmp_path, _flag_file_text(bit_blocks=[(0, "a")]).replace(
            "bit_offset = 0", "bit_offset = 1"
        ))


def test_bad_name_patterns_raise(tmp_path):
    with pytest.raises(SpecificationError, match="not snake_case"):
        _load_text(tmp_path, _flag_file_text(bit_blocks=[(1, "Bad-Name")]))
    with pytest.raises(SpecificationError, match="not snake_case"):
        _load_text(tmp_path, _flag_file_text().replace('prefix = "p"', 'prefix = "P x"'))


def test_product_and_release_mismatch_raise(tmp_path):
    with pytest.raises(SpecificationError, match="another product"):
        _load_text(tmp_path, _flag_file_text(), product_name="other")
    with pytest.raises(SpecificationError, match="another release"):
        _load_text(tmp_path, _flag_file_text(), release_name="other")


def test_invalid_toml_raises(tmp_path):
    with pytest.raises(SpecificationError):
        _load_text(tmp_path, "this is = = not toml")


def test_product_without_a_flag_file_gives_no_specs():
    assert flag_specs("epoch_astrometry", _RELEASE) == ()


def test_unplain_names_raise():
    with pytest.raises(SpecificationError):
        flag_specs("../x", _RELEASE)


def test_packaged_file_loads_and_matches_the_column_specification():
    specs = flag_specs(_PRODUCT, _RELEASE)
    assert len(specs) == 1
    spec = specs[0]
    assert spec.column == _FLAG_COLUMN
    assert len(spec.bits) == 14
    names = [flag_bit.name for flag_bit in spec.bits]
    assert len(set(names)) == 14
    numbers = [flag_bit.bit for flag_bit in spec.bits]
    assert len(set(numbers)) == 14
    record_names = [record.name for record in columns(_PRODUCT, _RELEASE)]
    assert spec.column in record_names
