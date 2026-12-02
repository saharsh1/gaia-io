"""Tests of the epoch-image acquisition flags: the width of a stored value, fields, and the preset."""

import astropy.table
import numpy
import pytest

from gaia_io import mask
from gaia_io.errors import SpecificationError
from gaia_io.flagbits import (
    FlagBit,
    FlagField,
    FlagSpec,
    _load_flag_file,
    decode,
    decode_fields,
    flag_specs,
    unknown_bits,
)

_PRODUCT = "epoch_image"
_RELEASE = "DR4_RC3"
_ALL_BYTES = numpy.arange(256)


def _spec_of(column_name):
    """Return the packaged FlagSpec of one column of epoch_image."""
    for flag_spec in flag_specs(_PRODUCT, _RELEASE):
        if flag_spec.column == column_name:
            return flag_spec
    raise AssertionError(f"no flag spec for {column_name}")


def _stored_as_int16(byte_values):
    """Return bytes 0..255 as the files store them: sign-extended into int16 (0xD0 -> -48)."""
    return numpy.asarray(byte_values, dtype=numpy.uint8).view(numpy.int8).astype(numpy.int16)


def test_packaged_spec_has_both_columns_as_bytes():
    acquisition_spec = _spec_of("ccd_acq_flags")
    gate_spec = _spec_of("gates")
    assert acquisition_spec.value_bits == 8
    assert gate_spec.value_bits == 8
    assert sorted(flag_bit.bit for flag_bit in acquisition_spec.bits) == list(range(8))
    assert sorted(flag_bit.bit for flag_bit in gate_spec.bits) == [4, 5, 6, 7]
    assert [(flag_field.name, flag_field.lowest_bit, flag_field.bit_count) for flag_field in gate_spec.fields] == [
        ("number", 0, 4)
    ]
    for flag_spec in (acquisition_spec, gate_spec):
        assert flag_spec.page.startswith("DR4-draft data model, p")


@pytest.mark.parametrize("bit_number", range(8))
def test_each_acquisition_bit_alone(bit_number):
    acquisition_spec = _spec_of("ccd_acq_flags")
    stored = _stored_as_int16([1 << bit_number])
    decoded = decode(stored, acquisition_spec)
    for flag_bit in acquisition_spec.bits:
        column_name = f"{acquisition_spec.prefix}_{flag_bit.name}"
        assert decoded[column_name].tolist() == [flag_bit.bit == bit_number]
    assert unknown_bits(stored, acquisition_spec).tolist() == [False]


def test_a_sign_extended_byte_decodes_as_its_byte():
    acquisition_spec = _spec_of("ccd_acq_flags")
    stored = _stored_as_int16(_ALL_BYTES)
    assert stored[0xD0] == -48
    decoded = decode(stored, acquisition_spec)
    for flag_bit in acquisition_spec.bits:
        expected = (_ALL_BYTES & (1 << flag_bit.bit)) != 0
        assert decoded[f"acq_{flag_bit.name}"].tolist() == expected.tolist()
    assert not unknown_bits(stored, acquisition_spec).any()


def test_a_stored_number_that_is_no_byte_has_an_unknown_bit():
    acquisition_spec = _spec_of("ccd_acq_flags")
    stored = numpy.array([-129, -128, 255, 256, 300], dtype=numpy.int16)
    assert unknown_bits(stored, acquisition_spec).tolist() == [True, False, False, True, True]


def test_the_gate_number_is_the_four_low_bits():
    gate_spec = _spec_of("gates")
    stored = _stored_as_int16(_ALL_BYTES)
    numbers = decode_fields(stored, gate_spec)["gate_number"]
    assert numbers.dtype == numpy.int64
    assert numbers.tolist() == (_ALL_BYTES & 0x0F).tolist()
    assert not unknown_bits(stored, gate_spec).any()


def test_a_masked_value_gives_a_masked_field():
    gate_spec = _spec_of("gates")
    stored = numpy.ma.MaskedArray([4, 5], mask=[False, True], dtype=numpy.int16)
    numbers = decode_fields(stored, gate_spec)["gate_number"]
    assert numpy.ma.getmaskarray(numbers).tolist() == [False, True]
    assert numbers[0] == 4
    assert decode(stored, gate_spec)["gate_multiple"].tolist() == [False, False]


def test_an_unlisted_bit_outside_a_field_is_unknown():
    spec = FlagSpec(
        column="c",
        prefix="p",
        page="",
        bit_offset=0,
        bits=(FlagBit(bit=7, name="top", meaning="m"),),
        value_bits=8,
        fields=(FlagField(name="low", lowest_bit=0, bit_count=2, meaning="m"),),
    )
    values = numpy.array([0x83, 0x04, 0x40], dtype=numpy.int16)
    assert unknown_bits(values, spec).tolist() == [False, True, True]


def _flag_file_text(flag_lines, field_block):
    """Return a flag file with one 8-bit flag, bit 7 listed, and the given field block."""
    text = 'product = "p"\nrelease = "r"\n\n[[flag]]\ncolumn = "c"\nprefix = "x"\n'
    text += 'bit_offset = 0\npage = ""\n' + flag_lines
    text += '\n[[flag.bit]]\nbit = 7\nname = "top"\nmeaning = "m"\n'
    text += field_block
    return text


def _field_block(lowest_bit, bit_count, name="number"):
    return f'\n[[flag.field]]\nname = "{name}"\nlowest_bit = {lowest_bit}\nbit_count = {bit_count}\nmeaning = "m"\n'


def _load_text(tmp_path, text):
    path = tmp_path / "flags.toml"
    path.write_text(text)
    return _load_flag_file(path)


def test_a_valid_field_loads(tmp_path):
    specs = _load_text(tmp_path, _flag_file_text("value_bits = 8\n", _field_block(0, 4)))
    assert specs[0].value_bits == 8
    assert specs[0].fields == (FlagField(name="number", lowest_bit=0, bit_count=4, meaning="m"),)


def test_a_file_without_the_optional_keys_keeps_64_bits(tmp_path):
    specs = _load_text(tmp_path, _flag_file_text("", ""))
    assert specs[0].value_bits == 64
    assert specs[0].fields == ()


def test_a_field_that_shares_a_bit_raises(tmp_path):
    with pytest.raises(SpecificationError, match="shares a bit"):
        _load_text(tmp_path, _flag_file_text("value_bits = 8\n", _field_block(6, 2)))


def test_two_fields_that_overlap_raise(tmp_path):
    blocks = _field_block(0, 3, "a") + _field_block(2, 2, "b")
    with pytest.raises(SpecificationError, match="shares a bit"):
        _load_text(tmp_path, _flag_file_text("value_bits = 8\n", blocks))


def test_a_field_outside_the_value_raises(tmp_path):
    with pytest.raises(SpecificationError, match="outside the value"):
        _load_text(tmp_path, _flag_file_text("value_bits = 6\n", _field_block(0, 2)).replace(
            "bit = 7", "bit = 5"
        ).replace("lowest_bit = 0", "lowest_bit = 5"))


def test_a_bit_outside_the_value_raises(tmp_path):
    with pytest.raises(SpecificationError, match="outside 0..5"):
        _load_text(tmp_path, _flag_file_text("value_bits = 6\n", ""))


@pytest.mark.parametrize("width_text", ["0", "65", "true", '"8"'])
def test_a_bad_value_width_raises(tmp_path, width_text):
    with pytest.raises(SpecificationError, match="value_bits"):
        _load_text(tmp_path, _flag_file_text(f"value_bits = {width_text}\n", ""))


def test_a_field_name_that_repeats_a_bit_name_raises(tmp_path):
    with pytest.raises(SpecificationError, match="duplicate bit name"):
        _load_text(tmp_path, _flag_file_text("value_bits = 8\n", _field_block(0, 2, "top")))


def _flag_table(ccd_index, acquisition_bytes, gate_bytes):
    """Build the part of a tidy epoch-image table that the preset reads.

    Inputs: one detector slot, acquisition byte and gate byte per line.
    Returns: a Table with ccd_index, the two stored columns (sign-extended
    int16) and their decoded columns, as tidy adds them.
    """
    table = astropy.table.Table()
    table["ccd_index"] = numpy.asarray(ccd_index, dtype=numpy.int64)
    table["ccd_acq_flags"] = _stored_as_int16(acquisition_bytes)
    table["gates"] = _stored_as_int16(gate_bytes)
    return _with_decoded_columns(table)


def _with_decoded_columns(table):
    """Add the decoded bit, field and unknown-bit columns of both flag columns, as tidy adds them."""
    for flag_spec in flag_specs(_PRODUCT, _RELEASE):
        for name, values in decode(table[flag_spec.column], flag_spec).items():
            table[name] = values
        for name, values in decode_fields(table[flag_spec.column], flag_spec).items():
            table[name] = values
        table[f"{flag_spec.prefix}_unknown_bit"] = unknown_bits(table[flag_spec.column], flag_spec)
    return table


def test_usable_windows_is_the_notebook_rule_on_every_byte_pair():
    # Every pair (acquisition byte, gate byte), on slot AF5.
    acquisition_bytes = numpy.repeat(_ALL_BYTES, 256)
    gate_bytes = numpy.tile(_ALL_BYTES, 256)
    table = _flag_table(numpy.full(len(acquisition_bytes), 5), acquisition_bytes, gate_bytes)
    keep, report = mask.apply_preset(table, _PRODUCT, _RELEASE, "usable_windows")
    notebook_keep = (gate_bytes == 0) & ((acquisition_bytes & 0xBF) == 0)
    assert keep.tolist() == notebook_keep.tolist()
    assert report.kept == 2


def test_usable_windows_drops_the_sky_mapper():
    table = _flag_table([0, 1, 9], [0x40, 0x40, 0x40], [12, 0, 0])
    keep, report = mask.apply_preset(table, _PRODUCT, _RELEASE, "usable_windows")
    assert keep.tolist() == [False, True, True]
    assert report.rules[0][0] == "not_sky_mapper"
    assert report.rules[0][1] == 1


def test_each_rule_of_usable_windows_removes_its_own_line():
    # One line per acquisition bit except 6, one per gate bit, one gated line.
    acquisition_bits = [7, 5, 4, 3, 2, 1, 0]
    gate_bits = [7, 6, 5, 4]
    acquisition_bytes = [1 << bit for bit in acquisition_bits] + [0] * len(gate_bits) + [0]
    gate_bytes = [0] * len(acquisition_bits) + [1 << bit for bit in gate_bits] + [3]
    lines = len(acquisition_bytes)
    table = _flag_table(numpy.full(lines, 2), acquisition_bytes, gate_bytes)
    keep, report = mask.apply_preset(table, _PRODUCT, _RELEASE, "usable_windows")
    assert not keep.any()
    removed_alone = {rule_name: removed for rule_name, removed, _, _ in report.rules}
    assert removed_alone.pop("not_sky_mapper") == 0
    # On valid bytes the two rules for a stored number that is not a byte remove nothing.
    assert removed_alone.pop("acquisition_flags_readable") == 0
    assert removed_alone.pop("gate_flags_readable") == 0
    assert set(removed_alone.values()) == {1}
    assert len(removed_alone) == lines


def test_usable_windows_drops_a_stored_number_that_is_not_a_byte():
    # 256 and -256 are not bytes, and their lowest 8 bits are all 0: no bit rule sees them.
    table = astropy.table.Table()
    table["ccd_index"] = numpy.array([3, 3, 3, 3], dtype=numpy.int64)
    table["ccd_acq_flags"] = numpy.array([0, 256, 0, -256], dtype=numpy.int16)
    table["gates"] = numpy.array([0, 0, 256, 0], dtype=numpy.int16)
    table = _with_decoded_columns(table)
    keep, report = mask.apply_preset(table, _PRODUCT, _RELEASE, "usable_windows")
    assert keep.tolist() == [True, False, False, False]
    removed_alone = {rule_name: removed for rule_name, removed, _, _ in report.rules}
    assert removed_alone["acquisition_flags_readable"] == 2
    assert removed_alone["gate_flags_readable"] == 1


def test_every_rule_of_usable_windows_cites_a_page():
    presets = mask._packaged_presets(_PRODUCT, _RELEASE)
    for rule in presets["usable_windows"]:
        assert rule.page.startswith("DR4-draft data model, p")
        assert rule.reason != ""
