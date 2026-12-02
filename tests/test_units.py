"""Tests of gaia_io.units: reading unit text and converting with astropy."""

import astropy.units
import numpy
import pytest

from gaia_io import units
from gaia_io.errors import SpecificationError


def test_parse_file_unit_reads_known_units():
    assert units.parse_file_unit("ns") == astropy.units.Unit("ns")
    assert units.parse_file_unit("mas") == astropy.units.Unit("mas")
    assert units.parse_file_unit("deg") == astropy.units.Unit("deg")


def test_parse_file_unit_empty_text_gives_none():
    assert units.parse_file_unit("") is None
    assert units.parse_file_unit("   ") is None


def test_parse_file_unit_never_raises_on_odd_text():
    # Only "does not raise" is asserted: the result may be a unit or None.
    units.parse_file_unit("'electron'.s**-1")
    units.parse_file_unit("um**-1")
    units.parse_file_unit("not a unit at all !!")


def test_convert_with_no_known_unit_raises():
    with pytest.raises(SpecificationError, match="no unit is known for column: some_column"):
        units.convert([1.0], "", "", "d", "some_column")


def test_convert_with_disagreeing_units_raises():
    with pytest.raises(SpecificationError, match="differs from the specification: some_column"):
        units.convert([1.0], "ns", "s", "d", "some_column")


def test_convert_uses_the_file_unit():
    quantity, note = units.convert([1.0], "ns", "ns", "d", "some_column")
    assert note == ""
    assert quantity.unit == astropy.units.Unit("d")


def test_convert_uses_the_specification_unit_when_the_file_has_none():
    quantity, note = units.convert([1.0], "", "ns", "d", "some_column")
    assert note == "unit asserted by the specification"
    assert quantity.unit == astropy.units.Unit("d")


def test_convert_with_an_unconvertible_target_raises():
    with pytest.raises(SpecificationError, match="cannot be converted: some_column"):
        units.convert([1.0], "mas", "mas", "d", "some_column")


def test_convert_integer_nanoseconds_to_days_matches_astropy():
    nanoseconds = numpy.array([0, 1, 86_400_000_000_000, 123_456_789_012_345], dtype=numpy.int64)
    quantity, note = units.convert(nanoseconds, "ns", "ns", "d", "some_column")
    expected = (nanoseconds * astropy.units.Unit("ns")).to(astropy.units.Unit("d"))
    numpy.testing.assert_allclose(quantity.value, expected.value)
    assert quantity.unit == astropy.units.Unit("d")
