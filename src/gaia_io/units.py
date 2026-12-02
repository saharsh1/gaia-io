"""Units: read the unit text of a file and convert with astropy.

This module holds no conversion factor and no unit name.  The unit of a
column comes from the stored file, or from the column specification when the
file has none.  Astropy does every conversion.

Contract
--------
parse_file_unit(text) -> astropy unit or None      (never raises)
convert(values, unit_in_file, specification_unit, target_unit, column_name)
    -> (astropy Quantity, note)
"""

import warnings

import astropy.units
import numpy

from gaia_io.errors import SpecificationError


def parse_file_unit(text):
    """Read the unit text of a file header.

    Inputs: text, the unit text (for example the FITS TUNITn text); may be
    empty.
    Returns: an astropy unit, or None if the text is empty or astropy cannot
    read it.  Never raises for a bad unit text.
    """
    if text is None:
        return None
    stripped_text = text.strip()
    if stripped_text == "":
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return astropy.units.Unit(stripped_text, format="fits")
        except (ValueError, TypeError):
            pass
        try:
            return astropy.units.Unit(stripped_text)
        except (ValueError, TypeError):
            return None


def convert(values, unit_in_file, specification_unit, target_unit, column_name):
    """Attach a unit to values and convert them to a target unit.

    Inputs:
        values              array-like numbers, in the unit of the file
        unit_in_file        unit text of the file (may be empty)
        specification_unit  unit text of the specification (may be empty)
        target_unit         unit text to convert to
        column_name         name of the column, used only in error messages
    Returns: (quantity, note).  quantity is an astropy Quantity in the target
    unit.  note is "" when the file gave the unit, and
    "unit asserted by the specification" when the specification gave it.
    Raises SpecificationError if no unit is known, if the file and the
    specification disagree, or if the unit cannot be converted.
    """
    file_unit = parse_file_unit(unit_in_file)

    if specification_unit.strip() != "":
        specification_unit_object = astropy.units.Unit(specification_unit)
    else:
        specification_unit_object = None

    if file_unit is None and specification_unit_object is None:
        raise SpecificationError(f"no unit is known for column: {column_name}")

    if file_unit is not None and specification_unit_object is not None:
        if file_unit != specification_unit_object:
            raise SpecificationError(
                f"the unit in the file differs from the specification: {column_name}"
            )

    if file_unit is not None:
        unit_used = file_unit
        note = ""
    else:
        unit_used = specification_unit_object
        note = "unit asserted by the specification"

    quantity = numpy.asarray(values) * unit_used
    try:
        converted = quantity.to(astropy.units.Unit(target_unit))
    except astropy.units.UnitConversionError:
        raise SpecificationError(f"the unit cannot be converted: {column_name}") from None
    return converted, note
