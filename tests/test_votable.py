"""Tests of gaia_io.votable.  No network."""

import numpy as np
import pytest
from astropy.table import Table

from gaia_io.errors import SpecificationError
from gaia_io.votable import NOTES_KEY, read_votable

_TEXT_ARRAY_VOTABLE = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
 <RESOURCE type="results">
  <TABLE>
   <FIELD datatype="long" name="source_id"/>
   <FIELD arraysize="50x*" datatype="char" name="original_solution_types"/>
   <DATA>
    <TABLEDATA>
     <TR><TD>11</TD><TD>OrbitalTargetedSearch</TD></TR>
     <TR><TD>22</TD><TD>SB1</TD></TR>
    </TABLEDATA>
   </DATA>
  </TABLE>
 </RESOURCE>
</VOTABLE>
"""


def test_an_ordinary_votable_reads_back_equal(tmp_path):
    planted = Table(
        {
            "source_id": np.array([1, 2, 3], dtype=np.int64),
            "value": np.array([0.5, 1.5, 2.5]),
        }
    )
    path = tmp_path / "plain.vot"
    planted.write(path, format="votable")

    result = read_votable(path)

    assert np.array_equal(result["source_id"], planted["source_id"])
    assert np.allclose(result["value"], planted["value"])
    assert result.meta[NOTES_KEY] == []


def test_a_text_array_column_is_read_with_a_note_and_the_file_is_unchanged(tmp_path):
    path = tmp_path / "text_array.vot"
    path.write_text(_TEXT_ARRAY_VOTABLE, encoding="utf-8")

    try:
        Table.read(path, format="votable")
    except Exception as error:
        assert type(error).__name__ == "E01"
    else:
        pytest.skip("this astropy reads text arrays")

    bytes_before = path.read_bytes()

    result = read_votable(path)

    assert len(result) == 2
    assert [str(value) for value in result["original_solution_types"]] == [
        "OrbitalTargetedSearch",
        "SB1",
    ]
    assert list(result["source_id"]) == [11, 22]
    notes = result.meta[NOTES_KEY]
    assert len(notes) == 1
    assert "original_solution_types" in notes[0]
    assert path.read_bytes() == bytes_before


def test_mixed_case_column_names_are_lower_cased_with_a_note(tmp_path):
    planted = Table(
        {
            "SOURCE_ID": np.array([1, 2], dtype=np.int64),
            "Designation": np.array(["a", "b"]),
            "solution_id": np.array([5, 6], dtype=np.int64),
        }
    )
    path = tmp_path / "mixed_case.vot"
    planted.write(path, format="votable")
    bytes_before = path.read_bytes()

    result = read_votable(path)

    assert result.colnames == ["source_id", "designation", "solution_id"]
    assert list(result["source_id"]) == [1, 2]
    assert result.meta[NOTES_KEY] == ["column names changed to lower case: 2"]
    assert path.read_bytes() == bytes_before


def test_lower_case_column_names_get_no_case_note(tmp_path):
    planted = Table({"source_id": np.array([1], dtype=np.int64)})
    path = tmp_path / "lower_case.vot"
    planted.write(path, format="votable")

    result = read_votable(path)

    assert result.colnames == ["source_id"]
    assert result.meta[NOTES_KEY] == []


def test_names_that_differ_only_by_case_are_left_unchanged(tmp_path):
    planted = Table(
        {
            "A": np.array([1], dtype=np.int64),
            "a": np.array([2], dtype=np.int64),
        }
    )
    path = tmp_path / "collision.vot"
    planted.write(path, format="votable")

    result = read_votable(path)

    assert result.colnames == ["A", "a"]
    assert result.meta[NOTES_KEY] == ["column names differ only by case; left unchanged"]


def test_the_fallback_path_also_lower_cases_and_keeps_its_note_first(tmp_path):
    upper_case_text = _TEXT_ARRAY_VOTABLE.replace(
        'name="original_solution_types"', 'name="ORIGINAL_SOLUTION_TYPES"'
    )
    path = tmp_path / "text_array_upper.vot"
    path.write_text(upper_case_text, encoding="utf-8")

    try:
        Table.read(path, format="votable")
    except Exception as error:
        assert type(error).__name__ == "E01"
    else:
        pytest.skip("this astropy reads text arrays")

    result = read_votable(path)

    assert result.colnames == ["source_id", "original_solution_types"]
    notes = result.meta[NOTES_KEY]
    assert len(notes) == 2
    assert "ORIGINAL_SOLUTION_TYPES" in notes[0]
    assert notes[1] == "column names changed to lower case: 1"


def test_a_file_that_is_not_a_votable_raises_specification_error(tmp_path):
    path = tmp_path / "not_a_votable.vot"
    path.write_text("this is plain text, not XML\n", encoding="utf-8")

    with pytest.raises(SpecificationError) as error_info:
        read_votable(path)

    assert str(error_info.value) == "the query result could not be read"
    assert str(tmp_path) not in str(error_info.value)
