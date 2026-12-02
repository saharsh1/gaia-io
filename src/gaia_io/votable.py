"""Read a query result as the archive served it (a VOTable file).

Contract
--------
NOTES_KEY = "gaia_io_notes"
    The key in ``table.meta`` that holds the notes of the reader.

result_was_cut(path) -> bool
    True when the file holds ``<INFO name="QUERY_STATUS" value="OVERFLOW">``:
    the archive stopped at its row limit and the table is incomplete (TAP
    1.1, section 2.9; VOTable 1.4, section 7).  astropy does not keep this
    element in the table it reads, so the file itself is scanned.

read_votable(path) -> astropy Table
    Reads a VOTable file.  ``table.meta[NOTES_KEY]`` is a list of text lines:
    empty when astropy read the file as it is; one line per column when the
    fallback below was needed; one last line when column names were changed
    to lower case ("column names changed to lower case: N").  The archive
    serves some names in upper or mixed case; the Gaia data model writes them
    in lower case.  If two names differ only by case, none is changed and the
    line says so.  Any failure raises SpecificationError with a fixed message.

Why there is a fallback
-----------------------
The archive may serve a column that is an array of text values, declared as
``<FIELD arraysize="50x*" datatype="char" ...>``.  That is valid VOTable, but
astropy cannot read it: it stops with an error of class ``E01`` ("Invalid size
specifier").  The served file is kept unchanged.  The fallback reads a COPY of
the text, in memory, in which each such arraysize is replaced by ``*``; the
column is then read as one text value per row.  A note in the table's
metadata says which columns were read this way.

Rules
-----
- The file on disk is never written, changed or deleted (the lower-casing of
  column names happens on the table in memory only).
- Error messages are fixed strings: never a path, an identifier or server text.
"""

import io
import re
import warnings
from pathlib import Path

from gaia_io.errors import SpecificationError

NOTES_KEY = "gaia_io_notes"

_UNREADABLE = "the query result could not be read"
_TEXT_ARRAY_SIZE = re.compile(r"^\d+x(\d+|\*)$")
_FIELD_TAG = re.compile(r"<FIELD\b[^>]*>")
_ATTRIBUTE = re.compile(r"""([A-Za-z_][\w:.\-]*)\s*=\s*("[^"]*"|'[^']*')""")
_TEXT_DATATYPES = ("char", "unicodeChar")


def _read_astropy(source):
    """Read a VOTable with astropy, ignoring its warnings.

    Inputs: a path or a file-like object.
    Returns: the astropy Table.
    """
    from astropy.table import Table

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Table.read(source, format="votable")


def _field_attributes(tag_text: str) -> dict:
    """Return the attributes of one start tag as a dict of name -> value.

    Inputs: the text of the tag, such as ``<FIELD name="a" datatype="char">``.
    Returns: dict of attribute name to value, without the quotes.
    """
    attributes = {}
    for match in _ATTRIBUTE.finditer(tag_text):
        attributes[match.group(1)] = match.group(2)[1:-1]
    return attributes


def _replace_text_array_sizes(text: str) -> tuple[str, list[str]]:
    """Replace the arraysize of every text-array FIELD by ``*`` in a copy.

    Inputs: the VOTable text.
    Returns: (new text, names of the fields that were changed).  A field is
    changed when its datatype is ``char`` or ``unicodeChar`` and its arraysize
    looks like ``<digits>x<digits or *>``.
    """
    changed_names = []

    def replace_one_tag(match):
        tag_text = match.group(0)
        attributes = _field_attributes(tag_text)
        if attributes.get("datatype") not in _TEXT_DATATYPES:
            return tag_text
        array_size = attributes.get("arraysize")
        if array_size is None or not _TEXT_ARRAY_SIZE.match(array_size):
            return tag_text
        changed_names.append(attributes.get("name", "unnamed"))
        return re.sub(
            r"""(arraysize\s*=\s*)("[^"]*"|'[^']*')""",
            lambda size_match: size_match.group(1) + '"*"',
            tag_text,
            count=1,
        )

    new_text = _FIELD_TAG.sub(replace_one_tag, text)
    return new_text, changed_names


def _lower_case_column_names(table) -> list[str]:
    """Rename every column whose name is not lower case to its lower-case form.

    Inputs: the astropy Table (changed in place).
    Returns: the list of notes to append (empty, or one line).  If two columns
    would have the same name after lower-casing, no column is renamed and the
    note says so.
    """
    old_names = list(table.colnames)
    new_names = [name.lower() for name in old_names]
    names_to_change = [
        (old_name, new_name)
        for old_name, new_name in zip(old_names, new_names)
        if old_name != new_name
    ]
    if len(names_to_change) == 0:
        return []
    if len(set(new_names)) != len(new_names):
        return ["column names differ only by case; left unchanged"]
    for old_name, new_name in names_to_change:
        table.rename_column(old_name, new_name)
    return [f"column names changed to lower case: {len(names_to_change)}"]


# The blocks of a file scanned at a time, and how much of the end of one
# block is scanned again with the next, so that a tag cut by the block
# boundary is still seen whole (a tag of this kind is far shorter).
_SCAN_BLOCK_BYTES = 1 << 20
_SCAN_OVERLAP_BYTES = 4096
_INFO_TAG = re.compile(rb"<INFO\b[^>]*>")
_QUERY_STATUS_NAME = re.compile(rb"""\bname\s*=\s*["']QUERY_STATUS["']""")
_OVERFLOW_VALUE = re.compile(rb"""\bvalue\s*=\s*["']OVERFLOW["']""")


def result_was_cut(path) -> bool:
    """Say whether the archive cut a query result at its row limit.

    Inputs: path of the VOTable file as the archive served it.
    Returns: True if an INFO element has the name QUERY_STATUS and the value
    OVERFLOW (in either order of the two attributes), else False.  The file
    is read in blocks and not changed.
    """
    # step 1, read the file block by block, keeping the end of the last block
    carried = b""
    with open(path, "rb") as handle:
        while True:
            block = handle.read(_SCAN_BLOCK_BYTES)
            if not block:
                return False
            text = carried + block
            # step 2, every INFO start tag of this stretch of the file
            for tag in _INFO_TAG.finditer(text):
                tag_text = tag.group(0)
                if _QUERY_STATUS_NAME.search(tag_text) and _OVERFLOW_VALUE.search(tag_text):
                    return True
            carried = text[-_SCAN_OVERLAP_BYTES:]


def read_votable(path):
    """Read a served VOTable file as an astropy Table, fully in memory.

    The archive serves some column names in upper or mixed case (for example
    ``SOURCE_ID``), while the Gaia data model writes them in lower case.  The
    returned table has lower-case column names; a note says how many were
    renamed.  If two names would collide after lower-casing, none is renamed.

    Inputs
    ------
    path : the path of the VOTable file (str or Path).

    Returns
    -------
    The astropy Table.  ``table.meta[NOTES_KEY]`` is a list of text lines: an
    empty list when the file was read as it is; else one line per text-array
    column that was read as one text value per row (first), then one line
    about the column names when any were renamed or left unchanged by the
    collision rule.  The file is not changed.

    Raises
    ------
    SpecificationError("the query result could not be read") if the file is
    not a readable VOTable, also after the fallback.
    """
    try:
        table = _read_astropy(path)
    except Exception as error:
        if type(error).__name__ != "E01":
            raise SpecificationError(_UNREADABLE) from None
    else:
        table.meta[NOTES_KEY] = _lower_case_column_names(table)
        return table

    # Only an astropy E01 error comes here.  Work on a copy of the text.
    changed_names = []
    try:
        original_text = Path(path).read_bytes().decode("utf-8")
        new_text, changed_names = _replace_text_array_sizes(original_text)
        table = _read_astropy(io.BytesIO(new_text.encode("utf-8")))
    except Exception:
        raise SpecificationError(_UNREADABLE) from None
    if len(changed_names) == 0:
        raise SpecificationError(_UNREADABLE)
    notes = []
    for column_name in changed_names:
        notes.append(f"text-array column read as one text value per row: {column_name}")
    notes.extend(_lower_case_column_names(table))
    table.meta[NOTES_KEY] = notes
    return table
