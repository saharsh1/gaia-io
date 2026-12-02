"""Offline run-through of the walk-through documents, as they are written.

The quickstart, the batch-download manual and the target-list page hold
commands and Python blocks that a reader copies.  These tests take the
blocks from the documents themselves and run them, in their order, against
the fake archive and a temporary data root.  A document that no longer runs
fails here.

What is real and what is a stand-in:
- the commands, the Python blocks and the gaia-io code are real;
- the archive is the fake of ``fake_archive.py``: every source-keyed table
  product is served for every source, and every catalogue query is
  answered with one row;
- the account is a dummy user name and password set in the environment of
  the test; no settings file of this machine is read.
"""

import re
import shlex
from pathlib import Path

import numpy
import pytest
from astropy.table import Table

import gaia_io as gio
import gaia_io.session
from fake_archive import FakeArchive
from gaia_io import cli, products, settings
from test_api import synthetic_table

REPOSITORY = Path(__file__).resolve().parent.parent
QUICKSTART = REPOSITORY / "docs" / "quickstart.md"
BATCH_MANUAL = REPOSITORY / "docs" / "batch_fetch.md"
TARGET_LIST_PAGE = REPOSITORY / "docs" / "new_target_list.md"

# The public sources of the run (tests/PUBLIC_SOURCES.md): Gaia BH3, which
# the documents name, and a second one, so that a group holds two sources.
BH3_SOURCE_ID = 4318465066420528000
SECOND_SOURCE_ID = 2237987199365376
PUBLIC_SOURCE_IDS = [BH3_SOURCE_ID, SECOND_SOURCE_ID]

# The folder the documents use for the list files; the tests put the files
# in the temporary folder instead.
DOCUMENTED_LIST_FOLDER = "~/repos/data/"

# A fenced block with its language word: group 1 is the word, group 2 the text.
FENCED_BLOCK = re.compile(r"```([^\n]*)\n(.*?)```", re.DOTALL)
# The sub-commands of gaia-io that these tests run; the others (query,
# table, open-data, ...) need files or downloads of their own and are
# covered by test_cli, test_tables and test_opendata.
SUB_COMMANDS_RUN_HERE = ("fetch", "catalogue", "status")


def _blocks(document: Path, language: str, start_heading: str = "", end_heading: str = "") -> list[str]:
    """Return the fenced blocks of one language, between two headings.

    Inputs: the document path; the language word of the fence ("bash" or
    "python"); the heading where the part starts ("" for the start of the
    document) and the heading where it ends ("" for the end).
    Returns: the texts of the blocks, in document order.
    """
    text = document.read_text(encoding="utf-8")
    if start_heading:
        text = text[text.index(start_heading) :]
    if end_heading:
        text = text[: text.index(end_heading)]
    found = []
    for block_language, block_text in FENCED_BLOCK.findall(text):
        if block_language.strip() == language:
            found.append(block_text)
    return found


def _gaia_io_command_lines(bash_block: str) -> list[str]:
    """Return the lines of a bash block that run gaia-io, continued lines joined.

    Inputs: the text of one bash block.
    Returns: the command lines that start with ``gaia-io``.
    """
    joined_block = bash_block.replace("\\\n", " ")   # a command continued on the next line
    lines = []
    for line in joined_block.splitlines():
        if line.startswith("gaia-io "):
            lines.append(line)
    return lines


def _served_tables() -> dict:
    """Return what the fake archive serves: every source-keyed table product, for each public source.

    Inputs: none.
    Returns: a dict from (retrieval type, source id) to an astropy Table.
    epoch_astrometry is a synthetic table with the columns of its
    specification, so that tidy, the presets and the per-transit combine of
    the quickstart run on it; the other products are small tables with a
    ``source_id`` column, which the grouped fetch needs to split the rows.
    """
    rng_values = numpy.random.default_rng(20261124)   # seed: the date of the test; only the values of the synthetic table
    astrometry_records = gio.columns.columns("epoch_astrometry", "DR4_RC3")
    served = {}
    for name in products.product_names():
        record = products.product(name)
        if record.kind != "table" or record.keyed_on != "source_id":
            continue
        for source_id in PUBLIC_SOURCE_IDS:
            if name == "epoch_astrometry":
                table = synthetic_table(astrometry_records, 4, rng_values)
                # per-CCD cells as one 2-D column, as a FITS file holds them
                for column_record in astrometry_records:
                    if column_record.kind == "per_ccd":
                        table[column_record.name] = numpy.stack(list(table[column_record.name]))
                table["source_id"] = numpy.full(len(table), source_id, dtype=numpy.int64)
            else:
                table = Table(
                    {
                        "source_id": numpy.full(3, source_id, dtype=numpy.int64),
                        "transit_id": numpy.arange(3, dtype=numpy.int64),
                    }
                )
            served[(record.retrieval_type, source_id)] = table
    return served


def _one_catalogue_row(query_text: str) -> Table:
    """Answer every catalogue query with one row of the columns the documents read.

    Inputs: the query text (not used: every query gets the same row).
    Returns: a one-row Table with ``source_id``, ``dr3_source_id`` and
    ``probable_match``.
    """
    return Table(
        {
            "source_id": numpy.array([BH3_SOURCE_ID], dtype=numpy.int64),
            "dr3_source_id": numpy.array([BH3_SOURCE_ID], dtype=numpy.int64),
            "probable_match": numpy.array([True]),
        }
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A machine as the documents assume it: settings, an account, an archive.

    Inputs: pytest's tmp_path and monkeypatch.
    Returns: a dict with ``folder`` (the working folder, which holds the
    list files), ``data_root`` and ``archive`` (the FakeArchive).
    """
    # step 1: nothing of this machine is read: no settings file, no variable
    for name in ("GAIA_IO_DATA_ROOT", "GAIA_IO_RELEASE", "GAIA_IO_CREDENTIALS_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GAIA_USER", "someone")
    monkeypatch.setenv("GAIA_PASSWORD", "a-dummy-password")

    # step 2: a settings file of the test, with its own data root
    data_root = tmp_path / "data"
    settings_file = tmp_path / "gaia_io.local.toml"
    settings_file.write_text(
        f'[store]\ndata_root = "{data_root}"\n[archive]\nrelease = "DR4_RC3"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [settings_file])

    # step 3: the fake archive in place of the real client, for gio.login and the command line
    archive = FakeArchive(products=_served_tables(), query_results=_one_catalogue_row, chatter=False)
    monkeypatch.setattr(gaia_io.session, "_real_archive_factory", lambda tap_server, data_server: archive)

    # step 4: the list files that the documents name, in the working folder
    folder = tmp_path / "work"
    folder.mkdir()
    list_text = "# public sources\n" + "\n".join(str(source_id) for source_id in PUBLIC_SOURCE_IDS) + "\n"
    for file_name in ("my_list.txt", "my_list_part_aa", "my_list_part_ab"):
        (folder / file_name).write_text(list_text, encoding="utf-8")
    monkeypatch.chdir(folder)
    return {"folder": folder, "data_root": data_root, "archive": archive}


def _run_command_line(line: str, folder: Path, capsys) -> tuple[int, str]:
    """Run one documented gaia-io line through the command line of the package.

    Inputs: the line as documented; the folder that holds the list files;
    pytest's capsys.
    Returns: (return code, printed text).
    """
    line = line.replace(DOCUMENTED_LIST_FOLDER, f"{folder}/")
    words = shlex.split(line)[1:]   # the words after "gaia-io"
    code = cli.main(words)
    printed = capsys.readouterr().out
    return code, printed


def _run_documented_commands(document, world, capsys, start_heading="", end_heading="") -> list[str]:
    """Run every fetch, catalogue and status line of a document part, in order; each must succeed.

    Inputs: the document; the world fixture; capsys; the headings of the part.
    Returns: the lines that were run.
    """
    lines_run = []
    for block in _blocks(document, "bash", start_heading, end_heading):
        for line in _gaia_io_command_lines(block):
            words = shlex.split(line)
            if not any(word in SUB_COMMANDS_RUN_HERE for word in words):
                continue
            code, printed = _run_command_line(line, world["folder"], capsys)
            assert code == 0, f"{document.name}: {line}\n{printed}"
            lines_run.append(line)
    return lines_run


def _run_python_blocks(document, start_heading="", end_heading="") -> dict:
    """Run the Python blocks of a document part, in order, in one namespace.

    Inputs: the document; the headings of the part.
    Returns: the namespace after the last block.
    ``source_ids`` is set beforehand: the quickstart uses it without
    defining it, as the reader's own list.
    """
    namespace = {"source_ids": list(PUBLIC_SOURCE_IDS)}
    for block in _blocks(document, "python", start_heading, end_heading):
        exec(compile(block, f"<{document.name}>", "exec"), namespace)
    return namespace


def test_the_quickstart_python_runs_from_download_to_catalogue(world):
    namespace = _run_python_blocks(QUICKSTART, "## 5. Download", "## 10. ")
    # the download stored the products of Gaia BH3, and the tidy table has one line per CCD
    assert namespace["report"].counts()["failed"] == 0
    assert len(namespace["tidy_table"]) == 40
    assert namespace["keep"].shape == (40,)


def test_the_quickstart_command_line_runs(world, capsys):
    lines_run = _run_documented_commands(QUICKSTART, world, capsys, "## 13. The command line", "## 14. ")
    assert len(lines_run) >= 5


def test_the_batch_manual_runs_as_written(world, capsys):
    # step 1: every fetch, catalogue and status command, in the order of the page
    lines_run = _run_documented_commands(BATCH_MANUAL, world, capsys)
    assert len(lines_run) >= 10

    # step 2: section B6, a second run sends no product request
    world["archive"].calls.clear()
    code, printed = _run_command_line(
        "gaia-io --collection my_list fetch --sources-file ~/repos/data/my_list.txt --products all --group-size 50",
        world["folder"],
        capsys,
    )
    assert code == 0
    product_requests = [call for call in world["archive"].calls if call["method"] == "load_data"]
    assert product_requests == []
    assert "failed 0" in printed

    # step 3: section B8, the lines of status look as the page shows them
    code, printed = _run_command_line(
        "gaia-io --collection my_list status --sources-file ~/repos/data/my_list.txt",
        world["folder"],
        capsys,
    )
    assert "epoch_astrometry: present 2, absent 0" in printed
    assert "sources: 2; with no manifest: 0" in printed
    assert re.search(r"catalogue all_source_flags: 1 rows, signed in", printed)

    # step 4: the Python blocks of the page, after the store holds the products
    namespace = _run_python_blocks(BATCH_MANUAL)
    assert namespace["report"].counts()["failed"] == 0
    assert len(namespace["source_ids"]) == 2


def test_the_target_list_page_runs_as_written(world, capsys):
    lines_run = _run_documented_commands(TARGET_LIST_PAGE, world, capsys)
    assert len(lines_run) == 3
    namespace = _run_python_blocks(TARGET_LIST_PAGE)
    assert len(namespace["kept_allwise_rows"]) == 1
