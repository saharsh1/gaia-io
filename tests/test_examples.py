"""Offline checks of the example scripts and of the notebook builder.

No data and no network are needed.
"""

import importlib.util
import re
from pathlib import Path

import pytest

import gaia_io

REPOSITORY = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((REPOSITORY / "examples").glob("*.py"))

LIVE_CALL_PATTERN = re.compile(
    r"gio\.(login|fetch_many|fetch_product|available|query_to_store)\b|gio\.query\("
)


def _load_builder():
    """Import tools/build_notebooks.py as a module."""
    path = REPOSITORY / "tools" / "build_notebooks.py"
    spec = importlib.util.spec_from_file_location("build_notebooks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _indent_of(line):
    """Return the number of leading spaces of a line."""
    return len(line) - len(line.lstrip(" "))


def test_there_are_five_examples():
    assert len(EXAMPLES) == 5


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.name)
def test_example_compiles(path):
    compile(path.read_text(encoding="utf-8"), path.name, "exec")


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.name)
def test_live_calls_sit_under_run_live(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "RUN_LIVE = False" in lines
    for number, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            continue
        if not LIVE_CALL_PATTERN.search(line):
            continue
        indent = _indent_of(line)
        assert indent > 0, f"{path.name}:{number + 1} live call at top level"
        # Walk back to the nearest non-blank line with a smaller indent.
        opener = None
        for earlier in range(number - 1, -1, -1):
            candidate = lines[earlier]
            if candidate.strip() == "":
                continue
            if _indent_of(candidate) < indent:
                opener = candidate
                break
        assert opener == "if RUN_LIVE:", f"{path.name}:{number + 1} not under if RUN_LIVE:"


def test_only_public_identifiers_appear():
    allowed_text = (REPOSITORY / "tests" / "PUBLIC_SOURCES.md").read_text(encoding="utf-8")
    allowed = set(re.findall(r"\d{15,}", allowed_text))
    for path in EXAMPLES:
        found = re.findall(r"\d{15,}", path.read_text(encoding="utf-8"))
        for number in found:
            assert number in allowed, f"{path.name}: {number} is not a public source"


def test_split_cells_on_small_text():
    builder = _load_builder()
    text = (
        '"""Title."""\n'
        "\n"
        "# %%\n"
        "x = 1\n"
        "\n"
        "# %% [markdown]\n"
        "# Step 1. Do it.\n"
        "#\n"
        "# More.\n"
        "\n"
        "# %%\n"
        "print(x)\n"
    )
    cells = builder.split_cells(text)
    assert cells == [
        ("markdown", "Title."),
        ("code", "x = 1"),
        ("markdown", "Step 1. Do it.\n\nMore."),
        ("code", "print(x)"),
    ]


def test_notebook_validates():
    nbformat = pytest.importorskip("nbformat")
    builder = _load_builder()
    cells = [("markdown", "Hello."), ("code", "x = 1")]
    notebook = builder.build_notebook(cells)
    nbformat.validate(notebook)
    assert notebook.metadata["kernelspec"]["name"] == "python3"
    assert [cell.cell_type for cell in notebook.cells] == ["markdown", "code"]


def test_every_gio_name_is_public():
    pattern = re.compile(r"\bgio\.([A-Za-z_][A-Za-z0-9_]*)")
    for path in EXAMPLES:
        for name in pattern.findall(path.read_text(encoding="utf-8")):
            assert name in gaia_io.__all__, f"{path.name}: gio.{name} is not in __all__"
