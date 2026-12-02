"""Turn the percent-format examples into Jupyter notebooks.

    python tools/build_notebooks.py

reads every ``examples/*.py`` and writes ``examples/notebooks/<name>.ipynb``.
The notebooks hold no outputs and nothing is executed.

Format of a source file:
- text before the first marker (the module docstring) becomes a first
  markdown cell, without the triple quotes;
- a line ``# %% [markdown]`` starts a markdown cell; the leading ``# `` of
  each of its lines is removed (a bare ``#`` becomes an empty line);
- a line ``# %%`` starts a code cell.
"""

import argparse
from pathlib import Path

MARKDOWN_MARKER = "# %% [markdown]"
CODE_MARKER = "# %%"


def _clean_markdown_line(line):
    """Remove the comment prefix of one markdown line.

    Inputs: one line of text.
    Returns: the line without its leading "# " (a bare "#" gives "").
    """
    if line.startswith("# "):
        return line[2:]
    if line.strip() == "#":
        return ""
    return line


def split_cells(text):
    """Split percent-format text into cells.

    Inputs: the text of a source file.
    Returns: a list of (kind, source) tuples, kind being "markdown" or "code".
    Empty cells are dropped.
    """
    cells = []
    current_kind = "preamble"
    current_lines = []

    def close_current():
        """Store the lines collected so far as one cell."""
        if current_kind == "preamble":
            source = "\n".join(current_lines).replace('"""', "").strip()
            kind = "markdown"
        elif current_kind == "markdown":
            cleaned = []
            for line in current_lines:
                cleaned.append(_clean_markdown_line(line))
            source = "\n".join(cleaned).strip()
            kind = "markdown"
        else:
            source = "\n".join(current_lines).strip()
            kind = "code"
        if source != "":
            cells.append((kind, source))

    for line in text.splitlines():
        stripped = line.rstrip()
        if stripped == MARKDOWN_MARKER:
            close_current()
            current_kind = "markdown"
            current_lines = []
        elif stripped == CODE_MARKER:
            close_current()
            current_kind = "code"
            current_lines = []
        else:
            current_lines.append(line)
    close_current()
    return cells


def build_notebook(cells):
    """Build an nbformat version 4 notebook from cells.

    Inputs: a list of (kind, source) tuples from ``split_cells``.
    Returns: an nbformat notebook with no outputs, kernel python3.
    """
    import nbformat

    notebook = nbformat.v4.new_notebook()
    notebook_cells = []
    for kind, source in cells:
        if kind == "markdown":
            notebook_cells.append(nbformat.v4.new_markdown_cell(source))
        else:
            notebook_cells.append(nbformat.v4.new_code_cell(source))
    notebook.cells = notebook_cells
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return notebook


def main(argv=None):
    """Convert every example to a notebook.

    Inputs: command-line arguments (None = sys.argv); optional
    ``--examples-dir`` names the folder that holds the ``.py`` files.
    Returns: 0 on success.
    """
    import nbformat

    default_directory = Path(__file__).resolve().parent.parent / "examples"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--examples-dir", default=str(default_directory))
    arguments = parser.parse_args(argv)

    examples_directory = Path(arguments.examples_dir)
    output_directory = examples_directory / "notebooks"
    output_directory.mkdir(parents=True, exist_ok=True)

    for source_path in sorted(examples_directory.glob("*.py")):
        text = source_path.read_text(encoding="utf-8")
        cells = split_cells(text)
        notebook = build_notebook(cells)
        target_path = output_directory / (source_path.stem + ".ipynb")
        nbformat.write(notebook, str(target_path))
        print("wrote", target_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
