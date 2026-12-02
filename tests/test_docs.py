"""Offline checks of the documentation: names, links, identifiers, API builder.

No data and no network are needed.
"""

import importlib.util
import re
from pathlib import Path

import gaia_io

REPOSITORY = Path(__file__).resolve().parent.parent
DOCUMENTS_WITH_CODE = (
    REPOSITORY / "README.md",
    REPOSITORY / "docs" / "quickstart.md",
    REPOSITORY / "docs" / "new_target_list.md",
    REPOSITORY / "docs" / "batch_fetch.md",
    REPOSITORY / "docs" / "catalogue_tables.md",
    REPOSITORY / "docs" / "consumer_calls.md",
    REPOSITORY / "examples" / "README.md",
)
GENERATED_API_FILE = REPOSITORY / "docs" / "api.md"

FENCED_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
FRONT_DOOR_NAME = re.compile(r"\bgio\.([A-Za-z_][A-Za-z0-9_]*)")
LINK = re.compile(r"\]\(([^)\s]+)\)")
LONG_NUMBER = re.compile(r"\d{15,}")


def _code_blocks(text: str) -> list[str]:
    """Return the text of every fenced block."""
    return FENCED_BLOCK.findall(text)


def _load_api_builder():
    """Import tools/build_api_docs.py as a module."""
    path = REPOSITORY / "tools" / "build_api_docs.py"
    spec = importlib.util.spec_from_file_location("build_api_docs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_gio_name_in_code_blocks_is_public():
    for document in DOCUMENTS_WITH_CODE:
        text = document.read_text(encoding="utf-8")
        for block in _code_blocks(text):
            for name in FRONT_DOOR_NAME.findall(block):
                assert name in gaia_io.__all__, f"{document.name}: gio.{name} is not in __all__"


def test_relative_links_point_to_existing_files():
    for document in DOCUMENTS_WITH_CODE:
        text = FENCED_BLOCK.sub("", document.read_text(encoding="utf-8"))
        for target in LINK.findall(text):
            if target.startswith(("http", "#", "mailto:")):
                continue
            path_text = target.split("#", 1)[0]
            resolved = (document.parent / path_text).resolve()
            if resolved == GENERATED_API_FILE.resolve():
                continue
            assert resolved.exists(), f"{document.name}: broken link {target}"


def test_only_public_identifiers_appear_in_the_documents():
    public_text = (REPOSITORY / "tests" / "PUBLIC_SOURCES.md").read_text(encoding="utf-8")
    allowed = set(LONG_NUMBER.findall(public_text))
    assert allowed, "no public identifier found"

    documents = [REPOSITORY / "README.md", REPOSITORY / "CHANGELOG.md"]
    documents.extend(sorted((REPOSITORY / "docs").rglob("*.md")))
    for document in documents:
        text = document.read_text(encoding="utf-8")
        for number in LONG_NUMBER.findall(text):
            assert number in allowed, f"{document.name} holds an identifier that is not public"


def test_api_builder_is_deterministic_and_complete():
    builder = _load_api_builder()
    first_text = builder.build_api_text()
    second_text = builder.build_api_text()
    assert first_text == second_text
    assert " at 0x" not in first_text

    import inspect

    for name in gaia_io.__all__:
        obj = getattr(gaia_io, name)
        if inspect.isfunction(obj) or inspect.isclass(obj):
            assert f"### {name}\n" in first_text, f"no heading for {name}"


GAIA_IO_COMMAND = re.compile(r"^gaia-io\b(.*)$", re.MULTILINE)
# The global options of the command line that take a value.
GLOBAL_OPTIONS_WITH_A_VALUE = ("--collection", "--release", "--data-root", "--credentials-file", "--login")


def _sub_command_of(command_words: list[str]) -> str:
    """Return the sub-command of one documented command line.

    Inputs: the words after ``gaia-io``.
    Returns: the first word that is not a global option or its value.
    """
    position = 0   # the index of the word looked at
    while position < len(command_words):
        word = command_words[position]
        if word in GLOBAL_OPTIONS_WITH_A_VALUE:
            position += 2
        elif word == "--verbose":
            position += 1
        else:
            return word
    return ""


def test_every_documented_command_exists_on_the_command_line():
    from gaia_io.cli import _build_parser

    parser = _build_parser()
    known_sub_commands = set()
    for action in parser._actions:
        if action.dest == "command":
            known_sub_commands = set(action.choices.keys())
    assert known_sub_commands, "the parser has no sub-command"

    documented = set()
    for document in DOCUMENTS_WITH_CODE:
        text = document.read_text(encoding="utf-8")
        for block in _code_blocks(text):
            joined_block = block.replace("\\\n", " ")   # a command continued on the next line
            for match in GAIA_IO_COMMAND.finditer(joined_block):
                words = match.group(1).split()
                sub_command = _sub_command_of(words)
                assert sub_command in known_sub_commands, (
                    f"{document.name}: 'gaia-io ... {sub_command}' is not a sub-command"
                )
                documented.add(sub_command)
                # the documented line parses; a line shortened with "..." is not a whole command
                if "..." not in words:
                    parser.parse_args(words)
    # every sub-command is shown at least once in the documents
    assert documented == known_sub_commands, sorted(known_sub_commands - documented)
