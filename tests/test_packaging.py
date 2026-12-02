"""Offline checks of the packaging: version, dependencies, entry point, ignore rules, hook.

No data and no network are needed.
"""

import fnmatch
import re
import tomllib
from pathlib import Path

import gaia_io

REPOSITORY = Path(__file__).resolve().parent.parent
PACKAGE = REPOSITORY / "src" / "gaia_io"

DATA_EXTENSIONS = (
    ".fits",
    ".fit",
    ".fits.gz",
    ".csv",
    ".ecsv",
    ".vot",
    ".votable",
    ".parquet",
    ".h5",
    ".hdf5",
    ".pkl",
    ".pickle",
    ".npy",
    ".npz",
    ".zip",
)


def _pyproject() -> dict:
    """Return the parsed pyproject.toml."""
    with open(REPOSITORY / "pyproject.toml", "rb") as handle:
        return tomllib.load(handle)


def _distribution_name(requirement: str) -> str:
    """Return the lower-case distribution name of a requirement text."""
    match = re.match(r"^[A-Za-z0-9_.-]+", requirement.strip())
    return match.group(0).lower().replace("_", "-")


def _ignore_patterns() -> list[str]:
    """Return the pattern lines of .gitignore (no blanks, no comments)."""
    patterns = []
    for line in (REPOSITORY / ".gitignore").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        patterns.append(stripped)
    return patterns


def _is_ignored(path: str, patterns: list[str]) -> bool:
    """Say whether a relative path is ignored by the patterns.

    A simplified copy of the gitignore rules, enough for this repository.
    The last matching pattern wins; a "!" pattern un-ignores.  Supported:
    a pattern without "/" is matched against the file name (``fnmatch``); a
    pattern that starts with "/" and ends with "/" is a folder at the top
    (the path must start with it); a pattern that ends with "/" only is
    matched against every folder name of the path.  Not supported: "**",
    patterns with "/" in the middle, escapes.  The real check is done by git.
    """
    path_parts = path.split("/")
    file_name = path_parts[-1]
    folder_names = path_parts[:-1]
    ignored = False
    for pattern in patterns:
        negated = pattern.startswith("!")
        if negated:
            pattern = pattern[1:]
        matches = False
        if pattern.startswith("/") and pattern.endswith("/"):
            matches = path.startswith(pattern[1:])
        elif pattern.endswith("/"):
            matches = any(fnmatch.fnmatch(name, pattern[:-1]) for name in folder_names)
        elif "/" not in pattern:
            matches = fnmatch.fnmatch(file_name, pattern)
        if matches:
            ignored = not negated
    return ignored


def test_version_is_0_1_0():
    assert gaia_io.__version__ == "0.1.0"


def test_there_are_exactly_three_runtime_dependencies():
    dependencies = _pyproject()["project"]["dependencies"]
    names = sorted(_distribution_name(requirement) for requirement in dependencies)
    assert names == ["astropy", "astroquery", "numpy"]


def test_script_entry_points_to_the_command_line():
    scripts = _pyproject()["project"]["scripts"]
    assert scripts["gaia-io"] == "gaia_io.cli:main"


def test_package_data_globs_cover_every_specification_file():
    """Every .toml under specs/ must match a package-data glob.

    ``fnmatch`` lets "*" match "/" as well, so this check is looser than
    setuptools; it catches a missing folder level, not every mistake.
    """
    globs = _pyproject()["tool"]["setuptools"]["package-data"]["gaia_io"]
    specification_files = sorted((PACKAGE / "specs").rglob("*.toml"))
    assert specification_files, "no specification file found"
    for path in specification_files:
        relative = path.relative_to(PACKAGE).as_posix()
        covered = any(fnmatch.fnmatch(relative, pattern) for pattern in globs)
        assert covered, f"not covered by a package-data glob: {relative}"


def test_gitignore_ignores_secrets_and_data():
    """Check .gitignore by its patterns, with the simplified matcher above.

    Limits: no "**", no patterns with "/" in the middle, no escapes.  The
    matcher is a stand-in for git, which is not called here.
    """
    patterns = _ignore_patterns()
    assert _is_ignored("gaia_io.local.toml", patterns)
    assert _is_ignored("credentials.local.txt", patterns)
    assert _is_ignored("data/x.fits", patterns)


def test_gitignore_keeps_the_credentials_example():
    patterns = _ignore_patterns()
    assert "!credentials.example.txt" in patterns
    assert not _is_ignored("credentials.example.txt", patterns)


def test_pre_commit_hook_exists_and_names_every_data_extension():
    hook = REPOSITORY / "tools" / "git-hooks" / "pre-commit"
    assert hook.is_file()
    text = hook.read_text(encoding="utf-8")
    assert text.startswith("#!/bin/sh")
    for extension in DATA_EXTENSIONS:
        assert extension in text, f"the hook does not name {extension}"
