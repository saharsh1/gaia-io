"""Where the data root and the credentials file of this machine are.

This is the ONLY module that reads a settings file.  It reads only the
``[store] data_root``, ``[archive] release`` and ``[credentials] file`` keys.  It never reads
the credentials file itself, and it never holds a password.
"""

import os
import tomllib
from pathlib import Path

from gaia_io import products
from gaia_io.errors import SpecificationError, StoreError

ENVIRONMENT_VARIABLE = "GAIA_IO_DATA_ROOT"
RELEASE_ENVIRONMENT_VARIABLE = "GAIA_IO_RELEASE"
CREDENTIALS_ENVIRONMENT_VARIABLE = "GAIA_IO_CREDENTIALS_FILE"
SETTINGS_FILE_NAME = "gaia_io.local.toml"
# The folder of the user's settings file, relative to the home folder.
USER_SETTINGS_FOLDER = Path(".config") / "gaia-io"


def _candidate_settings_files() -> list[Path]:
    """Return the places searched for the settings file, in order.

    The repository root is found from this source file, so that place
    exists only for an editable install (``pip install -e .``).  The user
    folder serves a plain install.

    Inputs: none.
    Returns: a list of three paths: the current folder first, then the
    repository root, then the user folder ``~/.config/gaia-io/``.
    """
    repository_root = Path(__file__).resolve().parents[2]
    return [
        Path.cwd() / SETTINGS_FILE_NAME,
        repository_root / SETTINGS_FILE_NAME,
        Path.home() / USER_SETTINGS_FOLDER / SETTINGS_FILE_NAME,
    ]


def _read_first_settings_file() -> tuple[dict, Path] | None:
    """Read the first existing settings file among the candidates.

    Inputs: none.
    Returns: (the parsed TOML as a dict, the path of the file), or None when
    no candidate file exists.
    """
    for settings_file in _candidate_settings_files():
        if not settings_file.is_file():
            continue
        with open(settings_file, "rb") as handle:
            parsed = tomllib.load(handle)
        return parsed, settings_file
    return None


def data_root() -> Path:
    """Return the data root of this machine.

    The environment variable GAIA_IO_DATA_ROOT wins.  Otherwise the first
    existing ``gaia_io.local.toml`` is read for ``[store] data_root``.

    Inputs: none.
    Returns: the data root as a Path, with ``~`` expanded.
    Raises: StoreError if nothing is set, or the file lacks the key.
    """
    from_environment = os.environ.get(ENVIRONMENT_VARIABLE, "")
    if from_environment:
        return Path(from_environment).expanduser()

    found = _read_first_settings_file()
    if found is not None:
        parsed, _settings_file = found
        store_section = parsed.get("store")
        if not isinstance(store_section, dict) or "data_root" not in store_section:
            raise StoreError("settings file has no [store] data_root")
        return Path(store_section["data_root"]).expanduser()

    raise StoreError(
        "no data root is set: set GAIA_IO_DATA_ROOT, or write gaia_io.local.toml "
        "(in the working folder, or in ~/.config/gaia-io/)"
    )


def release_name() -> str:
    """Return the name of the release to work on.

    The environment variable GAIA_IO_RELEASE wins.  Otherwise the first
    existing ``gaia_io.local.toml`` is read for ``[archive] release``.
    Otherwise, if the package knows exactly one release, that one is used;
    if it knows several, the one whose record says ``default = true``.

    Inputs: none.
    Returns: the release name, such as "DR4".  The name is not checked
    against the release specifications here.
    Raises: StoreError if no release is set, the package knows several, and
    none is marked default.
    """
    from_environment = os.environ.get(RELEASE_ENVIRONMENT_VARIABLE, "")
    if from_environment:
        return from_environment

    found = _read_first_settings_file()
    if found is not None:
        parsed, _settings_file = found
        archive_section = parsed.get("archive")
        if isinstance(archive_section, dict):
            release_value = archive_section.get("release")
            if isinstance(release_value, str) and release_value != "":
                return release_value

    packaged_names = products.release_names()
    if len(packaged_names) == 1:
        return packaged_names[0]
    try:
        return products.default_release_name()
    except SpecificationError:
        pass

    raise StoreError(
        "no release is set: set GAIA_IO_RELEASE or [archive] release in gaia_io.local.toml"
    )


def credentials_file() -> Path | None:
    """Return the path of the credentials file of this machine, if one is set.

    The environment variable GAIA_IO_CREDENTIALS_FILE wins.  Otherwise the
    first existing ``gaia_io.local.toml`` is read for ``[credentials] file``.
    A relative path in the settings file is taken relative to the folder of
    that settings file.  The file at the path is not opened here.

    Inputs: none.
    Returns: the path with ``~`` expanded, or None when nothing is set (no
    environment variable, no settings file, no table, no key, or an empty
    string).  This function does not raise for an absent setting.
    """
    from_environment = os.environ.get(CREDENTIALS_ENVIRONMENT_VARIABLE, "")
    if from_environment:
        return Path(from_environment).expanduser()

    found = _read_first_settings_file()
    if found is None:
        return None
    parsed, settings_file = found

    credentials_section = parsed.get("credentials")
    if not isinstance(credentials_section, dict):
        return None
    file_value = credentials_section.get("file")
    if not isinstance(file_value, str) or file_value == "":
        return None

    path = Path(file_value).expanduser()
    if not path.is_absolute():
        path = settings_file.parent / path
    return path
