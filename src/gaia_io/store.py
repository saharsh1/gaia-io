"""Keep the served files and the record of where they came from.

Contract
--------
Store(data_root, collection, release_name, now=None) -> store
    Refuses a data root inside a git work tree unless git ignores it.
    ``now`` is a callable returning a timezone-aware UTC datetime.

store.put(product, source_id, fits_file, served_zip=None, provenance=None,
          transit_id=None, served_member=None, zip_is_shared=False) -> path
    ``zip_is_shared=True`` is for a zip whose table holds the rows of several
    sources: it is kept once, under ``_served_groups/``, and the entry of
    each source points to it.  The FITS file is then one that gaia-io wrote
    from the rows of the source, and the entry says so with
    ``"split_from_group": true``.  ``served_member`` names the member of the
    zip the rows came from; the entry records it under ``served_member``.
store.put_absent(product, source_id, reason, provenance=None,
                 transit_id=None) -> None
store.put_catalogue(name, source_file, provenance=None) -> path
    The file is a ``.vot`` (the VOTable the archive served for a query) or a
    ``.fits`` file; the manifest entry records ``format`` ("votable" or
    "fits").  Any other suffix raises StoreError.
store.record_renamed_catalogue_files() -> list of dict
    For a catalogue file that was renamed by hand.  A file of the catalogue
    folder that no manifest entry describes (by file name and checksum) is
    compared, by its SHA-256, with the entries.  If an entry has the same
    checksum and its own file is gone, a new entry is appended for the file
    under its new name: the catalogue name, the provenance and the fetch
    time of the earlier entry, plus ``renamed_from``, ``recorded_utc`` and a
    ``note``.  It is ``current`` when the earlier entry was.  No file is
    touched; only the manifest gains entries.
store.retire_missing_catalogue_entry(name, note) -> bool
    The current entry of ``name`` stops being ``current`` when its file is
    not on disk; the entry stays, with ``retired`` (the note) and
    ``retired_utc``.  StoreError if the file is on disk.
store.get(product, source_id, transit_id=None) -> Table | Absent | None
store.get_catalogue(name) -> Table | None
    A "votable" entry is read by ``gaia_io.votable.read_votable``; a "fits"
    entry, or an older entry with no ``format`` key, is read as FITS.
store.has(product, source_id, transit_id=None) -> bool
store.manifest(source_id) -> dict
store.current_entry(product, source_id, transit_id=None) -> dict | None
store.source_directory / product_path / catalogue_path -> Path
store.collection_name, store.release_name -> str

default_store(collection, release_name) -> store
    The data root of this machine comes from ``gaia_io.settings``.

The tree
--------
    <data_root>/<collection>/<release>/
        <source_id>/
            manifest.json
            <product>.fits                  (one file per product)
            <product>/<transit_id>.fits     (one file per transit)
            _served/<zip file name>         (the archive's zip, as served)
        _served_groups/<zip file name>      (a zip of several sources, as served)
        catalogue/
            manifest.json
            <name>.vot                      (a query result, as served)
            <name>.fits                     (a FITS catalogue file)

What is stored
--------------
- The file as the archive served it.  No conversion.
- A manifest per source (JSON, indent 2): one entry per fetch, with
  checksum, size, time and provenance; for an absent product, the reason.
  The newest entry for a product (and transit) is marked ``current``.

Rules
-----
- Nothing is deleted or overwritten by this module.  There is no delete
  method.  A second download of a product is kept beside the first, with a
  time stamp before the suffix (``.fits`` or ``.vot``); the manifest names
  the current one.
- The folder tree is set in this module only, so it can change without
  touching callers.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from gaia_io import fitsread, settings
from gaia_io.absent import ABSENT_REASONS, Absent
from gaia_io.errors import StoreError

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_NAME_MESSAGE = "collection and release names may hold letters, digits, '_', '-', '.' only"
_BLOCK_SIZE = 1024 * 1024
_CATALOGUE_FORMATS = {".vot": "votable", ".fits": "fits"}
_CUT_RESULT_MESSAGE = (
    "this stored result was cut by the archive at its row limit (QUERY_STATUS "
    "OVERFLOW) and is incomplete: run the query again signed in, or in parts"
)
_UNKNOWN_CATALOGUE_TYPE = "unknown catalogue file type"

# The statuses that ``record_renamed_catalogue_files`` gives a file.
RENAMED_RECORDED = "recorded"            # a new manifest entry names the file
RENAMED_IS_A_COPY = "copy of a recorded file"   # the recorded file is still there
RENAMED_UNKNOWN = "no entry has this checksum"  # not a file this store recorded
_RENAMED_NOTE = "recorded by gaia-io from the checksum: the file was renamed by hand"
_RETIRE_FILE_PRESENT = "the file of this entry is on disk: the entry stays current"


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(_BLOCK_SIZE)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _check_name(name: str) -> str:
    """Return the name if it is a safe folder or file name, else raise StoreError."""
    if not isinstance(name, str) or not _NAME_PATTERN.match(name):
        raise StoreError(_NAME_MESSAGE)
    return name


def _read_json(path: Path, empty: dict) -> dict:
    """Read a JSON manifest, or return ``empty`` if the file does not exist."""
    if not path.is_file():
        return empty
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json_atomically(path: Path, content: dict) -> None:
    """Write JSON next to the target as ``<name>.tmp``, then replace the target."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2)
    os.replace(temporary, path)


def _nearest_existing_ancestor(path: Path) -> Path:
    """Return ``path`` if it exists, else its nearest existing parent."""
    candidate = path
    while not candidate.exists():
        if candidate.parent == candidate:
            break
        candidate = candidate.parent
    return candidate


def _refuse_unignored_git_tree(data_root: Path) -> None:
    """Raise StoreError if data_root is in a git work tree that does not ignore it.

    If git is missing, or the location is not in a work tree, nothing happens.
    """
    ancestor = _nearest_existing_ancestor(data_root)
    try:
        inside = subprocess.run(
            ["git", "-C", str(ancestor), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return
    if inside.returncode != 0:
        return
    # Probe a file inside the root: a pattern such as "data/" matches a
    # directory, but git cannot tell that a folder not yet created is one.
    probe = data_root / "gaia_io_probe"
    ignored = subprocess.run(
        ["git", "-C", str(ancestor), "check-ignore", "-q", str(probe)],
        capture_output=True,
        text=True,
    )
    if ignored.returncode != 0:
        raise StoreError("the data root is inside a git work tree and git does not ignore it")


class Store:
    """The local data store for one collection and one release."""

    def __init__(
        self,
        data_root: str | Path,
        collection: str,
        release_name: str,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        """Open the store, refusing an unignored git work tree, and make its folder.

        Inputs: data_root (str or Path, ``~`` expanded), collection and
        release_name (letters, digits, '_', '-', '.'), now (callable giving
        an aware UTC datetime; default the real clock).
        Returns: nothing.
        """
        self._collection = _check_name(collection)
        self._release_name = _check_name(release_name)
        self._now = now if now is not None else (lambda: datetime.now(timezone.utc))
        self._data_root = Path(data_root).expanduser().resolve()
        _refuse_unignored_git_tree(self._data_root)
        self._release_directory = self._data_root / self._collection / self._release_name
        self._release_directory.mkdir(parents=True, exist_ok=True)

    # ----- paths: the only place that knows the folder tree -----

    @property
    def collection_name(self) -> str:
        """Return the name of the collection of this store."""
        return self._collection

    @property
    def release_name(self) -> str:
        """Return the name of the release of this store."""
        return self._release_name

    @property
    def collection_directory(self) -> Path:
        """Return ``<root>/<collection>``, the folder that holds the releases.

        Nothing is created.  ``gaia_io.followup`` keeps the user's follow-up
        data in a folder beside the releases and finds the place with this.
        """
        return self._data_root / self._collection

    @property
    def release_directory(self) -> Path:
        """Return ``<root>/<collection>/<release>``.  Nothing is created."""
        return self._release_directory

    def stored_source_ids(self) -> list[int]:
        """Return the source_ids that have a folder with a manifest, sorted.

        Inputs: none.  Returns: list of int.  Nothing is read but the names.
        """
        source_ids = []
        for entry in self._release_directory.iterdir():
            if entry.is_dir() and entry.name.isdigit() and (entry / "manifest.json").is_file():
                source_ids.append(int(entry.name))
        return sorted(source_ids)

    def catalogue_entries(self) -> list[dict]:
        """Return every entry of the catalogue manifest, current or not, in order.

        Inputs: none.  Returns: a list of dicts (a copy); empty if none.
        """
        content = _read_json(self._catalogue_manifest_path(), {"entries": []})
        return list(content["entries"])

    def catalogue_directory(self) -> Path:
        """Return ``<root>/<collection>/<release>/catalogue``.  Nothing is created."""
        return self._release_directory / "catalogue"

    def source_directory(self, source_id: int) -> Path:
        """Return ``<root>/<collection>/<release>/<source_id>``."""
        return self._release_directory / str(int(source_id))

    def product_path(self, product: str, source_id: int, transit_id: int | None = None) -> Path:
        """Return the path of a product file (does not need to exist).

        Inputs: product name, source_id, optional transit_id.
        Returns: ``<source dir>/<product>.fits``, or
        ``<source dir>/<product>/<transit_id>.fits`` with a transit id.
        """
        _check_name(product)
        directory = self.source_directory(source_id)
        if transit_id is None:
            return directory / f"{product}.fits"
        return directory / product / f"{int(transit_id)}.fits"

    def catalogue_path(self, name: str, suffix: str = ".vot") -> Path:
        """Return the path of a catalogue file (does not need to exist).

        Inputs: query name, suffix (".vot" or ".fits"; else StoreError).
        Returns: ``<root>/<collection>/<release>/catalogue/<name><suffix>``.
        """
        _check_name(name)
        if suffix not in _CATALOGUE_FORMATS:
            raise StoreError(_UNKNOWN_CATALOGUE_TYPE)
        return self._release_directory / "catalogue" / f"{name}{suffix}"

    def _manifest_path(self, source_id: int) -> Path:
        return self.source_directory(source_id) / "manifest.json"

    def _catalogue_manifest_path(self) -> Path:
        return self._release_directory / "catalogue" / "manifest.json"

    # ----- internal helpers -----

    def _copy_without_overwriting(self, source_file: Path, target: Path, moment: datetime) -> Path:
        """Copy a file to target, or to a time-stamped sibling if target exists.

        Inputs: source file, wanted target path, the moment of this fetch.
        Returns: the path actually written.
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        destination = target
        if destination.exists():
            stamp = moment.strftime("%Y%m%dT%H%M%SZ")
            destination = target.with_name(f"{target.stem}.{stamp}{target.suffix}")
            if destination.exists():
                raise StoreError("a product file with this time stamp already exists")
        shutil.copy2(source_file, destination)
        return destination

    def _store_served_zip(self, source_id: int, served_zip: Path) -> tuple[str, str]:
        """Copy the served zip under ``_served/``; return (relative path, sha256)."""
        served_directory = self.source_directory(source_id) / "_served"
        served_directory.mkdir(parents=True, exist_ok=True)
        target = served_directory / Path(served_zip).name
        new_checksum = _sha256(Path(served_zip))
        if target.exists():
            if _sha256(target) != new_checksum:
                raise StoreError("a different served file with this name already exists")
        else:
            shutil.copy2(served_zip, target)
        return f"_served/{target.name}", new_checksum

    def _store_shared_zip(self, served_zip: Path) -> tuple[str, str]:
        """Copy a zip of several sources under ``_served_groups/``, once.

        Inputs: the path of the served zip.
        Returns: (path relative to a source directory, sha256).  The path
        starts with ``../`` because the folder sits beside the source folders.
        """
        shared_directory = self._release_directory / "_served_groups"
        shared_directory.mkdir(parents=True, exist_ok=True)
        target = shared_directory / Path(served_zip).name
        new_checksum = _sha256(Path(served_zip))
        if target.exists():
            if _sha256(target) != new_checksum:
                raise StoreError("a different served file with this name already exists")
        else:
            shutil.copy2(served_zip, target)
        return f"../_served_groups/{target.name}", new_checksum

    def _append_source_entry(self, source_id: int, entry: dict) -> None:
        """Add an entry to a source manifest, un-marking earlier entries of the same product."""
        manifest_path = self._manifest_path(source_id)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        content = _read_json(manifest_path, {"source_id": int(source_id), "entries": []})
        for earlier in content["entries"]:
            same_product = earlier["product"] == entry["product"]
            same_transit = earlier["transit_id"] == entry["transit_id"]
            if same_product and same_transit:
                earlier["current"] = False
        content["entries"].append(entry)
        _write_json_atomically(manifest_path, content)

    # ----- writing -----

    def put(
        self,
        product: str,
        source_id: int,
        fits_file: str | Path,
        served_zip: str | Path | None = None,
        provenance: dict | None = None,
        transit_id: int | None = None,
        served_member: str | None = None,
        zip_is_shared: bool = False,
    ) -> Path:
        """Store a served FITS file and record it in the manifest.

        Nothing is overwritten: a second file for the same product is kept
        beside the first with a time stamp.

        Inputs: product name, source_id, path of the FITS file to copy,
        optional path of the served zip, provenance dict, optional transit_id,
        optional name of the zip member the file came from, and
        zip_is_shared (True when the zip holds several sources: it is then
        kept once for all, and the FITS file is marked as written by gaia-io
        from the rows of this source).
        Returns: the path of the stored FITS file.
        """
        moment = self._now()
        target = self.product_path(product, source_id, transit_id)

        # The zip goes first: its conflict check can raise, and then no
        # orphan FITS copy is left without a manifest entry.
        served_relative = None
        served_checksum = None
        if served_zip is not None and zip_is_shared:
            served_relative, served_checksum = self._store_shared_zip(Path(served_zip))
        elif served_zip is not None:
            served_relative, served_checksum = self._store_served_zip(source_id, Path(served_zip))

        stored = self._copy_without_overwriting(Path(fits_file), target, moment)

        source_directory = self.source_directory(source_id)
        entry = {
            "product": product,
            "transit_id": None if transit_id is None else int(transit_id),
            "status": "present",
            "reason": None,
            "file": stored.relative_to(source_directory).as_posix(),
            "sha256": _sha256(stored),
            "size_bytes": stored.stat().st_size,
            "served_zip": served_relative,
            "served_sha256": served_checksum,
            "fetched_utc": moment.isoformat(),
            "current": True,
            "provenance": dict(provenance) if provenance else {},
        }
        # The key exists only for a file that came out of a named zip member,
        # so the entries of the one-source route keep their form.
        if served_member is not None:
            entry["served_member"] = served_member
        if zip_is_shared:
            entry["split_from_group"] = True
        self._append_source_entry(source_id, entry)
        return stored

    def put_absent(
        self,
        product: str,
        source_id: int,
        reason: str,
        provenance: dict | None = None,
        transit_id: int | None = None,
    ) -> None:
        """Record that the archive has no such product.

        Inputs: product name, source_id, reason (one of ABSENT_REASONS),
        provenance dict, optional transit_id.
        Returns: nothing.
        """
        if reason not in ABSENT_REASONS:
            raise ValueError("unknown absence reason")
        _check_name(product)
        moment = self._now()
        entry = {
            "product": product,
            "transit_id": None if transit_id is None else int(transit_id),
            "status": "absent",
            "reason": reason,
            "file": None,
            "sha256": None,
            "size_bytes": None,
            "served_zip": None,
            "served_sha256": None,
            "fetched_utc": moment.isoformat(),
            "current": True,
            "provenance": dict(provenance) if provenance else {},
        }
        self._append_source_entry(source_id, entry)

    def put_catalogue(
        self,
        name: str,
        source_file: str | Path,
        provenance: dict | None = None,
    ) -> Path:
        """Store a catalogue query result and record it in the catalogue manifest.

        Nothing is overwritten: a second file for the same name is kept beside
        the first with a time stamp before the suffix.

        Inputs: query name, path of the file to copy (suffix ``.vot`` or
        ``.fits``, any letter case; else StoreError), provenance dict.
        Returns: the path of the stored file.
        """
        moment = self._now()
        suffix = Path(source_file).suffix.lower()
        if suffix not in _CATALOGUE_FORMATS:
            raise StoreError(_UNKNOWN_CATALOGUE_TYPE)
        target = self.catalogue_path(name, suffix)
        stored = self._copy_without_overwriting(Path(source_file), target, moment)

        entry = {
            "name": name,
            "file": stored.relative_to(target.parent).as_posix(),
            "format": _CATALOGUE_FORMATS[suffix],
            "sha256": _sha256(stored),
            "size_bytes": stored.stat().st_size,
            "fetched_utc": moment.isoformat(),
            "current": True,
            "provenance": dict(provenance) if provenance else {},
        }
        manifest_path = self._catalogue_manifest_path()
        content = _read_json(manifest_path, {"entries": []})
        for earlier in content["entries"]:
            if earlier["name"] == name:
                earlier["current"] = False
        content["entries"].append(entry)
        _write_json_atomically(manifest_path, content)
        return stored

    def record_renamed_catalogue_files(self) -> list[dict]:
        """Record catalogue files that were renamed by hand, by their checksum.

        The manifest finds a file by its name, so a file renamed by hand is
        lost to ``get_catalogue``.  This function finds it again by its
        SHA-256 and appends a manifest entry under the new file name.  No
        file is read for its rows, moved or changed.

        Inputs: none.
        Returns: a list with one dict per file of the catalogue folder that
        no manifest entry describes, in file-name order:
            "file"         the file name on disk
            "status"       RENAMED_RECORDED: an entry was appended;
                           RENAMED_IS_A_COPY: an entry has the checksum and
                           its own file is still on disk (nothing appended);
                           RENAMED_UNKNOWN: no entry has the checksum
                           (nothing appended)
            "name"         the catalogue name of the matching entry, or None
            "renamed_from" the file name the matching entry records, or None
            "current"      whether the appended entry is current (False when
                           nothing was appended)
        An empty list: every file is described, and nothing was written.
        """
        # step 1, the manifest: which (file name, checksum) pairs it describes
        catalogue_directory = self.catalogue_directory()
        manifest_path = self._catalogue_manifest_path()
        content = _read_json(manifest_path, {"entries": []})
        described = set()
        for entry in content["entries"]:
            described.add((entry["file"], entry["sha256"]))

        # step 2, the catalogue files on disk that no entry describes
        moment = self._now()
        outcomes = []
        appended_any = False
        if not catalogue_directory.is_dir():
            return outcomes
        for path in sorted(catalogue_directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in _CATALOGUE_FORMATS:
                continue
            checksum = _sha256(path)
            if (path.name, checksum) in described:
                continue

            # step 3, the newest entry with the same checksum
            matching = None
            for entry in content["entries"]:
                if entry["sha256"] == checksum:
                    matching = entry
            if matching is None:
                outcomes.append(
                    {"file": path.name, "status": RENAMED_UNKNOWN, "name": None, "renamed_from": None, "current": False}
                )
                continue

            # step 4, the recorded file is still on disk, unchanged: this is a copy
            recorded_path = catalogue_directory / matching["file"]
            if recorded_path.is_file() and _sha256(recorded_path) == checksum:
                outcomes.append(
                    {
                        "file": path.name,
                        "status": RENAMED_IS_A_COPY,
                        "name": matching["name"],
                        "renamed_from": matching["file"],
                        "current": False,
                    }
                )
                continue

            # step 5, append an entry for the file under its new name
            new_entry = json.loads(json.dumps(matching))   # a deep copy of the entry
            new_entry["file"] = path.name
            new_entry["renamed_from"] = matching["file"]
            new_entry["recorded_utc"] = moment.isoformat()
            new_entry["note"] = _RENAMED_NOTE
            if matching["current"]:
                for earlier in content["entries"]:
                    if earlier["name"] == matching["name"]:
                        earlier["current"] = False
                new_entry["current"] = True
            content["entries"].append(new_entry)
            described.add((path.name, checksum))
            appended_any = True
            outcomes.append(
                {
                    "file": path.name,
                    "status": RENAMED_RECORDED,
                    "name": new_entry["name"],
                    "renamed_from": matching["file"],
                    "current": new_entry["current"],
                }
            )

        # step 6, one write of the manifest, only when an entry was appended
        if appended_any:
            _write_json_atomically(manifest_path, content)
        return outcomes

    def retire_missing_catalogue_entry(self, name: str, note: str) -> bool:
        """Stop the current entry of a catalogue name from being current, when its file is gone.

        For an entry whose file the user removed (a part that a merged
        result holds).  The entry stays in the manifest, with the note.

        Inputs: the catalogue name; a note that says why (kept in the entry
        under ``retired``).
        Returns: True if an entry was changed; False if the name has no
        current entry.  Raises StoreError if the file of the entry is on
        disk: such an entry stays current.
        """
        _check_name(name)
        manifest_path = self._catalogue_manifest_path()
        content = _read_json(manifest_path, {"entries": []})
        for entry in content["entries"]:
            if entry["name"] != name or not entry["current"]:
                continue
            if (self.catalogue_directory() / entry["file"]).is_file():
                raise StoreError(_RETIRE_FILE_PRESENT)
            entry["current"] = False
            entry["retired"] = note
            entry["retired_utc"] = self._now().isoformat()
            _write_json_atomically(manifest_path, content)
            return True
        return False

    # ----- reading -----

    def manifest(self, source_id: int) -> dict:
        """Return ``{"source_id": int, "entries": [...]}``; empty entries if none."""
        return _read_json(self._manifest_path(source_id), {"source_id": int(source_id), "entries": []})

    def current_entry(self, product: str, source_id: int, transit_id: int | None = None) -> dict | None:
        """Return the current manifest entry of a product (and transit), or None."""
        wanted_transit = None if transit_id is None else int(transit_id)
        for entry in self.manifest(source_id)["entries"]:
            same_product = entry["product"] == product
            same_transit = entry["transit_id"] == wanted_transit
            if same_product and same_transit and entry["current"]:
                return entry
        return None

    def has(self, product: str, source_id: int, transit_id: int | None = None) -> bool:
        """Return True if a current entry exists, whether present or absent."""
        return self.current_entry(product, source_id, transit_id) is not None

    def get(self, product: str, source_id: int, transit_id: int | None = None):
        """Return the current product as an astropy Table.

        Returns: None if never fetched, an Absent if the archive has no such
        product, else the Table read from the stored file.
        """
        entry = self.current_entry(product, source_id, transit_id)
        if entry is None:
            return None
        if entry["status"] == "absent":
            return Absent(product, entry["reason"])
        path = self.source_directory(source_id) / entry["file"]
        if not path.is_file():
            raise StoreError("the manifest names a file that is missing")
        return fitsread.read_fits_table(path)

    def current_catalogue_entry(self, name: str) -> dict | None:
        """Return the current manifest entry of a catalogue result, or None.

        Inputs: the catalogue name.
        Returns: the entry as a dict (its ``provenance`` holds the query text
        that made the file), or None if the store holds no such result.
        """
        _check_name(name)
        content = _read_json(self._catalogue_manifest_path(), {"entries": []})
        for entry in content["entries"]:
            if entry["name"] == name and entry["current"]:
                return entry
        return None

    def catalogue_names(self) -> list[str]:
        """Return the names of the current catalogue results, in manifest order.

        Inputs: none.  Returns: list of names; empty if nothing is stored.
        """
        content = _read_json(self._catalogue_manifest_path(), {"entries": []})
        names = []
        for entry in content["entries"]:
            if entry["current"] and entry["name"] not in names:
                names.append(entry["name"])
        return names

    def get_catalogue(self, name: str):
        """Return the current catalogue file as an astropy Table, or None.

        A VOTable that the archive cut at its row limit (it holds the mark
        QUERY_STATUS OVERFLOW) is refused with StoreError: an incomplete
        table is never returned.  Such a file can be in a store from before
        the check existed; it stays on disk, as every stored file does.
        """
        _check_name(name)
        content = _read_json(self._catalogue_manifest_path(), {"entries": []})
        for entry in content["entries"]:
            if entry["name"] == name and entry["current"]:
                path = self._release_directory / "catalogue" / entry["file"]
                if not path.is_file():
                    raise StoreError("the manifest names a file that is missing")
                # An entry written before the "format" key existed is FITS.
                if entry.get("format", "fits") == "votable":
                    from gaia_io.votable import read_votable, result_was_cut

                    if result_was_cut(path):
                        raise StoreError(_CUT_RESULT_MESSAGE)
                    return read_votable(path)
                return fitsread.read_fits_table(path)
        return None


def default_store(collection: str, release_name: str) -> Store:
    """Open the store at this machine's data root.

    Inputs: collection and release_name.
    Returns: a Store.
    """
    return Store(settings.data_root(), collection, release_name)
