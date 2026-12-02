"""A report of the stored files that may be removed.  It removes nothing.

gaia-io never deletes a file of the data root.  The store keeps every file
it was given, so it grows: an earlier file of the same product or name stays
when a later one is stored, and the parts of a query in parts stay beside
their merged result.  This module lists such files with their size and the
reason, so that the user can decide.  The user deletes; the code does not.

``refresh_manifest`` brings the catalogue manifest back in step with the
folder after the user renamed or removed files by hand.  It touches no data
file: it only appends manifest entries and un-marks ``current``.

Contract
--------
removable_files(store) -> CleanupReport
refresh_manifest(store) -> RefreshReport
    1. ``store.record_renamed_catalogue_files()``: a renamed file is found
       by its checksum and recorded under its new name.
    2. A current part whose file is gone stops being current, in two cases:
       a current, readable merged result holds its rows (the merged result
       names the part with the same checksum); or the part belongs to a
       split that misses a part, and a current, readable result of the
       whole name is stored.

RefreshReport
    renamed : tuple of (catalogue name, old file name, new file name)
    copies  : tuple of file names that are copies of a recorded file
    unknown : tuple of file names that no entry describes, by name or checksum
    retired : tuple of part names that stopped being current
    ``changed_nothing()``: True when the manifest was not written

CleanupReport
    files   : tuple of RemovableFile, in the order of the folders
    missing : tuple of paths (relative to the release folder) that a
              manifest names but that are not on disk (removed already)
    changed : tuple of paths whose file on disk is not the file the
              manifest recorded (another checksum: renamed, replaced or
              edited by hand).  Such a file is never listed as removable.
    unreadable : tuple of (name, "missing" or "changed"): current
              catalogue results whose file is gone or is not the recorded
              one.  ``store.get_catalogue`` cannot give them back as stored;
              they need the user's attention.
    ``total_bytes()``: the size of all files listed

A file is listed only when its SHA-256 equals the checksum its manifest
entry recorded: the report never trusts a file name alone.

RemovableFile
    path       : path relative to the release folder of the store
    size_bytes : the size on disk
    reason     : one of the REASON_ texts below

The reasons
-----------
REASON_REPLACED_CATALOGUE  a catalogue result that a later result of the
                           same name replaced (its entry is not current)
REASON_MERGED_PART         a part whose rows a current merged result holds:
                           the merged result names the part with the same
                           checksum
REASON_UNFINISHED_PART     a part of a split that has a missing part, when a
                           current result of the whole name is stored
REASON_REPLACED_PRODUCT    a product file that a later file of the same
                           product (and transit) replaced
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from gaia_io import parts as parts_module
from gaia_io import store as store_module

REASON_REPLACED_CATALOGUE = "replaced by a later result of the same name"
REASON_MERGED_PART = "a part whose rows the current merged result holds"
REASON_UNFINISHED_PART = "a part of an unfinished split; a complete result of the name is stored"
REASON_REPLACED_PRODUCT = "replaced by a later file of the same product"

# The name of a stored part: <name>.part<KK>of<NN> (the same form as gaia_io.parts).
_PART_NAME = re.compile(r"^(?P<name>.+)\.part(?P<part>\d+)of(?P<parts>\d+)$")


@dataclass(frozen=True)
class RemovableFile:
    """One file that may be removed: where, how large, and why."""

    path: str
    size_bytes: int
    reason: str


@dataclass(frozen=True)
class CleanupReport:
    """The files of one store that may be removed, and the files already gone."""

    files: tuple
    missing: tuple
    changed: tuple = ()
    unreadable: tuple = ()

    def total_bytes(self) -> int:
        """Return the size of all files listed, in bytes."""
        total = 0
        for removable in self.files:
            total += removable.size_bytes
        return total


@dataclass(frozen=True)
class RefreshReport:
    """What one call of ``refresh_manifest`` did; see the module docstring."""

    renamed: tuple
    copies: tuple
    unknown: tuple
    retired: tuple

    def changed_nothing(self) -> bool:
        """Say whether the manifest was left as it was."""
        return len(self.renamed) == 0 and len(self.retired) == 0


def _sha256(path: Path) -> str:
    """Return the SHA-256 of a file as hex text, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _listed(path: Path, recorded_sha256, release_directory: Path, reason: str, lists: dict) -> None:
    """Sort one file of a manifest entry into the lists of the report.

    Inputs: the path; the checksum the manifest recorded for it; the release
    folder; the reason; ``lists``, a dict with the lists "files", "missing"
    and "changed".
    Returns: nothing.  A file that is not on disk goes to "missing"; a file
    whose checksum is not the recorded one goes to "changed"; only the file
    the manifest describes goes to "files".
    """
    relative = path.relative_to(release_directory).as_posix()
    if not path.is_file():
        lists["missing"].append(relative)
    elif recorded_sha256 is None or _sha256(path) != recorded_sha256:
        lists["changed"].append(relative)
    else:
        lists["files"].append(RemovableFile(relative, path.stat().st_size, reason))


def _merged_part_checksums(current_entries: dict) -> dict:
    """Return, for each part that a current merged result names, its checksum.

    Inputs: dict from catalogue name to its current manifest entry.
    Returns: dict from part name to the sha256 the merged result recorded.
    """
    checksums = {}
    for entry in current_entries.values():
        recorded_parts = entry["provenance"].get(parts_module.MERGED_FROM_KEY)
        if not recorded_parts:
            continue
        for recorded in recorded_parts:
            checksums[recorded["name"]] = recorded["sha256"]
    return checksums


def _unfinished_part_names(current_entries: dict) -> set:
    """Return the part names of splits that miss a part, when the whole name is stored.

    Inputs: dict from catalogue name to its current manifest entry.
    Returns: set of part names.
    """
    # step 1, the current parts, by (name, number of parts)
    parts_of_split = {}
    for catalogue_name in current_entries:
        match = _PART_NAME.match(catalogue_name)
        if match is None:
            continue
        key = (match.group("name"), int(match.group("parts")))
        parts_of_split.setdefault(key, []).append(catalogue_name)

    # step 2, a split with fewer parts than its number, beside a stored whole result
    unfinished = set()
    for (whole_name, number_of_parts), names in parts_of_split.items():
        if len(names) < number_of_parts and whole_name in current_entries:
            unfinished.update(names)
    return unfinished


def removable_files(store) -> CleanupReport:
    """List the stored files of one store that may be removed.  Nothing is removed.

    Inputs: the Store (one collection and one release).
    Returns: a CleanupReport.
    """
    release_directory = store.release_directory
    catalogue_directory = store.catalogue_directory()
    lists = {"files": [], "missing": [], "changed": []}

    # step 1, the catalogue: the current entry of each name
    entries = store.catalogue_entries()
    current_entries = {}
    for entry in entries:
        if entry["current"]:
            current_entries[entry["name"]] = entry

    # step 2, catalogue files that a later result of the same name replaced
    for entry in entries:
        if not entry["current"]:
            _listed(catalogue_directory / entry["file"], entry.get("sha256"), release_directory, REASON_REPLACED_CATALOGUE, lists)

    # step 3, current parts that a merged result holds, or of an unfinished split
    merged_checksums = _merged_part_checksums(current_entries)
    unfinished = _unfinished_part_names(current_entries)
    unreadable = []
    for catalogue_name, entry in current_entries.items():
        path = catalogue_directory / entry["file"]
        if merged_checksums.get(catalogue_name) == entry["sha256"]:
            _listed(path, entry["sha256"], release_directory, REASON_MERGED_PART, lists)
        elif catalogue_name in unfinished:
            _listed(path, entry["sha256"], release_directory, REASON_UNFINISHED_PART, lists)
        # every other current result is kept: check that it can be read
        elif not path.is_file():
            unreadable.append((catalogue_name, "missing"))
        elif _sha256(path) != entry["sha256"]:
            unreadable.append((catalogue_name, "changed"))

    # step 4, product files that a later file of the same product replaced
    for source_id in store.stored_source_ids():
        source_directory = store.source_directory(source_id)
        for entry in store.manifest(source_id)["entries"]:
            if entry["current"] or entry.get("file") is None:
                continue
            _listed(source_directory / entry["file"], entry.get("sha256"), release_directory, REASON_REPLACED_PRODUCT, lists)

    return CleanupReport(
        files=tuple(lists["files"]),
        missing=tuple(lists["missing"]),
        changed=tuple(lists["changed"]),
        unreadable=tuple(unreadable),
    )


RETIRED_NOTE = "the file was removed; the current merged result {name} holds its rows"
RETIRED_STRAY_NOTE = (
    "the file was removed; it was a part of an unfinished split, and the complete "
    "current result {name} is stored"
)


def refresh_manifest(store) -> RefreshReport:
    """Bring the catalogue manifest in step with files renamed or removed by hand.

    No data file is read for its rows, moved, changed or removed.  The
    manifest gains entries and ``current`` marks are taken away; no entry
    is removed.

    Inputs: the Store (one collection and one release).
    Returns: a RefreshReport.
    """
    # step 1, files renamed by hand: recorded again by their checksum
    renamed = []
    copies = []
    unknown = []
    for outcome in store.record_renamed_catalogue_files():
        if outcome["status"] == store_module.RENAMED_RECORDED:
            renamed.append((outcome["name"], outcome["renamed_from"], outcome["file"]))
        elif outcome["status"] == store_module.RENAMED_IS_A_COPY:
            copies.append(outcome["file"])
        else:
            unknown.append(outcome["file"])

    # step 2, the current entries, after step 1
    catalogue_directory = store.catalogue_directory()
    current_entries = {}
    for entry in store.catalogue_entries():
        if entry["current"]:
            current_entries[entry["name"]] = entry

    # step 3, for each part that a merged result names: the name of that
    # merged result, when its own file is on disk with the recorded checksum
    merged_result_of_part = {}
    for merged_name, entry in current_entries.items():
        recorded_parts = entry["provenance"].get(parts_module.MERGED_FROM_KEY)
        if not recorded_parts:
            continue
        merged_path = catalogue_directory / entry["file"]
        if not merged_path.is_file() or _sha256(merged_path) != entry["sha256"]:
            continue
        for recorded in recorded_parts:
            merged_result_of_part[(recorded["name"], recorded["sha256"])] = merged_name

    # step 4, the parts of a split that misses a part, beside a current,
    # readable result of the whole name (the result was asked in another way)
    whole_result_of_stray_part = {}
    for part_name in _unfinished_part_names(current_entries):
        whole_name = _PART_NAME.match(part_name).group("name")
        whole_entry = current_entries[whole_name]
        whole_path = catalogue_directory / whole_entry["file"]
        if whole_path.is_file() and _sha256(whole_path) == whole_entry["sha256"]:
            whole_result_of_stray_part[part_name] = whole_name

    # step 5, a current part whose file is gone and whose rows are held: not current
    retired = []
    for part_name, entry in current_entries.items():
        if (catalogue_directory / entry["file"]).is_file():
            continue
        merged_name = merged_result_of_part.get((part_name, entry["sha256"]))
        if merged_name is not None:
            note = RETIRED_NOTE.format(name=merged_name)
        elif part_name in whole_result_of_stray_part:
            note = RETIRED_STRAY_NOTE.format(name=whole_result_of_stray_part[part_name])
        else:
            continue
        store.retire_missing_catalogue_entry(part_name, note)
        retired.append(part_name)

    return RefreshReport(
        renamed=tuple(renamed),
        copies=tuple(copies),
        unknown=tuple(unknown),
        retired=tuple(retired),
    )
