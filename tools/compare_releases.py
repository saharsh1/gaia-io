"""Compare the stored products of two releases, cell by cell.

    python tools/compare_releases.py                          # every collection that has both folders
    python tools/compare_releases.py public_prerelease        # the named collections only
    python tools/compare_releases.py --every-source           # every source, not one per kind of product
    python tools/compare_releases.py --old DR4_RC3 --new DR4  # the two releases (these are the defaults)
    python tools/compare_releases.py --data-root FOLDER       # another data root than the one of the settings

The collections of the pre-release server are in ``DR4_RC3`` folders.  The
same sources, fetched from the public archive, are in ``DR4`` folders.  This
script answers one question: did the archive serve the same tables?

What it does, per collection:

1. It checks every file that a manifest of the OLD release records against
   its recorded SHA-256.  This shows that the old folder is as it was stored.
2. For each kind of product it takes one source that has the product in both
   releases (the lowest source identifier), reads both stored files, and
   compares them: the columns (names, types, units), the number of rows, and
   every cell.  With ``--every-source`` it compares every such source.
3. It compares the catalogue results that both releases hold under the same
   name, in the same way.

It reads the local store only: no login, no network, and nothing is written.
It prints the identifier of each compared source, so its output is for the
screen and not for a tracked file.  The exit code is 1 when anything differs.
"""

import argparse
import hashlib
import sys

import numpy

import gaia_io

# --- constants of this script ---
OLD_RELEASE = "DR4_RC3"  # the release of the pre-release server
NEW_RELEASE = "DR4"  # the public release
CHECKSUM_BLOCK_BYTES = 1048576  # a file is read in blocks of this size for its SHA-256 [bytes]


def sha256_of_file(path):
    """Return the SHA-256 of a file as hexadecimal text.

    Inputs: the path of the file.
    Returns: the checksum (str, 64 characters).
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(CHECKSUM_BLOCK_BYTES)
            if len(block) == 0:
                break
            digest.update(block)
    return digest.hexdigest()


def recorded_files(store):
    """List every file that the manifests of a store record, with its recorded checksum.

    Every entry counts, current or not: the store keeps an earlier file when a
    later one arrives.  A served zip that several entries name is listed once.

    Inputs: the store of one collection and release.
    Returns: a list of (path, checksum) pairs, sorted by path.
    """
    checksum_of_path = {}  # a table from a file path to its recorded SHA-256

    # step 1, the files of each source: the product file and the served zip
    for source_id in store.stored_source_ids():
        source_directory = store.source_directory(source_id)
        for entry in store.manifest(source_id)["entries"]:
            if entry.get("file") is not None:
                product_path = (source_directory / entry["file"]).resolve()
                checksum_of_path[product_path] = entry["sha256"]
            if entry.get("served_zip") is not None:
                zip_path = (source_directory / entry["served_zip"]).resolve()
                checksum_of_path[zip_path] = entry["served_sha256"]

    # step 2, the catalogue results
    for entry in store.catalogue_entries():
        catalogue_path = (store.catalogue_directory() / entry["file"]).resolve()
        checksum_of_path[catalogue_path] = entry["sha256"]

    return sorted(checksum_of_path.items())


def check_recorded_checksums(store):
    """Compare every recorded file of a store with its recorded SHA-256.

    Inputs: the store of one collection and release.
    Returns: a dictionary with three entries:
        "checked"  the number of recorded files (int);
        "missing"  the paths of the recorded files that are not on disk (list);
        "changed"  the paths of the files whose checksum is not the recorded one (list).
    """
    missing = []
    changed = []
    pairs = recorded_files(store)
    for path, recorded_checksum in pairs:
        if not path.is_file():
            missing.append(path)
            continue
        if sha256_of_file(path) != recorded_checksum:
            changed.append(path)
    return {"checked": len(pairs), "missing": missing, "changed": changed}


def cell_as_array(cell):
    """Return one cell of a table as a plain numpy array, with a fill value where it is masked.

    Inputs: the cell (a number, a text, an array, or a masked value).
    Returns: (values, mask).  ``values`` is a numpy array; ``mask`` is a
    boolean array of the same shape, True where the cell has no value.
    """
    mask = numpy.ma.getmaskarray(cell)
    if isinstance(cell, numpy.ma.MaskedArray) or cell is numpy.ma.masked:
        values = numpy.ma.filled(numpy.ma.asarray(cell), 0)
    else:
        values = cell
    values = numpy.asarray(values)
    return values, mask


def cells_are_equal(old_cell, new_cell):
    """Say whether two cells hold the same value.

    Two cells are equal when they have the same shape, the same places with no
    value (masked), and the same value at every other place.  A NaN equals a
    NaN: a cell with no number in both releases is not a difference.

    Inputs: the two cells.
    Returns: True or False.
    """
    old_values, old_mask = cell_as_array(old_cell)
    new_values, new_mask = cell_as_array(new_cell)
    if old_values.shape != new_values.shape:
        return False
    if not numpy.array_equal(old_mask, new_mask):
        return False
    has_value = ~old_mask
    old_kept = old_values[has_value]
    new_kept = new_values[has_value]
    both_are_numbers = old_kept.dtype.kind in "fc" and new_kept.dtype.kind in "fc"
    if both_are_numbers:
        return bool(numpy.array_equal(old_kept, new_kept, equal_nan=True))
    if old_kept.dtype.kind == "O" or new_kept.dtype.kind == "O":
        # An object array holds one array per place (a variable-length cell).
        for old_item, new_item in zip(old_kept.ravel(), new_kept.ravel()):
            if not cells_are_equal(old_item, new_item):
                return False
        return True
    return bool(numpy.array_equal(old_kept, new_kept))


def count_different_cells(old_table, new_table, column_names, old_rows, new_rows):
    """Count, per column, the rows whose cells differ.

    Inputs
    ------
    old_table, new_table : the two astropy Tables, with the same number of rows.
    column_names : the names of the columns that both tables have (list of str).
    old_rows, new_rows : for each compared line, the row number in the old
        table and in the new table (integer arrays of the same length).

    Returns
    -------
    A table from a column name to its number of different cells; a column
    with no different cell is not in it.
    """
    different_per_column = {}
    for column_name in column_names:
        old_column = old_table[column_name]
        new_column = new_table[column_name]
        number_different = 0
        for old_row, new_row in zip(old_rows, new_rows):
            if not cells_are_equal(old_column[old_row], new_column[new_row]):
                number_different += 1
        if number_different > 0:
            different_per_column[column_name] = number_different
    return different_per_column


def rows_in_sorted_order(table, column_names):
    """Return the row numbers of a table, ordered by its plain columns.

    This is used when two tables differ row by row: the same rows in another
    order then compare equal.  Only the columns with one number or one text
    per row take part in the order.

    Inputs: the astropy Table; the names of the columns to order by.
    Returns: an integer array of shape (rows,).
    """
    keys = []
    for column_name in column_names:
        column = table[column_name]
        one_value_per_row = column.ndim == 1 and column.dtype.kind in "iufbUS"
        if not one_value_per_row:
            continue
        values = numpy.ma.filled(numpy.ma.asarray(column))
        if values.dtype.kind == "f":
            # a NaN has no place in an order: it is put with the zeros
            values = numpy.nan_to_num(values, nan=0.0)
        keys.append(values)
    if len(keys) == 0:
        return numpy.arange(len(table))
    # numpy.lexsort orders by its LAST key first, so the list is reversed:
    # the first column of the table is then the first key of the order.
    return numpy.lexsort(keys[::-1])


def compare_tables(old_table, new_table):
    """Compare two tables: their columns, their rows and every cell.

    Inputs: the old and the new astropy Table.

    Returns
    -------
    A dictionary with these entries:
        "columns_only_in_old"   names of the columns the new table lacks (list);
        "columns_only_in_new"   names of the columns the old table lacks (list);
        "other_type"    (name, old type, new type) of the common columns whose type differs (list);
        "other_unit"    (name, old unit, new unit) of the common columns whose unit differs (list);
        "rows_old", "rows_new"  the numbers of rows (int);
        "cells_compared"        common columns times rows, or 0 if the row numbers differ (int);
        "different_per_column"  a table from a column name to its number of different cells;
        "cells_different"       the sum of that table (int);
        "same_rows_in_another_order"  True if the cells differ row by row and
                                      agree after both tables are sorted;
        "identical"     True if nothing above differs.
    """
    # step 1, the columns
    columns_only_in_old = []
    common_columns = []
    for column_name in old_table.colnames:
        if column_name in new_table.colnames:
            common_columns.append(column_name)
        else:
            columns_only_in_old.append(column_name)
    columns_only_in_new = []
    for column_name in new_table.colnames:
        if column_name not in old_table.colnames:
            columns_only_in_new.append(column_name)

    other_type = []
    other_unit = []
    for column_name in common_columns:
        old_type = str(old_table[column_name].dtype)
        new_type = str(new_table[column_name].dtype)
        if old_type != new_type:
            other_type.append((column_name, old_type, new_type))
        old_unit = str(old_table[column_name].unit)
        new_unit = str(new_table[column_name].unit)
        if old_unit != new_unit:
            other_unit.append((column_name, old_unit, new_unit))

    # step 2, the cells, row by row in the stored order
    rows_old = len(old_table)
    rows_new = len(new_table)
    cells_compared = 0
    different_per_column = {}
    same_rows_in_another_order = False
    if rows_old == rows_new:
        cells_compared = len(common_columns) * rows_old
        stored_order = numpy.arange(rows_old)
        different_per_column = count_different_cells(
            old_table, new_table, common_columns, stored_order, stored_order
        )
        # step 3, if cells differ: the same rows in another order?
        if len(different_per_column) > 0:
            old_order = rows_in_sorted_order(old_table, common_columns)
            new_order = rows_in_sorted_order(new_table, common_columns)
            different_when_sorted = count_different_cells(
                old_table, new_table, common_columns, old_order, new_order
            )
            same_rows_in_another_order = len(different_when_sorted) == 0

    cells_different = sum(different_per_column.values())
    identical = (
        len(columns_only_in_old) == 0
        and len(columns_only_in_new) == 0
        and len(other_type) == 0
        and len(other_unit) == 0
        and rows_old == rows_new
        and cells_different == 0
    )
    return {
        "columns_only_in_old": columns_only_in_old,
        "columns_only_in_new": columns_only_in_new,
        "other_type": other_type,
        "other_unit": other_unit,
        "rows_old": rows_old,
        "rows_new": rows_new,
        "cells_compared": cells_compared,
        "different_per_column": different_per_column,
        "cells_different": cells_different,
        "same_rows_in_another_order": same_rows_in_another_order,
        "identical": identical,
    }


def report_lines(report):
    """Write the result of ``compare_tables`` as text lines.

    Inputs: the dictionary that ``compare_tables`` returns.
    Returns: a list of str.  The first line is the verdict; the others say
    what differs, and there are none for identical tables.
    """
    sizes = f"rows {report['rows_old']} and {report['rows_new']}, cells compared {report['cells_compared']}"
    if report["identical"]:
        return [f"identical ({sizes})"]
    lines = [f"DIFFERENT ({sizes}, cells different {report['cells_different']})"]
    if report["columns_only_in_old"]:
        lines.append("columns only in the old table: " + ", ".join(report["columns_only_in_old"]))
    if report["columns_only_in_new"]:
        lines.append("columns only in the new table: " + ", ".join(report["columns_only_in_new"]))
    for column_name, old_type, new_type in report["other_type"]:
        lines.append(f"type of {column_name}: {old_type} and {new_type}")
    for column_name, old_unit, new_unit in report["other_unit"]:
        lines.append(f"unit of {column_name}: {old_unit} and {new_unit}")
    if report["rows_old"] != report["rows_new"]:
        lines.append("the numbers of rows differ: the cells were not compared")
    for column_name, number_different in report["different_per_column"].items():
        lines.append(f"different cells in {column_name}: {number_different}")
    if report["same_rows_in_another_order"]:
        lines.append("the same rows in another order: after sorting, no cell differs")
    return lines


def status_of(store, product_name, source_id):
    """Return what a store holds of one product of one source.

    Inputs: the store; the product name; the source identifier.
    Returns: "present", "absent" (the archive has no such product for the
    source), or "not fetched".
    """
    entry = store.current_entry(product_name, source_id)
    if entry is None:
        return "not fetched"
    return entry["status"]


def product_names_of(store):
    """Return the names of the products that a store records, sorted.

    Inputs: the store.  Returns: a list of str.
    """
    names = set()
    for source_id in store.stored_source_ids():
        for entry in store.manifest(source_id)["entries"]:
            names.add(entry["product"])
    return sorted(names)


def compare_products(old_store, new_store, every_source):
    """Compare the stored products of two stores of one collection and print the lines.

    Inputs: the old store; the new store; every_source (True: every source
    that has the product in both; False: the one with the lowest identifier).
    Returns: (the number of compared tables that are not identical, the
    number of tables compared), both int.
    """
    old_sources = set(old_store.stored_source_ids())
    new_sources = set(new_store.stored_source_ids())
    common_sources = sorted(old_sources & new_sources)
    print(
        f"  sources: {len(old_sources)} old, {len(new_sources)} new, "
        f"{len(common_sources)} in both"
    )

    names = sorted(set(product_names_of(old_store)) | set(product_names_of(new_store)))
    number_not_identical = 0
    number_compared = 0
    for product_name in names:
        # step 1, the presence of the product, source by source
        present_in_both = []
        number_with_other_status = 0
        for source_id in common_sources:
            old_status = status_of(old_store, product_name, source_id)
            new_status = status_of(new_store, product_name, source_id)
            if old_status != new_status:
                number_with_other_status += 1
            elif old_status == "present":
                present_in_both.append(source_id)
        print(
            f"  {product_name}: present in both for {len(present_in_both)} sources; "
            f"another status in the two releases for {number_with_other_status}"
        )
        if number_with_other_status > 0:
            number_not_identical += 1

        # step 2, the tables of one source, or of every source
        if every_source:
            sources_to_compare = present_in_both
        else:
            sources_to_compare = present_in_both[:1]  # the lowest identifier only
        for source_id in sources_to_compare:
            old_structure = old_store.current_entry(product_name, source_id)["provenance"].get("data_structure")
            new_structure = new_store.current_entry(product_name, source_id)["provenance"].get("data_structure")
            old_table = old_store.get(product_name, source_id)
            new_table = new_store.get(product_name, source_id)
            report = compare_tables(old_table, new_table)
            number_compared += 1
            lines = report_lines(report)
            if old_structure != new_structure:
                lines.append(f"the data structures differ: {old_structure} and {new_structure}")
            if not report["identical"] or old_structure != new_structure:
                number_not_identical += 1
            print(f"    source {source_id}: {lines[0]}")
            for line in lines[1:]:
                print(f"      {line}")
    return number_not_identical, number_compared


def compare_catalogues(old_store, new_store):
    """Compare the catalogue results that both stores hold under the same name.

    Inputs: the old store; the new store.
    Returns: (the number of compared results that are not identical, the
    number of results compared), both int.
    """
    old_names = set(old_store.catalogue_names())
    new_names = set(new_store.catalogue_names())
    common_names = sorted(old_names & new_names)
    print(
        f"  catalogue results: {len(old_names)} old, {len(new_names)} new, "
        f"{len(common_names)} under the same name"
    )
    number_not_identical = 0
    for name in common_names:
        old_table = old_store.get_catalogue(name)
        new_table = new_store.get_catalogue(name)
        report = compare_tables(old_table, new_table)
        lines = report_lines(report)
        if not report["identical"]:
            number_not_identical += 1
        print(f"    {name}: {lines[0]}")
        for line in lines[1:]:
            print(f"      {line}")
    return number_not_identical, len(common_names)


def compare_collection(old_store, new_store, every_source):
    """Run the three steps on one collection and print the lines.

    Inputs: the old store; the new store; every_source (see ``compare_products``).
    Returns: (the number of differences found, the number of tables
    compared), both int.  A difference is a changed or missing old file, or a
    compared table that is not identical.
    """
    print(f"{old_store.collection_name}: {old_store.release_name} against {new_store.release_name}")

    # step 1, the old folder is as its manifests recorded it
    checksums = check_recorded_checksums(old_store)
    print(
        f"  files of {old_store.release_name} checked against their recorded SHA-256: "
        f"{checksums['checked']}, missing {len(checksums['missing'])}, changed {len(checksums['changed'])}"
    )
    for path in checksums["missing"]:
        print(f"    missing: {path}")
    for path in checksums["changed"]:
        print(f"    changed: {path}")
    number_of_differences = len(checksums["missing"]) + len(checksums["changed"])

    # step 2, the products; step 3, the catalogue results
    products_different, products_compared = compare_products(old_store, new_store, every_source)
    catalogues_different, catalogues_compared = compare_catalogues(old_store, new_store)
    number_of_differences += products_different + catalogues_different
    number_compared = products_compared + catalogues_compared
    if number_compared == 0:
        print("  no table is in both releases: nothing was compared")
    return number_of_differences, number_compared


def main(arguments_text):
    """Compare the named collections; exit code 1 when anything differs.

    Inputs: the words of the command line after the script name (list of str).
    Returns: 0 if every compared table is identical and every old file is
    unchanged; 1 if anything differs; 2 if no table was compared.
    """
    parser = argparse.ArgumentParser(description="Compare the stored products of two releases.")
    parser.add_argument("collections", nargs="*", help="collection names (default: every collection)")
    parser.add_argument("--old", default=OLD_RELEASE, help="the old release name")
    parser.add_argument("--new", default=NEW_RELEASE, help="the new release name")
    parser.add_argument("--every-source", action="store_true", help="compare every source, not one per product")
    parser.add_argument("--data-root", default=None, help="the data root (default: the one of the settings)")
    arguments = parser.parse_args(arguments_text)

    # step 1, the stores of each release; a collection needs both to be compared
    wanted_collections = arguments.collections or None
    old_store_of = {}  # a table from a collection name to its store of the old release
    for store in gaia_io.open_stores(wanted_collections, arguments.old, arguments.data_root):
        old_store_of[store.collection_name] = store
    new_store_of = {}  # the same for the new release
    for store in gaia_io.open_stores(wanted_collections, arguments.new, arguments.data_root):
        new_store_of[store.collection_name] = store

    # step 2, the comparison, collection by collection
    number_of_differences = 0
    number_compared = 0  # the tables compared, over all collections
    for collection_name in sorted(old_store_of):
        if collection_name not in new_store_of:
            print(f"{collection_name}: no folder {arguments.new}: not compared")
            continue
        differences, compared = compare_collection(
            old_store_of[collection_name], new_store_of[collection_name], arguments.every_source
        )
        number_of_differences += differences
        number_compared += compared

    if number_of_differences > 0:
        print(f"{number_of_differences} differences")
        return 1
    if number_compared == 0:
        print("nothing to compare")
        return 2
    print(f"no difference in {number_compared} compared tables")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
