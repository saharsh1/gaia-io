"""Write the factual part of the column specification from stored FITS files.

For one release and some products, read one stored file per source, describe
each column (name, unit as written, element type, cell shape), merge the
sources, and write ``<output-directory>/columns_<release>/<product>.toml``.
The hand keys of an existing file are kept.  No source identifier is printed.

Example
-------
    PYTHONPATH=src python tools/snapshot_schema.py --data-root DATA \\
        --collection COLLECTION --release DR4_RC3 --sources ID1 ID2 \\
        --products epoch_astrometry --output-directory src/gaia_io/specs
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from gaia_io.columns import _load_column_file
from gaia_io.products import product, product_names
from gaia_io.store import Store

_FACT_KEYS = ("name", "position", "unit_in_file", "element_type", "cell", "length_min", "length_max")
_HAND_KEYS = ("kind", "unit", "meaning", "page", "tidy_name", "tidy_unit", "erratum")


def _plain_dtype_name(dtype) -> str:
    """Return the numpy dtype name with the byte order removed."""
    import numpy

    return numpy.dtype(dtype).newbyteorder("=").name


def _describe_one_column(index: int, name: str, unit_text: str, column_values) -> dict:
    """Describe one column from its data.

    Inputs: 1-based position, name, TUNIT text, the column's data array.
    Returns: dict with the seven fact keys.
    """
    import numpy

    description = {
        "name": name,
        "position": index,
        "unit_in_file": unit_text,
        "element_type": "unknown",
        "cell": "scalar",
        "length_min": 0,
        "length_max": 0,
    }

    if column_values.dtype.kind in ("S", "U"):
        description["cell"] = "text"
        description["element_type"] = "str"
    elif column_values.dtype == object:
        # FITS variable-length array: one numpy array per row.
        description["cell"] = "array"
        lengths = [len(numpy.atleast_1d(value)) for value in column_values]
        if len(lengths) > 0:
            description["length_min"] = min(lengths)
            description["length_max"] = max(lengths)
        for value in column_values:
            if len(numpy.atleast_1d(value)) > 0:
                description["element_type"] = _plain_dtype_name(numpy.asarray(value).dtype)
                break
    elif column_values.ndim > 1:
        # Fixed-length array cells: shape is (rows, *cell_shape).
        description["cell"] = "array"
        cell_size = int(numpy.prod(column_values.shape[1:]))
        description["length_min"] = cell_size
        description["length_max"] = cell_size
        description["element_type"] = _plain_dtype_name(column_values.dtype)
    else:
        description["element_type"] = _plain_dtype_name(column_values.dtype)
    return description


def describe_table_file(fits_path) -> list[dict]:
    """Describe the columns of the first binary table of a FITS file.

    Inputs: path of a FITS file with a binary table in HDU 1.
    Returns: one dict per column, in file order, with the keys name,
    position, unit_in_file, element_type, cell, length_min, length_max.
    """
    from astropy.io import fits

    from gaia_io.fitsread import logical_array_columns

    logical_names = logical_array_columns(fits_path)
    descriptions = []
    with fits.open(fits_path, memmap=False) as hdul:
        table_hdu = hdul[1]
        header = table_hdu.header
        data = table_hdu.data
        for index, column in enumerate(table_hdu.columns.columns, start=1):
            unit_value = header.get(f"TUNIT{index}", "")
            unit_text = "" if unit_value is None else str(unit_value)
            description = _describe_one_column(index, column.name, unit_text, data[column.name])
            if column.name in logical_names:
                # Astropy shows these cells as int8 ASCII codes; they are logicals.
                description["element_type"] = "bool"
            descriptions.append(description)
    return descriptions


def _first_differing_name(names_a: list[str], names_b: list[str]) -> str:
    """Return the first name at which two name lists differ."""
    for name_a, name_b in zip(names_a, names_b):
        if name_a != name_b:
            return name_a
    longer = names_a if len(names_a) > len(names_b) else names_b
    return longer[min(len(names_a), len(names_b))]


def merge_descriptions(descriptions) -> list[dict]:
    """Merge the descriptions of several files of the same product.

    Inputs: list of lists of column dicts (one list per file).
    Returns: one list of column dicts.  Lengths are widened to the min and
    max over the files; a file that shows no array cell (lengths 0 and type
    "unknown") does not count for the lengths.
    Raises ValueError if the files do not agree on columns, units or cells.
    """
    if len(descriptions) == 0:
        raise ValueError("no descriptions to merge")
    first = descriptions[0]
    first_names = [item["name"] for item in first]
    for other in descriptions[1:]:
        other_names = [item["name"] for item in other]
        if other_names != first_names:
            raise ValueError(
                "the files do not have the same columns: " + _first_differing_name(first_names, other_names)
            )

    merged = []
    for column_index in range(len(first)):
        versions = [one_file[column_index] for one_file in descriptions]
        base = dict(versions[0])
        element_type = "unknown"
        for version in versions:
            if version["unit_in_file"] != base["unit_in_file"] or version["cell"] != base["cell"]:
                raise ValueError("the files disagree on a column: " + base["name"])
            if version["element_type"] != "unknown":
                if element_type == "unknown":
                    element_type = version["element_type"]
                elif element_type != version["element_type"]:
                    raise ValueError("the files disagree on a column: " + base["name"])
        base["element_type"] = element_type

        if base["cell"] == "array":
            informative = []
            for version in versions:
                shows_nothing = version["length_max"] == 0 and version["element_type"] == "unknown"
                if not shows_nothing:
                    informative.append(version)
            if len(informative) > 0:
                base["length_min"] = min(version["length_min"] for version in informative)
                base["length_max"] = max(version["length_max"] for version in informative)
            else:
                base["length_min"] = 0
                base["length_max"] = 0
        merged.append(base)
    return merged


def _toml_value(value) -> str:
    """Return a value as TOML text: an int as digits, a string as a JSON string."""
    if isinstance(value, int):
        return str(value)
    return json.dumps(value)


def render_column_file(product_name, release_name, merged, number_of_sources, generated_utc, existing=None) -> str:
    """Render the column file as TOML text.

    Inputs: product and release names, merged column dicts, how many stored
    files were read, the generation time (text), and optionally the records
    of a previous file whose hand keys are kept.
    Returns: the TOML text.  Hand values of columns that no longer exist are
    written at the end as "# dropped:" comment lines.
    """
    existing_by_name = {}
    if existing is not None:
        for record in existing:
            existing_by_name[record.name] = record

    lines = [
        "# Facts below are written by tools/snapshot_schema.py.",
        "# The hand keys (kind and after) are kept when the tool is run again.",
        f"product = {json.dumps(product_name)}",
        f"release = {json.dumps(release_name)}",
        f"generated_from_sources = {int(number_of_sources)}",
        f"generated_utc = {json.dumps(generated_utc)}",
    ]
    current_names = set()
    for item in merged:
        current_names.add(item["name"])
        lines.append("")
        lines.append("[[column]]")
        for key in _FACT_KEYS:
            lines.append(f"{key} = {_toml_value(item[key])}")
        lines.append("# --- filled by hand; kept when the tool is run again ---")
        previous = existing_by_name.get(item["name"])
        for key in _HAND_KEYS:
            hand_value = "" if previous is None else getattr(previous, key)
            lines.append(f"{key} = {_toml_value(hand_value)}")

    first_dropped = True
    for name, record in existing_by_name.items():
        if name in current_names:
            continue
        if all(getattr(record, key) == "" for key in _HAND_KEYS):
            continue
        if first_dropped:
            lines.append("")
            first_dropped = False
        pieces = [f"{key}={json.dumps(getattr(record, key))}" for key in _HAND_KEYS]
        lines.append(f"# dropped: {name} " + " ".join(pieces))
    return "\n".join(lines) + "\n"


def _build_argument_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description="Write column specifications from stored FITS files.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--sources", required=True, nargs="+", type=int)
    parser.add_argument("--products", required=True, nargs="+")
    parser.add_argument("--output-directory", required=True)
    return parser


def main(argv=None) -> int:
    """Run the tool.

    Inputs: argument list (None reads the command line).
    Returns: 0 if every product was written or skipped, 1 if any failed.
    """
    arguments = _build_argument_parser().parse_args(argv)
    store = Store(arguments.data_root, arguments.collection, arguments.release)

    if arguments.products == ["all"]:
        product_list = [name for name in product_names() if product(name).kind == "table"]
    else:
        product_list = list(arguments.products)

    output_folder = Path(arguments.output_directory) / f"columns_{arguments.release}"
    any_failed = False
    for product_name in product_list:
        if product_name not in product_names():
            print(f"{product_name}: FAILED (unknown product)")
            any_failed = True
            continue

        file_paths = []
        for source_id in arguments.sources:
            entry = store.current_entry(product_name, source_id)
            if entry is None or entry["status"] != "present":
                continue
            file_paths.append(store.source_directory(source_id) / entry["file"])
        if len(file_paths) == 0:
            print(f"{product_name}: no stored file")
            continue

        try:
            descriptions = [describe_table_file(file_path) for file_path in file_paths]
            merged = merge_descriptions(descriptions)
        except ValueError as problem:
            print(f"{product_name}: FAILED ({problem})")
            any_failed = True
            continue

        output_path = output_folder / f"{product_name}.toml"
        existing = None
        if output_path.is_file():
            existing = _load_column_file(output_path)
        generated_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        text = render_column_file(
            product_name, arguments.release, merged, len(file_paths), generated_utc, existing=existing
        )
        output_folder.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        print(f"{product_name}: {len(merged)} columns from {len(file_paths)} sources")
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
