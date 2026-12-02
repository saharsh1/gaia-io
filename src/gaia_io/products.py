"""The DR4 products and releases, as data.

This module reads the specification tables under ``gaia_io/specs/`` and gives
them out.  It never touches the network, and it reads nothing at import time:
the product registry is parsed on first use and kept for the process.

Release record (one per release, ``specs/release_<name>.toml``)
---------------------------------------------------------------
    name              "DR4"
    data_release      the string the archive expects ("Gaia DR4")
    tap_server, data_server
    schema            the TAP schema ("gaiadr4")
    data_structure    the DataLink structure ("DATAMODEL_GAIA")
    public            False: the release needs an archive account;
                      True: an anonymous session may read it
    specifications    the set of specification files the release uses (the
                      folders ``columns_<set>``, ``masks_<set>``, ... and
                      ``catalogue_queries_<set>.toml``); "" for a release
                      whose products this package does not describe
                      (catalogue queries with your own ADQL only)
    default           True for exactly one release: the one used when the
                      environment and the settings file name none
    anonymous_row_limit     the most rows the archive returns to an anonymous
                      user for one query; 0: not stated (a release that is
                      not public has none).  The key may be left out (0).
    anonymous_time_limit_s  the seconds after which the archive stops the
                      query of an anonymous user; 0: not stated.  May be
                      left out (0).

Product record (one ``[[product]]`` table in ``specs/products.toml``)
---------------------------------------------------------------------
    name              short name used in code
    retrieval_type    the DataLink retrieval type
    keyed_on          "source_id" | "transit_id" | "image_id"
    kind              "table" | "file"
    linking_parameter DataLink parameter for a non-source key, else ""
    has_table         catalogue table that says a source has the product
    has_column        column of that table tested by has_condition
    has_condition     "true" | "positive" | "any_row"
    datamodel_table   table of the Gaia data model that documents it, or ""
    verified          True if the presence rule was checked against the
                      archive, False if it comes from documentation only
    optional          False: part of "all" products; True: fetched only when
                      the user names it

Contract
--------
release(name) -> ReleaseRecord
product(name) -> ProductRecord
product_names() -> list[str]      (file order; every product)
default_product_names() -> list[str]   (file order; without the optional ones)
release_names() -> list[str]      (sorted)
default_release_name() -> str     (the release marked default)
specification_set(release_name) -> str   (the set of specification files)

An unknown name, or a malformed specification, raises SpecificationError.
A fact about the data model appears in the specification tables and nowhere
in the code.
"""

import importlib.resources
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from gaia_io.errors import SpecificationError

_ALLOWED_KEYED_ON = ("source_id", "transit_id", "image_id")
_ALLOWED_KIND = ("table", "file")
_ALLOWED_HAS_CONDITION = ("true", "positive", "any_row")


@dataclass(frozen=True)
class ReleaseRecord:
    """One archive release: servers, release string, schema, structure."""

    name: str
    data_release: str
    tap_server: str
    data_server: str
    schema: str
    data_structure: str
    public: bool
    specifications: str
    default: bool
    anonymous_row_limit: int = 0
    anonymous_time_limit_s: int = 0


# The keys a release file may leave out; each then has the value 0.
_OPTIONAL_RELEASE_KEYS = ("anonymous_row_limit", "anonymous_time_limit_s")


@dataclass(frozen=True)
class ProductRecord:
    """One Gaia product and the rule that says a source has it."""

    name: str
    retrieval_type: str
    keyed_on: str
    kind: str
    linking_parameter: str
    has_table: str
    has_column: str
    has_condition: str
    datamodel_table: str
    verified: bool
    optional: bool


_product_registry_cache: dict[str, ProductRecord] | None = None


def _specs_directory():
    """Return the packaged specs directory (a Traversable)."""
    return importlib.resources.files("gaia_io") / "specs"


def _field_names(record_class) -> set[str]:
    """Return the field names of a dataclass as a set."""
    return {field.name for field in fields(record_class)}


def _check_product_table(table: dict) -> ProductRecord:
    """Validate one [[product]] table and return its record.

    Inputs: the table as parsed from TOML.
    Returns: a ProductRecord.
    """
    if set(table.keys()) != _field_names(ProductRecord):
        raise SpecificationError("product record has wrong keys")
    if table["keyed_on"] not in _ALLOWED_KEYED_ON:
        raise SpecificationError("product keyed_on is not allowed")
    if table["kind"] not in _ALLOWED_KIND:
        raise SpecificationError("product kind is not allowed")
    if table["has_condition"] not in _ALLOWED_HAS_CONDITION:
        raise SpecificationError("product has_condition is not allowed")
    if table["has_condition"] == "any_row":
        if table["has_column"] != "":
            raise SpecificationError("any_row product must have empty has_column")
    else:
        if table["has_column"] == "":
            raise SpecificationError("product needs a has_column")
    if table["keyed_on"] != "source_id":
        if table["linking_parameter"] == "":
            raise SpecificationError("non-source product needs a linking_parameter")
    if not isinstance(table["optional"], bool):
        raise SpecificationError("product optional must be true or false")
    return ProductRecord(**table)


def _load_product_registry(path: Path | None = None) -> dict[str, ProductRecord]:
    """Parse and validate a product registry file.

    Inputs: path of a registry TOML file; None means the packaged file.
    Returns: dict from product name to ProductRecord, in file order.
    """
    if path is None:
        registry_file = _specs_directory() / "products.toml"
        with registry_file.open("rb") as handle:
            parsed = tomllib.load(handle)
    else:
        with open(path, "rb") as handle:
            parsed = tomllib.load(handle)
    records: dict[str, ProductRecord] = {}
    for table in parsed.get("product", []):
        record = _check_product_table(table)
        if record.name in records:
            raise SpecificationError("duplicate product name")
        records[record.name] = record
    return records


def _product_registry() -> dict[str, ProductRecord]:
    """Return the packaged registry, parsing it on first use."""
    global _product_registry_cache
    if _product_registry_cache is None:
        _product_registry_cache = _load_product_registry()
    return _product_registry_cache


def release_names() -> list[str]:
    """List the releases that have a specification file.

    Inputs: none.
    Returns: release names, sorted.
    """
    names = []
    for entry in _specs_directory().iterdir():
        file_name = entry.name
        if file_name.startswith("release_") and file_name.endswith(".toml"):
            names.append(file_name[len("release_"):-len(".toml")])
    return sorted(names)


def release(name: str) -> ReleaseRecord:
    """Return the record of one release.

    Inputs: name, such as "DR4".
    Returns: a ReleaseRecord.
    Raises SpecificationError for an unknown name or a malformed file.
    """
    if name not in release_names():
        raise SpecificationError(f"unknown release: {name}")
    release_file = _specs_directory() / f"release_{name}.toml"
    with release_file.open("rb") as handle:
        parsed = tomllib.load(handle)
    all_keys = _field_names(ReleaseRecord)
    required_keys = all_keys - set(_OPTIONAL_RELEASE_KEYS)
    given_keys = set(parsed.keys())
    if not required_keys <= given_keys or not given_keys <= all_keys:
        raise SpecificationError("release record has wrong keys")
    for key in _OPTIONAL_RELEASE_KEYS:
        value = parsed.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SpecificationError(f"release record: {key} must be an integer, 0 or more")
    if not isinstance(parsed["public"], bool):
        raise SpecificationError("release record: public must be true or false")
    if not isinstance(parsed["default"], bool):
        raise SpecificationError("release record: default must be true or false")
    if not isinstance(parsed["specifications"], str):
        raise SpecificationError("release record: specifications must be text")
    return ReleaseRecord(**parsed)


def default_release_name() -> str:
    """Return the name of the release marked ``default = true``.

    Inputs: none.
    Returns: the release name.
    Raises SpecificationError unless exactly one release is marked default.
    """
    marked = []
    for name in release_names():
        if release(name).default:
            marked.append(name)
    if len(marked) != 1:
        raise SpecificationError("exactly one release record must be marked default")
    return marked[0]


def specification_set(release_name: str) -> str:
    """Return the set of specification files that a release uses.

    A release of the package names its set in its record (the public DR4
    can use the files of the pre-release).  A name that is not a release of
    the package is returned as it is, so a specification file of that name
    is looked for.

    Inputs: the release name.
    Returns: the name of the set, such as "DR4_RC3".
    Raises SpecificationError for a release whose record names no set: its
    products are not described by this package.
    """
    if release_name not in release_names():
        return release_name
    set_name = release(release_name).specifications
    if set_name == "":
        raise SpecificationError(
            f"release {release_name} has no specification files: "
            "its products cannot be fetched or tidied here (catalogue queries only)"
        )
    return set_name


def product(name: str) -> ProductRecord:
    """Return the record of one product.

    Inputs: name, such as "epoch_astrometry".
    Returns: a ProductRecord.
    Raises SpecificationError for an unknown name.
    """
    registry = _product_registry()
    if name not in registry:
        raise SpecificationError(f"unknown product: {name}")
    return registry[name]


def product_names() -> list[str]:
    """List the product names.

    Inputs: none.
    Returns: names in the order of the specification file.
    """
    return list(_product_registry().keys())


def default_product_names() -> list[str]:
    """List the products that the word "all" stands for.

    A product marked ``optional`` in the specification file is left out: it
    is fetched only when the user names it.

    Inputs: none.
    Returns: names in the order of the specification file.
    """
    names = []
    for name, record in _product_registry().items():
        if not record.optional:
            names.append(name)
    return names
