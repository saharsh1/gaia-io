"""Tests of the product and release registry (offline)."""

import dataclasses
import importlib
import tomllib

import pytest

from gaia_io import products
from gaia_io.errors import SpecificationError

GOOD_PRODUCT = {
    "name": "p",
    "retrieval_type": "P",
    "keyed_on": "source_id",
    "kind": "table",
    "linking_parameter": "",
    "has_table": "t",
    "has_column": "c",
    "has_condition": "true",
    "datamodel_table": "",
    "verified": False,
}


def _write_registry(path, product_tables):
    """Write a registry TOML file from a list of product dicts."""
    lines = []
    for table in product_tables:
        lines.append("[[product]]")
        for key, value in table.items():
            if isinstance(value, bool):
                text = "true" if value else "false"
            else:
                text = '"' + value + '"'
            lines.append(f"{key} = {text}")
        lines.append("")
    path.write_text("\n".join(lines))


def _bad_registry_error(tmp_path, product_tables):
    """Load a registry written to tmp_path and return the error text."""
    registry_file = tmp_path / "registry.toml"
    _write_registry(registry_file, product_tables)
    with pytest.raises(SpecificationError) as caught:
        products._load_product_registry(registry_file)
    return str(caught.value)


def test_all_products_load_in_file_order():
    names = products.product_names()
    assert len(names) == 21
    assert len(set(names)) == 21
    for name in names:
        assert products.product(name).name == name


def test_allowed_sets():
    for name in products.product_names():
        record = products.product(name)
        assert record.keyed_on in ("source_id", "transit_id", "image_id")
        assert record.kind in ("table", "file")
        assert record.has_condition in ("true", "positive", "any_row")


def test_known_values():
    assert products.product("epoch_astrometry").retrieval_type == "EPOCH_ASTROMETRY"
    assert products.product("crowded_field_image").linking_parameter == "IMAGE_ID"


def test_unknown_names_raise():
    with pytest.raises(SpecificationError):
        products.product("no_such_product")
    with pytest.raises(SpecificationError):
        products.release("no_such_release")


def test_release_record():
    record = products.release("DR4_RC3")
    assert record.data_structure == "DATAMODEL_GAIA"
    assert record.schema == "gaiadr4"
    assert record.data_release == "Gaia DR4"
    assert "DR4_RC3" in products.release_names()


def test_records_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        products.product("epoch_astrometry").name = "other"
    with pytest.raises(dataclasses.FrozenInstanceError):
        products.release("DR4_RC3").schema = "other"


def test_rule_duplicate_name(tmp_path):
    _bad_registry_error(tmp_path, [GOOD_PRODUCT, dict(GOOD_PRODUCT)])


def test_rule_keyed_on_not_allowed(tmp_path):
    _bad_registry_error(tmp_path, [dict(GOOD_PRODUCT, keyed_on="other")])


def test_rule_kind_not_allowed(tmp_path):
    _bad_registry_error(tmp_path, [dict(GOOD_PRODUCT, kind="other")])


def test_rule_has_condition_not_allowed(tmp_path):
    _bad_registry_error(tmp_path, [dict(GOOD_PRODUCT, has_condition="other")])


def test_rule_missing_key(tmp_path):
    table = dict(GOOD_PRODUCT)
    del table["verified"]
    _bad_registry_error(tmp_path, [table])


def test_rule_extra_key(tmp_path):
    _bad_registry_error(tmp_path, [dict(GOOD_PRODUCT, extra="x")])


def test_rule_any_row_with_column(tmp_path):
    _bad_registry_error(
        tmp_path, [dict(GOOD_PRODUCT, has_condition="any_row", has_column="c")]
    )


def test_rule_condition_without_column(tmp_path):
    _bad_registry_error(tmp_path, [dict(GOOD_PRODUCT, has_column="")])


def test_rule_non_source_key_without_linking_parameter(tmp_path):
    _bad_registry_error(
        tmp_path, [dict(GOOD_PRODUCT, keyed_on="transit_id", linking_parameter="")]
    )


def test_import_reads_no_file(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a file was read at import")

    monkeypatch.setattr(tomllib, "load", refuse)
    importlib.reload(products)
    monkeypatch.undo()
    importlib.reload(products)



def test_default_product_names_are_all_names_without_the_optional_ones():
    every_name = products.product_names()
    default_names = products.default_product_names()
    left_out = [name for name in every_name if name not in default_names]
    assert left_out == ["mcmc_gsp_phot"]
    assert default_names == [name for name in every_name if name != "mcmc_gsp_phot"]
    assert products.product("mcmc_gsp_phot").optional is True
    assert products.product("epoch_astrometry").optional is False
