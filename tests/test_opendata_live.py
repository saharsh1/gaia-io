"""The download of the open-data examples: network, no account, no login.

Run with ``pytest -m live tests/test_opendata_live.py``.  It contacts ESA's
public file server only, sends nothing but the request for the file, and
writes into a temporary folder.
"""

import pytest

from gaia_io import api, mask, opendata


@pytest.mark.live
def test_setup_from_nothing_then_a_second_run(tmp_path):
    # step 1, the first run: the download, the twelve sources, the recipes
    store, report = api.setup_open_data(data_root=tmp_path / "root")
    spec = opendata.specification()
    counts = report.counts()
    assert counts["astrometry_stored"] == len(spec.sources) == 12
    assert counts["followup_stored"] == len(spec.recipes)

    # step 2, every source reads, tidies and takes the mask preset of the Gaia orbits
    for source_id in spec.sources:
        table = store.get("epoch_astrometry", source_id)
        tidy_table, _record = api.tidy_product("epoch_astrometry", table, release=spec.release)
        keep, _mask_report = mask.apply_preset(tidy_table, "epoch_astrometry", spec.release, "as_gaia_orbits")
        assert len(keep) == len(tidy_table) > 0
        entry = store.current_entry("epoch_astrometry", source_id)
        assert entry["served_sha256"] == spec.astrometry.sha256

    # step 3, the second run stores nothing
    _store, second_report = api.setup_open_data(data_root=tmp_path / "root")
    assert second_report.changed_nothing()
