"""One anonymous query on the public Gaia DR3 archive.

Run with ``pytest -m live tests/test_public_release_live.py``.  No login and
no credentials: the session is anonymous.  It asks for one row.
"""

import pytest

import gaia_io
from gaia_io import products
from gaia_io.session import login


@pytest.mark.live
def test_one_row_from_the_public_dr3_anonymously():
    session = login(products.release("DR3"), how="anonymous", ask=False)
    assert session.anonymous is True
    table = gaia_io.query("SELECT TOP 1 source_id FROM {schema}.gaia_source", session)
    assert len(table) == 1
    assert "source_id" in table.colnames
