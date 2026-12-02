"""One anonymous query on the public Gaia DR4 archive, from the release on.

Run with ``pytest -m live tests/test_public_dr4_live.py``.  No login and no
credentials: the session is anonymous.  It asks for one row.

The public DR4 opened on 2026-12-02 at 12:00 CET (11:00 UTC), and this test
passed on that day at 12:00:32 CET.  The clock check below is kept: with a
clock before that moment the test is skipped.
"""

from datetime import datetime, timezone

import pytest

import gaia_io
from gaia_io import products
from gaia_io.session import login

# The moment of the release: 2026-12-02, 12:00 CET, written in UTC.
RELEASE_MOMENT_UTC = datetime(2026, 12, 2, 11, 0, tzinfo=timezone.utc)


@pytest.mark.live
def test_one_row_from_the_public_dr4_anonymously():
    if datetime.now(timezone.utc) < RELEASE_MOMENT_UTC:
        pytest.skip("the public DR4 is not released yet")
    session = login(products.release("DR4"), how="anonymous", ask=False)
    assert session.anonymous is True
    table = gaia_io.query("SELECT TOP 1 source_id FROM {schema}.gaia_source", session)
    assert len(table) == 1
    assert "source_id" in table.colnames
