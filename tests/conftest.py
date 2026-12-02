"""Make the tests directory importable, so ``import fake_archive`` works."""

import sys
import time
from pathlib import Path

import pytest

_TESTS_DIRECTORY = str(Path(__file__).resolve().parent)
if _TESTS_DIRECTORY not in sys.path:
    sys.path.insert(0, _TESTS_DIRECTORY)


@pytest.fixture(autouse=True)
def no_real_waiting(monkeypatch):
    """Offline tests never wait: retries and batch pauses return at once.

    ``guarded_call`` and ``fetch_many`` look up ``time.sleep`` when they are
    called (their ``sleep`` argument defaults to None), so replacing it here
    reaches them.  A test that passes its own ``sleep`` is not affected.
    """
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
