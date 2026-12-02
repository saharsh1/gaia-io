"""Tests of gaia_io.batch against the fake archive."""

import numpy as np
import pytest
from astropy.table import Table
from fake_archive import SECRET_MARKER, FakeArchive

from gaia_io import products
from gaia_io.batch import BatchReport, fetch_many
from gaia_io.errors import SpecificationError
from gaia_io.session import Session
from gaia_io.store import Store

FIRST_SOURCE = 111111111111111111
SECOND_SOURCE = 222222222222222222


def _table(n_rows: int) -> Table:
    """Return a table of int64 ``transit_id`` and float64 ``value``."""
    return Table(
        {
            "transit_id": np.arange(n_rows, dtype=np.int64),
            "value": np.linspace(0.0, 1.0, n_rows).astype(np.float64),
        }
    )


def _source_table_names() -> list[str]:
    """Return the names of table products keyed on source_id."""
    names = []
    for name in products.product_names():
        record = products.product(name)
        if record.kind == "table" and record.keyed_on == "source_id":
            names.append(name)
    return names


def _non_table_name() -> str:
    """Return the name of a product that fetch does not handle."""
    for name in products.product_names():
        record = products.product(name)
        if record.kind != "table" or record.keyed_on != "source_id":
            return name
    raise AssertionError("the registry has no non-table product")


def _retrieval_type(name: str) -> str:
    return products.product(name).retrieval_type


def _load_data_calls(fake: FakeArchive) -> list:
    return [call for call in fake.calls if call["method"] == "load_data"]


class _Recorder:
    """A sleep replacement that records its arguments."""

    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)


def _setup(tmp_path, planted):
    """Return (fake, session, store, recorder) with ``planted`` products."""
    fake = FakeArchive(products=planted)
    session = Session(fake, products.release("DR4_RC3"))
    store = Store(tmp_path / "root", "c", "r")
    return fake, session, store, _Recorder()


def _two_names() -> list[str]:
    names = _source_table_names()
    assert len(names) >= 2
    return names[:2]


def _plant_all(names, sources):
    planted = {}
    for name in names:
        for source_id in sources:
            planted[(_retrieval_type(name), source_id)] = _table(3)
    return planted


def test_all_planted_are_fetched_with_a_pause_each(tmp_path):
    names = _two_names()
    sources = [FIRST_SOURCE, SECOND_SOURCE]
    fake, session, store, recorder = _setup(tmp_path, _plant_all(names, sources))
    report = fetch_many(sources, names, session, store, pause_s=0.25, sleep=recorder)
    assert len(report.done) == 4
    assert all(detail == "fetched" for _s, _p, detail in report.done)
    assert recorder.calls == [0.25, 0.25, 0.25, 0.25]


def test_a_failure_is_recorded_and_the_loop_continues(tmp_path):
    names = _two_names()
    planted = _plant_all(names, [FIRST_SOURCE])
    planted[(_retrieval_type(names[0]), FIRST_SOURCE)] = ConnectionError(SECRET_MARKER)
    fake, session, store, recorder = _setup(tmp_path, planted)
    report = fetch_many([FIRST_SOURCE], names, session, store, sleep=recorder)
    assert len(report.failed) == 1
    assert report.failed[0][1] == names[0]
    assert SECRET_MARKER not in report.failed[0][2]
    assert len(report.done) == 1
    assert report.done[0][1] == names[1]
    assert len(recorder.calls) == 2


def test_a_rerun_makes_no_call_and_no_pause(tmp_path):
    names = _two_names()
    sources = [FIRST_SOURCE]
    fake, session, store, recorder = _setup(tmp_path, _plant_all(names, sources))
    fetch_many(sources, names, session, store, sleep=recorder)
    calls_before = len(_load_data_calls(fake))
    second_recorder = _Recorder()
    report = fetch_many(sources, names, session, store, sleep=second_recorder)
    assert len(report.done) == 2
    assert all(detail == "already stored" for _s, _p, detail in report.done)
    assert len(_load_data_calls(fake)) == calls_before
    assert second_recorder.calls == []


def test_an_empty_product_is_absent_and_stays_absent_on_rerun(tmp_path):
    name = _source_table_names()[0]
    planted = {(_retrieval_type(name), FIRST_SOURCE): "empty"}
    fake, session, store, recorder = _setup(tmp_path, planted)
    report = fetch_many([FIRST_SOURCE], [name], session, store, sleep=recorder)
    assert report.absent == ((FIRST_SOURCE, name, "empty_table"),)
    calls_before = len(_load_data_calls(fake))
    second = fetch_many([FIRST_SOURCE], [name], session, store, sleep=_Recorder())
    assert second.absent == ((FIRST_SOURCE, name, "empty_table"),)
    assert len(_load_data_calls(fake)) == calls_before


def test_a_non_table_product_is_skipped_without_a_call(tmp_path):
    name = _non_table_name()
    fake, session, store, recorder = _setup(tmp_path, {})
    report = fetch_many([FIRST_SOURCE], [name], session, store, sleep=recorder)
    assert report.skipped == ((FIRST_SOURCE, name, "not supported by fetch yet"),)
    assert _load_data_calls(fake) == []
    assert recorder.calls == []


def test_an_unknown_product_raises_before_any_call(tmp_path):
    good = _source_table_names()[0]
    fake, session, store, recorder = _setup(tmp_path, {})
    with pytest.raises(SpecificationError):
        fetch_many([FIRST_SOURCE], [good, "no_such_product"], session, store, sleep=recorder)
    assert _load_data_calls(fake) == []


def test_no_store_raises_value_error(tmp_path):
    fake, session, _store, recorder = _setup(tmp_path, {})
    with pytest.raises(ValueError):
        fetch_many([FIRST_SOURCE], [_source_table_names()[0]], session, None, sleep=recorder)


def test_counts_and_failures_by_cause():
    report = BatchReport(
        done=((1, "a", "fetched"),),
        absent=((1, "b", "empty_table"), (2, "b", "empty_table")),
        failed=(
            (1, "c", "cause one"),
            (2, "c", "cause two"),
            (3, "c", "cause two"),
        ),
        skipped=(),
    )
    assert report.counts() == {"done": 1, "absent": 2, "failed": 3, "skipped": 0}
    causes = report.failures_by_cause()
    assert causes == {"cause two": 2, "cause one": 1}
    assert list(causes) == ["cause two", "cause one"]
