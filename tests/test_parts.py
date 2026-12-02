"""Offline tests of gaia_io.parts (a query in parts) and ``query --parts``.

The archive is the fake of ``fake_archive``: it answers each part with the
rows whose number modulo the number of parts is the part, as the archive
would for ``MOD(source_id, {parts}) = {part}``.
"""

import re

import numpy as np
import pytest
from astropy.table import Table
from fake_archive import FakeArchive

from gaia_io import fetch as fetch_module
from gaia_io import parts, products
from gaia_io.cli import main
from gaia_io.errors import StoreError
from gaia_io.session import Session
from gaia_io.store import Store

ALL_ROWS = np.arange(1, 24, dtype=np.int64)  # 23 synthetic ids
QUERY = "SELECT source_id FROM {schema}.binary_masses WHERE MOD(source_id, {parts}) = {part}"
_PART_IN_QUERY = re.compile(r"MOD\(source_id, (\d+)\) = (\d+)")


def _answer(query):
    """The rows of one part, read from the rendered query."""
    match = _PART_IN_QUERY.search(query)
    number_of_parts = int(match.group(1))
    part = int(match.group(2))
    return Table({"source_id": ALL_ROWS[ALL_ROWS % number_of_parts == part]})


def _session(fake):
    return Session(fake, products.release("DR3"), anonymous=True)


def _store(tmp_path):
    return Store(tmp_path / "root", "c", "DR3")


def _no_wait(seconds):
    pass


def _queries_sent(fake):
    return [call for call in fake.calls if call["method"] == "launch_job_async"]


def test_parts_are_stored_and_joined(tmp_path):
    fake = FakeArchive(query_results=_answer)
    store = _store(tmp_path)
    report = parts.query_in_parts_to_store(QUERY, _session(fake), store, "masses", 4, sleep=_no_wait)
    assert report.stored == ("masses.part01of04", "masses.part02of04", "masses.part03of04", "masses.part04of04")
    assert report.complete()
    assert "gaiadr3.binary_masses WHERE MOD(source_id, 4) = 0" in _queries_sent(fake)[0]["query"]
    joined = parts.read_parts(store, "masses")
    assert sorted(joined["source_id"]) == list(ALL_ROWS)
    assert joined.meta["parts"][0] == "masses.part01of04"


def test_a_second_run_sends_nothing(tmp_path):
    fake = FakeArchive(query_results=_answer)
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(fake), store, "masses", 3, sleep=_no_wait)
    second_fake = FakeArchive(query_results=_answer)
    report = parts.query_in_parts_to_store(QUERY, _session(second_fake), store, "masses", 3, sleep=_no_wait)
    assert report.stored == ()
    assert len(report.held) == 3
    assert _queries_sent(second_fake) == []


def test_a_cut_part_stops_the_run_and_a_later_run_goes_on(tmp_path):
    store = _store(tmp_path)
    fake = FakeArchive(query_results=_answer)
    original_launch = fake.launch_job_async

    def launch_and_cut_part_one(query, **keywords):
        fake.cut_results = "= 1" in query
        return original_launch(query, **keywords)

    fake.launch_job_async = launch_and_cut_part_one
    report = parts.query_in_parts_to_store(QUERY, _session(fake), store, "masses", 3, sleep=_no_wait)
    assert report.stored == ("masses.part01of03",)
    assert report.failed[0][0] == "masses.part02of03"
    assert "OVERFLOW" in report.failed[0][1]
    assert report.not_tried == ("masses.part03of03",)
    assert not report.complete()
    assert store.current_catalogue_entry("masses.part02of03") is None
    with pytest.raises(StoreError, match="not stored"):
        parts.read_parts(store, "masses")

    later = parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait)
    assert later.held == ("masses.part01of03",)
    assert later.stored == ("masses.part02of03", "masses.part03of03")
    assert sorted(parts.read_parts(store, "masses")["source_id"]) == list(ALL_ROWS)


def test_refusals_before_any_call(tmp_path):
    fake = FakeArchive(query_results=_answer)
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="must name the fields"):
        parts.query_in_parts_to_store("SELECT * FROM {schema}.x", _session(fake), store, "x", 3)
    for bad_parts in (1, parts.MAX_PARTS + 1, 2.5, True):
        with pytest.raises(ValueError, match="parts must be"):
            parts.query_in_parts_to_store(QUERY, _session(fake), store, "x", bad_parts)
    with pytest.raises(ValueError, match="filled by gaia-io"):
        parts.query_in_parts_to_store(QUERY, _session(fake), store, "x", 3, part=1)
    assert fake.calls == []


def test_parts_of_two_splits_are_refused(tmp_path):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 2, sleep=_no_wait)
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait)
    with pytest.raises(StoreError, match="different numbers of parts"):
        parts.read_parts(store, "masses")
    with pytest.raises(StoreError, match="no part"):
        parts.read_parts(store, "other")


def test_command_line_query_in_parts(tmp_path, capsys):
    query_file = tmp_path / "query.adql"
    query_file.write_text(QUERY, encoding="utf-8")
    arguments = [
        "--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"),
        "--login", "anonymous", "query", "--file", str(query_file), "--name", "masses", "--parts", "3",
    ]
    fake = FakeArchive(query_results=_answer)
    assert main(arguments, archive_factory=lambda tap, data: fake) == 0
    output = capsys.readouterr().out
    assert "parts: stored 3, held 0, failed 0, not tried 0" in output
    assert f"all 3 parts stored; merged as masses: {len(ALL_ROWS)} rows (merged)" in output

    # a file without the two fields is refused before the login
    query_file.write_text("SELECT source_id FROM {schema}.binary_masses", encoding="utf-8")
    other_fake = FakeArchive()
    assert main(arguments, archive_factory=lambda tap, data: other_fake) == 2
    assert other_fake.calls == []


# ----- merging the parts into one stored result -----


def test_merge_parts_stores_one_result_and_keeps_the_parts(tmp_path):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait, merge=False)
    report = parts.merge_parts(store, "masses")
    assert report.status == parts.MERGED
    assert report.rows == len(ALL_ROWS)
    merged = store.get_catalogue("masses")
    assert sorted(merged["source_id"]) == list(ALL_ROWS)
    entry = store.current_catalogue_entry("masses")
    recorded = entry["provenance"][parts.MERGED_FROM_KEY]
    assert [item["name"] for item in recorded] == ["masses.part01of03", "masses.part02of03", "masses.part03of03"]
    assert recorded[0]["sha256"] == store.current_catalogue_entry("masses.part01of03")["sha256"]
    for part in range(3):
        assert store.get_catalogue(parts.part_name("masses", part, 3)) is not None


def test_a_second_merge_writes_nothing(tmp_path):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait)
    parts.merge_parts(store, "masses")
    files_before = sorted(path.name for path in (tmp_path / "root" / "c" / "DR3" / "catalogue").iterdir())
    assert parts.merge_parts(store, "masses").status == parts.ALREADY_MERGED
    files_after = sorted(path.name for path in (tmp_path / "root" / "c" / "DR3" / "catalogue").iterdir())
    assert files_after == files_before


def test_merge_replaces_an_earlier_result_as_current_and_keeps_its_file(tmp_path):
    store = _store(tmp_path)
    earlier = tmp_path / "earlier.vot"
    Table({"source_id": np.array([99], dtype=np.int64)}).write(earlier, format="votable")
    store.put_catalogue("masses", earlier, provenance={"adql": "SELECT"})
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 2, sleep=_no_wait)
    parts.merge_parts(store, "masses")
    assert sorted(store.get_catalogue("masses")["source_id"]) == list(ALL_ROWS)
    stored_files = [path.name for path in (tmp_path / "root" / "c" / "DR3" / "catalogue").iterdir() if path.name.startswith("masses.") and "part" not in path.name]
    assert len(stored_files) == 2  # the earlier file and the merged one


def test_command_line_merge_parts_needs_no_login(tmp_path, capsys):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait, merge=False)
    arguments = ["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), "merge-parts", "--name", "masses"]

    def no_archive(tap_server, data_server):
        raise AssertionError("a session was opened")

    assert main(arguments, archive_factory=no_archive) == 0
    assert f"merged 3 parts as masses: {len(ALL_ROWS)} rows (merged)" in capsys.readouterr().out


def test_a_complete_run_merges_by_itself(tmp_path):
    store = _store(tmp_path)
    report = parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait)
    assert report.merge.status == parts.MERGED
    assert report.merge.rows == len(ALL_ROWS)
    assert sorted(store.get_catalogue("masses")["source_id"]) == list(ALL_ROWS)
    # a second run holds every part and writes nothing
    second = parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait)
    assert second.merge.status == parts.ALREADY_MERGED


def test_an_unfinished_run_does_not_merge(tmp_path):
    store = _store(tmp_path)
    fake = FakeArchive(query_results=_answer)
    original_launch = fake.launch_job_async

    def launch_and_cut_part_one(query, **keywords):
        fake.cut_results = "= 1" in query
        return original_launch(query, **keywords)

    fake.launch_job_async = launch_and_cut_part_one
    report = parts.query_in_parts_to_store(QUERY, _session(fake), store, "masses", 3, sleep=_no_wait)
    assert report.merge is None
    assert store.current_catalogue_entry("masses") is None


def test_a_new_split_merges_beside_a_stray_part_of_another(tmp_path):
    store = _store(tmp_path)
    fake = FakeArchive(query_results=_answer)
    original_launch = fake.launch_job_async

    def launch_and_cut_part_one(query, **keywords):
        fake.cut_results = "= 1" in query
        return original_launch(query, **keywords)

    fake.launch_job_async = launch_and_cut_part_one
    parts.query_in_parts_to_store(QUERY, _session(fake), store, "masses", 3, sleep=_no_wait)   # one stray part of 3
    report = parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 5, sleep=_no_wait)
    assert report.merge.status == parts.MERGED
    assert report.merge.parts[0] == "masses.part01of05"
    with pytest.raises(StoreError, match="different numbers of parts"):
        parts.read_parts(store, "masses")      # without naming the split
    assert len(parts.read_parts(store, "masses", parts=5)) == len(ALL_ROWS)


# ----- GitHub issue 1: the parts of two different queries are never joined -----

QUERY_UP_TO_TEN = (
    "SELECT source_id FROM {schema}.binary_masses WHERE source_id <= 10 AND MOD(source_id, {parts}) = {part}"
)


def _answer_up_to_ten(query):
    """The rows of one part of QUERY_UP_TO_TEN."""
    table = _answer(query)
    return table[table["source_id"] <= 10]


def _fail_part(fake, text_of_the_part):
    """Make the fake cut the result of the part whose query holds this text."""
    original_launch = fake.launch_job_async

    def launch_and_cut(query, **keywords):
        fake.cut_results = text_of_the_part in query
        return original_launch(query, **keywords)

    fake.launch_job_async = launch_and_cut


def test_every_part_records_the_template_of_its_query(tmp_path):
    store = _store(tmp_path)
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait)
    expected = "SELECT source_id FROM gaiadr3.binary_masses WHERE MOD(source_id, {parts}) = {part}"
    for part in range(3):
        provenance = store.current_catalogue_entry(parts.part_name("masses", part, 3))["provenance"]
        assert provenance[parts.TEMPLATE_KEY] == expected
        assert provenance["adql"] == expected.format(parts=3, part=part)
    assert store.current_catalogue_entry("masses")["provenance"][parts.TEMPLATE_KEY] == expected


def test_parts_of_two_queries_are_refused_after_an_interrupted_rerun(tmp_path, capsys):
    store = _store(tmp_path)
    # the first query, complete and merged: the ids 1 to 23 in three parts
    parts.query_in_parts_to_store(QUERY, _session(FakeArchive(query_results=_answer)), store, "masses", 3, sleep=_no_wait)
    merged_entry_before = store.current_catalogue_entry("masses")

    # another query under the same name and split; its second part fails
    fake = FakeArchive(query_results=_answer_up_to_ten)
    _fail_part(fake, ") = 1")
    report = parts.query_in_parts_to_store(QUERY_UP_TO_TEN, _session(fake), store, "masses", 3, sleep=_no_wait)
    assert report.stored == ("masses.part01of03",)
    assert not report.complete()

    # reading and merging both refuse the mixed parts
    with pytest.raises(StoreError) as raised:
        parts.read_parts(store, "masses")
    assert str(raised.value) == parts.DIFFERENT_QUERIES_MESSAGE
    with pytest.raises(StoreError, match="different query texts"):
        parts.merge_parts(store, "masses")
    code = main(["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), "merge-parts", "--name", "masses"])
    assert code == 2
    assert "different query texts" in capsys.readouterr().err

    # the earlier merged table is left as it was
    assert store.current_catalogue_entry("masses") == merged_entry_before
    assert sorted(store.get_catalogue("masses")["source_id"]) == list(ALL_ROWS)

    # after the failed part is stored, the merge holds exactly the ids 1 to 10
    resumed = parts.query_in_parts_to_store(
        QUERY_UP_TO_TEN, _session(FakeArchive(query_results=_answer_up_to_ten)), store, "masses", 3, sleep=_no_wait
    )
    assert resumed.held == ("masses.part01of03",)
    assert resumed.merge.status == parts.MERGED
    assert sorted(store.get_catalogue("masses")["source_id"]) == list(range(1, 11))


def test_parts_stored_before_the_template_was_recorded_are_still_read(tmp_path):
    store = _store(tmp_path)
    session = _session(FakeArchive(query_results=_answer))
    for part in range(3):
        # the way a part was stored before: the public query_to_store, with no template
        fetch_module.query_to_store(QUERY, session, store, parts.part_name("masses", part, 3), part=part, parts=3)
    assert parts.TEMPLATE_KEY not in store.current_catalogue_entry("masses.part01of03")["provenance"]
    assert sorted(parts.read_parts(store, "masses")["source_id"]) == list(ALL_ROWS)
    report = parts.merge_parts(store, "masses")
    assert report.status == parts.MERGED
    assert parts.TEMPLATE_KEY not in store.current_catalogue_entry("masses")["provenance"]

    # one part stored again with a template beside two without: refused
    fake = FakeArchive(query_results=_answer_up_to_ten)
    _fail_part(fake, ") = 1")
    parts.query_in_parts_to_store(QUERY_UP_TO_TEN, _session(fake), store, "masses", 3, sleep=_no_wait)
    with pytest.raises(StoreError, match="different query texts"):
        parts.read_parts(store, "masses")


# ----- GitHub issue 2: a new split after a cut part, on the command line -----


def test_command_line_retry_with_more_parts_merges_only_the_new_split(tmp_path, capsys):
    query_file = tmp_path / "query.adql"
    query_file.write_text(QUERY, encoding="utf-8")

    def arguments(*rest):
        return ["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), "--login", "anonymous", *rest]

    # two parts: the first is stored, the second is cut at the row limit
    fake = FakeArchive(query_results=_answer)
    _fail_part(fake, ") = 1")
    code = main(
        arguments("query", "--file", str(query_file), "--name", "masses", "--parts", "3"),
        archive_factory=lambda tap_server, data_server: fake,
    )
    assert code == 1
    capsys.readouterr()

    # the retry with five parts, under the same name
    code = main(
        arguments("query", "--file", str(query_file), "--name", "masses", "--parts", "5"),
        archive_factory=lambda tap_server, data_server: FakeArchive(query_results=_answer),
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "merged as masses: 23 rows" in output
    store = _store(tmp_path)
    assert sorted(store.get_catalogue("masses")["source_id"]) == list(ALL_ROWS)
    merged_from = store.current_catalogue_entry("masses")["provenance"]["merged_from_parts"]
    assert [recorded["name"] for recorded in merged_from] == [parts.part_name("masses", part, 5) for part in range(5)]

    # merge-parts alone: the message names the option, and the option chooses the split
    code = main(arguments("merge-parts", "--name", "masses"))
    captured = capsys.readouterr()
    assert code == 2
    assert "merge-parts --parts N" in captured.err
    code = main(arguments("merge-parts", "--name", "masses", "--parts", "5"))
    assert code == 0
    assert "already merged" in capsys.readouterr().out
