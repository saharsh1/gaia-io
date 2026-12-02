"""Offline tests of gaia_io.tables, ``gio.fetch_table`` and ``gaia-io table``.

The archive is the fake of ``fake_archive``.  It answers the count query
with the number of synthetic rows, a part with the rows of that part, and a
whole query with every row.  ``row_limit`` imitates the archive's limit for
an anonymous user: a result with that many rows or more is marked as cut.
"""

import re

import numpy as np
import pytest
from astropy.table import Table
from fake_archive import FakeArchive, _mark_as_cut

import gaia_io as gio
from gaia_io import products, settings, tables
from gaia_io.cli import main
from gaia_io.errors import ArchiveError, CredentialsError, SpecificationError, StoreError
from gaia_io.session import Session
from gaia_io.store import Store

_PART_IN_QUERY = re.compile(r"MOD\(source_id, (\d+)\) = (\d+)")
PASSWORD = "hunter2-unique"


class LimitedArchive(FakeArchive):
    """A fake archive with a table of ``number_of_rows`` rows and a row limit.

    A query result with ``row_limit`` rows or more is cut to ``row_limit``
    rows and marked QUERY_STATUS OVERFLOW, when the client is not logged in.
    """

    def __init__(self, number_of_rows, row_limit):
        super().__init__(query_results=self._answer, chatter=False)
        self.all_rows = np.arange(1, number_of_rows + 1, dtype=np.int64)
        self.row_limit = row_limit

    def _answer(self, query):
        if "COUNT(*)" in query:
            return Table({"number_of_rows": np.array([len(self.all_rows)], dtype=np.int64)})
        match = _PART_IN_QUERY.search(query)
        if match is None:
            return Table({"source_id": self.all_rows})
        number_of_parts = int(match.group(1))
        part = int(match.group(2))
        return Table({"source_id": self.all_rows[self.all_rows % number_of_parts == part]})

    def launch_job_async(self, query, dump_to_file=False, output_file=None, output_format=None, **kwargs):
        job = super().launch_job_async(
            query, dump_to_file=dump_to_file, output_file=output_file, output_format=output_format, **kwargs
        )
        rows = len(job.get_results())
        if not self.logged_in and rows >= self.row_limit and output_file is not None:
            _mark_as_cut(output_file)
        return job


def _release_with_limit(limit):
    """The DR3 record with another row limit for an anonymous user (synthetic)."""
    import dataclasses

    return dataclasses.replace(products.release("DR3"), anonymous_row_limit=limit)


def _session(fake, limit, anonymous=True):
    return Session(fake, _release_with_limit(limit), anonymous=anonymous)


def _store(tmp_path):
    return Store(tmp_path / "root", "c", "DR3")


def _queries_sent(fake):
    return [call["query"] for call in fake.calls if call["method"] == "launch_job_async"]


def _no_wait(seconds):
    pass


# ----- the specification file and the three texts of a query -----


def test_the_three_phase_one_queries_of_dr3():
    assert tables.query_names("DR3") == [
        "dr3_binary_masses",
        "dr3_nss_two_body_orbit_astrometric",
        "dr3_gaia_source_of_orbits",
    ]
    assert tables.named_query("dr3_gaia_source_of_orbits", "DR3").needs_sign_in is True
    assert tables.named_query("dr3_binary_masses", "DR3").needs_sign_in is False
    assert tables.query_names("DR4_RC3") == []


def test_the_texts_of_a_query_come_from_its_pieces():
    orbits = tables.named_query("dr3_nss_two_body_orbit_astrometric", "DR3")
    where = "nss_solution_type IN ('Orbital', 'AstroSpectroSB1')"
    assert orbits.whole_adql() == "SELECT * FROM {schema}.nss_two_body_orbit WHERE " + where
    assert orbits.count_adql() == "SELECT COUNT(*) AS number_of_rows FROM {schema}.nss_two_body_orbit WHERE " + where
    assert orbits.part_adql() == (
        "SELECT * FROM {schema}.nss_two_body_orbit WHERE " + where + " AND MOD(source_id, {parts}) = {part}"
    )
    masses = tables.named_query("dr3_binary_masses", "DR3")
    assert masses.part_adql() == "SELECT * FROM {schema}.binary_masses WHERE MOD(source_id, {parts}) = {part}"


def test_an_unknown_name_lists_the_named_queries():
    with pytest.raises(SpecificationError, match="dr3_binary_masses, dr3_nss_two_body_orbit_astrometric"):
        tables.named_query("no_such_query", "DR3")


def test_a_whole_table_by_its_name_and_no_free_text():
    record = tables.whole_table_query("binary_masses")
    assert record.name == "binary_masses"
    assert record.whole_adql() == "SELECT * FROM {schema}.binary_masses"
    for refused in ("binary_masses; DROP", "gaiadr3.binary_masses", "Binary", ""):
        with pytest.raises(ValueError):
            tables.whole_table_query(refused)


# ----- the choice of the split -----


@pytest.mark.parametrize(
    "number_of_rows, limit, expected",
    [
        (49_999, 50_000, 0),      # under the limit: one query
        (50_000, 50_000, 3),      # at the limit: parts; never 1 or 2
        (168_065, 50_000, 5),     # the DR3 orbits: 4.2 mean parts of 40 000 -> 5
        (195_315, 50_000, 5),     # the DR3 binary_masses: 4.9 -> 5
        (230_000, 50_000, 7),     # 5.75 -> 6 -> the next odd number, 7
        (10, 5, 3),
    ],
)
def test_the_number_of_parts_is_odd_and_under_the_limit(number_of_rows, limit, expected):
    number_of_parts = tables.number_of_parts_for(number_of_rows, limit)
    assert number_of_parts == expected
    if number_of_parts:
        assert number_of_parts % 2 == 1
        assert number_of_rows / number_of_parts <= tables.PART_FILL * limit


def test_anonymous_and_small_is_one_query(tmp_path):
    fake = LimitedArchive(number_of_rows=20, row_limit=100)
    query = tables.named_query("dr3_binary_masses", "DR3")
    table, report = tables.fetch_table_to_store(query, _session(fake, 100), _store(tmp_path), sleep=_no_wait)
    assert (report.status, report.rows, report.parts, report.anonymous) == (tables.STORED, 20, 0, True)
    assert len(table) == 20
    sent = _queries_sent(fake)
    assert len(sent) == 2 and "COUNT(*)" in sent[0] and "MOD(" not in sent[1]


def test_anonymous_and_large_is_asked_in_parts_and_merged(tmp_path):
    fake = LimitedArchive(number_of_rows=230, row_limit=100)
    store = _store(tmp_path)
    query = tables.named_query("dr3_binary_masses", "DR3")
    table, report = tables.fetch_table_to_store(query, _session(fake, 100), store, sleep=_no_wait)
    assert (report.status, report.rows, report.parts) == (tables.STORED, 230, 3)
    assert sorted(table["source_id"]) == list(range(1, 231))
    assert "MOD(source_id, 3) = 0" in _queries_sent(fake)[1]
    provenance = store.current_catalogue_entry("dr3_binary_masses")["provenance"]
    assert provenance["rows"] == 230 and provenance["anonymous"] is True
    assert len(provenance["merged_from_parts"]) == 3


def test_a_part_that_is_still_cut_leads_to_the_next_odd_number(tmp_path):
    # the release record says 100, the archive cuts at 70: 3 parts of about 77 rows are cut
    fake = LimitedArchive(number_of_rows=230, row_limit=70)
    store = _store(tmp_path)
    query = tables.named_query("dr3_binary_masses", "DR3")
    table, report = tables.fetch_table_to_store(query, _session(fake, 100), store, sleep=_no_wait)
    assert (report.rows, report.parts) == (230, 5)
    assert len(table) == 230


def test_signed_in_is_one_query_and_no_count(tmp_path):
    fake = LimitedArchive(number_of_rows=230, row_limit=100)
    fake.logged_in = True
    query = tables.named_query("dr3_gaia_source_of_orbits", "DR3")
    table, report = tables.fetch_table_to_store(
        query, _session(fake, 100, anonymous=False), _store(tmp_path), sleep=_no_wait
    )
    assert (report.rows, report.parts, report.anonymous) == (230, 0, False)
    sent = _queries_sent(fake)
    assert len(sent) == 1
    assert "gaiadr3.gaia_source AS g JOIN gaiadr3.nss_two_body_orbit AS n" in sent[0]


def test_a_stored_result_is_returned_with_no_archive_call(tmp_path):
    store = _store(tmp_path)
    query = tables.named_query("dr3_binary_masses", "DR3")
    first = LimitedArchive(number_of_rows=230, row_limit=100)
    tables.fetch_table_to_store(query, _session(first, 100), store, sleep=_no_wait)

    second = LimitedArchive(number_of_rows=230, row_limit=100)
    table, report = tables.fetch_table_to_store(query, _session(second, 100), store, sleep=_no_wait)
    assert (report.status, report.rows, report.parts, report.anonymous) == (tables.HELD, 230, 3, True)
    assert second.calls == []

    # refresh asks again; the parts are held by their text, so only the count is sent
    third = LimitedArchive(number_of_rows=230, row_limit=100)
    _table, report = tables.fetch_table_to_store(query, _session(third, 100), store, refresh=True, sleep=_no_wait)
    assert report.status == tables.STORED
    assert len(_queries_sent(third)) == 1


# ----- the sign-in message -----


def test_a_query_that_needs_sign_in_is_refused_for_an_anonymous_session_before_any_call(tmp_path):
    fake = LimitedArchive(number_of_rows=10, row_limit=100)
    query = tables.named_query("dr3_gaia_source_of_orbits", "DR3")
    with pytest.raises(CredentialsError) as raised:
        tables.fetch_table_to_store(query, _session(fake, 100), _store(tmp_path))
    assert str(raised.value) == tables.NEEDS_SIGN_IN_MESSAGE
    assert "--login stored" in tables.NEEDS_SIGN_IN_MESSAGE
    assert fake.calls == []


def test_an_anonymous_query_that_cannot_be_split_says_sign_in(tmp_path):
    fake = LimitedArchive(number_of_rows=230, row_limit=100)
    import dataclasses

    no_split = dataclasses.replace(tables.named_query("dr3_binary_masses", "DR3"), split_column="")
    with pytest.raises(ArchiveError) as raised:
        tables.fetch_table_to_store(no_split, _session(fake, 100), _store(tmp_path))
    assert str(raised.value) == tables.NO_SPLIT_MESSAGE


def test_too_many_parts_says_sign_in(tmp_path):
    fake = LimitedArchive(number_of_rows=5000, row_limit=100)
    query = tables.named_query("dr3_binary_masses", "DR3")
    with pytest.raises(ArchiveError) as raised:
        tables.fetch_table_to_store(query, _session(fake, 100), _store(tmp_path))
    assert str(raised.value) == tables.TOO_MANY_PARTS_MESSAGE


# ----- the front door and the command line -----


@pytest.fixture
def _stored_account(monkeypatch):
    """Credentials are stored (environment); no settings file of this machine is read."""
    monkeypatch.setenv("GAIA_PASSWORD", PASSWORD)
    monkeypatch.setenv("GAIA_USER", "someone")
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [])
    monkeypatch.delenv("GAIA_IO_CREDENTIALS_FILE", raising=False)


def _factory(fake):
    return lambda tap_server, data_server: fake


def _logins(fake):
    return [call for call in fake.calls if call["method"] == "login"]


def test_fetch_table_on_a_public_release_does_not_sign_in_by_itself(tmp_path, _stored_account):
    fake = LimitedArchive(number_of_rows=20, row_limit=50_000)
    table, report = gio.fetch_table(
        "dr3_binary_masses", "c", release="DR3", data_root=tmp_path / "root", archive_factory=_factory(fake)
    )
    assert len(table) == 20 and report.anonymous is True
    assert _logins(fake) == []       # credentials are stored, and were not sent

    # a second call: the stored table, and no archive client at all
    def no_archive(tap_server, data_server):
        raise AssertionError("no archive client is built for a stored result")

    table, report = gio.fetch_table(
        "dr3_binary_masses", "c", release="DR3", data_root=tmp_path / "root", archive_factory=no_archive
    )
    assert report.status == tables.HELD and len(table) == 20


def test_fetch_table_that_needs_sign_in_stops_before_any_archive_client(tmp_path, _stored_account):
    def no_archive(tap_server, data_server):
        raise AssertionError("no archive client is built before the sign-in message")

    with pytest.raises(CredentialsError, match="needs sign-in"):
        gio.fetch_table(
            "dr3_gaia_source_of_orbits", "c", release="DR3", data_root=tmp_path / "root", archive_factory=no_archive
        )


def test_fetch_table_signs_in_when_asked(tmp_path, _stored_account):
    fake = LimitedArchive(number_of_rows=20, row_limit=50_000)
    table, report = gio.fetch_table(
        "dr3_gaia_source_of_orbits",
        "c",
        release="DR3",
        how="stored",
        data_root=tmp_path / "root",
        archive_factory=_factory(fake),
    )
    assert len(table) == 20 and report.anonymous is False
    assert len(_logins(fake)) == 1


def test_fetch_table_of_any_table_by_name(tmp_path, _stored_account):
    fake = LimitedArchive(number_of_rows=20, row_limit=50_000)
    _table, report = gio.fetch_table(
        table="binary_masses", collection="c", release="DR3", data_root=tmp_path / "root", archive_factory=_factory(fake)
    )
    assert report.name == "binary_masses"
    assert Store(tmp_path / "root", "c", "DR3").catalogue_names() == ["binary_masses"]
    with pytest.raises(ValueError):
        gio.fetch_table("dr3_binary_masses", "c", table="binary_masses", release="DR3", data_root=tmp_path / "root")
    with pytest.raises(ValueError):
        gio.fetch_table(collection="c", release="DR3", data_root=tmp_path / "root")


def _arguments(tmp_path, *rest):
    return ["--collection", "c", "--release", "DR3", "--data-root", str(tmp_path / "root"), *rest]


def test_command_line_table_in_one_line(tmp_path, capsys, _stored_account):
    fake = LimitedArchive(number_of_rows=20, row_limit=50_000)
    code = main(_arguments(tmp_path, "table", "dr3_binary_masses"), archive_factory=_factory(fake))
    output = capsys.readouterr().out
    assert code == 0
    assert "table dr3_binary_masses: 20 rows stored (one query; anonymous session)" in output
    assert _logins(fake) == []

    code = main(_arguments(tmp_path, "table", "dr3_binary_masses"), archive_factory=_factory(fake))
    assert "already stored; the archive was not asked" in capsys.readouterr().out


def test_command_line_table_that_needs_sign_in(tmp_path, capsys, _stored_account):
    fake = LimitedArchive(number_of_rows=20, row_limit=50_000)
    code = main(_arguments(tmp_path, "table", "dr3_gaia_source_of_orbits"), archive_factory=_factory(fake))
    captured = capsys.readouterr()
    assert code == 2
    assert "needs sign-in" in captured.err and "--login stored" in captured.err
    assert fake.calls == []

    code = main(
        _arguments(tmp_path, "--login", "stored", "table", "dr3_gaia_source_of_orbits"),
        archive_factory=_factory(fake),
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "20 rows stored (one query; signed in)" in captured.out
    assert PASSWORD not in captured.out + captured.err


def test_command_line_table_lists_the_named_queries(tmp_path, capsys, _stored_account):
    code = main(_arguments(tmp_path, "table"))
    output = capsys.readouterr().out
    assert code == 0
    assert "dr3_binary_masses: the whole DR3 table binary_masses" in output
    assert "[needs sign-in: --login stored]" in output


def test_command_line_table_by_table_name(tmp_path, capsys, _stored_account):
    fake = LimitedArchive(number_of_rows=20, row_limit=50_000)
    code = main(_arguments(tmp_path, "table", "--table", "binary_masses"), archive_factory=_factory(fake))
    assert code == 0
    assert "table binary_masses: 20 rows stored" in capsys.readouterr().out


# ----- a result stored under the name by another query text -----


def test_a_result_of_another_query_under_the_name_is_not_returned_as_this_table(tmp_path):
    store = _store(tmp_path)
    fake = LimitedArchive(number_of_rows=20, row_limit=100)
    session = _session(fake, 100)
    # a result of another query, stored by hand under the name of a table query
    gio.query_to_store("SELECT TOP 5 * FROM {schema}.binary_masses", session, store, "dr3_binary_masses")
    query = tables.named_query("dr3_binary_masses", "DR3")
    assert tables.made_by_this_query(store.current_catalogue_entry("dr3_binary_masses"), query, session.release) is False

    with pytest.raises(StoreError) as raised:
        tables.fetch_table_to_store(query, session, store, sleep=_no_wait)
    assert str(raised.value) == tables.OTHER_QUERY_MESSAGE
    with pytest.raises(StoreError, match="another query text"):
        gio.fetch_table("dr3_binary_masses", "c", release="DR3", data_root=tmp_path / "root")

    # refresh asks again, and the new result is the table of this query
    table, report = tables.fetch_table_to_store(query, session, store, refresh=True, sleep=_no_wait)
    assert (report.status, len(table)) == (tables.STORED, 20)
    assert tables.made_by_this_query(store.current_catalogue_entry("dr3_binary_masses"), query, session.release) is True


def test_a_stored_result_is_compared_but_for_white_space_and_a_merged_one_by_its_template(tmp_path):
    store = _store(tmp_path)
    release = _release_with_limit(100)
    query = tables.named_query("dr3_nss_two_body_orbit_astrometric", "DR3")

    # the same query written on several lines
    whole_text = "SELECT *\n  FROM gaiadr3.nss_two_body_orbit\n  WHERE nss_solution_type IN ('Orbital', 'AstroSpectroSB1')"
    assert tables.made_by_this_query({"provenance": {"adql": whole_text}}, query, release) is True
    assert tables.made_by_this_query({"provenance": {"adql": whole_text + " AND ruwe > 1"}}, query, release) is False

    # a merged result records the template of its parts
    fake = LimitedArchive(number_of_rows=230, row_limit=100)
    tables.fetch_table_to_store(query, _session(fake, 100), store, sleep=_no_wait)
    merged_entry = store.current_catalogue_entry(query.name)
    assert "{part}" in merged_entry["provenance"]["adql_template"]
    assert tables.made_by_this_query(merged_entry, query, release) is True
    other_query = tables.named_query("dr3_binary_masses", "DR3")
    assert tables.made_by_this_query(merged_entry, other_query, release) is False

    # an entry that records neither text (merged before the template was recorded): not known
    assert tables.made_by_this_query({"provenance": {"merged_from_parts": []}}, query, release) is None
