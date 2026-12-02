"""Offline tests of gaia_io.catalogue (named catalogue queries) and its command line.

The archive is the fake of ``fake_archive``; the ids are small synthetic
numbers, not Gaia sources.
"""

import json

import numpy as np
import pytest
from astropy.table import Table
from fake_archive import FakeArchive

from gaia_io import catalogue, products, settings
from gaia_io.cli import main
from gaia_io.errors import SpecificationError
from gaia_io.session import Session
from gaia_io.store import Store

RELEASE = "DR4_RC3"
LIST_IDS = [1003, 1001, 1002, 1001]  # one repeat, not sorted: the module sorts and drops repeats
BASIC_NAMES = ["gaia_source", "all_source_flags", "dr3_neighbourhood"]
DR3_NAMES = [
    "dr3_allwise_best_neighbour",
    "dr3_allwise_neighbourhood",
    "dr3_allwise_rows",
    "dr3_tmass_best_neighbour",
    "dr3_tmass_neighbourhood",
    "dr3_tmass_rows",
]


# ----- helpers -----


def _session(fake):
    return Session(fake, products.release(RELEASE))


def _store(tmp_path):
    return Store(tmp_path / "root", "c", RELEASE)


def _neighbourhood_table():
    """DR4 -> DR3 links: 1001 has two DR3 neighbours, 1002 one, 1003 none;
    9999 is not in the list."""
    return Table(
        {
            "source_id": np.array([1001, 1001, 1002, 9999], dtype=np.int64),
            "dr3_source_id": np.array([5001, 5002, 5003, 5999], dtype=np.int64),
        }
    )


def _answer(query):
    """The fake's answer: the neighbour table for its query, else one row."""
    if "dr3_neighbourhood" in query:
        return _neighbourhood_table()
    return Table({"source_id": np.array([1], dtype=np.int64)})


def _queries(fake):
    """Return the query texts the fake received, in order."""
    texts = []
    for call in fake.calls:
        if call["method"] == "launch_job_async":
            texts.append(call["query"])
    return texts


def _catalogue_entries(store):
    manifest_path = store.catalogue_path("x").parent / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))["entries"]


# ----- the specification file -----


def test_groups_and_default_group():
    assert catalogue.group_names(RELEASE) == ["basic", "sed"]
    assert catalogue.default_group_names(RELEASE) == ["basic"]


def test_query_names_of_basic():
    assert catalogue.query_names(["basic"], RELEASE) == BASIC_NAMES


def test_sed_alone_adds_the_query_that_holds_the_dr3_ids():
    names = catalogue.query_names(["sed"], RELEASE)
    assert names == ["dr3_neighbourhood", "synthetic_photometry_gspc"] + DR3_NAMES


def test_every_packaged_query_avoids_lower_and_has_an_ids_field():
    # The archive refuses LOWER() (checked 2026-11-22).
    for record in catalogue.specification(RELEASE).queries.values():
        assert "{ids}" in record.adql
        assert "LOWER(" not in record.adql.upper()


def test_unknown_group_is_refused():
    with pytest.raises(SpecificationError):
        catalogue.query_names(["no_such_group"], RELEASE)


def _write_specification(tmp_path, text):
    path = tmp_path / "queries.toml"
    path.write_text(text, encoding="utf-8")
    return path


_GOOD_HEAD = """
default_groups = ["basic"]
[dr3_ids]
query = "neighbours"
key_column = "source_id"
column = "dr3_source_id"
[[query]]
name = "neighbours"
group = "basic"
id_kind = "release"
adql = "SELECT * FROM {schema}.n WHERE source_id IN {ids}"
"""


def test_a_well_formed_file_loads(tmp_path):
    loaded = catalogue.load_specification(_write_specification(tmp_path, _GOOD_HEAD))
    assert list(loaded.queries) == ["neighbours"]
    assert loaded.dr3_column == "dr3_source_id"


@pytest.mark.parametrize(
    "extra",
    [
        # a wrong key
        '[[query]]\nname = "x"\ngroup = "basic"\nid_kind = "release"\nadql = "{ids}"\nunit = "mag"\n',
        # an id kind that is not allowed
        '[[query]]\nname = "x"\ngroup = "basic"\nid_kind = "dr2"\nadql = "{ids}"\n',
        # no {ids} field
        '[[query]]\nname = "x"\ngroup = "basic"\nid_kind = "release"\nadql = "SELECT 1"\n',
        # a repeated name
        '[[query]]\nname = "neighbours"\ngroup = "basic"\nid_kind = "release"\nadql = "{ids}"\n',
    ],
)
def test_a_malformed_query_is_refused(tmp_path, extra):
    with pytest.raises(SpecificationError):
        catalogue.load_specification(_write_specification(tmp_path, _GOOD_HEAD + extra))


def test_dr3_ids_must_name_a_release_query(tmp_path):
    text = _GOOD_HEAD.replace('query = "neighbours"', 'query = "missing"')
    with pytest.raises(SpecificationError):
        catalogue.load_specification(_write_specification(tmp_path, text))


def test_a_default_group_without_query_is_refused(tmp_path):
    text = _GOOD_HEAD.replace('default_groups = ["basic"]', 'default_groups = ["sed"]')
    with pytest.raises(SpecificationError):
        catalogue.load_specification(_write_specification(tmp_path, text))


# ----- fetch_catalogue -----


def test_basic_stores_three_results_with_sorted_ids(tmp_path):
    fake = FakeArchive(query_results=_answer)
    store = _store(tmp_path)
    pauses = []

    report = catalogue.fetch_catalogue(LIST_IDS, ["basic"], _session(fake), store, sleep=pauses.append)

    assert [name for name, _detail in report.stored] == BASIC_NAMES
    assert report.counts() == {"stored": 3, "held": 0, "failed": 0, "skipped": 0}
    assert pauses == [1.0, 1.0, 1.0]
    schema = products.release(RELEASE).schema
    assert _queries(fake)[0] == f"SELECT * FROM {schema}.gaia_source WHERE source_id IN (1001, 1002, 1003)"
    for name in BASIC_NAMES:
        assert store.catalogue_path(name).is_file()


def test_a_second_call_asks_nothing_even_in_another_order(tmp_path):
    fake = FakeArchive(query_results=_answer)
    store = _store(tmp_path)
    catalogue.fetch_catalogue(LIST_IDS, ["basic"], _session(fake), store, sleep=lambda seconds: None)
    calls_after_first = len(_queries(fake))

    reversed_ids = list(reversed(LIST_IDS))
    report = catalogue.fetch_catalogue(reversed_ids, ["basic"], _session(fake), store, sleep=lambda seconds: None)

    assert len(_queries(fake)) == calls_after_first
    assert report.counts() == {"stored": 0, "held": 3, "failed": 0, "skipped": 0}


def test_a_grown_list_is_stored_beside_the_old_result(tmp_path):
    fake = FakeArchive(query_results=_answer)
    store = _store(tmp_path)
    catalogue.fetch_catalogue([1001], ["basic"], _session(fake), store, sleep=lambda seconds: None)
    report = catalogue.fetch_catalogue([1001, 1002], ["basic"], _session(fake), store, sleep=lambda seconds: None)

    assert report.counts()["stored"] == 3
    gaia_source_entries = []
    for entry in _catalogue_entries(store):
        if entry["name"] == "gaia_source":
            gaia_source_entries.append(entry)
    assert len(gaia_source_entries) == 2
    assert [entry["current"] for entry in gaia_source_entries] == [False, True]
    for entry in gaia_source_entries:
        assert (store.catalogue_path("x").parent / entry["file"]).is_file()


def test_sed_uses_the_dr3_ids_of_the_listed_sources_only(tmp_path):
    fake = FakeArchive(query_results=_answer)
    store = _store(tmp_path)

    report = catalogue.fetch_catalogue(LIST_IDS, ["sed"], _session(fake), store, sleep=lambda seconds: None)

    assert [name for name, _detail in report.stored] == ["dr3_neighbourhood", "synthetic_photometry_gspc"] + DR3_NAMES
    dr3_queries = _queries(fake)[2:]  # after dr3_neighbourhood and synthetic_photometry_gspc
    assert len(dr3_queries) == len(DR3_NAMES)
    for text in dr3_queries:
        # 5001, 5002 (of 1001) and 5003 (of 1002); not 5999, whose source is not listed
        assert text.endswith("IN (5001, 5002, 5003)")


def test_dr3_queries_are_skipped_when_the_neighbour_query_failed(tmp_path):
    def answer(query):
        if "dr3_neighbourhood" in query:
            raise ConnectionError("down")
        return _answer(query)

    fake = FakeArchive(query_results=answer)
    report = catalogue.fetch_catalogue(LIST_IDS, ["sed"], _session(fake), _store(tmp_path), sleep=lambda seconds: None)

    assert [name for name, _detail in report.failed] == ["dr3_neighbourhood"]
    assert report.failed[0][1] == "archive call failed: ConnectionError"
    assert [name for name, _detail in report.stored] == ["synthetic_photometry_gspc"]
    assert len(report.skipped) == len(DR3_NAMES)
    for _name, detail in report.skipped:
        assert detail == catalogue.NO_DR3_TABLE_DETAIL


def test_dr3_queries_are_skipped_when_no_listed_source_has_a_neighbour(tmp_path):
    fake = FakeArchive(query_results=_answer)
    report = catalogue.fetch_catalogue([1003], ["sed"], _session(fake), _store(tmp_path), sleep=lambda seconds: None)

    assert len(report.skipped) == len(DR3_NAMES)
    for _name, detail in report.skipped:
        assert detail == catalogue.NO_DR3_IDS_DETAIL


@pytest.mark.parametrize("source_ids", [[], list(range(1, catalogue.MAX_IDS_PER_QUERY + 2))])
def test_an_empty_or_too_long_list_is_refused_before_any_call(tmp_path, source_ids):
    fake = FakeArchive(query_results=_answer)
    with pytest.raises(ValueError):
        catalogue.fetch_catalogue(source_ids, ["basic"], _session(fake), _store(tmp_path))
    assert fake.calls == []


def test_an_unknown_group_is_refused_before_any_call(tmp_path):
    fake = FakeArchive(query_results=_answer)
    with pytest.raises(SpecificationError):
        catalogue.fetch_catalogue(LIST_IDS, ["photometry"], _session(fake), _store(tmp_path))
    assert fake.calls == []


# ----- the command line -----


@pytest.fixture(autouse=True)
def _credentials_and_no_settings_file(monkeypatch):
    # As in test_cli.py: fake credentials from the environment, no settings file.
    monkeypatch.setenv("GAIA_PASSWORD", "fake-for-tests")
    monkeypatch.setenv("GAIA_USER", "someone")
    monkeypatch.setattr(settings, "_candidate_settings_files", lambda: [])
    monkeypatch.delenv("GAIA_IO_CREDENTIALS_FILE", raising=False)


def _common(tmp_path):
    return ["--collection", "c", "--release", RELEASE, "--data-root", str(tmp_path / "root")]


def _run(arguments, fake, capsys):
    code = main(arguments, archive_factory=lambda tap_server, data_server: fake)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_fetch_runs_the_basic_group_by_default(tmp_path, capsys):
    fake = FakeArchive(query_results=_answer)
    arguments = _common(tmp_path) + ["fetch", "--sources", "1001", "--products", "epoch_astrometry"]
    code, out, _err = _run(arguments, fake, capsys)

    assert code == 0
    assert "catalogue: stored 3, held 0, failed 0, skipped 0" in out
    assert len(_queries(fake)) == 3
    assert "1001" not in out


def test_fetch_with_catalogue_none_sends_no_query(tmp_path, capsys):
    fake = FakeArchive(query_results=_answer)
    arguments = _common(tmp_path) + [
        "fetch", "--sources", "1001", "--products", "epoch_astrometry", "--catalogue", "none",
    ]
    code, out, _err = _run(arguments, fake, capsys)

    assert code == 0
    assert _queries(fake) == []
    assert "catalogue:" not in out


def test_catalogue_command_with_sed(tmp_path, capsys):
    fake = FakeArchive(query_results=_answer)
    arguments = _common(tmp_path) + ["catalogue", "--sources", "1001", "1002", "--groups", "sed"]
    code, out, _err = _run(arguments, fake, capsys)

    assert code == 0
    assert "catalogue: stored 8, held 0, failed 0, skipped 0" in out


def test_command_line_refuses_an_unknown_group_before_login(tmp_path, capsys):
    fake = FakeArchive(query_results=_answer)
    arguments = _common(tmp_path) + ["catalogue", "--sources", "1001", "--groups", "photometry"]
    code, _out, err = _run(arguments, fake, capsys)

    assert code == 2
    assert "unknown catalogue group" in err
    assert fake.calls == []


def test_command_line_refuses_a_long_list_before_login(tmp_path, capsys):
    sources_file = tmp_path / "list.txt"
    lines = []
    for number in range(1, catalogue.MAX_IDS_PER_QUERY + 2):  # one more than allowed
        lines.append(str(number))
    sources_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fake = FakeArchive(query_results=_answer)
    arguments = _common(tmp_path) + [
        "fetch", "--sources-file", str(sources_file), "--products", "epoch_astrometry",
    ]
    code, _out, err = _run(arguments, fake, capsys)

    assert code == 2
    assert "--catalogue none" in err
    assert fake.calls == []
