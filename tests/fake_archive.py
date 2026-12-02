"""A test double for the Gaia archive client (astroquery GaiaClass).

It imitates the three calls gaia-io uses: ``login``/``logout``,
``load_data`` (DataLink retrieval) and ``launch_job_async`` (TAP query).
Like the real client it prints account details when ``chatter`` is True, so
tests can check that gaia-io swallows them.

``products`` maps ``(retrieval_type, identifier)`` to one of:
    an astropy Table   served as a FITS member
    "empty"            a FITS member with one int column ``transit_id``, no rows
    "no_zip"           no member at all for that request
    an Exception       the call raises it
A missing key behaves like "empty".

A request for MORE THAN ONE identifier is answered as the real archive does:
one member that holds the rows of all the tables, stacked.  "empty" and
"no_zip" entries add no row; if no table is left, no zip is written.

``launch_job_async`` with ``dump_to_file=True`` writes the table as a VOTable
to ``output_file``, like the real client; ``write_query_file=False`` makes the
fake write no file even then.  ``query_results`` is a list (answered in
order), a function of the query text, or None: then every query is answered
with an empty table that has one int column ``source_id`` (the command line
runs the default catalogue queries after every fetch).
"""

import datetime
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

SECRET_MARKER = "SECRET-account-detail-do-not-leak"


class FakeHttpError(Exception):
    """Raised by the fake; carries a response with a status code."""

    def __init__(self, message, status_code):
        super().__init__(message)
        self.response = types.SimpleNamespace(status_code=status_code)


class _FakeJob:
    """What ``launch_job_async`` returns."""

    def __init__(self, table):
        self._table = table

    def get_results(self):
        return self._table


def _empty_table() -> Table:
    """Return a table with one int column ``transit_id`` and zero rows."""
    return Table({"transit_id": np.array([], dtype=int)})


def _mark_as_cut(path) -> None:
    """Add the archive's mark of a cut result after the table, as the archive does."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    marked = text.replace(
        "</RESOURCE>",
        '<INFO name="QUERY_STATUS" value="OVERFLOW"/>\n</RESOURCE>',
        1,
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(marked)


class FakeArchive:
    """A fake archive client; see the module docstring."""

    def __init__(self, products=None, query_results=None, chatter=True, write_query_file=True, cut_results=False):
        self.products = dict(products) if products else {}
        self.query_results = query_results
        self.chatter = chatter
        self.write_query_file = write_query_file
        # True: every written query result carries the archive's mark of a
        # result cut at the row limit (INFO QUERY_STATUS OVERFLOW)
        self.cut_results = cut_results
        self.calls = []
        self.logged_in = False
        self.fail_next = 0
        self._query_index = 0

    def _speak(self) -> None:
        """Print the secret marker to stdout and stderr, as the real client does."""
        if self.chatter:
            print(SECRET_MARKER)
            print(SECRET_MARKER, file=sys.stderr)

    def login(self, user=None, password=None, credentials_file=None):
        self._speak()
        # The password is deliberately not recorded.
        self.calls.append({"method": "login", "user": user})
        if password == "wrong":
            raise FakeHttpError(SECRET_MARKER, 401)
        self.logged_in = True

    def logout(self):
        self._speak()
        self.calls.append({"method": "logout"})
        self.logged_in = False

    def load_data(
        self,
        ids,
        data_release=None,
        retrieval_type=None,
        data_structure=None,
        format="fits",
        verbose=False,
        dump_to_file=False,
        linking_parameter=None,
        **kwargs,
    ):
        self._speak()
        identifiers = list(ids)
        self.calls.append(
            {
                "method": "load_data",
                "ids": identifiers,
                "data_release": data_release,
                "retrieval_type": retrieval_type,
                "data_structure": data_structure,
                "format": format,
                "verbose": verbose,
                "dump_to_file": dump_to_file,
                "linking_parameter": linking_parameter,
                **kwargs,
            }
        )
        if self.fail_next > 0:
            self.fail_next -= 1
            raise ConnectionError(SECRET_MARKER)

        served = []
        for identifier in identifiers:
            entry = self.products.get((retrieval_type, identifier), "empty")
            if isinstance(entry, Exception):
                raise entry
            served.append((identifier, entry))

        if len(identifiers) > 1:
            tables = [entry for _identifier, entry in served if not isinstance(entry, str)]
            if not tables:
                return {} if not dump_to_file else None
            members = [(f"{retrieval_type}_COMBINED.fits", vstack(tables))]
            if not dump_to_file:
                return {name: [table] for name, table in members}
            self._write_zip(members)
            return None

        members = []
        for identifier, entry in served:
            if isinstance(entry, str) and entry == "no_zip":
                continue
            if isinstance(entry, str):
                table = _empty_table()
            else:
                table = entry
            member_name = f"{retrieval_type}-{identifier}.fits"
            members.append((member_name, table))

        if not dump_to_file:
            return {name: [table] for name, table in members}

        if members:
            self._write_zip(members)
        return None

    def _write_zip(self, members) -> None:
        """Write one zip of FITS members into the current working directory."""
        now = datetime.datetime.now()
        zip_name = f"datalink_output_{now.strftime('%Y%m%dT%H%M%S')}.{now.microsecond:06d}.zip"
        with tempfile.TemporaryDirectory() as temporary_directory:
            with zipfile.ZipFile(Path.cwd() / zip_name, "w") as archive_zip:
                for member_name, table in members:
                    member_path = Path(temporary_directory) / member_name
                    table.write(member_path, format="fits")
                    archive_zip.write(member_path, arcname=member_name)

    def launch_job_async(
        self,
        query,
        dump_to_file=False,
        output_file=None,
        output_format=None,
        **kwargs,
    ):
        self._speak()
        # The output path is deliberately not recorded.
        self.calls.append(
            {
                "method": "launch_job_async",
                "query": query,
                "dump_to_file": dump_to_file,
                "output_format": output_format,
            }
        )
        if self.query_results is None:
            table = Table({"source_id": np.array([], dtype=np.int64)})
        elif callable(self.query_results):
            table = self.query_results(query)
        else:
            table = self.query_results[self._query_index]
            self._query_index += 1
        if dump_to_file and output_file is not None and self.write_query_file:
            table.write(output_file, format="votable", overwrite=True)
            if self.cut_results:
                _mark_as_cut(output_file)
        return _FakeJob(table)
