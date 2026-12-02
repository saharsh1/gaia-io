# Catalogue tables from the public archive

This page takes you from nothing to a whole Gaia catalogue table in Python.
The example is the Gaia DR3 table `binary_masses` (195 315 rows). You need
no archive account for it. Each step points to the section of
[the quickstart](quickstart.md) that explains it in full.

## 1. Install

```bash
pip install -e .
```

Python 3.11, 3.12 or 3.13 (quickstart, section 2).

## 2. Say where the data live

Choose a folder outside every git repository, and name it once:

```bash
export GAIA_IO_DATA_ROOT=~/gaia_data
```

A settings file does the same for every later session (quickstart,
section 3).

## 3. Fetch the table

```bash
gaia-io --collection my_tables --release DR3 table dr3_binary_masses
```

or, in Python:

```python
import gaia_io as gio

table, report = gio.fetch_table("dr3_binary_masses", "my_tables", release="DR3")
print(report.status, report.rows, report.parts)
```

`my_tables` is a **collection**: a folder name that you choose. `DR3` is the
release: the public Gaia DR3 archive. `dr3_binary_masses` is the name of a
**table query**, a query that the package holds. This one call:

- opens an anonymous session (no account, nothing sent);
- counts the rows of the result;
- asks in parts, because the archive returns at most 50 000 rows per query
  to an anonymous user, and merges the parts;
- stores the result as the archive served it, with the query text, the time,
  a checksum and the number of rows in a manifest;
- returns the table.

The command prints one line, for example:

```text
table dr3_binary_masses: 195315 rows stored (asked in 5 parts and merged; anonymous session)
```

A second call asks nothing: the stored table is returned.

## 4. Which tables have a name

```bash
gaia-io --collection my_tables --release DR3 table
```

lists the table queries of the release. Today `DR3` has three:

| Name | What it holds | Session |
|---|---|---|
| `dr3_binary_masses` | the whole table `binary_masses` | anonymous |
| `dr3_nss_two_body_orbit_astrometric` | every column of the orbits of type `Orbital` and `AstroSpectroSB1` (168 065 rows) | anonymous |
| `dr3_gaia_source_of_orbits` | twelve columns of `gaia_source` for the sources of those orbits | needs sign-in |

Any other table that has a `source_id` column is fetched by its own name,
and stored under that name:

```bash
gaia-io --collection my_tables --release DR3 table --table binary_masses
```

## 5. A query that needs sign-in

The archive stops a long query of an anonymous user after one minute. The
third query above joins two tables and takes longer. gaia-io never signs in
to the public archive by itself: without an account the command stops at
once, before it contacts the archive, and says that the query needs sign-in.
With an archive account (quickstart, section 3, for the credentials file):

```bash
gaia-io --collection my_tables --release DR3 --login stored table dr3_gaia_source_of_orbits
```

In Python: `gio.fetch_table("dr3_gaia_source_of_orbits", "my_tables", release="DR3", how="stored")`.

## 6. Read the table again

In any later session, with no archive call:

```python
import gaia_io as gio

store = gio.open_store("my_tables", release="DR3")
masses = store.get_catalogue("dr3_binary_masses")     # an astropy Table
print(len(masses), masses.colnames[:5])
```

The column names are lower case, as the Gaia data model writes them (the
archive serves some in upper case; the file on disk is not changed).

What the store holds, with no login:

```bash
gaia-io --collection my_tables --release DR3 status
```

## 7. When something goes wrong

| What you see | What it means | What to do |
|---|---|---|
| `this query needs sign-in` | the named query is one that the archive stops for an anonymous user | add `--login stored` (step 5) |
| `archive call failed: ... [HTTP 500]` with the hint that the query may need sign-in | an anonymous query ran longer than the archive allows | sign in |
| `the archive cut the result at its row limit` | a query of your own returned 50 000 rows or more to an anonymous session | use `table --table NAME`, or a query in parts (quickstart, section 10) |
| `no data root is set` | step 2 was skipped | set `GAIA_IO_DATA_ROOT` |
| a run stopped half way | parts already stored are kept | run the same command again: it goes on where it stopped |

## 8. Keeping the store tidy

The parts stay on disk beside the merged table. `cleanup-report` lists what
you may remove, and removes nothing. After you removed or renamed files by
hand, `refresh-manifest` brings the manifest back in step (quickstart,
section 10):

```bash
gaia-io --collection my_tables --release DR3 cleanup-report
gaia-io --collection my_tables --release DR3 refresh-manifest
```

## The public DR4

Gaia DR4 was released on 2026-12-02. The same commands work with
`--release DR4`, for a table by its name (`--table`); `DR4` has no named
table query yet (quickstart, section 10, "The public DR4").
