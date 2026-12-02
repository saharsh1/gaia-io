# Quickstart

For the usual job, a new list of sources from text file to tables, see
[A new target list, start to finish](new_target_list.md). Every option of a
batch download, and what to do when a request fails, are in
[Batch downloads, a walk-through](batch_fetch.md).

This page takes about ten minutes. Follow it from top to bottom. Every code
block uses the public source Gaia BH3 (`4318465066420528000`).

## 1. What gaia-io does

gaia-io downloads Gaia DR4 products from the Gaia archive. It keeps each
file exactly as the archive served it. It turns the tables into clean arrays
when you ask. It never fits a model, and it never removes a measurement
unless you call a function that says so.

## 2. Install

```bash
pip install -e .
```

This installs the package and its three dependencies: `numpy`, `astropy` and
`astroquery`. The package needs Python 3.11, 3.12 or 3.13. The tests need
one more package, `pytest`:

```bash
pip install -e ".[dev]"
pytest                    # offline; no archive, no account
```

## 3. Settings

Settings say where your data live and which release to use. They are set
once per machine, in a file that git ignores.

```bash
cp gaia_io.example.toml gaia_io.local.toml
```

gaia-io looks for `gaia_io.local.toml` in three places, in this order: the
folder you work in, the root of the gaia-io source tree (found only when the
package is installed with `pip install -e .`), and your user folder,
`~/.config/gaia-io/`. For a plain `pip install`, put the file in the user
folder, or set the three environment variables named below.

Edit `gaia_io.local.toml`. It has three keys.

- `[store] data_root`: the folder that holds all downloaded data. Keep it
  outside every git repository. The environment variable `GAIA_IO_DATA_ROOT`
  overrides it.
- `[archive] release`: the name of the release record to use, for example
  `DR4`. The environment variable `GAIA_IO_RELEASE` overrides it. Set one of
  them, or name the release in each call, so that you know which release
  you read. The package knows two public releases: `DR3` (catalogue queries
  and whole tables only) and `DR4` (the public release of 2026-12-02,
  products and catalogue queries); see section 10.
- `[credentials] file`: the path of your credentials file. A relative path is
  relative to the folder of `gaia_io.local.toml`. The environment variable
  `GAIA_IO_CREDENTIALS_FILE` overrides it.

Now make the credentials file. It has two lines: your archive user name, then
your password.

```bash
cp credentials.example.txt credentials.local.txt
chmod 600 credentials.local.txt
```

Edit `credentials.local.txt`. The `chmod 600` command lets only you read the
file. The login checks this permission and refuses a file that other users
can read. The password is never printed, stored or logged.

The credentials file is optional. `gio.login()` opens the session in the
first of these ways that applies:

| Way | When |
|---|---|
| Stored | The environment variables `GAIA_USER` and `GAIA_PASSWORD` are set, or else the credentials file exists. |
| Typed | Nothing is stored: the login asks for your user name, then for your password (hidden as you type). A credentials file that is named in the settings but is not on this machine leads here too, after one line that says so. |
| Anonymous | You press Enter alone at the user-name question; or nothing is stored and the login may not ask (`ask=False`, or a notebook that runs with nobody at it). No credentials are sent. |

You can also name the way yourself, with `how`:

```python
session = gio.login()                    # how="auto": the table above
session = gio.login(how="stored")        # only what is stored; an error if nothing is; no question
session = gio.login(how="typed")         # always asks, whatever is stored
session = gio.login(how="anonymous")     # sends no credentials
```

On the command line the same choice is `gaia-io --login stored`, `--login
typed` or `--login anonymous`, before the sub-command. `how="typed"` is for
a shared machine or a second account: it does not look at what is stored.
In a notebook, the questions appear as an input box and a hidden password
box under the cell.

`session.anonymous` says which kind of session you have, and the command
line prints one line for an anonymous one. An anonymous session reads public
releases. The archive applies its own limits to anonymous users (on the size of a query result
and on how long it keeps a result); see the help pages of the archive.

The public archive (the release `DR3`), whole catalogue tables, the row
limit of an anonymous user, queries in parts and the clean-up of a store
are in section 10.

## 4. The store

The **store** is the folder tree where downloaded files live. A **collection**
is a folder name you choose, such as `my_sources`, that groups the sources of
one project. Inside the data root the tree looks like this:

```
<data_root>/<collection>/<release>/<source_id>/manifest.json
<data_root>/<collection>/<release>/<source_id>/<product>.fits
<data_root>/<collection>/<release>/<source_id>/<product>/<transit_id>.fits
<data_root>/<collection>/<release>/<source_id>/_served/<zip file name>
<data_root>/<collection>/<release>/_served_groups/<zip file name>
<data_root>/<collection>/<release>/catalogue/manifest.json
<data_root>/<collection>/<release>/catalogue/<name>.vot
```

The tree is a first version. See [the data tree](data_tree.md). The store
makes three promises.

1. What the archive served is kept, unchanged. For a fetch of one source it
   is the product file itself. For a grouped fetch (section 5) it is the zip
   of the group, under `_served_groups/`.
2. Nothing is overwritten. A second download is kept beside the first, with a
   time stamp in its name (for example `epoch_astrometry.20261122T101500Z.fits`).
   The manifest marks the newest one as current.
3. Nothing is deleted. The store has no delete function.

The `manifest.json` file records each fetch: when, from where, the file size
and a checksum. The store refuses a data root that sits inside a git work
tree which does not ignore it.

### Several collections

Collections are independent. A source can be stored in two collections, and
a fetch into one collection asks the archive for a source that another
collection already holds. Before a fetch, the command line says so in one
line per such collection; the fetch itself is not changed.

To see what is stored where, look across the collections. This reads the
manifests only and writes nothing:

```bash
gaia-io find
gaia-io find --source 4318465066420528000
```

The first command prints one line per collection and release. The second
names every collection that holds the source, with its products there
(section 13 has the other forms).

To read a list of sources that are spread over several collections, open the
collections together and ask for each source. The order of the list is the
order of preference:

```python
stores = gio.open_stores(["my_sources", "my_other_sources"])
table, store = gio.get_product("epoch_astrometry", SOURCE_ID, stores)
if store is not None:
    print("read from the collection", store.collection_name)
```

`gio.get_product` returns the table from the first collection that holds the
product as a file. If none does, it returns the `Absent` of the first
collection that recorded an absence; if no collection has an entry, it
returns `(None, None)`. `gio.open_stores()` with no list opens every
collection of the data root; `release="all"` opens every release.

There is no merge of collections: gaia-io never moves or copies stored
files. The functions of `gio.search` answer the same questions as `find`.

## 5. Download

```python
import gaia_io as gio

SOURCE_ID = 4318465066420528000   # Gaia BH3, a public source

session = gio.login()                      # release and credentials from the settings
store = gio.open_store("my_sources")       # data root and release from the settings

has_product = gio.available([SOURCE_ID], session)   # which products does the source have?
report = gio.fetch_many([SOURCE_ID], ["epoch_astrometry", "epoch_rv_single"], session, store)
print(report.counts())

gio.logout(session)
```

`gio.available` asks the catalogue which products each source has. Call it
before a large batch. It tells "the archive has no such product" apart from
"the download failed".

`gio.fetch_many` fetches one product at a time and pauses between archive
calls. A product already in the store is not fetched again. The report holds
four lists of `(source_id, product, detail)`: `done`, `absent`, `failed` and
`skipped`. `report.counts()` gives the four numbers. `report.failures_by_cause()`
groups the failures by their message.

**Absent** means that the archive has no such product for this source. It is
a normal answer, not an error. The store records it, and `store.get` returns
an `Absent` value instead of a table. An `Absent` has a `reason`:
`no_file` (the archive returned no file), `empty_table` (the table has no
rows) or `not_in_catalogue` (a reason the store accepts; `fetch` itself
records only the first two).

### Many sources: the grouped fetch

`gio.fetch_many` makes one archive request for each source and product. For
many sources there is a second way, with one request for each product and
group of sources:

```python
report = gio.fetch_many_grouped(source_ids, ["epoch_astrometry", "epoch_rv_single"], session, store)
```

It takes the same arguments and gives the same report. `group_size` sets
the number of sources per request (50 if you do not give it).

| | `gio.fetch_many` | `gio.fetch_many_grouped` |
|---|---|---|
| archive requests | one per source and product | one per product and group |
| what the archive serves | one table for the source | one table with the rows of all the sources of the group |
| the product file of a source | the served file | written by gaia-io from the rows of that source |
| the served zip | in the source folder, under `_served/` | once for the group, under `_served_groups/` |
| good for | a few sources | many sources |

The two ways give the same tables. This was checked on the 12 public
sources on 2026-11-22: 117 tables, every column. Two things can differ and
neither is a measurement. A text column is as wide as the longest text of
the whole group. The header key `DATE-HDU` holds the time of serving.

You can use both ways on one collection. Each asks the store first, so a
product that one way stored is not fetched again by the other.

In the manifest, an entry from a grouped fetch carries two more keys:
`"split_from_group": true` (the product file was written by gaia-io) and
`served_member` (the name of the table inside the zip that the rows came
from). Its `provenance` holds `request_size`, the number of sources in the
request.

In a grouped fetch, `no_file` also means: the table of the group has no row
for this source. The archive does not say why. If you need to tell "no such
product" from "not delivered", ask `gio.available` first.

## 6. Read and tidy

```python
store = gio.open_store("my_sources")
table = store.get("epoch_astrometry", SOURCE_ID)
if isinstance(table, gio.Absent):
    print("the archive has no epoch astrometry for this source:", table.reason)
else:
    tidy_table, record = gio.tidy_product("epoch_astrometry", table)
    print(record.rows_in, record.slots_per_row, record.lines_out)
```

`store.get` reads the stored file and returns an astropy table, exactly as
served. It returns `None` if the store holds nothing for that source and
product.

`gio.tidy_product` turns the served table into one line per measurement. For
epoch astrometry, one line is one (transit, CCD) pair. A **transit** is one
passage of the star across Gaia's focal plane. A **CCD** is one of the
detectors that measure it. The function chooses its method from the
specification files, not from a list of product names.

The second value, the **tidy record**, says what the call did: rows in, lines
out, the unit conversions it made (source column, unit in, unit out, new
column), the columns whose unit came from the specification, the errata that
apply, the number of non-finite values it added, and any decoded flag bits,
sample grids or codes.

Every epoch product that has a `transit_id` column also gets four columns
decoded from it: `transit_id_obmt` (the on-board time, in ns),
`transit_id_field_of_view` (1 = preceding telescope, 2 = following),
`transit_id_ccd_row` and `transit_id_af1_reference_pixel_ac`. The bit layout
is in `src/gaia_io/specs/transit_id_<release>.toml`. If the field of view of
a line is not 1 or 2, or its CCD row is not 1 to 7, that value is masked and the tidy record counts the
line (`transit_id_not_allowed`); the call goes on. For epoch images, tidy also decodes the
acquisition flags of each window: `acq_*` from `ccd_acq_flags`, and
`gate_number` with `gate_*` from `gates`.

Tidy adds, and it never replaces. Every column of the archive table is still
in the tidy table, under its own name, with its values unchanged. A converted
value gets a new column with a new name. The input table is not changed. If
the file and the specification disagree on a unit, the call stops and names
the column.

## 7. Cleaning choices

A **preset** is a named list of quality rules for one product. A rule says
which lines to keep, for example "the position is a finite number". The rules
are data, in `src/gaia_io/specs/masks_<release>/`. Nothing is applied unless
you call it, and the tidy table always keeps every line.

```python
keep, mask_report = gio.mask.apply_preset(
    tidy_table, "epoch_astrometry", gio.release_name(), "all_valid_measurements"
)
print(mask_report.lines, mask_report.kept)
for rule_name, removed_alone, removed_in_order, reason in mask_report.rules:
    print(rule_name, removed_alone, removed_in_order, reason)
```

`keep` is a boolean array with one entry per line (True means keep). You
apply it yourself: `tidy_table[keep]`. The report says how many lines each
rule removes by itself, and how many it removes that no earlier rule had
already removed.

Epoch astrometry has two presets.

- `all_valid_measurements` keeps every measurement that exists: not the Sky
  Mapper, with a time, an angle, a position and a positive error. It does
  not follow the Gaia solution's own choice of measurements. The column
  `used_by_agis_al` stays in the table if you want to select on it.
- `as_gaia_orbits` follows the Gaia solution's own selection (the
  measurements it used), and then also drops the Sky Mapper, empty lines,
  non-positive errors and gross position outliers.

Epoch images have one preset, `usable_windows`. It keeps the windows of AF1
to AF9 that have no gate and no acquisition flag except "wide window". So it
drops windows that are missing, at the CCD edge, with eliminated samples, hit
by an AOCS update or a charge injection, or gated. It also drops a window
whose stored flag number is not a byte, because its flags cannot be read.
It keeps truncated windows: no acquisition flag marks them. The column
`window_truncated` of the tidy table is true for a window of AF2 to AF9 that
was cut across scan because of a neighbour (some samples sum fewer than 12
pixels); filter on it if you want those windows out.

`gio.mask.preset_names("epoch_astrometry", gio.release_name())` lists the
presets of a product.

## 8. One value per transit

A transit holds about nine usable measurements, one per astrometric CCD.
`gio.combine.per_transit_from_table` merges them into one value per transit.

```python
visits, combine_report = gio.combine.per_transit_from_table(
    tidy_table,
    keep,
    transit_column="transit_index",
    time_column="time",
    angle_column="scan_angle",
    position_column="centroid_pos_al",
    error_column="centroid_pos_error_al",
)
print(combine_report)
```

This loses detail. The detail inside each transit is gone, and a lone
discrepant CCD is removed by a robust cut (the report counts the removals).
Keep your per-CCD table, and use it for any fit. The result has two errors
per transit.

- `error_ivw` assumes the CCD measurements are independent. They are not, so
  it under-states the error of the transit.
- `error_scatter` comes from the scatter of the measurements. It can
  over-state the error when only two or three measurements survive.

Neither is a fit error. The full formulas are in the docstring of
`gaia_io.combine`.

## 9. Catalogue queries

A query asks the archive's catalogue for table rows. The language is ADQL, a
dialect of SQL used by astronomical archives.

```python
session = gio.login()
catalogue = gio.query(
    "SELECT source_id, ref_epoch FROM {schema}.gaia_source WHERE source_id IN {ids}",
    session,
    ids=[SOURCE_ID],
)

store = gio.open_store("my_sources")
stored = gio.query_to_store(
    "SELECT source_id, ref_epoch FROM {schema}.gaia_source WHERE source_id IN {ids}",
    session,
    store,
    "bh3_gaia_source",
    ids=[SOURCE_ID],
)
gio.logout(session)
```

`{schema}` is filled from the release record. Other `{name}` fields are
filled from the keyword arguments. `gio.query_to_store` also keeps the
archive's answer, a VOTable file (an XML table format), unchanged in the
store, under the name you give. It records the exact query text beside it.
It returns the table read back from that file.

The parameter rule: a parameter is an integer, a finite float, or a
non-empty list or tuple of integers. A string is refused. The reason is
safety: no free text can enter a query, so a query cannot be changed by the
value of a variable.

The recorded query text is the text that was sent, with the identifiers
written out. The store is outside git, so this is allowed; but a manifest
of a list of non-public targets names those targets.

### Named catalogue queries

The usual queries for a list of sources are written once, in
`src/gaia_io/specs/catalogue_queries_<release>.toml`, and grouped:

| Group | Queries | When |
|---|---|---|
| `basic` | `gaia_source`, `all_source_flags`, `dr3_neighbourhood` | by default, after every fetch on the command line |
| `sed` | `synthetic_photometry_gspc`, and the 2MASS and AllWISE rows | only when named |

```python
session = gio.login()
store = gio.open_store("my_sources")
report = gio.fetch_catalogue(source_ids, ["basic", "sed"], session, store)
print(report.counts())        # stored, held, failed, skipped
gio.logout(session)
```

Each result is stored under the query's name (`store.get_catalogue("gaia_source")`).
A query whose current result was made by the same query text is not sent
again; the identifiers are sorted first, so their order does not matter. A
longer or different list gives a new result, kept beside the old one.

The release DR4 has no cross-match table to 2MASS or AllWISE. The `sed`
group reaches them through `dr3_neighbourhood`, which links each source to
its Gaia DR3 neighbours: the DR3 cross-match tables, then the 2MASS and
AllWISE rows. Every DR3 neighbour is used, not only the probable match; the
choice of the match is left to you (`dr3_neighbourhood` has the column
`probable_match`).

A list of more than 500 sources is refused: the archive limits the length
of a query. Split the list.

## 10. Catalogue tables from a public release

Section 9 asks for the rows of a list of sources. This section is for a
whole table, such as every orbit of Gaia DR3. The short walk through this
job, from install to the table in Python, is
[Catalogue tables from the public archive](catalogue_tables.md).

### The releases

| Release | Archive | Session | What it serves here |
|---|---|---|---|
| `DR3` | the public archive, schema `gaiadr3` | anonymous, or an account | catalogue queries only: a product fetch or a tidy is refused, because the products and specifications of this package describe DR4 |
| `DR4` (the default) | the public archive, schema `gaiadr4` | anonymous, or an account | products and catalogue queries; see the end of this section |

Name the release in the call (`release="DR3"`, `--release DR3`). The store
keeps each release in its own folder: `<data_root>/<collection>/DR3/`.

### One call for a whole table

```python
import gaia_io as gio

table, report = gio.fetch_table("dr3_binary_masses", "my_tables", release="DR3")
print(report.status, report.rows, report.parts)
```

The same on the command line:

```bash
gaia-io --collection my_tables --release DR3 table dr3_binary_masses
```

`gio.fetch_table` opens the store, asks the archive, stores the complete
result under the name, and returns the table. You give no ADQL, no number of
parts and no session. What it does, in order:

1. A result that is already stored is returned. The archive is not asked.
   `refresh=True` (`--refresh`) asks again. A result that another query
   text stored under the same name is refused, not returned.
2. On a public release the session is anonymous. The call counts the rows
   first. Fewer rows than the archive's limit: one query. More: it asks in
   parts (an odd number, see below), stores each part, and merges them.
3. With `how="stored"` (`--login stored`) the session is signed in: one
   query, no split.

`report.status` is `stored` or `already stored`; `report.parts` is the
number of parts (0 for one query).

The first argument is the name of a **table query**. The table queries of a
release are written once, in `src/gaia_io/specs/table_queries_<release>.toml`.
`gaia-io --collection my_tables --release DR3 table` (no name) lists them,
and so does `gio.tables.query_names("DR3")`. Today `DR3` has three:

| Name | What it holds | Session |
|---|---|---|
| `dr3_binary_masses` | the whole DR3 table `binary_masses` | anonymous |
| `dr3_nss_two_body_orbit_astrometric` | every column of the DR3 orbits of type `Orbital` and `AstroSpectroSB1` | anonymous |
| `dr3_gaia_source_of_orbits` | position, parallax, G, BP−RP, RUWE and two image-parameter columns of `gaia_source`, for the sources of those orbits | needs sign-in |

**A query that needs sign-in.** The third query joins `gaia_source` with the
orbits; the archive stops such a query of an anonymous user. gaia-io never
signs in to a public release by itself. Without `--login stored` the call
stops before it contacts the archive, with one line that says so:

```bash
gaia-io --collection my_tables --release DR3 --login stored table dr3_gaia_source_of_orbits
```

**Any table by its name.** For a table with no named query, give the name
of the table. It must have a `source_id` column. Every column and row is
stored, under the name of the table:

```python
table, report = gio.fetch_table(table="binary_masses", collection="my_tables", release="DR3")
```

```bash
gaia-io --collection my_tables --release DR3 table --table binary_masses
```

Read a stored table again, with no session, in any later run:

```python
store = gio.open_store("my_tables", release="DR3")
table = store.get_catalogue("dr3_binary_masses")
```

### Your own query, by hand

`gio.fetch_table` is built from the pieces below. Use them for a query of
your own. With credentials stored, `gio.login()` signs in with them (`auto`);
ask for an anonymous session by name:

```python
session = gio.login(release="DR3", how="anonymous")     # or how="stored": signed in
rows = gio.query("SELECT TOP 5 source_id, parallax FROM {schema}.gaia_source", session)   # in memory

store = gio.open_store("my_tables", release="DR3")
gio.query_to_store("SELECT TOP 1000 * FROM {schema}.binary_masses", session, store, "dr3_masses_head")   # stored
```

The manifest entry of a stored result records the query text, the number of
rows (`rows`) and whether the session was anonymous (`anonymous`).

**The row limit.** The archive returns at most 50 000 rows per query to an
anonymous user, and no limit to a signed-in user (Gaia archive user quotas,
<https://www.cosmos.esa.int/web/gaia-users/archive/collaborate>, read
2026-11-23). A result that reaches the limit is cut, and the archive marks
the file `QUERY_STATUS OVERFLOW`. gaia-io reads that mark: `gio.query` and
`gio.query_to_store` raise an error and store nothing, and a cut file that is
already in a store is refused on reading.

**The time limit.** An anonymous query also stops after one minute (the same
quota table). A query that joins `gaia_source` can exceed it in any number
of parts: on 2026-11-23 a join of `gaia_source` with 24 000 orbits failed
with HTTP 500 after 61 s, whether split by `MOD` or by a `source_id` range.
Such a query needs a signed-in session (120 minutes, no row limit). When an
anonymous query fails with HTTP 500, the error message of gaia-io says that
the query may need sign-in.

**A query in parts.** For a larger table, sign in, or ask in parts. You write
the split into the query with the two fields `{part}` and `{parts}`, and
gaia-io runs it once per part:

```python
report = gio.parts.query_in_parts_to_store(
    "SELECT * FROM {schema}.binary_masses WHERE MOD(source_id, {parts}) = {part}",
    session, store, "dr3_binary_masses", 7,
)
table = gio.parts.read_parts(store, "dr3_binary_masses")    # all parts, joined in memory
```

Each part is stored as served under `<name>.partKKofNN` and checked for the
mark. A part already stored by the same text is not asked again, so a second
call goes on where the first stopped. The call stops at the first part that
fails; if a part is still cut, use more parts.

Each part records the query that made it. If you run another query in parts
under the same name and it stops half way, the store holds parts of two
queries. `read_parts` and `merge_parts` then refuse to join them, and the
earlier merged result stays as it was. Run the new query again until every
part is stored.

When every part is stored, the call merges them as one stored result under
the name itself (`report.merge` says what it did; `merge=False` keeps the
parts only). Parts stored earlier are merged with:

```python
report = gio.parts.merge_parts(store, "dr3_binary_masses")
table = store.get_catalogue("dr3_binary_masses")              # the merged table
```

`merge_parts` writes the joined rows as one VOTable and stores it under the
name itself, so it becomes the current result of that name. Its manifest
entry says that gaia-io wrote it, lists each part with its checksum, and
records the number of rows. The parts stay as served, and an earlier file of
the same name stays on disk. A second call with the same parts writes
nothing.

Choose the split so that the parts are even, and check it with a `COUNT(*)`
per part first. **With `MOD(source_id, {parts})`, use an odd number of
parts.** The Gaia source identifiers seen so far are all even (all 168 065 of
the DR3 orbits of `nss_two_body_orbit`, checked 2026-11-23), so an even
number leaves parts empty or too large: `MOD(source_id, 14) = 1` gave no row,
and one part of 6 of DR3 `binary_masses` held 65 545 of 195 315 rows.
`MOD(source_id, 7)` gave seven parts of 27 603 to 28 368 rows. For
`gaia_source`, the archive itself advises a split on `random_index`.
`gio.fetch_table` chooses the smallest odd number whose mean part holds at
most 80 % of the limit, and goes to the next odd number if the archive
still cuts a part.

### Clean-up

gaia-io never deletes a file in the data root, so a store grows: an earlier
file stays when a later one of the same name or product is stored, and the
parts stay beside their merged result. A report lists what you may remove,
with sizes and reasons; it removes nothing:

```bash
gaia-io --collection my_tables --release DR3 cleanup-report
```

(`gio.cleanup.removable_files(store)` in Python.) A file is listed only when
its checksum is the one its manifest recorded. You remove the listed files
yourself.

**After you removed or renamed files by hand.** The manifest finds a file by
its name, so a renamed file is lost to `store.get_catalogue`, and the entry
of a removed part still says `current`. One command brings the manifest back
in step. It touches no data file:

```bash
gaia-io --collection my_tables --release DR3 refresh-manifest
```

(`gio.cleanup.refresh_manifest(store)` in Python.) It does two things:

- A catalogue file that no manifest entry describes is compared, by its
  SHA-256, with the entries. If an entry has the same checksum and its own
  file is gone, the file was renamed: a new entry is appended under the new
  file name, with the catalogue name, the provenance and the fetch time of
  the earlier entry, and a note. It is current when the earlier entry was.
  A copy of a file that is still in place, and a file with a checksum that
  no entry has, are reported and not recorded.
- A part whose file is gone stops being `current` when a current merged
  result holds its rows, or when it is a part of an unfinished split and
  the complete result of the name is stored. Its entry stays, with a note.

`gaia-io status` (section 13) lists the current catalogue results of a
store, with their rows.

### The public DR4

Gaia DR4 was released on 2026-12-02. `DR4` is the default release of
gaia-io: a call that names no release uses it, with an anonymous session or
with an account. Its record is `src/gaia_io/specs/release_DR4.toml`.

- **Catalogue queries work.** The server and the schema (`gaiadr4`) were
  confirmed on the release day by one anonymous query. You can run the same
  check; it asks for one row:

  ```bash
  pytest -m live tests/test_public_dr4_live.py
  ```

- **Product requests are not confirmed yet.** The release string
  (`Gaia DR4`) and the DataLink structure (`DATAMODEL_GAIA`) of the record
  are the names of the pre-release server. In the first minutes of the
  release the product service answered HTTP 503 (service unavailable), so
  no product fetch has passed yet. The record marks both lines "expected".
- **If the archive refuses a name.** A wrong schema fails a query with HTTP
  400 or 500, and a wrong release string fails a product request with HTTP
  500; the message does not name the cause. The names are in one place, the
  record: correct the line there.
- **The default decides where `gio.open_store` looks.** A store of a release
  is in the folder of that release's name. Data that you stored before the
  release under another release name stay in their folder; read them with
  that name (`release="..."`, `--release ...`), or fetch your collections
  again under `DR4`.
- **Whole tables.** `DR4` has no named table query yet
  (`specs/table_queries_DR4.toml` does not exist). A table by its name
  works: `gaia-io --collection my_tables table --table <name>`.

The specification files that the record of `DR4` names describe its products
until a difference is found (section 14).

## 11. Follow-up RVs

You may have radial velocities from another spectrograph. `gio.followup`
takes them as you give them, converts them to one convention, and keeps them.
It fits nothing.

From arrays:

```python
table = gio.followup.rv_table(
    times, rvs, rv_errors,
    time_reference="bjd_utc",
    rv_unit="m/s",
    instrument="spec_a",
    dataset="run1",
    source_id=source_id,
    source_id_release="DR4",
)
```

From a text file (CSV, whitespace or ECSV). `column_map` names the columns of
the file; `time`, `rv` and `rv_error` are required, `instrument` is optional:

```python
table = gio.followup.read_rv_text(
    "my_rvs.csv",
    {"mjd_mid": "time", "vrad": "rv", "vrad_err": "rv_error"},
    time_reference="bjd_utc",
    time_format="mjd",
    rv_unit="m/s",
    instrument="spec_a",
    dataset="run1",
    source_id=source_id,
    source_id_release="DR4",
)
```

Nothing is stored yet, and no row is dropped. The table has these columns:

| Column | Unit | Meaning |
|---|---|---|
| `bjd_tdb` | d | mid-exposure time, barycentric Julian date, TDB scale; computed |
| `time_given` | d | the time as you gave it, as a Julian date in the reference and scale of `time_reference`; kept for audit |
| `rv` | km / s | radial velocity; positive = receding |
| `rv_error` | km / s | the 1-sigma error as given; no jitter added |
| `instrument` | text | the spectrograph |
| `dataset` | text | where the rows came from; a plain short name |
| `offset_group` | text | the rows that share one zero point; default `<instrument>.<dataset>` |
| `time_reference` | text | the time reference of `time_given`, as you gave it |
| `rv_reference` | text | `barycentric` or `heliocentric`; recorded, not converted |
| `reference` | text | bibcode or observer; may be empty |
| `notes` | text | free text; may be empty |
| `keep` | bool | your selection, default true; the converter never drops a row |

The time references accepted are `bjd_tdb`, `bjd_utc`, `hjd_utc` and `jd_tcb`
(a Julian date in TCB, as Gaia gives its observation times; astropy changes
the scale to TDB). A
geocentric time, or no `time_reference`, is refused. `time_format` is `jd`
or `mjd`.

The time note. astropy changes UTC to TDB (the difference is 69.2 s in 2025).
For `hjd_utc` the light time from the Sun to the barycentre stays in the
result: at most 4.6 s over 1990 to 2035 (computed with astropy's ephemeris). `rv_reference` (`barycentric` or
`heliocentric`) is recorded, not converted.

Each dataset gets its own zero point: the default `offset_group` is
`<instrument>.<dataset>`. To merge datasets into one zero point, give the same
`offset_group` to each call. `keep` is your selection; set it to false on a
row to leave that row out of the fit inputs.

Store the table, and read it back:

```python
path = gio.followup.add_rv(store, table, original_file="my_rvs.csv")
stored = gio.followup.get_rv(store, source_id)    # None if nothing is stored
```

Follow-up data are yours, not the archive's, so they are kept in a simpler
way than the Gaia products: one plain file per dataset, beside the release
folders.

```text
<data_root>/<collection>/followup/<source_id>/
    rv/<dataset>.ecsv            one file per dataset
    original/<dataset>/<file>    your file, as you gave it
```

- `add_rv` writes one new file and touches no other. There is no manifest,
  no version and no time stamp.
- `get_rv` reads every file in `rv/` and returns their rows as one table. It
  finds them from any release, and it creates nothing.
- The files are ECSV: plain text with the units and the types in a header.
  You can read one by eye, and you can edit it, for example to set `keep` to
  `False` on a row.
- Nothing is overwritten and nothing is deleted. A dataset that already has
  a file is refused. To change a dataset, add it under a new name (`run1_v2`)
  and remove the old file yourself.

Datasets of different origin come back as one table: a paper's table in
BJD_TDB and your own reduction in BJD_UTC, each with its own `reference` and
`notes`. These are columns, so every row keeps the values of its dataset.
Only the source must agree: `add_rv` refuses a table whose `source_id_release`
differs from the files of the source.

The inputs of a fit:

```python
inputs = gio.followup.orblet_inputs(stored)
more = gio.followup.stack_rv_sets([inputs, other_inputs])
```

`orblet_inputs` returns a dict for the rows with `keep` true: `t_mjd` (MJD,
TDB), `rv` and `rv_err` (km/s), `offset_index` (the group of each row),
`offset_groups` (the names, in index order), `instruments` (the instrument of
each group) and `rows_per_group`. Index 0 is the reference zero point: it is
the group of the first kept row. The number of zero points is
`len(offset_groups)`. The number of instruments is `len(set(instruments))`. A
group of fewer than 3 rows carries almost no information on its zero point;
the counts are reported, and the fit decides. A group must hold one
instrument.

`stack_rv_sets` joins several such dicts and renumbers the groups. The first
set's first group stays index 0. A group name in two sets is refused: to merge
two zero points, give the same `offset_group` in `rv_table`.

## 12. The open-data examples

You can try the whole process with public data and no archive account. One
call sets up a collection, `open_prerelease`, in your data root:

```python
import gaia_io as gio

store, report = gio.setup_open_data()
print(report.counts())
```

The same from the command line:

```bash
gaia-io --collection open_prerelease open-data
```

What it puts in place:

- **The epoch astrometry of 12 sources.** ESA's public Gaia DR4 preview
  of June 2026 (<https://www.cosmos.esa.int/web/gaia/dr4-prerelease>) is one
  zip with one table of all the sources. The zip is downloaded once, its
  checksum is compared with the recorded one, and it is kept as served. One
  FITS file per source is written from the rows of that source and stored as
  the product `epoch_astrometry`. The values, units and element types are
  those of the table. The manifest of each source records the address, the
  date and the checksum.
- **The follow-up RVs of the examples.** Each has a recipe in
  `specs/opendata.toml`: the column map, the time reference and the unit, as
  you would give them to `read_rv_text` (section 11). Where the journal
  serves a machine-readable table (Gaia-4, Stefánsson et al. 2025), that file
  is downloaded and its checksum is compared with the recorded one. Where
  none with a fixed checksum exists (Gaia BH3, Panuzzo et al. 2024: the four
  ground RVs of Table 6 and the 17 Gaia RVS epoch RVs of Table B.2), a small
  text file of the package is used (folder `opendata_tables/`). The Gaia RVs
  of BH3 are stored this way, as a follow-up dataset with their own zero
  point; the archive product `epoch_rv_single` is fetched from the archive like every other product. The recipe is run, and the table goes into the
  follow-up folder of its source with a copy of the text file. If a download
  fails, the report says so for that table, the rest is stored, and the next
  call tries again.

After that, everything reads as for your own collections:

```python
table = store.get("epoch_astrometry", 4318465066420528000)
tidy_table, record = gio.tidy_product("epoch_astrometry", table)
rv_table = gio.followup.get_rv(store, 4318465066420528000)
```

The collection goes into your data root (section 3). With no settings file
yet, name a folder in the call: `gio.setup_open_data(data_root="...")`, or
`gaia-io --data-root ... --collection open_prerelease open-data`.

A second call stores nothing: `report.changed_nothing()` is then true.
Nothing is overwritten. If you already have ESA's zip,
`gio.setup_open_data(zip_file="...")` uses it and downloads nothing. The
setup is one explicit call: `pip install` does not know your data root and
writes nothing into it.

The open-data collection holds epoch astrometry only. The other products
(photometry, spectra, the Gaia epoch RVs) need the archive.

## 13. The command line

The command is `gaia-io`. The global options come before the sub-command:
`--collection` (required, except for `find`), `--release` (default: the release of the
settings), `--data-root`, `--credentials-file`, `--login` and `--verbose`.
`--login` names the way to log in: `auto` (the default: stored, then typed,
then anonymous), `stored`, `typed` or `anonymous` (section 3). Without
`--verbose`, no source identifier is printed. Return codes: 0 for success, 1
if a fetch failed, 2 for a usage or settings error.

| Sub-command | Does | Logs in |
|---|---|---|
| `fetch` | fetch products for sources, then the basic catalogue rows | yes |
| `catalogue` | store the named catalogue rows of sources | yes |
| `query` | run an ADQL file and store the result (`--parts N`: in parts) | yes, or anonymous |
| `table` | store a whole catalogue table with one call | anonymous on a public release, unless `--login` says otherwise |
| `merge-parts` | merge stored parts as one result | no |
| `status` | say what the store holds | no |
| `cleanup-report` | list the stored files that may be removed; removes nothing | no |
| `refresh-manifest` | record files renamed or removed by hand; touches no data file | no |
| `find` | look across every collection: where a source, a product or a catalogue result is stored; needs no `--collection` | no |
| `open-data` | set up the open-data examples | no |

Fetch products:

```bash
gaia-io --collection my_sources fetch --sources 4318465066420528000 --products epoch_astrometry epoch_rv_single
```

The word `all` stands for every product that is not marked optional in the
registry. Today one product is optional, `mcmc_gsp_phot`: its request for a
group of sources is very slow. A name beside `all` adds it:

```bash
gaia-io --collection my_sources fetch --sources-file my_list.txt --products all mcmc_gsp_phot
```

For many sources, `--group-size` switches to the grouped fetch of section 5,
with that many sources per archive request:

```bash
gaia-io --collection my_sources fetch --sources-file my_list.txt --products all --group-size 50
```

After the products, `fetch` stores the catalogue rows of the `basic` group
(section 9). `--catalogue basic sed` adds the `sed` group; `--catalogue none`
sends no catalogue query. With the catalogue queries on, a list of more than
500 sources is refused before the login.

Store only the catalogue rows, for example the `sed` group of a collection
that is already fetched:

```bash
gaia-io --collection my_sources catalogue --sources-file my_list.txt --groups sed
```

Say what the store holds. This command does not log in. It counts the
products of the sources you name, or of every stored source when you name
none, and lists the current catalogue results with their number of rows:

```bash
gaia-io --collection my_sources status --sources 4318465066420528000
gaia-io --collection my_sources status
```

`fetch`, `catalogue` and `status` also accept `--sources-file`, a file with
one identifier per line (blank lines and text after `#` are ignored).

Store a whole catalogue table with one call (section 10). With no name, the
command lists the table queries of the release:

```bash
gaia-io --collection my_tables --release DR3 table dr3_binary_masses
gaia-io --collection my_tables --release DR3 table
```

Look across the collections of the data root (section 4). `find` does not
log in and needs no `--collection`; with `--collection` it looks at that one
collection, and with `--release` at that one release. With no option it
prints one line per collection and release. The other forms take one option
each: a source, a list of sources, a product, or a text of a catalogue name:

```bash
gaia-io find
gaia-io find --source 4318465066420528000
gaia-io find --sources-file my_list.txt
gaia-io find --product epoch_rv_single
gaia-io find --catalogue gaia_source
```

No source identifier is printed: `--sources-file` prints how many of the
listed sources each collection holds, and how many are stored nowhere.

Set up the open-data examples of section 12. This command does not log in.

```bash
gaia-io --collection open_prerelease open-data
```

Run an ADQL file and keep the result in the store as a catalogue entry:

```bash
gaia-io --collection my_sources query --file my_query.adql --name my_catalogue
```

The same on the public DR3, with no credentials:

```bash
gaia-io --collection my_sources --release DR3 --login anonymous query --file my_query.adql --name my_catalogue
```

In parts (see section 10; the file names `{part}` and
`{parts}`):

```bash
gaia-io --collection my_sources --release DR3 --login anonymous query --file my_query.adql --name my_catalogue --parts 7
```

When every part is stored, `query --parts` merges them as `my_catalogue`.
Parts stored earlier are merged without a login:

```bash
gaia-io --collection my_sources --release DR3 merge-parts --name my_catalogue
```

If parts of two splits are stored under the name (a run with 3 parts was
cut, and a run with 5 followed), name the split to merge:

```bash
gaia-io --collection my_sources --release DR3 merge-parts --name my_catalogue --parts 5
```

The file holds the query text. It may use `{schema}`, but no other field,
because the command line passes no parameters.

List the stored files that may be removed, and bring the manifest back in
step after you removed or renamed files by hand (section 10). Neither
command logs in, and neither removes or changes a data file:

```bash
gaia-io --collection my_tables --release DR3 cleanup-report
gaia-io --collection my_tables --release DR3 refresh-manifest
```

## 14. Where the facts live

Each fact about the Gaia data model is written once, in a specification file
under `src/gaia_io/specs/`. The code reads these files. `<set>` below is the
set of specification files that a release record names. The record of `DR4`
names its set; a release can get its own set when a difference is found. See
[the specification guide](../src/gaia_io/specs/README.md).

| Kind | Folder or file | What it says |
|---|---|---|
| release | `release_<name>.toml` | servers, release string, TAP schema, DataLink structure, whether the release is public (an anonymous session may read it), the set of specification files it uses (`specifications`; empty for `DR3`), whether it is the default release, and the row and time limits of an anonymous user |
| table queries | `table_queries_<release>.toml` | the named queries for whole catalogue tables (section 10): columns, FROM text, WHERE text, the column of the split, and whether the query needs sign-in |
| products | `products.toml` | the registry of products, the rule that says a source has one, and whether a product is optional (left out of `all`) |
| catalogue queries | `catalogue_queries_<set>.toml` | the named catalogue queries, their groups, and where the DR3 ids come from |
| columns | `columns_<set>/` | each column of each product: unit in the file, type, meaning |
| masks | `masks_<set>/` | the named quality presets |
| flags | `flags_<set>/` | the meaning of each bit of a bit-mask column |
| grids | `grids_<set>/` | the coordinate of each sample of a sampled column |
| codes | `codes_<set>/` | the name of each small integer code |
| windows | `windows_<set>/` | how the pixel windows are cut from the flat sample lists |
| follow-up RVs | `followup_rv.toml` | the follow-up RV table: columns and units, metadata keys, accepted time references and formats, plausible time range, folder name |

Where the Gaia documentation and the data disagree, the case is written
down, with its date and evidence, in [the errata](errata.md).

## 15. What is not done yet

- There is no command-line command for follow-up RVs yet.
- The folder tree is a first version. Open points are in
  [the data tree](data_tree.md).
- Five products have no stored example yet, so they have no column
  specification and `gio.tidy_product` cannot tidy them: bright-star and
  crowded-field astrometry and photometry, double-lined radial velocities,
  XP spectra of solar-system objects, and lens components.
- Two products are FITS images, `crowded_field_image` and `residual_image`.
  They are in the registry, but `gio.fetch_product` and `gio.fetch_many`
  do not handle them yet.
- Nine products are tidied without any unit conversion yet.
- `gio.fetch_catalogue` refuses a list of more than 500 sources; it does
  not split it.
- The grouped fetch was tested on one group of 12 sources (17 s per source,
  against 80 s one source at a time). Its speed for larger groups is not
  measured.
- A grouped request for `mcmc_gsp_phot` took 15 minutes for 12 sources. The
  cause is not known. The product is optional for that reason.
- The grouped fetch does not call `gio.available` itself, so it cannot tell
  "no such product" from "not delivered".
- Two lines of the record of the public release, `DR4`, are expected values:
  the release string and the DataLink structure, which product requests use
  (section 10, "The public DR4"). No product fetch on the public archive
  has passed yet.
- One release setting serves two uses. With the release set to `DR3` (for
  catalogue tables), `gio.tidy_product(product, table)` and a preset called
  with `gio.release_name()` are refused for a DR4 table, because `DR3` has
  no specification files. Name the release of the table in the call:
  `gio.tidy_product(product, table, release="DR4")`.
- `refresh-manifest` records renamed catalogue files only. A product file
  renamed by hand is reported by `cleanup-report --verbose` and is not
  recorded again.
- It is open whether the RVS wavelengths are in air or in vacuum, and whether
  `obs_time_rv` already includes the barycentric correction. See
  [the errata](errata.md).
