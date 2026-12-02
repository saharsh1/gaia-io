# gaia-io

Retrieve, store and tidy Gaia DR4 products, and whole catalogue tables of
the public Gaia archive.

**Status: version 0.1.0, with later work not yet released (see the
[changelog](CHANGELOG.md)).** Download, store, tidy, mask and combine work.
The package knows two public releases:

| Release | What | Session |
|---|---|---|
| `DR3` | the public Gaia DR3 archive; catalogue queries and whole tables only | anonymous, or an account |
| `DR4` | Gaia DR4 (public release of 2026-12-02); products and catalogue queries | anonymous, or an account |

Name the release you want: `--release DR4` on the command line, the
environment variable `GAIA_IO_RELEASE`, or `[archive] release` in your
settings file. An anonymous session is limited by the archive (see the
quickstart); an account from the [Gaia archive](https://gea.esac.esa.int/archive/)
lifts the limits.

Where to go next:

- [Quickstart](docs/quickstart.md): install, settings, first download.
- [Catalogue tables from the public archive](docs/catalogue_tables.md): a whole table with one call, no account.
- [A new target list, start to finish](docs/new_target_list.md): the usual job, step by step.
- [Batch downloads, a walk-through](docs/batch_fetch.md): every option of `fetch`, how to watch a run, what to do when a request fails.
- [What a consumer reads](docs/consumer_calls.md): the eight calls that `bina` and `amrf-triage` use.
- [The open-data examples](docs/quickstart.md#12-the-open-data-examples): public data, no account, one call.
- [API reference](docs/api.md): every public function, generated from the code.
- [Examples](examples/README.md): five short tutorials on public data.
- [Changelog](CHANGELOG.md): what each version holds, and its known limits.
- [Errata](docs/errata.md): where the Gaia documentation and the data disagree.

## What it is

One rule: **gaia-io returns what was measured: the Gaia products, and
follow-up measurements that the user gives.** It downloads a product, keeps
the file exactly as the archive served it, and can turn the table into clean
arrays. It fits nothing, and it removes no measurement unless you call
a function that says so.

It is a set of small functions in the sense of `orblet`: each one takes what
it needs as arguments and returns a value. No global state, no work at
import.

## The parts

| Module | Does | Touches |
|---|---|---|
| `session` | log in to the archive; credentials are never printed | network |
| `products` | the list of DR4 products and of releases, as data | nothing |
| `fetch` | `fetch(product, id)`, `query(adql)`, `available(ids)` | network |
| `store` | keep the served file and a record of where it came from | disk |
| `tidy` | archive table → clean arrays; adds columns, never replaces | nothing |
| `mask` | named quality cuts, applied only when you call them | nothing |
| `combine` | merge measurements (per-transit averages); loses detail, by request | nothing |
| `batch` | a loop over sources and products, with resume; one source at a time, or in groups | network, disk |
| `catalogue` | the named catalogue queries of a list of sources (`gaia_source`, the SED photometry) | network, disk |
| `tables` | a whole catalogue table with one call (`gio.fetch_table`): the named table queries; parts, merge and the kind of session chosen for you | network, disk |
| `parts` | a query in parts, each part stored as served; the merge of the parts | network, disk |
| `search` | look across the collections of the data root: where a source, a product or a catalogue result is stored; read a source from the first collection that holds it | disk |
| `cleanup` | a report of the stored files that may be removed (it removes nothing); the manifest brought back in step after a rename or removal by hand | disk |
| `followup` | follow-up RVs that you give: one plain file per dataset, times in BJD_TDB, velocities in km/s, the inputs of a fit with one zero point per group | disk |
| `opendata` | the open-data examples: public Gaia astrometry and published follow-up RVs of two sources, set up with one call and no account | network, disk |
| `windows` | epoch-image pixel windows, one 2-D window per (transit, slot) | nothing |
| `fitsread` | the one FITS reader; decodes lists of logical values | disk |
| `votable` | read a query result (a VOTable) as served | disk |
| `units` | read a unit text and convert with astropy | nothing |
| `settings` | data root, release and credentials file of this machine | settings file |
| `columns` | the columns of each product, from the specification files | nothing |
| `flagbits` | bit-mask columns to named boolean columns | nothing |
| `grids` | the coordinate of each sample of a sampled column | nothing |
| `codes` | small integer codes to their names | nothing |
| `cli` | the `gaia-io` command: `fetch`, `catalogue`, `query`, `table`, `merge-parts`, `status`, `find`, `cleanup-report`, `refresh-manifest`, `open-data` | network, disk |

## How it reads

```python
import gaia_io as gio

session = gio.login()                    # release and credentials file from the settings
store = gio.open_store("my_sources")     # data root and release from the settings

report = gio.fetch_many(source_ids, ["epoch_astrometry", "epoch_rv_single"], session, store)
table = store.get("epoch_astrometry", source_id)

tidy_table, record = gio.tidy_product("epoch_astrometry", table)   # record: what was done
keep, mask_report = gio.mask.apply_preset(                         # mask_report: what was removed
    tidy_table, "epoch_astrometry", gio.release_name(), "all_valid_measurements"
)
visits, combine_report = gio.combine.per_transit_from_table(
    tidy_table, keep,
    transit_column="transit_index", time_column="time", angle_column="scan_angle",
    position_column="centroid_pos_al", error_column="centroid_pos_error_al",
)

catalogue = gio.query(
    "SELECT source_id, ref_epoch FROM {schema}.gaia_source WHERE source_id IN {ids}",
    session, ids=source_ids,
)
gio.logout(session)
```

`gio.fetch_product(product, source_id, session, store)` fetches one product
for one source. `gio.fetch_many_grouped` takes the arguments of
`gio.fetch_many` and makes one archive request per product for a group of
sources; see [the quickstart](docs/quickstart.md), section 5. `gio.fetch` and `gio.tidy` are the modules; the functions
carry the `_product` names so that the two never clash. The release comes from
`GAIA_IO_RELEASE`, else `[archive] release` in `gaia_io.local.toml`. Set one
of them, or pass `release=` / `--release`, so that you know which release you
read.

A whole catalogue table of the public archive is one call, with no account,
no ADQL and no session of your own:

```python
table, report = gio.fetch_table("dr3_binary_masses", "my_tables", release="DR3")
```

```bash
gaia-io --collection my_tables --release DR3 table dr3_binary_masses
```

It counts the rows, asks in parts when the archive's limit for an anonymous
user needs that, merges the parts, and stores the result. A second call
returns the stored table. A table larger than one anonymous query, queries
in parts, and the clean-up of a store are in
[the quickstart](docs/quickstart.md), section 10.

## Three promises

1. **The original is kept.** The file from the archive stays in the store,
   unchanged. Anything tidy can be rebuilt from it. In a grouped fetch the
   archive serves one table for many sources: that file is kept, and the
   file of each source is written from its rows and marked so.
2. **Tidy adds, it never replaces.** Every archive column stays under its
   name. Converted values get new names, and each call returns a record of
   what it converted.
3. **No typed-in conversion.** Units come from the file, the expectation
   comes from a specification table (`src/gaia_io/specs/`), and astropy does
   the conversion. A disagreement stops the call and names the column.
   Errors found in the Gaia documentation go in `docs/errata.md`.

## Your data

- Data live under a data root that you set once per machine
  (`gaia_io.example.toml`). Keep it outside every git repository.
- The package contacts the Gaia archive only. It has no upload function.
- Passwords are read from the environment, a file you name, or a prompt.
  They are never written, logged or shown.
- Your follow-up data and any private target list are your responsibility.
  The package makes an accident hard (`.gitignore`, a store that refuses a
  tracked folder); it cannot make one impossible.

## Credentials (optional)

Public releases need no account. If you have an archive account, the
password is read from one of three places, in this order: the
environment variable `GAIA_PASSWORD` (with `GAIA_USER`), a two-line file,
or a prompt. To set up the file, which is never tracked by git:

```bash
cp credentials.example.txt credentials.local.txt
chmod 600 credentials.local.txt      # owner-only: the login refuses anything wider
# edit credentials.local.txt: line 1 your user name, line 2 your password
gaia-io --collection my_sources --credentials-file credentials.local.txt fetch ...
```

With `[credentials] file = "credentials.local.txt"` set in `gaia_io.local.toml`
(a relative path is relative to the folder of that file), no option is needed:
`gaia-io --collection my_sources fetch ...` finds the credentials file by
itself. The option `--credentials-file` and the environment variable
`GAIA_IO_CREDENTIALS_FILE` override the setting.

## Install

```bash
pip install -e .          # numpy, astropy, astroquery
pip install -e ".[dev]"   # adds pytest, for the tests
pytest                    # offline tests
pytest -m live            # contacts the archive
```

Python 3.11, 3.12 or 3.13. The settings file is found in the folder you work
in, in the root of this source tree (an editable install), or in
`~/.config/gaia-io/` ([quickstart](docs/quickstart.md), section 3).
