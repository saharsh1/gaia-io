# Batch downloads, a walk-through

This page takes a list of Gaia source identifiers in a text file, downloads
their products and catalogue rows, and shows how to check the result. Part A
is done once per machine. Part B is the walk-through: follow it from top to
bottom for each new list. Part C explains every option. Part D gives
ready-made commands. Part E says what to do when something fails.

The short version of the same job is
[A new target list, start to finish](new_target_list.md). The names
`my_list` and `my_list.txt` are examples: choose your own.

## Part A. Once per machine

### A1. Open the right Python environment

The command `gaia-io` exists only in the Python environment where gaia-io is
installed. Open that environment first, in every new terminal:

```bash
conda activate gaia_env
which gaia-io
```

If `which` prints nothing, or the shell says `gaia-io: command not found`,
the environment is not open. The `(base)` at the start of the prompt tells
you that you are still in the base environment.

### A2. Check the settings

gaia-io finds your data root, your release and your credentials in the
settings file `gaia_io.local.toml` (quickstart, section 3). This command
prints the data root and the release that a fetch will use. It does not
contact the archive:

```bash
python -c "from gaia_io import settings; print(settings.data_root()); print(settings.release_name())"
```

Every download goes into that data root. The folder you run the command
from does not change it.

### A3. From which folder to run

From any folder. Two things depend on the folder:

- A settings file `gaia_io.local.toml` in the current folder is read first,
  before the one in the gaia-io repository. Do not put a second settings file
  in a folder unless you want it to win.
- A relative path in `--sources-file` is read from the current folder. Give
  the full path, and the folder does not matter.

## Part B. The walk-through

### B1. Write the list

Write one source identifier per line. Blank lines and text after `#` are
ignored.

```text
# my_list.txt: one Gaia source identifier per line
4318465066420528000   # Gaia BH3
```

Keep the file outside every git repository. A list of non-public targets
must never enter git. A good place is beside the data root, for example
`~/repos/data/my_list.txt`.

A list of more than 500 sources is refused while catalogue queries are on
(section C4). For a longer list, see section D6.

### B2. Choose what to fetch

Four choices make one command. Section C explains each in full.

| Choice | Option | The usual answer |
|---|---|---|
| which products | `--products` | `all`, or a short list of names (C2) |
| how many sources per archive request | `--group-size` | `50` (C3) |
| which catalogue rows | `--catalogue` | leave it out: the `basic` rows (C4) |
| how to log in | `--login` | leave it out: your stored account (C5) |

### B3. Run the fetch

```bash
gaia-io --collection my_list fetch --sources-file ~/repos/data/my_list.txt --products all --group-size 50
```

`--collection` names the folder of this list inside the data root. Use one
collection per list or per project. The options before `fetch` are global
options (C1); the options after it belong to `fetch`.

What happens, in order:

1. The command checks the list, the product names and the catalogue groups.
   A mistake stops it here, before any login, with one line that starts
   with `gaia-io:`.
2. It logs in. With no stored account it asks for your user name and your
   password.
3. It fetches the products, one product at a time, for one group of
   sources per request.
4. It sends the catalogue queries.
5. It logs out and prints the counts.

**The terminal stays silent while the command runs.** The counts come only
at the end. One request can take minutes on the archive side. Section B4
shows how to watch the progress.

### B4. Watch the progress (optional)

Open a second terminal, open the environment (A1), and run either command.
Neither logs in.

```bash
gaia-io --collection my_list status --sources-file ~/repos/data/my_list.txt
find ~/repos/data/gaia-products/my_list -type f -newermt "-5 minutes" | wc -l
```

- `status` prints, for each product, how many sources have it `present`
  and how many have it `absent`. Run it again later: the numbers grow.
- `find` counts the files written in the last 5 minutes. Replace
  `~/repos/data/gaia-products` with your data root (A2).

A file appears only when the request for one product comes back. With
`--group-size 50` and 50 sources, the first file can take some minutes.

### B5. Read the counts

At the end the command prints two lines, for example for 20 sources:

```text
done 250, absent 110, failed 0, skipped 40
catalogue: stored 3, held 0, failed 0, skipped 0
```

Each count is a number of (source, product) pairs:

| Count | Means |
|---|---|
| `done` | the product is in the store: fetched now, or already stored by an earlier run |
| `absent` | the archive has no such product for this source. A normal answer. The store records it, so it is not asked again |
| `failed` | the request failed. Nothing was stored for this pair. Section E says why it can fail |
| `skipped` | the fetch does not handle this product yet: the two image files, `crowded_field_image` and `residual_image` |

The `catalogue` line counts catalogue queries: `stored` (new result),
`held` (the same query is already stored, not sent again), `failed`,
`skipped`.

When `failed` is not 0, one more block follows:

```text
failures by cause:
  archive call failed: HTTPError [HTTP 503]: 18
```

Each line is one cause and its number of failed pairs. The number in
brackets is the HTTP status. Section E says what to do for each.

The return code of the command is 0 when nothing failed, 1 when a product
or a catalogue query failed, and 2 for a mistake in the command or the
settings.

### B6. Run again until nothing fails

**Run the same command again.** It is safe: nothing is overwritten and
nothing is fetched twice. What the store holds, `present` or `absent`, is
not asked again. A group whose sources are all in the store sends no
request. Repeat until `failed` is 0.

You can stop a run with Ctrl-C. What it stored before stays in the store,
and the next run goes on from there.

### B7. Add the photometry for an SED fit (optional)

```bash
gaia-io --collection my_list catalogue --sources-file ~/repos/data/my_list.txt --groups sed
```

This adds the catalogue rows of the `sed` group (C4) and fetches no
product.

### B8. Check what the store holds

```bash
gaia-io --collection my_list status --sources-file ~/repos/data/my_list.txt
```

The output has one line per product, then the number of sources, then the
catalogue results:

```text
epoch_astrometry: present 20, absent 0
epoch_rv_single: present 14, absent 6
sources: 20; with no manifest: 0
catalogue results: 3
catalogue all_source_flags: 20 rows, signed in
```

`with no manifest` counts the sources of the list that the store does not
hold at all: no request for them has come back yet. Without
`--sources-file`, `status` counts every source of the collection.

### B9. Read the tables in Python

```python
import gaia_io as gio

store = gio.open_store("my_list")
gaia_source = store.get_catalogue("gaia_source")              # one row per source
served_table = store.get("epoch_astrometry", 4318465066420528000)
tidy_table, record = gio.tidy_product("epoch_astrometry", served_table)
```

`store.get` returns `None` if the product was never fetched, and an
`Absent` value if the archive has none. The quickstart, sections 6 to 8,
goes on from here: tidy, cleaning choices, one value per transit.

## Part C. The options

### C1. The global options (before the sub-command)

| Option | Value | Default |
|---|---|---|
| `--collection` | the folder of this list in the data root | required |
| `--release` | `DR4` or `DR3` | the release of the settings (A2) |
| `--data-root` | a folder | the data root of the settings |
| `--credentials-file` | a two-line file: user name, password | the file of the settings |
| `--login` | `auto`, `stored`, `typed` or `anonymous` | `auto` |
| `--verbose` | no value | off |

`--verbose` prints one line per (source, product) pair, with the source
identifier. Without it, no source identifier is printed. Do not paste the
output of a `--verbose` run of a non-public list into a shared place.

`--release DR3` cannot fetch products: the products of this package
describe DR4. On DR3, use catalogue queries and whole tables
([Catalogue tables from the public archive](catalogue_tables.md)).

### C2. `--products`: which products

Give one or more product names, or the word `all`.

- `all` stands for every product that is not marked optional: 20 products.
  Two of them are image files that the fetch skips (`skipped`), so 18 are
  fetched.
- A name beside `all` adds it: `--products all mcmc_gsp_phot`.
- An unknown name stops the command before the login.

The products, by family:

| Family | Products |
|---|---|
| astrometry | `epoch_astrometry`, `epoch_astrometry_bright`, `epoch_astrometry_crowded_field` |
| photometry | `epoch_photometry`, `epoch_photometry_ccd`, `epoch_photometry_crowded_field` |
| radial velocities | `epoch_rv_single`, `epoch_rv_double` |
| RVS spectra | `epoch_spectrum_rvs`, `mean_spectrum_rvs` |
| XP spectra | `epoch_spectrum_xp`, `epoch_spectrum_xp_sso`, `epoch_spectrum_xp_crowding`, `mean_spectrum_xp`, `mean_spectrum_xp_gravlens` |
| flags | `epoch_flags_nss`, `epoch_flags_vari` |
| images | `epoch_image` (a table, fetched); `crowded_field_image`, `residual_image` (files, skipped) |
| optional | `mcmc_gsp_phot`: not in `all`. A grouped request for 12 sources took 892 s on 2026-11-22; the cause is not known |

The registry of products is
[src/gaia_io/specs/products.toml](../src/gaia_io/specs/products.toml).

The files are small. On 2026-11-24 a collection of 26 sources held about
30 MB for all products together. The largest were `epoch_image` and
`epoch_spectrum_rvs` (about 0.3 MB per source each). The time of a run
depends on the archive, not on the size.

### C3. `--group-size`: sources per request

| | Not given | `--group-size N` |
|---|---|---|
| archive requests | one per source and product | one per product and group of N sources |
| the product file of a source | the served file | written by gaia-io from the rows of that source; the served zip is kept once for the group |
| measured (12 sources, 2026-11-22) | 80 s per source | 17 s per source |

The two ways give the same tables (quickstart, section 5). You can mix them
in one collection: each asks the store first.

`50` is a good size. A smaller group gives an earlier first file and a
smaller loss when one request fails. The speed of groups larger than 12
sources is not measured.

One difference: in a grouped request, `absent` with the reason `no_file`
also covers "the archive sent no row for this source". The archive does not
say why. To tell "no such product" from "not delivered", ask
`gio.available` first (D7).

### C4. `--catalogue`: which catalogue rows

After the products, `fetch` sends catalogue queries for the sources of the
list.

| Value | Queries |
|---|---|
| not given | the default group, `basic`: `gaia_source`, `all_source_flags`, `dr3_neighbourhood` |
| `--catalogue basic sed` | also `sed`: `synthetic_photometry_gspc` and the 2MASS and AllWISE rows |
| `--catalogue none` | no catalogue query |

With catalogue queries on, a list of more than 500 sources is refused
before the login: the archive limits the length of one query.

The sub-command `catalogue` sends the same queries without fetching
products. It takes `--groups` in place of `--catalogue`:

```bash
gaia-io --collection my_list catalogue --sources-file ~/repos/data/my_list.txt --groups basic sed
```

A query whose result is stored, made by the same query text, is not sent
again (`held`). A longer or different list makes a new result beside the
old one. The groups are written in
`src/gaia_io/specs/catalogue_queries_<set>.toml` (quickstart, section 9).

### C5. `--login`: how to log in

| Value | What happens |
|---|---|
| `auto` (default) | your stored account (the environment, else the credentials file); with nothing stored, the command asks for user name and password |
| `stored` | only the stored account; an error if nothing is stored; never asks |
| `typed` | always asks, whatever is stored |
| `anonymous` | sends no credentials. Only for a public release |

The archive limits an anonymous session (rows per query, time per result).
An account lifts the limits.

### C6. `--sources` and `--sources-file`

`fetch`, `catalogue` and `status` take identifiers on the command line
(`--sources 4318465066420528000`), from a file (`--sources-file`), or both.
The identifiers on the command line come first. An identifier given twice
is used once.

## Part D. Ready-made commands

Each command assumes the environment is open (A1). Replace the collection
and the path of the list.

### D1. Everything, the usual run

```bash
gaia-io --collection my_list fetch --sources-file ~/repos/data/my_list.txt --products all --group-size 50
```

### D2. A minimal run: the orbit products only

```bash
gaia-io --collection my_list fetch --sources-file ~/repos/data/my_list.txt --products epoch_astrometry epoch_rv_single epoch_rv_double --catalogue basic --group-size 50
```

Three requests per group instead of 18. Add the other products later with
D1 into the same collection: what is stored is not asked again.

### D3. One product, no catalogue query: a quick test of the archive

```bash
gaia-io --collection my_list fetch --sources-file ~/repos/data/my_list.txt --products epoch_astrometry --catalogue none --group-size 50
```

One request. Use it to see whether the archive answers before you start a
long run.

### D4. Everything, with the optional product

```bash
gaia-io --collection my_list fetch --sources-file ~/repos/data/my_list.txt --products all mcmc_gsp_phot --group-size 50
```

### D5. Catalogue rows only

```bash
gaia-io --collection my_list catalogue --sources-file ~/repos/data/my_list.txt --groups basic sed
```

### D6. A list of more than 500 sources

Fetch the products with no catalogue query, which has no length limit:

```bash
gaia-io --collection my_list fetch --sources-file ~/repos/data/my_list.txt --products all --group-size 50 --catalogue none
```

Then split the list into files of 500 lines and send the catalogue queries
for each file:

```bash
split -l 500 ~/repos/data/my_list.txt ~/repos/data/my_list_part_
gaia-io --collection my_list catalogue --sources-file ~/repos/data/my_list_part_aa --groups basic
gaia-io --collection my_list catalogue --sources-file ~/repos/data/my_list_part_ab --groups basic
```

Each file gives its own result under the same names (`gaia_source`,
`all_source_flags`, `dr3_neighbourhood`). The newest becomes the current
one, and `store.get_catalogue` returns only that one. The earlier results
stay on disk. To read every file's rows, send the catalogue queries of each
file into a collection of its own, for example
`--collection my_list_catalogue_aa`. gaia-io does not split a long list by
itself yet.

### D7. Ask first which products the sources have (Python)

```python
import gaia_io as gio

session = gio.login()
has_product = gio.available([4318465066420528000], session)
gio.logout(session)
```

`has_product` is a table with one row per source and one column per
product flag (for example `has_epoch_astrometry`).

### D8. The same run in Python

```python
import gaia_io as gio

# step 1: the list, one identifier per line; text after "#" is a comment
source_ids = []
with open("my_list.txt", encoding="utf-8") as handle:
    for line in handle:
        text = line.split("#", 1)[0].strip()
        if text != "":
            source_ids.append(int(text))

# step 2: the products of the word "all"
product_names = gio.products.default_product_names()

# step 3: log in, fetch in groups of 50, then the basic catalogue rows
session = gio.login()
store = gio.open_store("my_list")
report = gio.fetch_many_grouped(source_ids, product_names, session, store, group_size=50)
catalogue_report = gio.fetch_catalogue(source_ids, ["basic"], session, store)
gio.logout(session)

# step 4: the counts, as the command line prints them
print(report.counts())
print(report.failures_by_cause())
print(catalogue_report.counts())
```

## Part E. When something fails

| What you see | What it means | What to do |
|---|---|---|
| `gaia-io: command not found` | the environment is not open | `conda activate gaia_env` (A1) |
| `gaia-io: the sources file cannot be read (No such file or directory): ...` | the path of `--sources-file` is wrong | give the full path (A3) |
| `gaia-io: more than 500 sources for the catalogue queries` | the list is too long for one catalogue query | D6 |
| `gaia-io: release DR3 has no specification files ...` | products cannot be fetched on DR3 | use `--release DR4`; for DR3, see [Catalogue tables](catalogue_tables.md) |
| `gaia-io: a source identifier is not an integer` | a line of the list holds other text | put text after a `#` |
| `[HTTP 401]` or `[HTTP 403]` | the archive refused the login or the account | check the user name and the password of your archive account |
| `[HTTP 503]` | the server answers, but it does not serve: maintenance or a closed service | try later with the same command; D3 is a cheap test |
| `[HTTP 500]` | an error on the server | run again later with the same command |
| a failure with no HTTP status, for example `ConnectionError` | the network or the server did not answer | check the network, then run again |
| the run takes long, and no file appears | each request is retried twice, after 5 s and 10 s, before it counts as failed; a slow product can take minutes | watch with B4. If nothing appears for a long time, stop with Ctrl-C and run D3 |

The messages never hold the server's own text: that text can carry your
account name. Only the error class and the HTTP status are printed.

**A new release.** Gaia DR4 is public since 2026-12-02. Run the same commands
with `--release DR4`, into the same collection; the store keeps releases
side by side (quickstart, section 10, "The public DR4").
