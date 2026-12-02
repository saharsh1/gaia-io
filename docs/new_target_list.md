# A new target list, start to finish

This page takes one list of Gaia source identifiers from a text file to
tables you can read in Python. Each step points to the section of
[the quickstart](quickstart.md) that explains it in full. Every option, how
to watch a run, and what to do when a request fails are in
[Batch downloads, a walk-through](batch_fetch.md). The names `my_list` and
`my_list.txt` are examples: choose your own.

## 1. Write the list

Write one source identifier per line. Blank lines and text after `#` are
ignored.

```text
# my_list.txt: one Gaia source identifier per line
<source_id>
<source_id>
```

Keep the file outside every git repository. A good place is the data root,
beside the collection it feeds:
`<data_root>/my_list/sources.txt`. A list of non-public targets must never
enter git.

A list of more than 500 sources is refused by the catalogue queries
(step 3). Split a longer list into several files, and run steps 2 and 3 for
each file.

## 2. Fetch the products and the basic catalogue rows

```bash
gaia-io --collection my_list fetch --sources-file my_list.txt --products all --group-size 50
```

This one command logs in, then:

- fetches every product that is not optional, 50 sources per archive
  request (quickstart, section 5);
- stores the catalogue rows of the group `basic`: `gaia_source` (positions,
  G, BP and RP), `all_source_flags` (which products each source has) and
  `dr3_neighbourhood` (the Gaia DR3 neighbours of each source)
  (quickstart, section 9).

It prints counts, never an identifier (add `--verbose` to see them). For a
list of 20 sources, for example:

```text
done 250, absent 110, failed 0, skipped 40
catalogue: stored 3, held 0, failed 0, skipped 0
```

`skipped` counts the two image products that the fetch does not handle yet,
two per source.
`absent` means the archive has no such product for a source: a normal
answer.

**If `failed` is not 0, run the same command again.** What the store already
holds is not asked again, so a second run fetches only what is missing.
Repeat until `failed` is 0.

## 3. Add the photometry for an SED fit

```bash
gaia-io --collection my_list catalogue --sources-file my_list.txt --groups sed
```

This stores `synthetic_photometry_gspc` (Gaia's synthetic photometry from
the XP spectra) and the AllWISE and 2MASS rows. The release DR4 has no
cross-match table of its own, so these rows are reached through the DR3
neighbours of step 2 (quickstart, section 9). Not every source has a row:
a source has one only where the DR3 cross-match found an AllWISE or 2MASS
counterpart, and `synthetic_photometry_gspc` covers only part of the
sources (6 of the 12 public sources).

## 4. Check what the store holds

```bash
gaia-io --collection my_list status --sources-file my_list.txt
```

This does not log in. It prints, for each product, how many sources have it
present and how many have it absent.

## 5. Read the tables in Python

```python
import gaia_io as gio

store = gio.open_store("my_list")

# The catalogue tables: one row per source (or per DR3 neighbour).
gaia_source = store.get_catalogue("gaia_source")
neighbours = store.get_catalogue("dr3_neighbourhood")
allwise_rows = store.get_catalogue("dr3_allwise_rows")

# One product of one source, as served, then tidied.
source_id = int(gaia_source["source_id"][0])          # the first source of the table
served_table = store.get("epoch_astrometry", source_id)
tidy_table, record = gio.tidy_product("epoch_astrometry", served_table)
```

`store.get` returns `None` if the product was never fetched, and an `Absent`
value if the archive has none (quickstart, section 5).

**Choose the DR3 match yourself.** `dr3_neighbourhood` lists every DR3
neighbour of a source, and the AllWISE and 2MASS rows were fetched for all
of them. The column `probable_match` marks the neighbour the archive
considers the same star. Keep the rows you trust:

```python
probable_dr3_ids = set()
for row in neighbours:
    if row["probable_match"]:
        probable_dr3_ids.add(int(row["dr3_source_id"]))

kept_allwise_rows = []
for row in allwise_rows:
    if int(row["dr3_source_id"]) in probable_dr3_ids:
        kept_allwise_rows.append(row)
```

## 6. Good to know

- **Nothing is overwritten.** A new fetch adds files and keeps the old
  ones; a grown list stores a new catalogue result beside the old one.
- **The manifests name the sources.** The record of each catalogue query
  holds the query text as sent, with the identifiers written out. The data
  root is outside git, so this is allowed; do not copy a manifest into a
  repository.
- **A new release.** Gaia DR4 is public since 2026-12-02 (quickstart,
  section 10, "The public DR4"). Steps 2 to 4 can be run
  again with `--release` naming the release, into the same collection: the
  store keeps releases side by side.
