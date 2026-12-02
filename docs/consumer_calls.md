# What a consumer reads

A **consumer** is a package that reads what gaia-io stored and computes on
it: `bina` (orbits) and `amrf-triage` (classification) today. A consumer
needs no archive session and no account. This page lists the eight calls
they use, with what each returns. The full text of each is in the
[API reference](api.md) and in the docstring.

```python
import gaia_io as gio
```

## The store

```python
store = gio.open_store("my_sources")                  # the release of the settings
store = gio.open_store("my_tables", release="DR3")    # a named release
```

The data root comes from the settings (quickstart, section 3). Name the
release when the collection is not on the default release.

## 1. `store.get(product, source_id)`: one product of one source

```python
table = store.get("epoch_astrometry", source_id)
```

It returns one of three things. Test for them in this order:

| Value | Meaning |
|---|---|
| `None` | the store holds nothing for this source and product: it was never fetched |
| a `gio.Absent` | the archive has no such product for this source; `table.reason` is `no_file`, `empty_table` or `not_in_catalogue` |
| an astropy `Table` | the product, exactly as the archive served it: one row per transit |

`store.stored_source_ids()` lists the sources of the collection.

## 2. `store.get_catalogue(name)`: one catalogue table

```python
orbits = store.get_catalogue("dr3_nss_two_body_orbit_astrometric")
```

An astropy `Table`, or `None` if the store holds no result of that name.
The column names are lower case. A result that the archive cut at its row
limit is refused with `StoreError`: an incomplete table is never returned.
`store.catalogue_names()` lists the names. How a table gets into the store:
[Catalogue tables from the public archive](catalogue_tables.md).

## 3. `gio.tidy_product(product, table, release=None)`: one line per measurement

```python
tidy_table, record = gio.tidy_product("epoch_astrometry", table)
```

- `tidy_table`: for epoch astrometry, one line per (transit, CCD). Every
  archive column is kept under its name; converted values are new columns
  (for example `time` and `scan_angle`), each with its unit.
  `transit_index` and `ccd_index` say where a line came from.
- `record`: a `TidyRecord` of what was done: `rows_in`, `slots_per_row`,
  `lines_out`, `conversions`, `asserted_units`, `errata`, `non_finite`.

`release=None` means the release of the settings. If that release is `DR3`
(it has no specification files), name the release of the table:
`release="DR4"`.

## 4. `gio.mask.apply_preset(tidy_table, product, release, preset)`: a named selection

```python
keep, mask_report = gio.mask.apply_preset(
    tidy_table, "epoch_astrometry", gio.release_name(), "all_valid_measurements"
)
selected = tidy_table[keep]
```

- `keep`: a boolean array, one entry per line, True = keep. The table is
  not changed; you apply `keep` yourself.
- `mask_report`: `lines`, `kept`, and `rules`, a tuple of
  `(rule_name, removed_alone, removed_in_order, reason)`.

`gio.mask.preset_names(product, release)` lists the presets (quickstart,
section 7).

## 5. `gio.combine.per_transit(...)`: one value per transit

```python
values, combine_report = gio.combine.per_transit(
    transit_id, time, scan_angle, position, position_error
)
```

Five arrays of one length, one entry per measurement; `scan_angle` in
radians. `values` is a dict of arrays, one entry per transit, in the order
in which the transits first appear: `transit_id`, `time`, `scan_angle`
(rad), `position`, `error_ivw`, `error_scatter`, `chi2_per_dof`,
`n_rejected`, `n_used`. This loses the detail inside a transit; neither
error is a fit error (quickstart, section 8).
`gio.combine.per_transit_from_table` does the same from a tidy table and a
`keep` array, and returns a `Table`.

## 6. `gio.followup.get_rv(store, source_id)`: the follow-up RVs of a source

```python
rv_table = gio.followup.get_rv(store, source_id)
```

An astropy `Table` with the rows of every dataset of the source, or `None`
if none is stored. The follow-up folder sits beside the release folders, so
a store of any release finds it. Columns: `bjd_tdb` (d), `time_given` (d),
`rv` and `rv_error` (km/s; positive = receding), `instrument`, `dataset`,
`offset_group`, `time_reference`, `rv_reference`, `reference`, `notes`,
`keep` (quickstart, section 11).

## 7. `gio.followup.orblet_inputs(rv_table)`: the arrays of a fit

```python
inputs = gio.followup.orblet_inputs(rv_table)
```

A dict for the rows with `keep` true, with these keys in this order:

| Key | Holds |
|---|---|
| `t_mjd` | mid-exposure times, MJD, TDB scale (d) |
| `rv` | radial velocities (km/s) |
| `rv_err` | the 1-sigma errors (km/s) |
| `offset_index` | the zero-point group of each row, 0 to n−1 |
| `offset_groups` | the group names, in index order |
| `instruments` | the instrument of each group, in index order |
| `rows_per_group` | the kept rows of each group, in index order |

Index 0 is the reference zero point: the group of the first kept row.

## 8. `gio.followup.stack_rv_sets([inputs, more_inputs])`: several sets as one

One dict with the same seven keys. The arrays are joined in the order of
the list, and the groups are renumbered: the first set's first group stays
index 0. A group name that appears in two sets is refused.

## Sources spread over several collections

A source list can span collections. Open the collections together, in the
order of preference, and read each source from the first one that holds it:

```python
stores = gio.open_stores(["bh_candidates", "public_prerelease"])
table, store = gio.get_product("epoch_astrometry", source_id, stores)
```

`table` is as for `store.get` (a `Table`, a `gio.Absent`, or `None`), and
`store` is the store it came from (`store.collection_name`), or `None`. A
collection that holds the product as a file wins over one that recorded an
absence. `gio.search.find_source(source_id, stores)` lists every collection
that holds a source.

## What a consumer does not need

No `gio.login`, no `gio.fetch_many` and no `gio.fetch_table`: those fill
the store. A consumer that also fills it calls them once, before it reads.
For public data with no account, `gio.setup_open_data()` fills the
collection `open_prerelease` (quickstart, section 12).
