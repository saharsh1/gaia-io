# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Changed

- The open-data examples store their collection under the release `DR4`, the
  default release, in place of `DR4_RC3` (`specs/opendata.toml`). A call with
  no release name now finds the data that `gaia-io open-data` stores. A
  collection stored earlier under `DR4_RC3` stays there and is read with
  `release="DR4_RC3"`.

### Added

- The transit identifier, decoded (module `transitid`, file
  `specs/transit_id_DR4_RC3.toml`). Tidy adds four int64 columns **by
  default** to every epoch product with a `transit_id` column (astrometry,
  image, photometry, CCD photometry, RV, RVS and XP spectra, XP crowding,
  NSS and variability epoch flags): `transit_id_obmt` [ns],
  `transit_id_field_of_view` (1 = preceding, 2 = following),
  `transit_id_ccd_row` and `transit_id_af1_reference_pixel_ac` [pix]. A
  field of view other than 1 or 2, or a CCD row other than 1 to 7, is masked
  on that line and counted; the call goes on. `TidyRecord` has two new fields, `transit_id_parts` and
  `transit_id_not_allowed` (the count). The data model's formula for the field of view
  lacks a pair of parentheses: `docs/errata.md`, E003.
- The acquisition flags of `epoch_image`, decoded line by line
  (`specs/flags_DR4_RC3/epoch_image.toml`): `acq_*` (8 bits of
  `ccd_acq_flags`), `gate_*` (4 bits of `gates`), the integer
  `gate_number`, and `acq_unknown_bit`, `gate_unknown_bit`. Added by
  default; the record's `decoded_flags` lists both columns.
- A warning column for truncated windows of `epoch_image`,
  `window_truncated` (from `shape_af`; `specs/windows_DR4_RC3/epoch_image.toml`,
  new optional `[truncation]` table). Nothing is cut; `TidyRecord` counts
  the lines in the new field `truncated_windows`. The preset
  `usable_windows` keeps truncated windows.
- `tools/check_store.py`: a script, run by hand, that compares the decoded
  columns with independent columns of the local store (field of view, CCD
  row, on-board time, AF1 pixel, gate number, flags, the preset) and prints
  how many were compared and how many disagree.
- `tools/compare_releases.py`: a script, run by hand, that compares the
  stored products of two releases (`DR4_RC3` against `DR4` by default), one
  source per kind of product or every source: the columns, the rows and
  every cell. It also checks every file of the old release against the
  SHA-256 in its manifest. It reads the local store only and writes nothing.
- The mask preset `usable_windows` for `epoch_image`
  (`specs/masks_DR4_RC3/epoch_image.toml`), applied only on request: AF1 to
  AF9, no acquisition flag except "wide window", no gate, and both stored
  flag numbers are bytes. Each rule cites its page.
- Flag files take two optional keys: `value_bits` (the width of the value
  in the data model; a byte stored sign-extended in an int16 decodes as its
  byte) and `[[flag.field]]` (a group of bits read as one number).
  `flagbits.decode_fields`.
- `meaning` and `page` of `transit_id` in every epoch column file, and of
  `ccd_row`, `shape_af`, `aocs_update`, `transit_acq_flags`,
  `ccd_acq_flags`, `gates`, `transit_proc_flags`, `ccd_proc_flags` of
  `epoch_image`.
- `search` (also `gaia-io find`): a look across every collection of the data
  root, from the manifests only: a summary, the collections that hold a
  source, how many of a list of sources each collection holds, how many
  sources have a product, and the catalogue results whose name holds a
  text. `find` needs no `--collection` and no login, and writes nothing.
- `gio.open_stores(collections)` and `gio.get_product(product, source_id,
  stores)`: a list of sources that is spread over several collections is
  read in one loop, each source from the first collection that holds it.
  `Store.collection_name` and `Store.release_name`.
- `gaia-io fetch` says, before the login, how many of the sources another
  collection of the same release already holds. The fetch is not changed.
- `docs/batch_fetch.md`: a walk-through of batch downloads: every option of
  `fetch`, `catalogue` and `status`, ready-made commands, how to watch a
  run, and what each failure means.
- `tests/test_walkthroughs.py`: runs the quickstart (sections 5 to 9 and
  the command line), the batch manual and the target-list page as written,
  against the fake archive.
- `gio.fetch_table` (also `gaia-io table NAME`, module `tables`): a whole
  catalogue table with one call. A stored result is returned with no
  archive call. An anonymous session counts the rows, asks in the smallest
  odd number of parts under the row limit, and merges; a signed-in session
  sends one query. On a public release the call is anonymous unless the
  user asks for sign-in, and a query marked as needing sign-in stops before
  any archive call with a message that says so. `table=` (`--table`) takes
  any archive table with a `source_id` column.
- `specs/table_queries_DR3.toml`: the three phase-one queries of the GAMS
  triage as named table queries (`dr3_binary_masses`,
  `dr3_nss_two_body_orbit_astrometric`, `dr3_gaia_source_of_orbits`).
- `Store.record_renamed_catalogue_files()`: a catalogue file renamed by hand
  is found by its SHA-256 and recorded under its new name, with the
  provenance of the earlier entry. `Store.retire_missing_catalogue_entry()`.
  `cleanup.refresh_manifest` (also `gaia-io refresh-manifest`) does both
  for a store: renamed files, and parts removed by hand that a stored result
  holds. No data file is touched.
- The manifest entry of a stored query records the number of rows (`rows`)
  and whether the session was anonymous (`anonymous`); a merged result
  records both too.
- `gaia-io status` lists the current catalogue results with their rows, and
  counts every stored source when none is named.
- The release record `DR4` (the public release of 2026-12-02), prepared:
  its schema, release string and DataLink structure are expected values, to
  be confirmed on the release day; it is not the default. A live test of it
  that is skipped before the release moment.
- Two optional keys of a release record, `anonymous_row_limit` and
  `anonymous_time_limit_s` (set for `DR3`: 50 000 rows, 60 s).
- A third place for the settings file: `~/.config/gaia-io/`, for a plain
  install.
- Documents: `docs/catalogue_tables.md` (a whole table, start to read),
  `docs/consumer_calls.md` (the calls a consumer uses); the quickstart has a
  section of its own for public-release tables, parts and clean-up.

- `cleanup` (also `gaia-io cleanup-report`): the stored files of a store
  that may be removed, with size and reason (replaced by a later file;
  a part held by a merged result; a part of an unfinished split beside a
  complete result). A file is listed only when its checksum is the
  recorded one. It warns of a current result whose file is missing or
  changed. It removes nothing.
- `parts.query_in_parts_to_store` merges by itself when every part is
  stored (`merge=False` turns this off); `read_parts` and `merge_parts`
  take `parts=N` to choose one split when parts of several are stored.
- `Store.release_directory`, `Store.catalogue_directory()`,
  `Store.catalogue_entries()`, `Store.stored_source_ids()`.
- `parts` (also `gaia-io query --parts N`): a query in parts. The query names
  the split with the fields `{part}` and `{parts}`; each part is stored as
  served under `<name>.partKKofNN`; a second run goes on where the first
  stopped; `read_parts` joins the parts in memory; `merge_parts` (and
  `gaia-io merge-parts --name ...`, and `query --parts` when every part is
  stored) stores the joined parts as one result under the name, marked as
  written by gaia-io with the checksum of each part.
- `Store.catalogue_names()`: the names of the current catalogue results.
- The release `DR3`: the public Gaia DR3 archive (`gaiadr3`), for
  catalogue queries with an anonymous session
  (`gio.login(release="DR3", how="anonymous")`, `gaia-io --release DR3
  --login anonymous query ...`). A product fetch or a tidy on it is refused.
- Two keys in a release record: `specifications`, the set of specification
  files the release uses (so the public DR4 can start with the files of the
  pre-release), and `default`, the release used when none is set.
- The failure message of an archive call gives the HTTP status also when the
  error carries it as `code` or as its bare text (a 401 was hidden before).
- `opendata` (also `gio.setup_open_data` and `gaia-io open-data`): the
  open-data examples, set up with one call and no archive account. It
  downloads ESA's public Gaia DR4 pre-release epoch astrometry (12 sources,
  one zip, checksum checked), keeps the zip as served and stores one
  `epoch_astrometry` file per source, written from the rows of that source.
  It then runs the recipes of `specs/opendata.toml`: each reads a text file
  with `read_rv_text` and stores it with `add_rv`. The file is a public one,
  downloaded and checked (the journal table of Gaia-4), or a small text file
  of the package where no public file exists (`opendata_tables/`). A second
  call stores nothing.
- `followup`: a new time reference, `jd_tcb` (a Julian date in TCB, as Gaia
  gives its observation times); astropy changes the scale to TDB.
- `login(how=...)` and `gaia-io --login ...` name the way to log in: `stored`
  (only what is stored; an error if nothing is), `typed` (always a question,
  whatever is stored), `anonymous` (nothing is sent to log in), or `auto`,
  the default: the first of the three that applies.
- An anonymous session. With `auto`, the login is anonymous when nothing is
  stored and it may not ask, when nobody can answer (a notebook that runs
  with nobody at it, a script with no terminal), or when the Enter key alone
  answers the user-name question. `Session.anonymous` says which kind;
  `logout` then sends nothing. A release record has a new key `public`; an
  anonymous login to a release that is not public (`DR4_RC3`) is refused
  before any call.

- `followup` (also `gio.followup`): follow-up radial velocities that the user
  gives. `rv_table` makes the table from arrays (times in BJD_TDB, velocities
  in km/s, one zero point per dataset by default); `read_rv_text` reads it
  from a CSV, whitespace or ECSV file; `add_rv` writes it as one plain ECSV
  file per dataset under `<collection>/followup/<source_id>/`, beside the
  release folders, with the user's file kept as given (no manifest, no
  versions; nothing is overwritten); `get_rv` reads all the dataset files of
  a source as one table; `orblet_inputs` gives the arrays of a fit
  with one zero point per group; `stack_rv_sets` joins several such sets. The
  convention is in `specs/followup_rv.toml`.
- `Store.collection_directory`: the folder that holds the releases of a
  collection.
- `catalogue.fetch_catalogue` (also `gio.fetch_catalogue`): the named
  catalogue queries of a list of sources, in groups. `basic`: `gaia_source`,
  `all_source_flags`, `dr3_neighbourhood`. `sed`:
  `synthetic_photometry_gspc` and, through the DR3 neighbours, the AllWISE
  and 2MASS cross-match rows (DR4_RC3 has no cross-match table of its own).
  The queries are in `specs/catalogue_queries_DR4_RC3.toml`. A query already
  stored with the same text is not sent again. A list of more than 500
  sources is refused.
- Command line: `fetch` stores the `basic` group after the products
  (`--catalogue basic sed` adds a group, `--catalogue none` turns it off);
  a new sub-command `catalogue --groups ...`.
- `Store.current_catalogue_entry(name)`: the current manifest entry of a
  catalogue result.
- `docs/new_target_list.md`: a new target list from text file to tables,
  step by step (fetch, SED rows, status, reading, the DR3 match).

- `fetch.fetch_group` and `batch.fetch_many_grouped`: one archive request for
  one product and a group of sources. The archive serves one table for the
  group; the zip is kept as served and one file per source is written from
  that source's rows. The tables equal those of `fetch`, except the width of
  text columns. The command line takes `fetch --group-size N`.
- `store`: a zip of several sources is kept once, under `_served_groups/`;
  the manifest entry of each source names it and its member
  (`served_member`) and marks the file as written by gaia-io
  (`split_from_group`).

### Changed

- The default release is now `DR4` (its record says `default = true`; the
  record `DR4_RC3` says `false`). A call that names no release reads the
  folder `DR4` of a collection. Stores made on the pre-release server are in
  `DR4_RC3` folders: reach them with `release="DR4_RC3"`, `--release
  DR4_RC3` or `GAIA_IO_RELEASE=DR4_RC3`. Nothing in a data root is moved.
- The record `DR4_RC3` names the release as the pre-release server now
  serves it: `data_release = "Gaia DR4"` and `schema = "gaiadr4"` (they
  were "Gaia DR4_RC3" and `user_dr4rc3`). From 2026-11-30 the server refuses
  the old names with HTTP 500 or 400. The name of the record, its folders
  and its specifications stay `DR4_RC3`; the served table of the checked
  product is identical. `docs/errata.md`, E004.
- `tidy.unpack_per_slot`, `windows.add_windows`, `tidy.convert_per_row` and
  `tidy.convert_per_row_sampled` take the optional keywords `flag_specs`
  (the per-slot shape) and `transit_spec`. The named functions and
  `gio.tidy_product` read both from the specifications. A call without them
  works as before.
- `TidyRecord.decoded_flags` counts the field columns with the bit columns.
- A failed query of an anonymous session with HTTP 500 says that the query
  may need sign-in.
- `gio.query_to_store` reads the served file once, before it stores it, and
  returns that table (the store keeps a byte copy of the file).
- `gaia-io status` prints `sources: N; with no manifest: M` in place of
  `sources with no manifest: M`.
- With no release set, the package uses the release marked `default`
  (`DR4_RC3`); the command line now takes the release of the settings when
  `--release` is not given.
- `login`: a file of account details that is named but does not exist no
  longer stops the login. With a prompt allowed, one line says that the file
  was not found and the login asks; without a prompt, the session is
  anonymous (a public release) or refused (a release that is not public).

- The first design rule now reads "gaia-io returns what was measured: the
  Gaia products, and follow-up measurements that the user gives".
- `products`: a product can be marked `optional` in `specs/products.toml`.
  The word `all` on the command line no longer includes an optional product;
  name it to fetch it (`--products all mcmc_gsp_phot`). `mcmc_gsp_phot` is
  optional: its request for a group of sources is very slow.
  `products.default_product_names()` lists the products that `all` stands for.

### Fixed

- `login` now checks that the session is signed in. astroquery returns
  from a refused login with no error, and the session would run as an
  anonymous user (at most 50,000 rows per query, no error). `login` reads
  the client's signed-in flag and raises `ArchiveError` with a fixed
  message that holds no user name, no password and no server text.
- `--sources-file` with a wrong path printed a Python traceback. It now
  prints one line, `gaia-io: the sources file cannot be read (...): <path>`,
  with return code 2, before any login.
- The parts of two different queries were joined (GitHub issue 1). After a
  run in parts of another query under the same name that stopped before
  its last part, `parts.read_parts`, `parts.merge_parts` and `gaia-io
  merge-parts` joined new parts with old ones. Each part now records the
  template of its query (`adql_template`: the text with `{part}` and
  `{parts}` left as fields), and parts whose templates differ are refused.
  The earlier merged result stays as it was. Parts stored before this fix
  are read as before when all of them lack the template.
- `gio.query` failed on a column of text arrays, such as
  `nss_two_body_orbit.original_solution_types` (GitHub issue 3; erratum
  E002), with the message "archive call failed: E01". It now reads the
  served file with `votable.read_votable`, as `gio.query_to_store` does, so
  the two return the same table. This changes the column names of
  `gio.query`: they are lower case, as for a stored result.
- `gaia-io merge-parts` could not merge when parts of two splits were stored
  (GitHub issue 2; `query --parts N` itself merges the right split since
  the change above). It takes `--parts N` now, and the message names it.
- `gio.fetch_table` returned any result stored under the name of the query
  as "already stored". A result that another query text stored under that
  name is now refused, with a message that names `refresh`.
- A query result that the archive cut at its row limit (`QUERY_STATUS
  OVERFLOW`; 50 000 rows for an anonymous user of the public archive) was
  stored and reported as complete. Now `query` and `query_to_store` raise
  and store nothing, and `get_catalogue` refuses a cut file already stored.
- The commit hook `tools/git-hooks/pre-commit` failed with a syntax error on
  the `/bin/sh` of macOS and refused every commit.

## 0.1.0 - 2026-11-22

### Added

- `session`: log in to the archive from the environment, a credentials file
  or a prompt; every archive call is guarded so that no account text is shown.
- `settings`: the data root, release and credentials file of one machine.
- `products`: the registry of DR4 products and releases, read from
  specification tables.
- `fetch`: `fetch`, `query`, `query_to_store` and `available`.
- `batch`: `fetch_many`, a loop over sources and products with a report.
- `store`: the file as served, a manifest per source, no overwrite, no
  delete.
- `tidy`: archive table to clean arrays; adds columns, never replaces.
- `windows`: the 2-D pixel windows of the epoch-image product.
- `mask`: named quality presets, applied only on request, with a report.
- `combine`: one value per transit, with two errors and a report.
- `units`, `fitsread`, `votable`: unit conversion with astropy, a FITS reader
  that decodes logical lists, a VOTable reader.
- `columns`, `flagbits`, `grids`, `codes`: the readers of the column, flag,
  grid and code specifications.
- `cli`: the `gaia-io` command with `fetch`, `status` and `query`.
- `api`: the front door (`login`, `open_store`, `release_name`,
  `tidy_product`) that fills in the settings.
- Specification files for release `DR4_RC3` under `src/gaia_io/specs/`.
- Five example scripts and a notebook builder, `docs/quickstart.md`, and
  `tools/build_api_docs.py`, which writes `docs/api.md`.
- A pre-commit hook in `tools/git-hooks/` that refuses data files, secrets
  and large files.

### Known limits

- The folder tree of the store is a first version (`docs/data_tree.md`).
- Five products have no stored example yet, so they have no column
  specification: bright-star and crowded-field astrometry and photometry,
  double-lined radial velocities, XP spectra of solar-system objects, and
  lens components.
- The two FITS-only image products, `crowded_field_image` and
  `residual_image`, are in the registry, but `fetch` does not handle them
  yet.
- Nine products are tidied without any unit conversion yet.
- The release record is the pre-release server, `DR4_RC3`. The public release
  of 2026-12-02 needs a new record.
- Open: whether the RVS wavelengths are in air or in vacuum, and whether
  `obs_time_rv` includes the barycentric correction (`docs/errata.md`).
