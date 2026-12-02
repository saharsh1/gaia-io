# Errata: where the Gaia documentation and the data disagree

One dated entry per case. A specification line that departs from the
documentation points to its entry here. An entry is closed when a later
documentation issue corrects the point. The table also records reader
limitations when they change how a column is read.

| Id | Date | Product, column | The documentation says | The data or the archive shows | Evidence | Decision |
|---|---|---|---|---|---|---|
| E001 | 2026-11-21 | DataLink, `data_structure` | The data structures are called `RAW` and `INDIVIDUAL` (access tutorial) | The pre-release server refuses `RAW` ("deprecated - use 'DATAMODEL_GAIA' instead") | A fetch of a public source on 2026-11-21 | The release record carries `DATAMODEL_GAIA` |
| E002 | 2026-11-21 | `nss_two_body_orbit.original_solution_types` | "string[3] array" (draft data model, p. 813) | The archive serves a VOTable field `arraysize="50x*"` `datatype="char"`, which is valid; astropy cannot read text arrays and stops with error `E01` | A query for public sources on 2026-11-21 | A reader limitation, not a documentation or archive error. The served file is kept unchanged; `gaia_io.votable.read_votable` reads the column as one text value per row and adds a note to the table's metadata |
| E003 | 2026-11-29 | All epoch tables, `transit_id` (field of view) | Field-of-view = `1 + (transit_id >> 15) & 0x03` (draft data model, p. 199; the same text in every table with `transit_id`). With the precedence of C, Java and Python this is `(1 + (transit_id >> 15)) & 0x03` | The intended reading is `1 + ((transit_id >> 15) & 0x03)`: 1 = preceding, 2 = following. The two readings agree for bit values 0 to 2 and differ only for 3 (0 against 4). On the stored data the two bits are 0 or 1 on every line, so the stored data cannot tell the readings apart | The bits agree with the field of view from the 106.5-minute pairing of transit times on 6 030 of 6 030 labelled windows of the twelve public pre-release sources (`tests/PUBLIC_SOURCES.md`; 2026-11-29) | `specs/transit_id_DR4_RC3.toml` writes the inner parentheses, and with `allowed = [1, 2]` any other value is masked in the tidy table and counted in the tidy record |
| E004 | 2026-11-30 | The pre-release server, release name and schema | The pre-release content is `Gaia DR4_RC3` in the schema `user_dr4rc3` (the names the server served until 2026-11-29) | From 2026-11-30 the server has no schema `user_dr4rc3` and answers a product request for `Gaia DR4_RC3` with HTTP 500, a query with HTTP 500 or 400. It serves a schema `gaiadr4` and the release name `Gaia DR4` | A fetch on 2026-11-30: `epoch_astrometry` of Gaia BH3 under `Gaia DR4` with `DATAMODEL_GAIA` is identical to the copy stored under the old name (77 lines, 37 columns, 2 849 cells). With `DATAMODEL_STANDARD` four columns are missing (`solution_id`, `source_id`, `ra0`, `dec0`) | The record `release_DR4_RC3.toml` carries `Gaia DR4` and `gaiadr4`; its own name and its folders stay `DR4_RC3`. A server change, not a documentation error |

Open questions that are not yet errata (the draft does not settle them;
check against the formal documentation of 2026-12-02):

- whether `obs_time_rv` of the RVS tables already includes the correction
  to the barycentre (the draft states both);
- whether the wavelengths of the RVS epoch spectra are in air or in vacuum.
