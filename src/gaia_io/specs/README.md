# Specifications

Every fact about the Gaia data model that the code needs is a line in a
table here. The code reads these tables; it holds no such fact itself.

- `release_<name>.toml`: one per archive release (servers, release string,
  TAP schema, DataLink structure; `public`: `true` if anyone may read
  the release, `false` if it needs an archive account; `specifications`: the
  set of specification files the release uses, the `<set>` of the folder
  and file names below, or `""` for a release whose products are not
  described (`DR3`: catalogue queries only); `default`: `true` for the one
  release used when none is set; `anonymous_row_limit` and
  `anonymous_time_limit_s`: the limits of the archive for an anonymous user,
  which may be left out, and then count as 0, "not stated").
  `release_DR4.toml` is the public release of 2026-12-02: its schema is
  confirmed, and its two lines marked "expected" (used by product requests)
  are not confirmed yet.
- `table_queries_<release>.toml`: the named queries for whole catalogue
  tables (`gaia_io.tables`, `gio.fetch_table`). One `[[query]]` table per
  query, written in pieces (`columns`, `from`, `where`, `split_column`), so
  that the count of the rows, the whole query and one part come from one
  source; `needs_sign_in` says that an anonymous session is refused. The
  file is named by the release, not by the set: a query names tables of one
  archive schema.
- `opendata.toml`: the open-data examples (the public file of the epoch
  astrometry and the recipes of the follow-up RV tables).
  `gaia_io.opendata` reads it.
- `products.toml`: the registry, one `[[product]]` table per product
  (retrieval type, key, the catalogue rule that says a source has it, and
  `optional`: `true` leaves the product out of the word `all` on the command
  line, so it is fetched only when it is named).
- `catalogue_queries_<set>.toml`: the named catalogue queries of a
  release (name, group, kind of id, ADQL text), the default groups, and the
  stored result the DR3 ids are read from. `gaia_io.catalogue` reads it.
- `followup_rv.toml`: the follow-up RV table of gaia-io. It is not a Gaia
  product and belongs to no release (an exception to rule 1 below): its
  columns and units, its metadata keys, the accepted time references and
  time formats, the plausible time range, and the folder names.
  `gaia_io.followup` reads it.
- `columns_<set>/<product>.toml`: one per product and release, one line
  per column (written from the stored files; see below).

- `masks_<set>/<product>.toml`: named quality masks (see the end of this
  file).
- `transit_id_<set>.toml`: the parts of the transit identifier and the
  products whose tidy table gets them (see "Transit identifier" below).

A column file starts with `product`, `release`, `generated_from_sources`
(how many stored files were read) and `generated_utc`. Then one column line:

```toml
[[column]]
name = "obs_time_tcb"
position = 7                 # 1-based position in the file
unit_in_file = "ns"          # the TUNITn text of the FITS header, "" if none
element_type = "int64"       # numpy dtype name of one element
cell = "array"               # "scalar" | "array" | "text"
length_min = 10              # cell = "array": fewest and most elements in one
length_max = 10              #   cell over all rows read; else 0
# --- filled by hand later; the tool writes them empty and keeps them on a rerun ---
kind = ""                    # "" | "per_transit" | "per_ccd" | "per_sample" | "other"
unit = ""                    # the unit the documentation gives (astropy unit string)
meaning = ""
page = ""
tidy_name = ""               # name of the column that tidy adds, if any
tidy_unit = ""               # its unit
erratum = ""                 # id of an entry in docs/errata.md, if any
```

The first seven keys are facts read from stored files by
`tools/snapshot_schema.py`; the last seven are written by hand.

Rules:

1. A specification belongs to a release. When the formal DR4 documentation
   replaces the draft, a new set is written and the two are compared.
2. A unit, a zero point, a flag bit or a server option is written once,
   here, and never in the code.
3. When the documentation is wrong, the line carries what the data show,
   and `erratum` points to the entry that says why.

## Flag bits

`flags_<set>/<product>.toml` says what each bit of a bit-mask column
means. Tidy reads it and adds one boolean column per listed bit.

```toml
product = "epoch_rv_single"
release = "DR4_RC3"

[[flag]]
column = "rv_invalid_reason"   # the bit-mask column
prefix = "rv_invalid"          # tidy adds <prefix>_<name>, and <prefix>_unknown_bit
bit_offset = 0                 # 0: bit n has the value 2**n; 1: it has the value 2**(n-1)
page = "DR4-draft data model, pp. 975-977"

[[flag.bit]]
bit = 1                        # the number the documentation gives
name = "hot_star"              # snake_case, unique in the flag
meaning = "Hot star."
```

A bit that is set but not listed sets `<prefix>_unknown_bit`; the value is
never dropped. A bit number minus `bit_offset` must lie in 0..63.

Two optional keys of a `[[flag]]`:

```toml
value_bits = 8                 # width of the value in the data model (default 64)

[[flag.field]]                 # a group of bits read as one unsigned number
name = "number"                # tidy adds the integer column <prefix>_<name>
lowest_bit = 0                 # the lowest bit has the value 2**lowest_bit
bit_count = 4
meaning = "..."
```

`value_bits` reads a stored number as its lowest `value_bits` bits. A byte
stored sign-extended in a wider integer (0xD0 as -48) then decodes as the
byte. A stored number that no value of that width gives sets
`<prefix>_unknown_bit`. A field may not share a bit with a listed bit or with
another field, and must lie inside `value_bits`. In the per-slot shape
(epoch astrometry, epoch images) a per-CCD flag column is decoded line by
line.

## Transit identifier

`transit_id_<set>.toml` says how `transit_id` is decoded. Tidy adds one
int64 column per part to the products listed in `products`.

```toml
release = "DR4_RC3"
column = "transit_id"
page = "..."
erratum = "E003"               # id in docs/errata.md, "" if none
products = ["epoch_astrometry", "epoch_image"]

[[part]]
added_column = "transit_id_field_of_view"
shift = 15                     # the part is offset + scale * ((transit_id >> shift) & mask)
mask = 0x03
scale = 1
offset = 1
unit = ""                      # astropy unit string, "" if none
allowed = [1, 2]               # [] = any value; another value is masked and counted
meaning = "..."
```

The shift and mask are taken on the unsigned 64-bit value. The largest value
of a part must fit in int64. A masked identifier gives a masked value in
every part. A value outside `allowed` is masked in its part only; the tidy
record counts those lines (`transit_id_not_allowed`), and the call goes on.

## Grid file

`grids_<set>/<product>.toml` gives the coordinate of each sample of a
sampled column (a column with one value per sample in each cell). The
coordinate is not in the archive file; the documentation gives it as a rule.
Tidy adds one 2-D column of shape (rows, count) per grid.

```toml
product = "epoch_spectrum_rvs"
release = "DR4_RC3"

[[grid]]
name = "wavelength"            # the column that tidy adds
for_columns = ["flux", "flux_error"]   # the sampled columns the grid belongs to
start = 846.0                  # coordinate of sample 0
step = 0.025                   # sample i is at start + i * step
count = 961                    # samples in one cell
unit = "nm"                    # astropy unit string
medium = ""                    # "air" | "vacuum" | "" (not stated by the documentation)
meaning = "..."
page = "..."
```

`count` must be at least 1 and `step` must not be 0. A cell that does not hold
exactly `count` samples stops the tidy call.

## Code file

`codes_<set>/<product>.toml` says what each value of a coded column
(a small integer) means. Tidy adds one text column with the name of each code.

```toml
product = "epoch_spectrum_rvs"
release = "DR4_RC3"

[[code]]
column = "normalisation_method"            # the coded column
added_column = "normalisation_method_name" # the text column that tidy adds
page = "..."

[[code.value]]
value = 3                      # unique in the code
name = "divided_by_median"     # snake_case, unique in the code
meaning = "..."
```

A value that is not listed gets the name `unknown`; a masked value gets
`masked`. The value is never dropped.

## Window layout

`windows_<set>/<product>.toml` says how the pixel windows of the
epoch-image product are cut from its flat sample lists. `gaia_io.windows` reads
it and adds one 2-D window per (transit, detector slot).

```toml
product = "epoch_image"
release = "DR4_RC3"
added_column = "window"          # name of the column that holds the windows
size_along_column = "n_samp_al"  # samples along scan per slot (10 values per row)
size_across_column = "n_samp_ac" # samples across scan per slot
page = "DR4-draft data model, pp. 207-208, 216"

[[samples]]
column = "af19_samples"          # flat list that holds the windows of the slots below
slots = [1, 2, 3, 4, 5, 6, 7, 8, 9]   # consecutive in this list, in this order
```

Every slot must be listed exactly once over all `[[samples]]` entries. A window
has `size_along * size_across` samples, stored along-scan line by line.

An optional `[truncation]` table adds a warning column; it cuts nothing:

```toml
[truncation]
column = "shape_af"              # per transit, one value per along-scan sample; empty if it does not apply
full_value = 11                  # the value of a full sample
slots = [2, 3, 4, 5, 6, 7, 8, 9] # the slots that the column describes
added_column = "window_truncated"
page = "DR4-draft data model, pp. 202-203"
```

The added column is true on a line whose slot is listed, whose window is not
empty, and whose transit has at least one value other than `full_value`. The
tidy record counts those lines (`truncated_windows`).

## Mask presets

`masks_<set>/<product>.toml` holds named quality masks. A file has
`product`, `release` and one or more presets; a preset is an ordered list of
rules. The code applies a preset only when the caller asks, and never changes
the table.

```toml
[[preset]]
name = "as_gaia_orbits"
description = "..."

[[preset.rule]]
name = "used_by_agis"
function = "is_set"          # is_finite | is_set | is_positive | absolute_below | not_equal | equal
columns = ["used_by_agis_al"]  # one column; is_finite takes one or more
value = 0.0                  # bound (absolute_below) or number (equal, not_equal); else write 0.0
reason = "..."
page = "..."                 # documentation page, "" if none
```

Rule names are unique inside a preset; preset names are unique in a file.
The columns are those of the tidy table, plus `transit_index` and `ccd_index`.
