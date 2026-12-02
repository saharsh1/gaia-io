# The data tree (a first version)

The data root is set once per machine (`gaia_io.example.toml`). What sits
under it is defined in one place in `store.py`, so the tree can change
without touching any caller. A temporary root is in use while the package
is set up.

**The tree drawn below IS what `store.py` implements today.** It is a first
version. The points to decide at the end are still open.

## The tree today

```
<data_root>/
  <collection>/                 e.g. public_prerelease, or a name you choose
    <release>/                  e.g. DR4
      <source_id>/
        manifest.json           one entry per fetch: time, checksum, size,
                                provenance; the reason for an absent product
        <product>.fits          the file as served, e.g. epoch_astrometry.fits
        <product>.<stamp>.fits  a later download of the same product, kept
                                beside the first (stamp: YYYYMMDDTHHMMSSZ)
        <product>/
          <transit_id>.fits     one file per transit, for products keyed so
        _served/
          <zip file name>       the archive's zip, as served
      _served_groups/
        <zip file name>         the zip of a grouped fetch, as served: one
                                table with the rows of several sources. Kept
                                once. The <product>.fits of each source is
                                then written by gaia-io from that source's
                                rows, and its manifest entry names the zip,
                                the member, and "split_from_group": true
      catalogue/
        manifest.json           one entry per stored query: name, file, format,
                                checksum, provenance (including the query text)
        <name>.vot              a query result, a VOTable as served
        <name>.fits             a FITS catalogue file
    followup/                   follow-up RVs that you give; no release, no manifest
      <source_id>/
        rv/<dataset>.ecsv       one file per dataset, plain text (ECSV)
        original/<dataset>/
          <file>                your file, as given
```

Rules the store follows:

- What the archive served is kept, with no conversion: the product file of
  a one-source fetch, or the zip of a grouped fetch. A product file that
  gaia-io wrote from a group table is marked in the manifest.
- The folder `followup/` is not part of the store of served products. It
  holds data that you give, one file per dataset; every file there counts,
  and none is versioned. `gaia_io.followup` writes a new file and never
  changes or removes one.
- Nothing is overwritten or deleted. The store has no delete function.
- The newest manifest entry of a product (and transit) is marked `current`.
- The store refuses a data root inside a git work tree that does not ignore it.

## Points to decide

1. **Collections.** A top level that separates public sources from private
   targets, so that sharing the public set can never carry a private file.
   Fixed names, or free names chosen per project? Today they are free names.
2. **Release above or below the source.** Above (as drawn) keeps a release
   together and makes "delete nothing, add the new release beside it"
   natural. Below keeps everything about one source together.
3. **A second download of the same product.** Today it is kept beside the
   first with a time stamp (`epoch_astrometry.20261202T000000Z.fits`), and
   the manifest names the current one. Is that the form to keep?
4. **Tidy products.** Today they are rebuilt on request and not stored. The
   alternative is a `tidy/` folder beside the served files (with the tidy
   record).
5. **Where the root lives** on each machine, and whether it is backed up.
