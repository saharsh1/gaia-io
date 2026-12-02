# Examples

Five short tutorials. Each is a Python file in "percent" format: `# %%` marks
a code cell and `# %% [markdown]` a text cell. The `.py` files are the source.

| File | What it shows |
|---|---|
| `01_fetch_and_store.py` | What the store holds for one source: the manifest, one entry, one table. |
| `02_epoch_astrometry.py` | Archive table to arrays: tidy, count slots, masks, combine per transit. |
| `03_radial_velocities_and_spectra.py` | Radial velocities and RVS spectra: tidy, count, plot. |
| `04_image_windows.py` | The 2-D pixel windows and their along-scan profile. |
| `05_catalogue_queries.py` | Stored catalogue tables and how a query is written. |

They use public data only (Gaia BH3 and the other public pre-release
sources of `tests/PUBLIC_SOURCES.md`). By default they run offline: they read
a collection named `public_prerelease` from your store. Every cell that
contacts the archive sits under `if RUN_LIVE:`, and `RUN_LIVE` is `False` in
the first code cell. Set it to `True` only if you have an archive account.

## Before you run one: the collection

The tutorials do not create their collection. There are two ways to have
one.

**With no archive account: `open_prerelease`.** One call downloads ESA's
public pre-release epoch astrometry of the same sources (quickstart,
section 12):

```bash
gaia-io --collection open_prerelease open-data
```

Then change the collection name in the tutorial, in the line
`store = gio.open_store("public_prerelease")`, to `"open_prerelease"`. This
serves tutorial 02 (epoch astrometry) and the manifest part of tutorial 01.
Tutorials 03, 04 and 05 need products and catalogue rows from the archive.

**From the public archive: `public_prerelease`.** Gaia DR4 is public since
2026-12-02, and no account is needed. One command fetches every product of
the example sources, and the basic catalogue rows, into the collection that
the tutorials name. Write the identifiers of `tests/PUBLIC_SOURCES.md` into
a text file, one per line, and run:

```bash
gaia-io --collection public_prerelease --login anonymous fetch --sources-file public_sources.txt --products all --group-size 12
```

Product requests on the public archive are not confirmed yet (quickstart,
section 10, "The public DR4").

Tutorial 05 reads two catalogue results under earlier names,
`gaia_source_public12` and `all_source_flags_public12`. The command above
stores the same rows under the names `gaia_source` and `all_source_flags`:
change the two names in the tutorial to read them.

## Run one as a script

    pip install -e ".[examples]"
    python examples/02_epoch_astrometry.py

Set `GAIA_IO_EXAMPLES_NO_DISPLAY=1` to draw without opening windows.

## Build and open the notebooks

    python tools/build_notebooks.py
    jupyter lab examples/notebooks

The notebooks are written to `examples/notebooks/`. They hold no outputs;
run the cells to fill them. Jupyter itself is not installed by the
`examples` extra.
