"""Example 1: what the store holds for one source.

This tutorial opens the local store, lists what it holds for one source,
and reads one table.  The last part (switched off by default) shows how the
data got into the store in the first place.

The source is Gaia BH3, a published black-hole binary (Panuzzo et al. 2024).
"""

# %%
import gaia_io as gio

# RUN_LIVE decides whether this script may contact the Gaia archive.
# False (the default): nothing leaves your computer, and the script reads
# only data that are already in the store.
# True: the cells under "if RUN_LIVE:" log in to the archive and download.
RUN_LIVE = False

SOURCE_ID = 4318465066420528000  # Gaia BH3, a public source

# %% [markdown]
# # Example 1: what the store holds for one source
#
# `gaia-io` keeps every file it downloads in a folder called the store.
# This example shows what is in the store for one source.
#
# The source is Gaia BH3, a published black-hole binary.
# Its Gaia DR4 `source_id` is the long number in the first cell.
#
# The switch `RUN_LIVE` is set to `False` in the first cell.
# While it is `False`, no cell contacts the archive.
# Everything here is read from files on your disk.
#
# **Step 1. Open the store.**
# `open_store` takes the name of a collection (a folder of sources).
# The data folder and the release come from the settings of this machine.
# The release is the Gaia data release, for example `DR4`.

# %%
store = gio.open_store("public_prerelease")
release = gio.release_name()
print("release:", release)

# %% [markdown]
# **Step 2. Read the manifest of the source.**
# Every source has a small text file, the manifest.
# It lists every fetch that was ever done for that source.
# One fetch is one entry.
# If a product was fetched twice, there are two entries.
# The entry marked `current` is the newest.
#
# The next cell prints one line per current entry: the product name,
# and whether the archive had it (`present`) or not (`absent`).
# For an absent product the entry also holds the reason.

# %%
manifest = store.manifest(SOURCE_ID)
entries = manifest["entries"]
print("entries in the manifest:", len(entries))

current_entries = []
for entry in entries:
    if entry["current"]:
        current_entries.append(entry)

for entry in current_entries:
    line = entry["product"] + ": " + entry["status"]
    if entry["status"] == "absent":
        line = line + " (reason: " + str(entry["reason"]) + ")"
    print(line)

# %% [markdown]
# **Step 3. Look at one entry in full.**
# `current_entry` returns the current entry of one product.
# Its fields are:
#
# - `status`: `present` (a file is stored) or `absent` (the archive has none).
# - `file`: the name of the stored file, relative to the folder of the source.
# - `sha256`: a checksum of the file, a long text computed from every byte.
#   If one byte of the file changes, the checksum changes.
#   You can use it to prove that the file is the one that was downloaded.
# - `fetched_utc`: the date and time of the download (UTC).
# - `provenance`: a dictionary that says where the file came from
#   (for example the release and the version of `gaia-io`).

# %%
epoch_entry = store.current_entry("epoch_astrometry", SOURCE_ID)
print("status:", epoch_entry["status"])
print("file:", epoch_entry["file"])
print("sha256:", epoch_entry["sha256"])
print("fetched (UTC):", epoch_entry["fetched_utc"])
print("provenance:", epoch_entry["provenance"])

# %% [markdown]
# **Step 4. Read one table.**
# `store.get` returns the table of one product for one source.
# It returns one of three things:
#
# - an astropy `Table`, if the file is in the store;
# - `gio.Absent`, if the archive has no such product for this source;
# - `None`, if nobody ever fetched it.
#
# The table is exactly what the archive served.
# `gaia-io` keeps the file as the archive served it.
# It does not convert units, does not drop columns, and does not fill gaps.
# That makes the file a safe record: any later choice (a mask, a unit
# conversion) is made on a copy and can be redone.
# You will meet those choices in example 2.

# %%
table = store.get("epoch_astrometry", SOURCE_ID)
if isinstance(table, gio.Absent):
    print("the archive has no such product:", table.reason)
elif table is None:
    print("this product was never fetched")
else:
    print("rows (one row is one transit):", len(table))
    print("first column names:")
    first_names = table.colnames[:8]
    for name in first_names:
        print("   ", name)

# %% [markdown]
# **Step 5 (live only). Download one source and two products.**
# The cell below runs only if you set `RUN_LIVE = True` in the first cell.
# It needs an archive account.
# It does five things:
#
# 1. `login` opens an archive session.
# 2. `available` asks the archive which of your sources have epoch data.
# 3. `fetch_many` downloads one source and two products into the store.
#    It prints a count of what happened.
# 4. It also prints the failures, grouped by cause.
# 5. `logout` closes the session.
#
# Run it a second time and it downloads nothing.
# `fetch_many` looks in the manifest first.
# A product that is already in the store is skipped.
# Nothing in the store is ever overwritten or deleted.

# %%
if RUN_LIVE:
    session = gio.login()
    has = gio.available([SOURCE_ID], session)
    print("available:", has)
    report = gio.fetch_many([SOURCE_ID], ["epoch_astrometry", "epoch_rv_single"], session, store)
    print("counts:", report.counts())
    print("failures by cause:", report.failures_by_cause())
    gio.logout(session)
