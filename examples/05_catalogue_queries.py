"""Example 5: catalogue tables and queries.

This tutorial reads two stored catalogue tables of the twelve public
sources, and shows how a query is sent to the archive and stored.
"""

# %%
import gaia_io as gio

# RUN_LIVE decides whether this script may contact the Gaia archive.
# False (the default): nothing leaves your computer, and the script reads
# only data that are already in the store.
# True: the cell under "if RUN_LIVE:" logs in and sends one query.
RUN_LIVE = False

SOURCE_ID = 4318465066420528000  # Gaia BH3, a public source

# %% [markdown]
# # Example 5: catalogue queries
#
# Besides the per-source products, the store can hold catalogue tables.
# A catalogue table has one row per source.
# It comes from a query to the archive, written in ADQL
# (a database language like SQL).
#
# **Step 1. Open the store and read the `gaia_source_public12` table.**
# It holds the main Gaia columns for the twelve sources of the public
# pre-release.
# It is a table of 123 columns.
# The column names are in lower case.

# %%
store = gio.open_store("public_prerelease")
source_table = store.get_catalogue("gaia_source_public12")
print("sources:", len(source_table))

# %% [markdown]
# **Step 2. Print the G magnitude and the reference epoch.**
# `phot_g_mean_mag` is the mean brightness in Gaia's G band, in magnitudes.
# A larger number means a fainter star.
# `ref_epoch` is the epoch to which the position and motion refer, in years.
# The next cell prints one line per source.

# %%
magnitude_unit = source_table["phot_g_mean_mag"].unit
epoch_unit = source_table["ref_epoch"].unit
print("source_id | G magnitude (", magnitude_unit, ") | reference epoch (", epoch_unit, ")")
for row in source_table:
    print(row["source_id"], "|", float(row["phot_g_mean_mag"]), "|", float(row["ref_epoch"]))

# %% [markdown]
# **Step 3. Read the flags table.**
# `all_source_flags_public12` tells, for each source, which products exist.
# A true value means that the archive has that product for that source.
#
# - `has_epoch_astrometry`: epoch astrometry (example 2).
# - `has_epoch_rv`: epoch radial velocities (example 3).
# - `has_epoch_image`: epoch image windows (example 4).
# - `non_single_star`: the archive solved the source as a binary or multiple.

# %%
flags_table = store.get_catalogue("all_source_flags_public12")
print("source_id | astrometry | rv | image | non_single_star")
for row in flags_table:
    print(
        row["source_id"],
        "|",
        row["has_epoch_astrometry"],
        "|",
        row["has_epoch_rv"],
        "|",
        row["has_epoch_image"],
        "|",
        row["non_single_star"],
    )

# %% [markdown]
# **Step 4. How a query is written.**
# `query` and `query_to_store` take ADQL text with two kinds of placeholder:
#
# - `{schema}` is replaced by the name of the release's table folder.
#   The release is chosen once in the settings.
#   Your text then works for any release without edits.
# - `{ids}` is replaced by the value you pass under the keyword `ids`.
#   Any other name in braces works the same way.
#
# Only numbers and lists of integers are accepted as such values.
# Text is refused.
# This keeps a stray quote or a semicolon from changing the query.
# Source identifiers are integers, so they fit.
#
# `query_to_store` sends the query, then keeps the answer in the store.
# The answer is stored as the VOTable that the archive served.
# A VOTable is the standard XML table format of astronomy.
# Nothing is converted on the way in.
# The third argument is the name under which the result is stored.
# Read it later with `store.get_catalogue(name)`.
#
# The cell below runs only if you set `RUN_LIVE = True` in the first cell.
# It needs an archive account.
# It asks for two columns of one source.

# %%
if RUN_LIVE:
    session = gio.login()
    source_ids = [SOURCE_ID]
    sql = "SELECT source_id, ref_epoch FROM {schema}.gaia_source WHERE source_id IN {ids}"
    result = gio.query_to_store(sql, session, store, "my_query_name", ids=source_ids)
    print(result)
    gio.logout(session)
