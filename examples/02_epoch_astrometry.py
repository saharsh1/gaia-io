"""Example 2: epoch astrometry, from the archive table to arrays.

This tutorial turns the table the archive served into tidy arrays, chooses
which measurements to keep, and combines the measurements of each transit.

The source is Gaia BH3, a published black-hole binary (Panuzzo et al. 2024).
"""

# %%
import os

import matplotlib

if os.environ.get("GAIA_IO_EXAMPLES_NO_DISPLAY") == "1":
    matplotlib.use("Agg")  # the reviewer's test run: draw without a screen
import matplotlib.pyplot as plt
import numpy

import gaia_io as gio

# RUN_LIVE decides whether this script may contact the Gaia archive.
# False (the default): nothing leaves your computer.
# This example has no live part; the switch is here for uniformity.
RUN_LIVE = False

SOURCE_ID = 4318465066420528000  # Gaia BH3, a public source


def plain_values(table, column_name):
    """Return one column as a plain numpy array, without units.

    Inputs: an astropy table and a column name.
    Returns: a numpy array with one entry per line of the table.
    """
    column = table[column_name]
    values = getattr(column, "value", column)
    return numpy.asarray(values)


# %% [markdown]
# # Example 2: epoch astrometry
#
# Gaia sees a star many times.
# One passage of the star across Gaia's focal plane is a **transit**.
# During one transit, ten detectors measure the star one after another.
# One detector is a **CCD**.
# The first one is the Sky Mapper (index 0).
# The next nine are the astrometric CCDs AF1 to AF9 (indices 1 to 9).
# Each CCD measures the position of the star along the scan.
# **Along scan** is the direction in which Gaia measures precisely.
#
# **Step 1. Open the store and read the table.**
# The table is what the archive served.
# It has one row per transit.
# The ten per-CCD values of a transit sit inside one row, as lists.

# %%
store = gio.open_store("public_prerelease")
release = gio.release_name()
table = store.get("epoch_astrometry", SOURCE_ID)
print("rows in the archive table (one row is one transit):", len(table))

# %% [markdown]
# **Step 2. Tidy the table.**
# `tidy_product` unpacks each row into ten lines, one per (transit, CCD).
# It also converts units and adds helper columns:
# `transit_index`, `ccd_index`, and a `time` and `scan_angle` with units.
# It does not remove any measurement.
# It returns the tidy table and a record of what it did.
# What this step keeps: every measurement, including empty ones.
# What it loses: nothing.
# The per-transit lists are now spread over lines.
#
# The record says how many rows went in, how many lines came out,
# and which unit conversions were made.

# %%
tidy_table, record = gio.tidy_product("epoch_astrometry", table)
print("rows in:", record.rows_in)
print("slots per row:", record.slots_per_row)
print("lines out:", record.lines_out)
print("conversions (column, from, to, new column):")
for conversion in record.conversions:
    print("   ", conversion)

# %% [markdown]
# **Step 3. Count the kinds of line.**
# Each transit has 10 lines: one for the Sky Mapper (`ccd_index` 0)
# and nine for the astrometric CCDs, AF1 to AF9 (`ccd_index` 1 to 9).
# The Sky Mapper only detects the star. Its position is never used for
# astrometry, so we set its lines apart first.
# Every astrometric line is then one of three kinds:
#
# 1. Measured and used: the CCD gave a position,
#    and the Gaia solution used it (`used_by_agis_al` is true).
# 2. Measured and not used: the CCD gave a position,
#    but the Gaia solution did not use it.
#    Why it did not is not documented. Whether to keep these is your choice
#    (Step 5).
# 3. Empty: the CCD gave no position (the position is NaN, "not a number").
#    These lines have no scan angle either.

# %%
position = plain_values(tidy_table, "centroid_pos_al")
used_by_gaia = plain_values(tidy_table, "used_by_agis_al").astype(bool)
ccd_index = plain_values(tidy_table, "ccd_index")
is_sky_mapper = ccd_index == 0
is_astrometric = ~is_sky_mapper
is_measured = is_astrometric & numpy.isfinite(position)
is_measured_and_used = is_measured & used_by_gaia
is_measured_not_used = is_measured & ~used_by_gaia
is_empty = is_astrometric & ~numpy.isfinite(position)

print("lines in total:", len(position))
print("Sky Mapper lines (set apart):", int(is_sky_mapper.sum()))
print("astrometric lines:", int(is_astrometric.sum()))
print("  measured and used:", int(is_measured_and_used.sum()))
print("  measured and not used:", int(is_measured_not_used.sum()))
print("  empty:", int(is_empty.sum()))

# %% [markdown]
# **Step 4. Plot the measured positions against time.**
# Each point is one CCD measurement.
# The vertical axis is the along-scan position in milli-arcseconds (mas).
# The horizontal axis is the time in days since J2010.0 (TCB time scale).
# Circles were used by the Gaia solution.
# Crosses were not.
# Caption: the along-scan direction changes from transit to transit,
# so the points do not form a smooth curve.
# Up to nine points sit close together at each transit, one per astrometric CCD.

# %%
time_days = plain_values(tidy_table, "time")

plt.figure()
plt.plot(
    time_days[is_measured_and_used],
    position[is_measured_and_used],
    "o",
    label="used by the Gaia solution",
)
plt.plot(
    time_days[is_measured_not_used],
    position[is_measured_not_used],
    "x",
    label="not used",
)
plt.xlabel("time (days since J2010.0, TCB)")
plt.ylabel("along-scan position (mas)")
plt.legend()
plt.show()

# %% [markdown]
# **Step 5. Choose which measurements to keep.**
# A preset is a named rule that gives a yes or no for every line.
# `apply_preset` returns `keep` (one true or false per line) and a report.
# It does not change the table.
# Two presets exist for this product:
#
# - `all_valid_measurements`: keep every measurement that exists.
#   It drops only the empty lines.
# - `as_gaia_orbits`: also drop what the Gaia solution did not use,
#   and drop gross outliers.
#   This is the choice if you want to match the Gaia solution.
#
# The choice is yours.
# The first keeps more data but includes points that Gaia judged bad.
# The second matches Gaia but throws away points that may be fine.
# Neither is "correct".
#
# The report lists each rule, how many lines it removes,
# and why.
# "Removed alone" counts the lines that this rule removes by itself.
# "Removed in order" counts only lines that no earlier rule had removed.

# %%
print(gio.mask.preset_names("epoch_astrometry", release))

keep_all, report_all = gio.mask.apply_preset(
    tidy_table, "epoch_astrometry", release, "all_valid_measurements"
)
keep_gaia, report_gaia = gio.mask.apply_preset(
    tidy_table, "epoch_astrometry", release, "as_gaia_orbits"
)


def print_report(preset_name, keep, report):
    """Print one mask report as a small table.

    Inputs: the preset name, the keep array, the report.
    Returns: nothing.
    """
    print()
    print("preset:", preset_name)
    print("lines kept:", report.kept, "of", report.lines)
    print("rule | removed alone | removed in order | reason")
    for rule_name, removed_alone, removed_in_order, reason in report.rules:
        print(rule_name, "|", removed_alone, "|", removed_in_order, "|", reason)


print_report("all_valid_measurements", keep_all, report_all)
print_report("as_gaia_orbits", keep_gaia, report_gaia)

# %% [markdown]
# **Step 6. Combine the CCDs of each transit.**
# Ten measurements per transit are not independent.
# `per_transit_from_table` merges the kept lines of one transit into one value.
# It uses `keep_gaia`, the `as_gaia_orbits` choice.
# What this step keeps: one position, one time and one scan angle per transit.
# What it loses: the detail inside a transit.
# Your original table is not changed.
#
# For each transit it returns:
#
# - `position` (mas): the weighted mean position;
# - `error_ivw` (mas): the error if the CCDs were independent;
# - `error_scatter` (mas): the error from the spread of the CCDs;
# - `n_used`: how many CCDs survived.
#
# The weights are one over the squared error of each CCD.
# A CCD whose position is far from the others is removed first.
# It is removed if it is more than 5 times its quoted error from
# the median of the others.

# %%
visits, combine_report = gio.combine.per_transit_from_table(
    tidy_table,
    keep_gaia,
    transit_column="transit_id",
    time_column="time",
    angle_column="scan_angle",
    position_column="centroid_pos_al",
    error_column="centroid_pos_error_al",
    carry_columns=("parallax_factor_al",),
)
print("transits:", combine_report.transits)
print("measurements in:", combine_report.measurements_in)
print("measurements rejected:", combine_report.measurements_rejected)
print("transits with one survivor:", combine_report.transits_with_one_survivor)
print("columns:", visits.colnames)

# %% [markdown]
# **Step 7. Plot the per-transit values with both errors.**
# Top panel: each point is one transit, with the error bar `error_ivw`.
# Bottom panel: the same points with the error bar `error_scatter`.
# The axes are time in days since J2010.0 and along-scan position in mas.
# Caption: where the bottom bars are larger than the top bars,
# the CCDs of that transit disagree more than their quoted errors allow.
# A transit with one survivor has no scatter error, so it has no bar below.

# %%
visit_time = plain_values(visits, "time")
visit_position = plain_values(visits, "position")
visit_error_ivw = plain_values(visits, "error_ivw")
visit_error_scatter = plain_values(visits, "error_scatter")

figure, axes = plt.subplots(2, 1, sharex=True)
axes[0].errorbar(visit_time, visit_position, yerr=visit_error_ivw, fmt="o")
axes[0].set_ylabel("position (mas), bars: error_ivw")
axes[1].errorbar(visit_time, visit_position, yerr=visit_error_scatter, fmt="o")
axes[1].set_ylabel("position (mas), bars: error_scatter")
axes[1].set_xlabel("time (days since J2010.0, TCB)")
plt.show()

# %% [markdown]
# **Step 8. Why neither error is a fit error.**
# The CCDs of one transit share errors.
# They share the pointing of the satellite at that moment,
# and the same geometry.
# So the ten measurements are not independent.
#
# - `error_ivw` assumes they are independent.
#   That makes it too small.
# - `error_scatter` measures the spread of the survivors.
#   With only two or three survivors it can be too large.
#
# Neither is a safe error for a fit.
# `gaia-io` gives you both, with `chi2_per_dof` and the counts,
# so you can decide.
# For a fit, use the per-CCD lines of the tidy table, not these merged values.
