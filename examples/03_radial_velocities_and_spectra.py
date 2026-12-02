"""Example 3: radial velocities and RVS spectra.

This tutorial reads the radial velocities and the spectra of one source
from the store, tidies them, and plots them.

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
    Returns: a numpy array with one entry per row of the table.
    """
    column = table[column_name]
    values = getattr(column, "value", column)
    return numpy.asarray(values)


# %% [markdown]
# # Example 3: radial velocities and spectra
#
# Gaia's radial-velocity spectrometer (RVS) records a spectrum at each transit.
# One passage of the star across Gaia's focal plane is a **transit**.
# From each spectrum the archive also gives one **radial velocity**:
# the speed of the star along our line of sight, in km/s.
#
# **Step 1. Open the store.**

# %%
store = gio.open_store("public_prerelease")
release = gio.release_name()

# %% [markdown]
# **Step 2. Read and tidy the radial velocities.**
# `epoch_rv_single` has one row per transit.
# The tidy table keeps one row per transit.
# It converts the units and turns the archive's flag bits into one true or
# false column per reason.
# Those columns are called `rv_invalid_<reason>`.
# What this step keeps: every transit, valid or not.
# What it loses: nothing.

# %%
rv_table = store.get("epoch_rv_single", SOURCE_ID)
rv_tidy, rv_record = gio.tidy_product("epoch_rv_single", rv_table)
print("transits (rows):", len(rv_tidy))

# %% [markdown]
# **Step 3. Count the valid and the invalid values.**
# `rv_validity_flag` is true when the archive marks the value as valid.
# Then list which reasons for invalidity are set, and for how many transits.
# One transit can have more than one reason.

# %%
valid = plain_values(rv_tidy, "rv_validity_flag").astype(bool)
print("valid:", int(valid.sum()))
print("invalid:", int((~valid).sum()))

print("reasons set (number of transits):")
for column_name in rv_tidy.colnames:
    if column_name.startswith("rv_invalid_"):
        flags = plain_values(rv_tidy, column_name).astype(bool)
        number_set = int(flags.sum())
        if number_set > 0:
            print("   ", column_name, number_set)

# %% [markdown]
# **Step 4. Plot the valid radial velocities.**
# Each point is one transit.
# The vertical axis is the radial velocity in km/s.
# The horizontal axis is the time in days since J2010.0 (TCB time scale).
# The bars are the quoted errors, in km/s.
# Caption: radial velocities of the transits that the archive marks as valid.
# Invalid transits are not drawn.

# %%
rv_time = plain_values(rv_tidy, "time")
rv_value = plain_values(rv_tidy, "radial_velocity").astype(float)
rv_error = plain_values(rv_tidy, "radial_velocity_error").astype(float)

plt.figure()
plt.errorbar(rv_time[valid], rv_value[valid], yerr=rv_error[valid], fmt="o")
plt.xlabel("time (days since J2010.0, TCB)")
plt.ylabel("radial velocity (km/s)")
plt.show()

# %% [markdown]
# **Step 5. Read and tidy the spectra.**
# `epoch_spectrum_rvs` has one row per transit.
# Each row holds a spectrum of 961 samples.
# The `flux` column is the brightness at each sample.
# The `wavelength` column has shape (rows, 961), in nanometres (nm).
# Some flux samples are NaN ("not a number").
# They are masked bins: samples that the archive could not fill.
# We plot anyway: matplotlib leaves a gap at a NaN.
#
# The column `normalisation_method_name` says how the archive scaled the flux.
# The next cell lists the names that occur.
# What this step keeps: every spectrum.
# What it loses: nothing.

# %%
spectrum_table = store.get("epoch_spectrum_rvs", SOURCE_ID)
spectrum_tidy, spectrum_record = gio.tidy_product("epoch_spectrum_rvs", spectrum_table)
print("spectra (rows):", len(spectrum_tidy))

names_seen = []
for name in spectrum_tidy["normalisation_method_name"]:
    text = str(name)
    if text not in names_seen:
        names_seen.append(text)
print("normalisation names present:", names_seen)

# %% [markdown]
# **Step 6. Choose which spectra to keep.**
# The preset `as_gaia_orbits` drops the spectra that Gaia itself
# would not use.
# The other preset, `normalised_only`, keeps only normalised spectra.
# The choice is yours.
# We use `as_gaia_orbits`.
# The report says how many rows each rule removed, and why.

# %%
keep, spectrum_report = gio.mask.apply_preset(
    spectrum_tidy, "epoch_spectrum_rvs", release, "as_gaia_orbits"
)
print("rows kept:", spectrum_report.kept, "of", spectrum_report.lines)
print("rule | removed alone | removed in order | reason")
for rule_name, removed_alone, removed_in_order, reason in spectrum_report.rules:
    print(rule_name, "|", removed_alone, "|", removed_in_order, "|", reason)

# %% [markdown]
# **Step 7. Plot three spectra.**
# The horizontal axis is the wavelength in nm.
# The vertical axis is the flux as the archive gives it (normalised, so near 1
# where there is no line).
# The spectra are shifted up by 0.5 each, so that they do not overlap.
# The shift is only for the picture.
# Caption: the first three kept spectra of the source,
# from bottom to top.

# %%
kept_rows = numpy.flatnonzero(keep)
number_to_plot = min(3, len(kept_rows))
offset_step = 0.5  # vertical shift between spectra (flux units)

plt.figure()
for plot_index in range(number_to_plot):
    row_index = int(kept_rows[plot_index])
    wavelength_nm = numpy.asarray(spectrum_tidy["wavelength"][row_index], dtype=float)
    flux = numpy.asarray(spectrum_tidy["flux"][row_index], dtype=float)
    number_nan = int(numpy.isnan(flux).sum())
    print("row", row_index, "NaN flux samples:", number_nan, "of", len(flux))
    plt.plot(wavelength_nm, flux + plot_index * offset_step)
plt.xlabel("wavelength (nm)")
plt.ylabel("flux (normalised) plus shift")
plt.show()

# %% [markdown]
# **Open question: air or vacuum.**
# The Gaia draft documentation does not settle whether the RVS wavelengths
# are in air or in vacuum.
# The two differ by about 0.2 nm in this band (roughly 860 nm), which is
# about 80 km/s in velocity.
# The repository lists this as an open question in `docs/errata.md`.
# Check it against the formal documentation before you use the wavelengths
# for velocities.
