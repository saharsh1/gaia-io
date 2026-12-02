"""Example 4: epoch image windows.

This tutorial reads the small pixel windows that Gaia keeps around a star
at each transit, and plots one of them.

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
# # Example 4: image windows
#
# Around a bright star, Gaia reads a small window of pixels on each CCD.
# One passage of the star across Gaia's focal plane is a **transit**.
# One detector is a **CCD**.
# Slot 0 is the Sky Mapper.
# Slots 1 to 9 are the astrometric CCDs AF1 to AF9.
# A window has two directions.
# **Along scan** is the direction in which Gaia measures precisely.
# **Across scan** is the direction at right angles to it.
#
# **Step 1. Open the store, read the table and tidy it.**
# The tidy table has one line per (transit, slot).
# The column `window` holds the pixel window of that line,
# as a 2-D array of shape (samples along scan, samples across scan).
# Tidying keeps every window and changes no sample.

# %%
store = gio.open_store("public_prerelease")
table = store.get("epoch_image", SOURCE_ID)
tidy_table, record = gio.tidy_product("epoch_image", table)
print("lines:", len(tidy_table))
print("conversions:", record.conversions)

# %% [markdown]
# **Step 2. Count the window shapes.**
# A window can be 2-D (several samples across scan)
# or empty (shape (0, 0): that slot has no CCD).
# The next cell counts each shape, with a plain loop and a dictionary.
# The key is the shape, the value is the number of lines with that shape.
# BH3 is bright, so its windows on AF2 to AF9 are 2-D, 18 samples by 12.

# %%
shape_counts = {}
for window in tidy_table["window"]:
    shape = tuple(window.shape)
    if shape in shape_counts:
        shape_counts[shape] = shape_counts[shape] + 1
    else:
        shape_counts[shape] = 1

for shape in shape_counts:
    print("shape", shape, ":", shape_counts[shape], "lines")

# %% [markdown]
# **Step 3. Pick one window.**
# We take the first line that belongs to AF2 (slot 2) and has a 2-D window.
# A slot with an empty window, shape (0, 0), is skipped.

# %%
ccd_index = plain_values(tidy_table, "ccd_index")
chosen_line = None
for line_index in range(len(tidy_table)):
    window = tidy_table["window"][line_index]
    is_af2 = int(ccd_index[line_index]) == 2
    if is_af2 and window.ndim == 2 and window.shape[1] > 1:
        chosen_line = line_index
        break

print("chosen line:", chosen_line)
chosen_window = tidy_table["window"][chosen_line]
print("window shape (along scan, across scan):", chosen_window.shape)

# %% [markdown]
# **Step 4. Plot the window and its along-scan profile.**
# Left panel: the window as an image.
# The horizontal axis is the sample index along scan (counted from 0).
# The vertical axis is the sample index across scan.
# The colour is the pixel value, in electrons (the unit the archive gives).
# We transpose the window for the plot, so that along scan is horizontal.
# Right panel: the profile, which is the window summed across scan.
# `sum_across_scan` adds, for each along-scan sample, all the across-scan
# samples.
# Its horizontal axis is the same along-scan sample index.
# Caption: one transit of BH3 on AF2.
#
# What the sum loses: the across-scan detail.
# Two different windows can give the same profile.
# The profile cannot tell a star centred across scan from one that is off
# centre.
# `gaia-io` never sums for you; you ask for it by name.

# %%
profile = gio.windows.sum_across_scan(chosen_window)

figure, axes = plt.subplots(1, 2)
image = axes[0].imshow(chosen_window.T, origin="lower", aspect="auto")
axes[0].set_xlabel("sample index along scan")
axes[0].set_ylabel("sample index across scan")
figure.colorbar(image, ax=axes[0], label="pixel value (electrons)")

along_scan_index = numpy.arange(len(profile))
axes[1].plot(along_scan_index, profile, "o-")
axes[1].set_xlabel("sample index along scan")
axes[1].set_ylabel("sum across scan (electrons)")
plt.show()
