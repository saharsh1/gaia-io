"""Check the decoded columns of gaia-io against independent columns of the stored data.

    python tools/check_store.py                     # every collection of the data root
    python tools/check_store.py public_prerelease   # the named collections only

The tests of the package use invented tables: they show that the code follows
the specification files.  This script shows that the specification files fit
the real files.  For each collection it prints one line per check: how many
transits or windows were compared and how many disagree.  It reads the local
store only: no login, no network, and nothing is written.  Run it by hand
after a download of new data and after a new release.

What is compared with what
--------------------------
field of view  ``transit_id_field_of_view`` against the telescope from the
               times of the transits (the following field crosses a source
               106.5 minutes after the preceding one)
CCD row        ``transit_id_ccd_row`` against the column ``ccd_row``
on-board time  ``transit_id_obmt`` against ``obs_time_tcb``: a straight line
AF1 pixel      ``transit_id_af1_reference_pixel_ac`` against ``mu`` on AF1
gate number    ``gate_number`` is 12 on the Sky Mapper and never above 12
flag columns   no value of ``ccd_acq_flags`` or ``gates`` has an unknown bit
preset         ``usable_windows`` against the rule on the stored bytes
not allowed    no field of view or CCD row outside the allowed values

The script prints the identifier of each source that has a disagreement, so
its output is for the screen and not for a tracked file.
"""

import sys

import numpy

import gaia_io
from gaia_io import mask

# --- constants of the checks (not facts of the data model: the limits of this script) ---
PAIR_DELAY_DAYS = 106.5 / 1440.0  # the following field crosses a source this long after the preceding one [days]
PAIR_TOLERANCE_DAYS = 90.0 / 86400.0  # how far a delay may be from that value to pair two transits [days]
SKY_MAPPER_SLOT = 0  # ccd_index of the Sky Mapper; 1 to 9 are AF1 to AF9
AF1_SLOT = 1  # ccd_index of AF1
SKY_MAPPER_GATE = 12  # the permanent gate of the Sky Mapper (data model, p. 206)
LARGEST_GATE = 12  # no gate number is above this (data model, p. 206)
ACQUISITION_BITS_THAT_REJECT = 0xBF  # every bit of ccd_acq_flags but bit 6, "wide window"
TIME_RESIDUAL_LIMIT_S = 10.0  # a transit farther than this from the straight line disagrees [s]
PIXEL_DIFFERENCE_LIMIT = 1.0  # mu and the AF1 pixel may differ by this much [pix]
NANOSECONDS_PER_SECOND = 1.0e9

IMAGE_PRODUCT = "epoch_image"
ASTROMETRY_PRODUCT = "epoch_astrometry"

# CHECK_NAMES: the checks, in the order of the printed lines.
CHECK_NAMES = (
    "field of view",
    "CCD row",
    "on-board time",
    "AF1 pixel",
    "gate number",
    "flag columns",
    "preset",
    "not allowed",
)


def field_of_view_from_times(transit_times_days):
    """Label each transit by its telescope, from the times of the transits alone.

    A transit with a partner 106.5 minutes after it, and none before it, is in
    the preceding field (1).  One with a partner before it, and none after it,
    is in the following field (2).  Any other transit gets no label (0).

    Inputs: the time of each transit [days], shape (transits,).
    Returns: an integer array of shape (transits,): 1, 2, or 0 for no label.
    """
    labels = numpy.zeros(len(transit_times_days), dtype=numpy.int64)
    for transit_number, time in enumerate(transit_times_days):  # transit_number counts the transits
        delay_after = transit_times_days - time
        delay_before = time - transit_times_days
        has_partner_after = numpy.any(numpy.abs(delay_after - PAIR_DELAY_DAYS) < PAIR_TOLERANCE_DAYS)
        has_partner_before = numpy.any(numpy.abs(delay_before - PAIR_DELAY_DAYS) < PAIR_TOLERANCE_DAYS)
        if has_partner_after and not has_partner_before:
            labels[transit_number] = 1
        elif has_partner_before and not has_partner_after:
            labels[transit_number] = 2
    return labels


def read_tidy(store, product_name, source_id):
    """Return the tidy table of one stored product of one source, or None if it is not stored.

    Inputs: the store; the product name; the source identifier.
    Returns: an astropy Table (one line per transit and CCD), or None.
    """
    if not store.has(product_name, source_id):
        return None
    raw_table = store.get(product_name, source_id)
    if isinstance(raw_table, gaia_io.Absent):
        return None
    tidy_table, _ = gaia_io.tidy_product(product_name, raw_table, release=store.release_name)
    return tidy_table


def plain(column):
    """Return a column as a plain numpy array (a masked value becomes NaN in a float column)."""
    if column.dtype.kind == "f":
        return numpy.ma.filled(numpy.ma.asarray(column), numpy.nan)
    return numpy.asarray(column)


def check_astrometry(astrometry, counts, clock_points):
    """Run the checks that need the astrometry of one source: field of view, AF1 pixel; collect the clock points.

    Inputs: the tidy astrometry table; ``counts``, a table from a check name to
    [compared, disagree], changed in place; ``clock_points``, a list that gets
    one (on-board time [ns], observation time [ns]) pair of arrays.
    Returns: True if a check disagrees for this source.
    """
    # step 1, one line per transit: the AF1 line carries the transit-level values
    is_af1 = plain(astrometry["ccd_index"]) == AF1_SLOT
    time_days = plain(astrometry["time"])[is_af1]
    has_time = numpy.isfinite(time_days)

    # step 2, the field of view: the decoded value against the label from the times
    decoded_field = numpy.ma.filled(numpy.ma.asarray(astrometry["transit_id_field_of_view"]), 0)[is_af1]
    labels = field_of_view_from_times(time_days[has_time])
    is_labelled = labels != 0
    field_disagrees = labels[is_labelled] != decoded_field[has_time][is_labelled]
    counts["field of view"][0] += int(is_labelled.sum())
    counts["field of view"][1] += int(field_disagrees.sum())

    # step 3, the AF1 pixel: the decoded value against mu, the window centre on AF1
    decoded_pixel = plain(astrometry["transit_id_af1_reference_pixel_ac"])[is_af1].astype(float)
    window_centre = plain(astrometry["mu"])[is_af1]
    has_centre = numpy.isfinite(window_centre)
    pixel_difference = numpy.abs(window_centre[has_centre] - decoded_pixel[has_centre])
    pixel_disagrees = pixel_difference > PIXEL_DIFFERENCE_LIMIT
    counts["AF1 pixel"][0] += int(has_centre.sum())
    counts["AF1 pixel"][1] += int(pixel_disagrees.sum())

    # step 4, the clock: keep the two times; the straight line is fitted per collection
    on_board_ns = plain(astrometry["transit_id_obmt"])[is_af1].astype(float)
    observed_ns = plain(astrometry["obs_time_tcb"])[is_af1].astype(float)
    has_both = numpy.isfinite(observed_ns)
    clock_points.append((on_board_ns[has_both], observed_ns[has_both]))

    return bool(field_disagrees.any() or pixel_disagrees.any())


def check_image(image, release_name, counts):
    """Run the checks on the images of one source: CCD row, gate number, flag columns, preset.

    Inputs: the tidy image table; the release name; ``counts``, a table from a
    check name to [compared, disagree], changed in place.
    Returns: True if a check disagrees for this source.
    """
    slot = plain(image["ccd_index"])
    is_af1 = slot == AF1_SLOT
    is_sky_mapper = slot == SKY_MAPPER_SLOT

    # step 1, the CCD row: one value per transit, so only the AF1 line is counted
    decoded_row = numpy.ma.filled(numpy.ma.asarray(image["transit_id_ccd_row"]), 0)[is_af1]
    row_disagrees = decoded_row != plain(image["ccd_row"])[is_af1]
    counts["CCD row"][0] += int(is_af1.sum())
    counts["CCD row"][1] += int(row_disagrees.sum())

    # step 2, the gate number: 12 on the Sky Mapper, never above 12
    gate_number = plain(image["gate_number"])
    wrong_sky_mapper_gate = is_sky_mapper & (gate_number != SKY_MAPPER_GATE)
    gate_too_large = gate_number > LARGEST_GATE
    gate_disagrees = wrong_sky_mapper_gate | gate_too_large
    counts["gate number"][0] += len(image)
    counts["gate number"][1] += int(gate_disagrees.sum())

    # step 3, the flag columns: no stored value has a bit that the specification does not list
    has_unknown_bit = plain(image["acq_unknown_bit"]) | plain(image["gate_unknown_bit"])
    counts["flag columns"][0] += len(image)
    counts["flag columns"][1] += int(has_unknown_bit.sum())

    # step 4, the preset: on AF1 to AF9 it keeps the lines that the rule on the stored bytes keeps
    preset_keeps, _ = mask.apply_preset(image, IMAGE_PRODUCT, release_name, "usable_windows")
    acquisition_bytes = plain(image["ccd_acq_flags"]).astype(int)
    gate_bytes = plain(image["gates"]).astype(int)
    rule_keeps = (gate_bytes == 0) & ((acquisition_bytes & ACQUISITION_BITS_THAT_REJECT) == 0)
    is_astrometric = ~is_sky_mapper
    preset_disagrees = preset_keeps[is_astrometric] != rule_keeps[is_astrometric]
    counts["preset"][0] += int(is_astrometric.sum())
    counts["preset"][1] += int(preset_disagrees.sum())

    return bool(row_disagrees.any() or gate_disagrees.any() or has_unknown_bit.any() or preset_disagrees.any())


def check_not_allowed(tidy_table, counts):
    """Count the lines whose field of view or CCD row is outside the allowed values (masked by tidy).

    Inputs: a tidy table with the transit_id parts; ``counts``, changed in place.
    Returns: True if a line has such a value.
    """
    field_is_masked = numpy.ma.getmaskarray(tidy_table["transit_id_field_of_view"])
    row_is_masked = numpy.ma.getmaskarray(tidy_table["transit_id_ccd_row"])
    identifier_is_masked = numpy.ma.getmaskarray(tidy_table["transit_id"])
    is_not_allowed = (field_is_masked | row_is_masked) & ~identifier_is_masked
    counts["not allowed"][0] += len(tidy_table)
    counts["not allowed"][1] += int(is_not_allowed.sum())
    return bool(is_not_allowed.any())


def check_clock(clock_points, counts):
    """Fit one straight line of the observation time against the on-board time, and count the outliers.

    Inputs: the list of (on-board time [ns], observation time [ns]) pairs of a
    collection; ``counts``, changed in place.
    Returns: the text of the fit for the printed line ("" if there is no point).
    """
    if len(clock_points) == 0:
        return ""
    on_board_ns = numpy.concatenate([pair[0] for pair in clock_points])  # pair[0]: the on-board times of one source
    observed_ns = numpy.concatenate([pair[1] for pair in clock_points])  # pair[1]: its observation times
    if len(on_board_ns) < 3:
        return ""
    # The mean is taken out first, so that the fit keeps its precision on numbers of 1e17.
    centred_on_board_ns = on_board_ns - on_board_ns.mean()
    slope, intercept = numpy.polyfit(centred_on_board_ns, observed_ns, 1)
    residual_s = (observed_ns - (slope * centred_on_board_ns + intercept)) / NANOSECONDS_PER_SECOND
    is_outlier = numpy.abs(residual_s) > TIME_RESIDUAL_LIMIT_S
    counts["on-board time"][0] += len(on_board_ns)
    counts["on-board time"][1] += int(is_outlier.sum())
    return f"slope - 1 = {slope - 1.0:.2e}, largest residual {numpy.abs(residual_s).max():.2f} s"


def check_collection(store):
    """Run every check on one collection and print its lines.

    Inputs: the store of one collection.
    Returns: the number of disagreements of the collection (all checks together).
    """
    counts = {}  # a table from a check name to [compared, disagree]
    for check_name in CHECK_NAMES:
        counts[check_name] = [0, 0]
    clock_points = []
    sources_with_a_disagreement = []

    for source_id in store.stored_source_ids():
        source_disagrees = False
        astrometry = read_tidy(store, ASTROMETRY_PRODUCT, source_id)
        if astrometry is not None:
            source_disagrees = check_astrometry(astrometry, counts, clock_points) or source_disagrees
            source_disagrees = check_not_allowed(astrometry, counts) or source_disagrees
        image = read_tidy(store, IMAGE_PRODUCT, source_id)
        if image is not None:
            source_disagrees = check_image(image, store.release_name, counts) or source_disagrees
            source_disagrees = check_not_allowed(image, counts) or source_disagrees
        if source_disagrees:
            sources_with_a_disagreement.append(source_id)

    clock_text = check_clock(clock_points, counts)

    print(f"{store.collection_name} ({store.release_name})")
    compared_in_all_checks = 0
    for check_name in CHECK_NAMES:
        compared_in_all_checks += counts[check_name][0]  # [0]: the number compared
    if compared_in_all_checks == 0:
        print("  no stored astrometry or images: nothing to compare")
        return 0
    total_disagreements = 0
    for check_name in CHECK_NAMES:
        compared, disagree = counts[check_name]
        total_disagreements += disagree
        line = f"  {check_name:14s} compared {compared:8d}   disagree {disagree:6d}"
        if check_name == "on-board time" and clock_text != "":
            line = line + "   " + clock_text
        print(line)
    for source_id in sources_with_a_disagreement:
        print(f"  a disagreement in source {source_id}")
    return total_disagreements


def main(collection_names):
    """Check the named collections (every collection if none is named); exit code 1 on a disagreement."""
    if len(collection_names) == 0:
        stores = gaia_io.open_stores()
    else:
        stores = gaia_io.open_stores(collections=collection_names)
    total_disagreements = 0
    for store in stores:
        total_disagreements += check_collection(store)
    if total_disagreements > 0:
        print(f"{total_disagreements} disagreements")
        return 1
    print("no disagreement")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
