"""Merge measurements.  Loses detail, so only on request.

Gaia measures a source about ten times during one transit of a field of view
(one measurement per CCD).  This module combines the measurements of one
transit into one value.  Several measurements become one: the detail inside a
transit is lost.  The per-CCD lines are never touched; the input table is
never changed, and the caller keeps the original.

What is computed for each transit
---------------------------------
Let the surviving measurements be x_i (position), sigma_i (error), t_i
(time), psi_i (scan angle), i = 1..n.  The weights are w_i = 1 / sigma_i^2.

    position       = sum(w_i x_i) / sum(w_i)
    time           = sum(w_i t_i) / sum(w_i)
    scan_angle     = atan2(sum(w_i sin psi_i), sum(w_i cos psi_i))
    error_ivw      = 1 / sqrt(sum(w_i))
    error_scatter  = sqrt(sum(w_i (x_i - position)^2) / ((n - 1) sum(w_i)))
    chi2_per_dof   = sum((x_i - position)^2 / sigma_i^2) / (n - 1)

With n = 1, error_ivw is the error of that one measurement, and
error_scatter and chi2_per_dof are NaN (undefined).  Algebraically
error_scatter = error_ivw * sqrt(chi2_per_dof); each is computed from its
own definition.

The scan angle is in radians and is combined by a circular mean, because an
arithmetic mean of angles near +pi and -pi gives a value near 0, which is
wrong.  The time uses the same weights as the position, so the time stays
consistent with the position.

Rejection of outliers
---------------------
Before the sums, a robust cut removes a measurement i when

    |x_i - median(x of the survivors)| / sigma_i > reject_k

and repeats (new median over the survivors) until nothing changes or five
passes are done.  A lone discrepant CCD is removed.  A shift of the whole
transit moves the median with it, so a coherent shift is NOT removed.  The
median point has zero deviation, so one measurement always survives.  If a
quoted error is not finite or not positive, the cut uses the survivors' MAD
(median absolute deviation, times 1.4826 to match a Gaussian sigma) as the
scale instead; if the MAD is zero too, nothing is removed.  The error
columns of a transit that has such an error give NaN or infinite values:
the weights need finite positive errors.

Why two errors, and why neither is a fit error
----------------------------------------------
The errors of the CCDs of one transit are correlated (a shared attitude and
geometry error), so the measurements are not independent.  error_ivw assumes
independence and therefore UNDER-states the error of the transit.
error_scatter measures the scatter of the survivors and can OVER-state it
when only two or three survive.  Neither is a defensible error for a fit.
Both are returned, with chi2_per_dof and the counts, so the caller can
decide.  A fit should use the per-CCD lines.

Functions
---------
within_transit_survivors(positions, errors, reject_k) -> boolean array
per_transit(...) -> (dict of arrays, CombineReport)
per_transit_from_table(...) -> (astropy Table, CombineReport)
"""

from dataclasses import dataclass

import numpy
from astropy import units
from astropy.table import Column, Table

DEFAULT_REJECT_K = 5.0

# Most rejection passes.  Gross outliers go in one or two passes; the cap
# only bounds the loop.
_MAXIMUM_PASSES = 5


@dataclass(frozen=True)
class CombineReport:
    """What the combination did.

    transits: number of output rows.
    measurements_in: number of input measurements.
    measurements_rejected: measurements removed by the within-transit cut,
    summed over the transits.
    transits_with_one_survivor: transits whose value rests on one
    measurement (their scatter error and chi2_per_dof are NaN).
    reject_k: the rejection threshold used.
    """

    transits: int
    measurements_in: int
    measurements_rejected: int
    transits_with_one_survivor: int
    reject_k: float


def within_transit_survivors(positions, errors, reject_k) -> numpy.ndarray:
    """Say which measurements of ONE transit survive the robust cut.

    Inputs: positions, shape (m,), along-scan values; errors, shape (m,),
    their quoted errors, same unit; reject_k, the threshold in units of the
    quoted error.
    Returns: boolean array, shape (m,), True = survives.  At least one entry
    is True.

    A measurement is removed when |position - median of survivors| / error
    is above reject_k.  The median is computed again over the survivors
    until the set no longer changes (at most five passes).  The median is
    used instead of the mean because one gross outlier moves a mean but not
    a median.
    """
    positions = numpy.asarray(positions, dtype=float)
    errors = numpy.asarray(errors, dtype=float)
    survivors = numpy.ones(positions.shape[0], dtype=bool)
    for _ in range(_MAXIMUM_PASSES):
        survivor_positions = positions[survivors]
        median = numpy.median(survivor_positions)
        deviation = numpy.abs(positions - median)  # shape (m,)
        errors_usable = numpy.isfinite(errors) & (errors > 0.0)
        if numpy.all(errors_usable):
            # Normal case: each deviation against its own quoted error.
            scaled = deviation / errors
        else:
            # Fallback for degenerate errors: the survivors' MAD, scaled to
            # a Gaussian sigma.  A zero MAD switches the cut off.
            mad = numpy.median(numpy.abs(survivor_positions - median))
            scale = 1.4826 * mad
            if numpy.isfinite(scale) and scale > 0.0:
                scaled = deviation / scale
            else:
                scaled = numpy.zeros_like(deviation)
        new_survivors = survivors & (scaled <= reject_k)
        if not new_survivors.any():
            # Never empty a transit.
            break
        if numpy.array_equal(new_survivors, survivors):
            break
        survivors = new_survivors
    return survivors


def per_transit(
    transit_id,
    time,
    scan_angle,
    position,
    position_error,
    reject_k=DEFAULT_REJECT_K,
):
    """Combine the measurements of each transit into one value.

    Inputs: five arrays with one common length n, one entry per
    measurement: transit_id (the grouping key); time (any unit, plain
    numbers); scan_angle (radians); position (along-scan value, any unit);
    position_error (same unit as position).  reject_k: rejection threshold,
    see the module docstring.
    Returns: (values, CombineReport).  values is a dict of arrays, one entry
    per transit, in the order in which the transits first appear:

        transit_id, time, scan_angle (rad), position, error_ivw,
        error_scatter, chi2_per_dof, n_rejected, n_used

    Formulas: see the module docstring.  Raises ValueError if the arrays do
    not have one common length.
    """
    transit_id = numpy.asarray(transit_id)
    time = numpy.asarray(time, dtype=float)
    scan_angle = numpy.asarray(scan_angle, dtype=float)
    position = numpy.asarray(position, dtype=float)
    position_error = numpy.asarray(position_error, dtype=float)
    lengths = {
        transit_id.shape,
        time.shape,
        scan_angle.shape,
        position.shape,
        position_error.shape,
    }
    if len(lengths) != 1 or transit_id.ndim != 1:
        raise ValueError("the input arrays do not have one common length")

    # numpy.unique sorts; return_index gives the first line of each id, and
    # sorting those lines restores the first-appearance order.
    unique_ids, first_lines = numpy.unique(transit_id, return_index=True)
    ordered_ids = unique_ids[numpy.argsort(first_lines)]  # shape (transits,)

    transits = ordered_ids.shape[0]
    out_id = numpy.empty(transits, dtype=transit_id.dtype)
    out_time = numpy.empty(transits, dtype=float)
    out_angle = numpy.empty(transits, dtype=float)
    out_position = numpy.empty(transits, dtype=float)
    out_error_ivw = numpy.empty(transits, dtype=float)
    out_error_scatter = numpy.empty(transits, dtype=float)
    out_chi2 = numpy.empty(transits, dtype=float)
    out_rejected = numpy.empty(transits, dtype=int)
    out_used = numpy.empty(transits, dtype=int)

    for row, one_id in enumerate(ordered_ids):
        in_transit = transit_id == one_id  # shape (n,)
        group_positions = position[in_transit]  # shape (m,)
        group_errors = position_error[in_transit]
        group_times = time[in_transit]
        group_angles = scan_angle[in_transit]

        survivors = within_transit_survivors(group_positions, group_errors, reject_k)
        used = int(survivors.sum())
        out_used[row] = used
        out_rejected[row] = int(group_positions.shape[0]) - used

        kept_positions = group_positions[survivors]  # shape (used,)
        kept_errors = group_errors[survivors]
        kept_times = group_times[survivors]
        kept_angles = group_angles[survivors]

        # Inverse-variance weights.
        weights = 1.0 / (kept_errors * kept_errors)
        weight_sum = float(numpy.sum(weights))

        mean_position = float(numpy.sum(weights * kept_positions) / weight_sum)
        out_position[row] = mean_position
        out_error_ivw[row] = float(1.0 / numpy.sqrt(weight_sum))
        out_time[row] = float(numpy.sum(weights * kept_times) / weight_sum)
        # Circular mean: safe near +pi and -pi.
        out_angle[row] = float(
            numpy.arctan2(
                numpy.sum(weights * numpy.sin(kept_angles)),
                numpy.sum(weights * numpy.cos(kept_angles)),
            )
        )

        if used >= 2:
            residuals = kept_positions - mean_position
            degrees_of_freedom = used - 1
            out_error_scatter[row] = float(
                numpy.sqrt(
                    numpy.sum(weights * residuals**2) / (degrees_of_freedom * weight_sum)
                )
            )
            out_chi2[row] = float(
                numpy.sum(residuals**2 / (kept_errors * kept_errors))
                / degrees_of_freedom
            )
        else:
            # One survivor: no scatter to measure.
            out_error_scatter[row] = numpy.nan
            out_chi2[row] = numpy.nan
        out_id[row] = one_id

    values = {
        "transit_id": out_id,
        "time": out_time,
        "scan_angle": out_angle,
        "position": out_position,
        "error_ivw": out_error_ivw,
        "error_scatter": out_error_scatter,
        "chi2_per_dof": out_chi2,
        "n_rejected": out_rejected,
        "n_used": out_used,
    }
    report = CombineReport(
        transits=int(transits),
        measurements_in=int(position.shape[0]),
        measurements_rejected=int(out_rejected.sum()),
        transits_with_one_survivor=int(numpy.count_nonzero(out_used == 1)),
        reject_k=float(reject_k),
    )
    return values, report


def _plain_column(table, column_name: str):
    """Return (values, unit) of one column: plain values and its unit or None.

    Inputs: table; column name.
    Returns: numpy array, shape (lines,); astropy unit or None.
    Raises ValueError if the column does not exist.
    """
    if column_name not in table.colnames:
        raise ValueError(f"the table has no such column: {column_name}")
    column = table[column_name]
    unit = getattr(column, "unit", None)
    raw = getattr(column, "value", column)
    values = numpy.asarray(numpy.ma.getdata(raw))
    return values, unit


def _same_or_both_nan(first, second) -> numpy.ndarray:
    """Element-wise equality in which two NaN count as equal."""
    equal = first == second
    if first.dtype.kind == "f":
        both_nan = numpy.isnan(first) & numpy.isnan(second)
        equal = equal | both_nan
    return equal


def per_transit_from_table(
    table,
    keep,
    *,
    transit_column,
    time_column,
    angle_column,
    position_column,
    error_column,
    carry_columns=(),
    reject_k=DEFAULT_REJECT_K,
):
    """Combine the kept lines of a tidy table into one row per transit.

    Inputs: table (astropy Table, one line per measurement); keep, boolean
    array with one entry per line (True = use the line); the names of the
    columns holding the transit identifier, the time, the scan angle, the
    along-scan position and its error; carry_columns, names of per-transit
    columns to copy through; reject_k, the rejection threshold.
    A column with a unit is used by its plain values; the output columns
    keep that unit.  The error is converted to the unit of the position if
    both have units.  An angle with a unit other than radian is converted to
    radians; an angle without a unit is taken as radians.
    Returns: (astropy Table, CombineReport).  Columns: transit_id, time,
    scan_angle, position, error_ivw, error_scatter, chi2_per_dof,
    n_rejected, n_used, then the carried columns.  A carried column takes
    the value of the first kept line of each transit.
    The input table is not changed.
    Raises ValueError for a keep array of the wrong length, a missing
    column, or a carried column that is not constant within a transit.
    """
    keep = numpy.asarray(keep, dtype=bool)
    if keep.shape != (len(table),):
        raise ValueError("keep does not have one entry per line")

    ids, _ = _plain_column(table, transit_column)
    times, time_unit = _plain_column(table, time_column)
    angles, angle_unit = _plain_column(table, angle_column)
    positions, position_unit = _plain_column(table, position_column)
    errors, error_unit = _plain_column(table, error_column)
    for carried_name in carry_columns:
        if carried_name not in table.colnames:
            raise ValueError(f"the table has no such column: {carried_name}")

    if angle_unit is not None and angle_unit != units.rad:
        angles = (angles * angle_unit).to(units.rad).value
    if error_unit is not None and position_unit is not None:
        errors = (errors * error_unit).to(position_unit).value
    angles = numpy.asarray(angles, dtype=float)
    errors = numpy.asarray(errors, dtype=float)

    values, report = per_transit(
        ids[keep],
        times[keep],
        angles[keep],
        positions[keep],
        errors[keep],
        reject_k=reject_k,
    )

    # Line (among the kept lines) where each output transit first appears.
    kept_ids = ids[keep]
    unique_ids, first_lines, inverse = numpy.unique(
        kept_ids, return_index=True, return_inverse=True
    )
    first_in_output_order = first_lines[numpy.argsort(first_lines)]  # (transits,)

    output = Table()
    output["transit_id"] = values["transit_id"]
    output["time"] = Column(values["time"], unit=time_unit)
    angle_output_unit = units.rad if angle_unit is not None else None
    output["scan_angle"] = Column(values["scan_angle"], unit=angle_output_unit)
    output["position"] = Column(values["position"], unit=position_unit)
    output["error_ivw"] = Column(values["error_ivw"], unit=position_unit)
    output["error_scatter"] = Column(values["error_scatter"], unit=position_unit)
    output["chi2_per_dof"] = values["chi2_per_dof"]
    output["n_rejected"] = values["n_rejected"]
    output["n_used"] = values["n_used"]

    for carried_name in carry_columns:
        carried_values, _ = _plain_column(table, carried_name)
        carried_kept = numpy.asarray(carried_values)[keep]
        # first_lines[inverse] is, for every kept line, the first line of
        # its own transit; the value must agree with it.
        first_of_own_transit = carried_kept[first_lines[inverse]]
        if not numpy.all(_same_or_both_nan(carried_kept, first_of_own_transit)):
            raise ValueError(
                f"a carried column is not constant within a transit: {carried_name}"
            )
        carried_column = table[carried_name][keep]
        output[carried_name] = carried_column[first_in_output_order]
    return output, report
