"""Tests of gaia_io.combine: one value per transit.  Offline, synthetic."""

import copy
import importlib.util
from pathlib import Path

import numpy
import pytest
from astropy import units
from astropy.table import Column, Table

from gaia_io.combine import (
    DEFAULT_REJECT_K,
    CombineReport,
    per_transit,
    per_transit_from_table,
    within_transit_survivors,
)

# An earlier reducer, on the machine where gaia-io was written.  Where the
# file is absent, the test that compares with it is skipped.
REFERENCE_PATH = Path.home() / "repos/software/gaia-orbits/src/gaia_dr4/loaders/_visit_reduce.py"
NO_REJECTION = 1.0e6


def _three_transits(seed: int):
    """Three transits of 9 measurements each; returns the five arrays."""
    generator = numpy.random.default_rng(seed)
    transit_id = numpy.repeat(numpy.array([30, 10, 20]), 9)
    time = 100.0 + generator.uniform(0.0, 0.01, size=27)
    scan_angle = generator.uniform(-1.0, 1.0, size=27)
    position = generator.normal(0.0, 0.2, size=27)
    position_error = generator.uniform(0.1, 0.3, size=27)
    return transit_id, time, scan_angle, position, position_error


def _assert_same_values(first: dict, second: dict) -> None:
    assert set(first.keys()) == set(second.keys())
    for key in first:
        assert numpy.array_equal(first[key], second[key], equal_nan=True), key


def test_hand_computed_expectations():
    transit_id, time, scan_angle, position, position_error = _three_transits(11)
    values, report = per_transit(
        transit_id, time, scan_angle, position, position_error, reject_k=NO_REJECTION
    )
    assert isinstance(report, CombineReport)
    assert report.transits == 3
    assert report.measurements_in == 27
    assert report.measurements_rejected == 0
    assert report.transits_with_one_survivor == 0
    # First-appearance order: 30, 10, 20.
    assert list(values["transit_id"]) == [30, 10, 20]
    for row in range(3):
        lines = slice(9 * row, 9 * row + 9)
        x = position[lines]
        sigma = position_error[lines]
        weights = 1.0 / sigma**2
        mean = numpy.sum(weights * x) / numpy.sum(weights)
        expected_ivw = 1.0 / numpy.sqrt(numpy.sum(weights))
        expected_scatter = numpy.sqrt(
            numpy.sum(weights * (x - mean) ** 2) / (8 * numpy.sum(weights))
        )
        expected_chi2 = numpy.sum((x - mean) ** 2 / sigma**2) / 8
        expected_time = numpy.sum(weights * time[lines]) / numpy.sum(weights)
        assert values["position"][row] == pytest.approx(mean, rel=1e-12)
        assert values["error_ivw"][row] == pytest.approx(expected_ivw, rel=1e-12)
        assert values["error_scatter"][row] == pytest.approx(expected_scatter, rel=1e-12)
        assert values["chi2_per_dof"][row] == pytest.approx(expected_chi2, rel=1e-12)
        assert values["time"][row] == pytest.approx(expected_time, rel=1e-12)
        assert values["n_used"][row] == 9
        assert values["n_rejected"][row] == 0


def test_scatter_error_is_ivw_error_times_root_chi2():
    transit_id, time, scan_angle, position, position_error = _three_transits(12)
    values, _ = per_transit(transit_id, time, scan_angle, position, position_error)
    expected = values["error_ivw"] * numpy.sqrt(values["chi2_per_dof"])
    assert numpy.allclose(values["error_scatter"], expected, rtol=1e-12, atol=0.0)


def test_gross_outlier_is_rejected():
    generator = numpy.random.default_rng(13)
    position = generator.normal(0.0, 0.05, size=9)
    position[4] = 10.0
    position_error = numpy.full(9, 0.1)
    values, report = per_transit(
        numpy.zeros(9, dtype=int),
        numpy.arange(9, dtype=float),
        numpy.zeros(9),
        position,
        position_error,
    )
    assert values["n_rejected"][0] == 1
    assert values["n_used"][0] == 8
    assert report.measurements_rejected == 1
    others = numpy.delete(position, 4)
    assert values["position"][0] == pytest.approx(numpy.mean(others), rel=1e-12)


def test_coherent_shift_of_whole_transit_is_not_rejected():
    generator = numpy.random.default_rng(14)
    position = 10.0 + generator.normal(0.0, 0.05, size=9)
    values, _ = per_transit(
        numpy.zeros(9, dtype=int),
        numpy.arange(9, dtype=float),
        numpy.zeros(9),
        position,
        numpy.full(9, 0.1),
    )
    assert values["n_rejected"][0] == 0


def test_single_measurement_transit():
    values, report = per_transit([5], [1.5], [0.3], [2.0], [0.25])
    assert values["error_ivw"][0] == pytest.approx(0.25, rel=1e-12)
    assert numpy.isnan(values["error_scatter"][0])
    assert numpy.isnan(values["chi2_per_dof"][0])
    assert values["n_used"][0] == 1
    assert values["position"][0] == 2.0
    assert report.transits_with_one_survivor == 1


def test_circular_mean_near_pi():
    angles = numpy.array([numpy.pi - 0.01, -numpy.pi + 0.01, numpy.pi - 0.02])
    values, _ = per_transit(
        numpy.zeros(3, dtype=int),
        numpy.zeros(3),
        angles,
        numpy.zeros(3),
        numpy.full(3, 0.1),
    )
    assert abs(abs(values["scan_angle"][0]) - numpy.pi) < 0.05


def test_first_appearance_order_with_interleaved_lines():
    transit_id = numpy.array([7, 3, 7, 3, 7, 3, 1])
    position = numpy.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 5.0])
    values, report = per_transit(
        transit_id,
        numpy.arange(7, dtype=float),
        numpy.zeros(7),
        position,
        numpy.full(7, 0.1),
    )
    assert list(values["transit_id"]) == [7, 3, 1]
    assert list(values["position"]) == [0.0, 1.0, 5.0]
    assert report.transits_with_one_survivor == 1


def test_degenerate_error_uses_mad_fallback():
    generator = numpy.random.default_rng(15)
    position = generator.normal(0.0, 0.1, size=9)
    position[2] = 50.0
    position_error = numpy.full(9, 0.1)
    position_error[2] = numpy.nan
    values, _ = per_transit(
        numpy.zeros(9, dtype=int),
        numpy.arange(9, dtype=float),
        numpy.zeros(9),
        position,
        position_error,
    )
    assert values["n_rejected"][0] == 1
    assert numpy.isfinite(values["position"][0])
    assert abs(values["position"][0]) < 1.0
    survivors = within_transit_survivors(position, position_error, DEFAULT_REJECT_K)
    assert not survivors[2]
    assert survivors.sum() == 8


def test_zero_error_uses_mad_fallback():
    generator = numpy.random.default_rng(16)
    position = generator.normal(0.0, 0.1, size=9)
    position[0] = 50.0
    position_error = numpy.full(9, 0.1)
    position_error[0] = 0.0
    survivors = within_transit_survivors(position, position_error, DEFAULT_REJECT_K)
    assert not survivors[0]


def test_unequal_lengths_raise_and_empty_input_is_empty():
    with pytest.raises(ValueError, match="one common length"):
        per_transit([1, 1], [0.0], [0.0, 0.0], [0.0, 0.0], [0.1, 0.1])
    values, report = per_transit([], [], [], [], [])
    for key, array in values.items():
        assert len(array) == 0, key
    assert report.transits == 0
    assert report.measurements_in == 0
    assert report.measurements_rejected == 0
    assert report.transits_with_one_survivor == 0


def _table_with_units(seed: int) -> Table:
    transit_id, time, scan_angle, position, position_error = _three_transits(seed)
    generator = numpy.random.default_rng(seed + 1000)
    table = Table()
    table["transit"] = transit_id
    table["time"] = Column(time, unit=units.d)
    table["angle"] = Column(scan_angle, unit=units.rad)
    table["position"] = Column(position, unit=units.mas)
    table["error"] = Column(position_error, unit=units.mas)
    # Per-transit constant column, and one that varies within a transit.
    table["factor"] = numpy.repeat(generator.uniform(-1.0, 1.0, size=3), 9)
    table["varying"] = generator.uniform(0.0, 1.0, size=27)
    return table


_COLUMNS = dict(
    transit_column="transit",
    time_column="time",
    angle_column="angle",
    position_column="position",
    error_column="error",
)


def test_table_all_kept_equals_arrays():
    table = _table_with_units(21)
    keep = numpy.ones(len(table), dtype=bool)
    output, report = per_transit_from_table(table, keep, **_COLUMNS)
    values, expected_report = per_transit(
        table["transit"].data,
        table["time"].value,
        table["angle"].value,
        table["position"].value,
        table["error"].value,
    )
    assert report == expected_report
    assert list(output.colnames[:9]) == [
        "transit_id",
        "time",
        "scan_angle",
        "position",
        "error_ivw",
        "error_scatter",
        "chi2_per_dof",
        "n_rejected",
        "n_used",
    ]
    for key in values:
        assert numpy.array_equal(
            numpy.asarray(output[key]), values[key], equal_nan=True
        ), key


def test_table_partial_keep_units_and_carried_column():
    table = _table_with_units(22)
    keep = numpy.ones(len(table), dtype=bool)
    keep[[1, 5, 12, 20]] = False
    original = copy.deepcopy(table)
    output, report = per_transit_from_table(
        table, keep, carry_columns=("factor",), **_COLUMNS
    )
    values, _ = per_transit(
        table["transit"].data[keep],
        table["time"].value[keep],
        table["angle"].value[keep],
        table["position"].value[keep],
        table["error"].value[keep],
    )
    for key in values:
        assert numpy.array_equal(
            numpy.asarray(output[key]), values[key], equal_nan=True
        ), key
    assert report.measurements_in == int(keep.sum())
    assert output["time"].unit == units.d
    assert output["scan_angle"].unit == units.rad
    assert output["position"].unit == units.mas
    assert output["error_ivw"].unit == units.mas
    assert output["error_scatter"].unit == units.mas
    # Carried column: one value per transit, the first kept line's value.
    assert list(output["transit_id"]) == [30, 10, 20]
    expected_factor = [table["factor"][0], table["factor"][9], table["factor"][18]]
    assert list(output["factor"]) == expected_factor
    # The input table is unchanged.
    assert table.colnames == original.colnames
    for name in table.colnames:
        assert numpy.array_equal(table[name], original[name])
        assert table[name].unit == original[name].unit


def test_table_angle_in_degrees_is_converted_and_no_unit_is_radians():
    table = _table_with_units(23)
    keep = numpy.ones(len(table), dtype=bool)
    reference, _ = per_transit_from_table(table, keep, **_COLUMNS)
    in_degrees = table.copy()
    in_degrees["angle"] = Column(numpy.degrees(table["angle"].value), unit=units.deg)
    converted, _ = per_transit_from_table(in_degrees, keep, **_COLUMNS)
    assert numpy.allclose(
        converted["scan_angle"], reference["scan_angle"], rtol=0.0, atol=1e-12
    )
    assert converted["scan_angle"].unit == units.rad
    without_unit = table.copy()
    without_unit["angle"] = table["angle"].value
    plain, _ = per_transit_from_table(without_unit, keep, **_COLUMNS)
    assert numpy.array_equal(
        numpy.asarray(plain["scan_angle"]), numpy.asarray(reference["scan_angle"])
    )


def test_table_errors():
    table = _table_with_units(24)
    keep = numpy.ones(len(table), dtype=bool)
    with pytest.raises(ValueError, match="keep does not have one entry per line"):
        per_transit_from_table(table, keep[:-1], **_COLUMNS)
    with pytest.raises(ValueError, match="a carried column is not constant"):
        per_transit_from_table(table, keep, carry_columns=("varying",), **_COLUMNS)
    with pytest.raises(ValueError, match="the table has no such column: nothing"):
        per_transit_from_table(table, keep, carry_columns=("nothing",), **_COLUMNS)
    wrong = dict(_COLUMNS, error_column="absent")
    with pytest.raises(ValueError, match="the table has no such column: absent"):
        per_transit_from_table(table, keep, **wrong)


def _load_reference():
    if not REFERENCE_PATH.is_file():
        pytest.skip("the reference module is not on this machine")
    spec = importlib.util.spec_from_file_location("reference_visit_reduce", REFERENCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_equal_to_the_reference_on_random_data():
    reference = _load_reference()
    generator = numpy.random.default_rng(2026)
    for data_set in range(20):
        transits = int(generator.integers(1, 31))
        transit_ids = generator.choice(100000, size=transits, replace=False)
        lines_ids = []
        lines_time = []
        lines_angle = []
        lines_position = []
        lines_error = []
        lines_factor = []
        for transit_number in range(transits):
            count = int(generator.integers(1, 10))
            centre = generator.normal(0.0, 5.0)
            base_time = generator.uniform(0.0, 3000.0)
            base_angle = generator.uniform(-numpy.pi, numpy.pi)
            errors = generator.uniform(0.05, 0.5, size=count)
            positions = centre + generator.normal(0.0, 1.0, size=count) * errors
            if count >= 3 and generator.uniform() < 0.4:
                positions[int(generator.integers(0, count))] += generator.choice([-1, 1]) * 20.0
            lines_ids.extend([transit_ids[transit_number]] * count)
            lines_time.extend(base_time + generator.uniform(0.0, 0.001, size=count))
            lines_angle.extend(
                numpy.angle(numpy.exp(1j * (base_angle + generator.normal(0.0, 0.01, size=count))))
            )
            lines_position.extend(positions)
            lines_error.extend(errors)
            lines_factor.extend([generator.uniform(-1.0, 1.0)] * count)
        order = generator.permutation(len(lines_ids))
        transit_id = numpy.array(lines_ids)[order]
        time = numpy.array(lines_time)[order]
        angle = numpy.array(lines_angle)[order]
        position = numpy.array(lines_position)[order]
        error = numpy.array(lines_error)[order]
        factor = numpy.array(lines_factor)[order]
        reject_k = float(generator.choice([3.0, 5.0, 8.0]))

        expected = reference.reduce_visits(
            transit_id, time, angle, position, error, factor, None, None, None,
            reject_k=reject_k,
        )
        values, _ = per_transit(transit_id, time, angle, position, error, reject_k=reject_k)

        pairs = [
            ("transit_id", "transit_id"),
            ("obs_time", "time"),
            ("scan_angle", "scan_angle"),
            ("centroid_pos", "position"),
            ("err_ivw", "error_ivw"),
            ("err_scatter", "error_scatter"),
            ("chi2_per_dof", "chi2_per_dof"),
            ("n_ccd_rejected", "n_rejected"),
        ]
        for reference_key, key in pairs:
            assert numpy.array_equal(
                expected[reference_key], values[key], equal_nan=True
            ), (data_set, key)
