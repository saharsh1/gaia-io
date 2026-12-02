"""Tests of gaia_io.windows on synthetic tables built from the real column records."""

import importlib.util
from pathlib import Path

import astropy.table
import numpy
import pytest

import gaia_io.flagbits
import gaia_io.windows
from gaia_io import units
from gaia_io.columns import columns
from gaia_io.errors import SpecificationError
from gaia_io.windows import (
    add_windows,
    cut_windows,
    epoch_image,
    sum_across_scan,
    window_spec,
    _load_window_file,
)

_PRODUCT = "epoch_image"
_RELEASE = "DR4_RC3"
_SLOTS = 10
# An earlier loader, on the machine where gaia-io was written.  Where the
# file is absent, the comparison with it is left out.
_REFERENCE_PATH = Path.home() / "repos/software/gaia-orbits/src/gaia_dr4/loaders/image.py"

# Window sizes (n_along, n_across) of the 10 slots (SM, AF1..AF9) of three transits.
_BRIGHT_SIZES = [(40, 6), (18, 6)] + [(18, 12)] * 8
_FAINT_SIZES = [(20, 3), (6, 1)] + [(12, 1)] * 8
_EMPTY_AF9_SIZES = [(20, 3), (12, 1)] + [(18, 1)] * 7 + [(0, 0)]
_ALL_SIZES = [_BRIGHT_SIZES, _FAINT_SIZES, _EMPTY_AF9_SIZES]
_ROWS = len(_ALL_SIZES)


def _ramp_for_transit(transit, slots, sizes):
    """Return the flat sample list of the listed slots of one transit.

    The values are a ramp that starts at 10000 * (transit + 1), so every
    sample of the table has its own value.
    """
    total = sum(sizes[slot][0] * sizes[slot][1] for slot in slots)
    return (10000.0 * (transit + 1) + numpy.arange(total)).astype(numpy.float32)


def _synthetic_table(all_sizes):
    """Build an astropy Table with the real columns and dtypes of epoch_image.

    Fixed-length array columns are 2-D (rows, length), as astropy returns them;
    variable-length ones are object columns of arrays.  The sample columns
    hold ramps that match the window sizes.
    """
    column_records = columns(_PRODUCT, _RELEASE)
    spec = window_spec(_PRODUCT, _RELEASE)
    sample_slots = {name: slots for name, slots in spec.samples}
    rows = len(all_sizes)
    table = astropy.table.Table()
    for record in column_records:
        dtype = numpy.dtype(record.element_type)
        if record.name in sample_slots:
            cells = numpy.empty(rows, dtype=object)
            for transit in range(rows):
                cells[transit] = _ramp_for_transit(
                    transit, sample_slots[record.name], all_sizes[transit]
                )
            table[record.name] = cells
        elif record.name == spec.size_along_column:
            table[record.name] = numpy.array(
                [[size[0] for size in sizes] for sizes in all_sizes], dtype=dtype
            )
        elif record.name == spec.size_across_column:
            table[record.name] = numpy.array(
                [[size[1] for size in sizes] for sizes in all_sizes], dtype=dtype
            )
        elif record.cell == "array" and record.length_min == record.length_max:
            # (rows, length): distinct values per transit.
            table[record.name] = (
                numpy.arange(rows * record.length_max).reshape(rows, record.length_max) % 100
            ).astype(dtype)
        elif record.cell == "array":
            cells = numpy.empty(rows, dtype=object)
            for transit in range(rows):
                cells[transit] = (numpy.arange(record.length_max) + transit).astype(dtype)
            table[record.name] = cells
        else:
            table[record.name] = numpy.arange(rows).astype(dtype)
        if record.tidy_name != "":
            table[record.name].unit = units.parse_file_unit(record.unit_in_file)
    return table


@pytest.fixture
def records():
    return columns(_PRODUCT, _RELEASE)


@pytest.fixture
def spec():
    return window_spec(_PRODUCT, _RELEASE)


@pytest.fixture
def table():
    return _synthetic_table(_ALL_SIZES)


def _expected_window(flat_samples, offset, n_along, n_across):
    """Build a window element by element: [i, j] is flat index offset + i * n_across + j."""
    window = numpy.empty((n_along, n_across), dtype=flat_samples.dtype)
    for i in range(n_along):
        for j in range(n_across):
            window[i, j] = flat_samples[offset + i * n_across + j]
    return window


def _slot_offset(slots, sizes, slot):
    """Offset of a slot inside its sample list: sizes of the earlier listed slots."""
    offset = 0
    for earlier_slot in slots:
        if earlier_slot == slot:
            break
        offset += sizes[earlier_slot][0] * sizes[earlier_slot][1]
    return offset


def _window_of_line(tidy_table, spec, transit, slot):
    return tidy_table[spec.added_column][transit * _SLOTS + slot]


def _slots_and_column_of(spec, slot):
    for column_name, slots in spec.samples:
        if slot in slots:
            return column_name, slots
    raise AssertionError("slot not listed")


def test_cut_windows_shapes_and_contents():
    sizes_along = numpy.array([40, 18, 18, 18, 18, 18, 18, 18, 18, 18])
    sizes_across = numpy.array([6, 6, 12, 12, 12, 12, 12, 12, 12, 12])
    slots = [1, 2, 3]
    total = 18 * 6 + 18 * 12 + 18 * 12
    flat_samples = numpy.arange(total, dtype=numpy.float32)
    windows = cut_windows(flat_samples, sizes_along, sizes_across, slots, "samples")
    assert len(windows) == 3
    assert [window.shape for window in windows] == [(18, 6), (18, 12), (18, 12)]
    offsets = [0, 18 * 6, 18 * 6 + 18 * 12]
    for window, offset in zip(windows, offsets):
        numpy.testing.assert_array_equal(
            window, _expected_window(flat_samples, offset, window.shape[0], window.shape[1])
        )
        assert window.dtype == numpy.float32
    assert windows[0][2, 3] == flat_samples[2 * 6 + 3]


def test_cut_windows_empty_slot_gives_an_empty_window():
    sizes_along = numpy.array([2, 0])
    sizes_across = numpy.array([3, 0])
    windows = cut_windows(numpy.arange(6.0), sizes_along, sizes_across, [0, 1], "samples")
    assert windows[0].shape == (2, 3)
    assert windows[1].shape == (0, 0)


def test_cut_windows_wrong_total_raises():
    sizes = numpy.array([2, 2])
    with pytest.raises(SpecificationError, match="do not add up.*samples"):
        cut_windows(numpy.arange(9.0), sizes, sizes, [0, 1], "samples")
    with pytest.raises(SpecificationError, match="do not add up"):
        cut_windows(numpy.arange(7.0), sizes, sizes, [0, 1], "samples")


def test_cut_windows_negative_size_raises():
    with pytest.raises(SpecificationError, match="negative"):
        cut_windows(numpy.arange(4.0), numpy.array([-2, 2]), numpy.array([-2, 2]), [0], "samples")


def test_epoch_image_lines_and_columns(table, records, spec):
    tidy_table, tidy_record = epoch_image(table, _RELEASE)
    assert len(tidy_table) == _ROWS * _SLOTS
    assert tidy_record.slots_per_row == _SLOTS
    assert tidy_record.rows_in == _ROWS
    for record in records:
        assert record.name in tidy_table.colnames
    assert "scan_angle" in tidy_table.colnames
    assert spec.added_column in tidy_table.colnames
    numpy.testing.assert_array_equal(
        numpy.asarray(tidy_table["transit_index"]), numpy.repeat(numpy.arange(_ROWS), _SLOTS)
    )
    numpy.testing.assert_array_equal(
        numpy.asarray(tidy_table["ccd_index"]), numpy.tile(numpy.arange(_SLOTS), _ROWS)
    )
    scan_record = [record for record in records if record.tidy_name == "scan_angle"][0]
    expected_angle = numpy.deg2rad(numpy.asarray(table[scan_record.name]).reshape(-1))
    numpy.testing.assert_allclose(numpy.asarray(tidy_table["scan_angle"]), expected_angle)


def test_epoch_image_windows_have_the_right_shape_and_content(table, spec):
    tidy_table, _ = epoch_image(table, _RELEASE)
    for transit in range(_ROWS):
        sizes = _ALL_SIZES[transit]
        for slot in range(_SLOTS):
            window = _window_of_line(tidy_table, spec, transit, slot)
            n_along, n_across = sizes[slot]
            assert window.shape == (n_along, n_across)
            column_name, slots = _slots_and_column_of(spec, slot)
            flat_samples = table[column_name][transit]
            offset = _slot_offset(slots, sizes, slot)
            numpy.testing.assert_array_equal(
                window, _expected_window(flat_samples, offset, n_along, n_across)
            )
            assert window.dtype == numpy.float32


def test_empty_af9_slot_gives_an_empty_window(table, spec):
    tidy_table, _ = epoch_image(table, _RELEASE)
    window = _window_of_line(tidy_table, spec, 2, 9)
    assert window.shape == (0, 0)
    assert window.size == 0


def test_two_dimensional_windows_stay_two_dimensional(table, spec):
    tidy_table, _ = epoch_image(table, _RELEASE)
    window = _window_of_line(tidy_table, spec, 0, 2)
    assert window.ndim == 2
    assert window.shape == (18, 12)


def test_carried_array_columns_are_unchanged_on_every_line(table, records, spec):
    tidy_table, _ = epoch_image(table, _RELEASE)
    carried_names = [
        record.name
        for record in records
        if record.kind == "per_transit" and record.cell == "array"
    ]
    assert len(carried_names) > 0
    twenty_long = [r.name for r in records if r.cell == "array" and r.length_max == 20]
    assert len(twenty_long) == 1
    assert twenty_long[0] in carried_names
    for name in carried_names:
        for transit in range(_ROWS):
            for slot in range(_SLOTS):
                cell = tidy_table[name][transit * _SLOTS + slot]
                numpy.testing.assert_array_equal(cell, table[name][transit])
    # The first sample column: the whole list is on every line.
    first_sample_column = spec.samples[0][0]
    # Line 14 is transit 1 (faint), slot 4; its SM list has 20 * 3 samples.
    cell = tidy_table[first_sample_column][1 * _SLOTS + 4]
    assert cell.shape == (20 * 3,)


def test_input_table_is_unchanged(table):
    snapshot = {
        name: [numpy.array(cell, copy=True) for cell in table[name]] for name in table.colnames
    }
    colnames_before = list(table.colnames)
    epoch_image(table, _RELEASE)
    assert table.colnames == colnames_before
    for name in table.colnames:
        for row in range(len(table)):
            numpy.testing.assert_array_equal(numpy.asarray(table[name][row]), snapshot[name][row])


def test_sum_across_scan():
    window = numpy.arange(18 * 12, dtype=numpy.float32).reshape(18, 12)
    profile = sum_across_scan(window)
    assert profile.shape == (18,)
    numpy.testing.assert_array_equal(profile, window.sum(axis=1))

    one_column_window = numpy.arange(18, dtype=numpy.float32).reshape(18, 1)
    one_column_profile = sum_across_scan(one_column_window)
    assert one_column_profile.shape == (18,)
    numpy.testing.assert_array_equal(one_column_profile, one_column_window[:, 0])

    line = numpy.arange(7.0)
    numpy.testing.assert_array_equal(sum_across_scan(line), line)


def _write_windows_file(path, first_slots, second_slots):
    path.write_text(
        'product = "epoch_image"\n'
        'release = "DR4_RC3"\n'
        'added_column = "window"\n'
        'size_along_column = "n_samp_al"\n'
        'size_across_column = "n_samp_ac"\n'
        'page = ""\n'
        "[[samples]]\n"
        'column = "sm_samples"\n'
        f"slots = {first_slots}\n"
        "[[samples]]\n"
        'column = "af19_samples"\n'
        f"slots = {second_slots}\n"
    )


def test_windows_file_that_lists_a_slot_twice_or_misses_one_raises(
    table, records, tmp_path
):
    twice_path = tmp_path / "twice.toml"
    _write_windows_file(twice_path, [0, 1], [1, 2, 3, 4, 5, 6, 7, 8, 9])
    with pytest.raises(SpecificationError, match="cover every slot once"):
        add_windows(table, _load_window_file(twice_path), records, _PRODUCT, _RELEASE)

    missing_path = tmp_path / "missing.toml"
    _write_windows_file(missing_path, [0], [1, 2, 3, 4, 5, 6, 7, 8])
    with pytest.raises(SpecificationError, match="cover every slot once"):
        add_windows(table, _load_window_file(missing_path), records, _PRODUCT, _RELEASE)


def test_packaged_windows_file_covers_every_slot_once(spec, table, records):
    tidy_table, _ = add_windows(table, spec, records, _PRODUCT, _RELEASE)
    assert len(tidy_table) == _ROWS * _SLOTS


def test_windows_source_has_no_typed_in_data_model_names():
    source_text = Path(gaia_io.windows.__file__).read_text()
    for forbidden_text in ['"sm_samples"', '"af19', "n_samp"]:
        assert forbidden_text not in source_text


def _load_reference_function():
    """Return epoch_image_windows_from_row of the gaia-orbits loader, or skip."""
    if _REFERENCE_PATH.is_file():
        try:
            module_spec = importlib.util.spec_from_file_location(
                "reference_image_loader", _REFERENCE_PATH
            )
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            return module.epoch_image_windows_from_row
        except Exception:
            pass
    pytest.importorskip("gaia_dr4")
    from gaia_dr4.loaders.image import epoch_image_windows_from_row

    return epoch_image_windows_from_row


def test_windows_equal_the_reference_loader(table, spec):
    """Compare our windows with the gaia-orbits reference.

    The reference, for each AF slot 1..9 with a non-empty window, yields a dict
    whose "samples" is the across-scan SUM of the window (shape (n_along,),
    float64).  It skips the SM and empty windows.  We compare, slot by slot,
    that array with ``sum_across_scan`` of our window; for a window with one
    across-scan sample the sum equals the window values themselves.
    """
    reference_function = _load_reference_function()
    tidy_table, _ = epoch_image(table, _RELEASE)
    for transit in range(_ROWS):
        row = {name: table[name][transit] for name in table.colnames}
        reference_windows = list(reference_function(row))
        sizes = _ALL_SIZES[transit]
        expected_slots = [
            slot for slot in range(1, _SLOTS) if sizes[slot][0] * sizes[slot][1] > 0
        ]
        assert [item["ccd"] for item in reference_windows] == expected_slots
        for item in reference_windows:
            our_window = _window_of_line(tidy_table, spec, transit, item["ccd"])
            our_profile = sum_across_scan(our_window)
            numpy.testing.assert_allclose(our_profile, item["samples"], rtol=1e-5)


def test_epoch_image_decodes_the_acquisition_flags_line_by_line(table):
    tidy_table, tidy_record = epoch_image(table, _RELEASE)
    flag_specs = gaia_io.flagbits.flag_specs(_PRODUCT, _RELEASE)
    assert [entry[0] for entry in tidy_record.decoded_flags] == [
        flag_spec.column for flag_spec in flag_specs
    ]
    for flag_spec in flag_specs:
        # (rows, slots) -> (rows * slots,): the same order as the tidy lines.
        line_values = numpy.asarray(table[flag_spec.column]).reshape(-1).astype(numpy.int64)
        for flag_bit in flag_spec.bits:
            column_name = f"{flag_spec.prefix}_{flag_bit.name}"
            expected = (line_values & (1 << (flag_bit.bit - flag_spec.bit_offset))) != 0
            assert numpy.asarray(tidy_table[column_name]).tolist() == expected.tolist()
        for flag_field in flag_spec.fields:
            column_name = f"{flag_spec.prefix}_{flag_field.name}"
            field_mask = (1 << flag_field.bit_count) - 1
            expected = (line_values >> flag_field.lowest_bit) & field_mask
            assert numpy.asarray(tidy_table[column_name]).tolist() == expected.tolist()


def test_epoch_image_adds_the_transit_id_parts_after_the_archive_columns(table, records):
    tidy_table, tidy_record = epoch_image(table, _RELEASE)
    assert len(tidy_record.transit_id_parts) > 0
    archive_names = [record.name for record in records]
    last_archive_position = max(tidy_table.colnames.index(name) for name in archive_names)
    for name in tidy_record.transit_id_parts:
        assert tidy_table.colnames.index(name) > last_archive_position
    assert tidy_table.colnames[:2] == ["transit_index", "ccd_index"]
    assert tidy_table.colnames[-1] == window_spec(_PRODUCT, _RELEASE).added_column


def _table_with_shapes(shape_cells):
    """Return the synthetic table with the given cells in the truncation column (one cell per transit)."""
    table = _synthetic_table(_ALL_SIZES)
    truncation = window_spec(_PRODUCT, _RELEASE).truncation
    cells = numpy.empty(_ROWS, dtype=object)
    for transit in range(_ROWS):
        cells[transit] = numpy.asarray(shape_cells[transit], dtype=numpy.int16)
    table[truncation.column] = cells
    return table, truncation


def test_packaged_windows_file_has_a_truncation_table():
    truncation = window_spec(_PRODUCT, _RELEASE).truncation
    assert truncation.slots == (2, 3, 4, 5, 6, 7, 8, 9)
    assert truncation.page.startswith("DR4-draft data model, p")
    assert truncation.added_column != window_spec(_PRODUCT, _RELEASE).added_column


def test_a_truncated_transit_marks_its_listed_windows_and_nothing_is_removed():
    # Transit 0: 2-D windows, no shape.  Transit 1: every sample full.
    # Transit 2: one sample that is not full; its AF9 window is empty.
    truncation = window_spec(_PRODUCT, _RELEASE).truncation
    full = truncation.full_value
    table, truncation = _table_with_shapes([[], [full] * 12, [full] * 17 + [full - 4]])
    tidy_table, tidy_record = epoch_image(table, _RELEASE)
    assert len(tidy_table) == _ROWS * _SLOTS
    marks = numpy.asarray(tidy_table[truncation.added_column]).reshape(_ROWS, _SLOTS)
    assert marks.dtype == bool
    assert not marks[0].any()
    assert not marks[1].any()
    # Slots 0 and 1 (Sky Mapper, AF1) are not listed; slot 9 has no window.
    assert marks[2].tolist() == [False, False] + [True] * 7 + [False]
    assert tidy_record.truncated_windows == ((truncation.added_column, 7),)
    # The windows stay the last column, and the warning is next to them.
    assert tidy_table.colnames[-1] == window_spec(_PRODUCT, _RELEASE).added_column
    assert tidy_table.colnames[-2] == truncation.added_column


def test_an_eliminated_sample_is_a_truncated_window():
    truncation = window_spec(_PRODUCT, _RELEASE).truncation
    full = truncation.full_value
    table, truncation = _table_with_shapes([[], [full] * 11 + [-1], [full] * 18])
    tidy_table, tidy_record = epoch_image(table, _RELEASE)
    marks = numpy.asarray(tidy_table[truncation.added_column]).reshape(_ROWS, _SLOTS)
    assert marks[1].tolist() == [False, False] + [True] * 8
    assert not marks[2].any()
    assert tidy_record.truncated_windows == ((truncation.added_column, 8),)


def test_a_windows_file_without_a_truncation_table_adds_no_warning(table, records, tmp_path):
    path = tmp_path / "plain.toml"
    _write_windows_file(path, [0], [1, 2, 3, 4, 5, 6, 7, 8, 9])
    plain_spec = _load_window_file(path)
    assert plain_spec.truncation is None
    tidy_table, tidy_record = add_windows(table, plain_spec, records, _PRODUCT, _RELEASE)
    assert tidy_record.truncated_windows == ()
    assert window_spec(_PRODUCT, _RELEASE).truncation.added_column not in tidy_table.colnames


@pytest.mark.parametrize(
    "truncation_lines",
    [
        'column = "c"\nfull_value = 11\nslots = [2]\nadded_column = "t"\n',  # no page
        'column = "c"\nfull_value = "11"\nslots = [2]\nadded_column = "t"\npage = ""\n',
        'column = "c"\nfull_value = 11\nslots = []\nadded_column = "t"\npage = ""\n',
        'column = "c"\nfull_value = 11\nslots = [-1]\nadded_column = "t"\npage = ""\n',
    ],
)
def test_a_bad_truncation_table_raises(tmp_path, truncation_lines):
    path = tmp_path / "bad.toml"
    _write_windows_file(path, [0], [1, 2, 3, 4, 5, 6, 7, 8, 9])
    path.write_text(path.read_text() + "[truncation]\n" + truncation_lines)
    with pytest.raises(SpecificationError, match="truncation"):
        _load_window_file(path)
