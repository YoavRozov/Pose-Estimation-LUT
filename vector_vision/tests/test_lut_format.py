"""The binary table format. The byte offsets here are what a C++ reader has to use."""
import dataclasses
import struct
import sys

import numpy as np
import pytest

from vector_vision.lut_format import build_table, read_table, write_table

INFO = dict(tag_id=7, partner_id=23, n_theta=4, x_min=1.0, y_min=0.5, xy_resolution=0.05, theta_resolution_deg=90.0,
            field_length=16.541, field_width=8.069, fx=1000.0, fy=1001.0, cx=640.0, cy=360.0,
            image_width=1280, image_height=720, cam_to_robot=[0.25, 0, 0.3, 0, 0, 0, 1],
            field_layout="some-map.json")
# (theta, x, y) grid indices, sorted. Runs: (0,2,3..5), (0,2,9), (0,3,10), (2,3,11)
IT = np.array([0, 0, 0, 0, 0, 2])
IX = np.array([2, 2, 2, 2, 3, 3])
IY = np.array([3, 4, 5, 9, 10, 11])


@pytest.fixture
def corners():
    c = np.random.default_rng(0).uniform(-0.5, 719.5, (6, 8)).astype(np.float32)
    c[0, 0], c[1, 0] = -0.5, 1279.5  # both ends of the valid range
    return c


def test_file_round_trip(tmp_path, corners):
    write_table(tmp_path / "t.lut", build_table(IT, IX, IY, corners, INFO))
    table = read_table(tmp_path / "t.lut")
    np.testing.assert_allclose(table.poses(), np.column_stack([1.0 + IX * 0.05, 0.5 + IY * 0.05, np.radians(IT * 90.0)]),
                               atol=1e-6)
    np.testing.assert_allclose(table.corners_px(), corners, atol=0.0101)
    assert table.header["field_layout"] == b"some-map.json"


def test_byte_layout(tmp_path, corners):
    write_table(tmp_path / "t.lut", build_table(IT, IX, IY, corners, INFO))
    raw = (tmp_path / "t.lut").read_bytes()
    assert raw[:8] == b"VVLUT\0\0\0"
    assert struct.unpack_from("<6I", raw, 8) == (1, 7, 6, 4, 4, 23)  # version, tag, entries, runs, thetas, partner
    assert struct.unpack_from("<4d", raw, 32) == (1.0, 0.5, 0.05, 90.0)
    assert struct.unpack_from("<2d", raw, 64) == (16.541, 8.069)
    scale, offset = struct.unpack_from("<2d", raw, 80)
    assert struct.unpack_from("<5I", raw, 256) == (0, 3, 3, 4, 4)  # first run of each theta
    assert struct.unpack_from("<5I", raw, 276) == (0, 3, 4, 5, 6)  # first entry of each run
    assert struct.unpack_from("<4H", raw, 296) == (2, 2, 3, 3)  # x index of each run
    assert struct.unpack_from("<4H", raw, 304) == (3, 9, 10, 11)  # first y index of each run
    first = np.array(struct.unpack_from("<8H", raw, 312)) / scale - offset
    np.testing.assert_allclose(first, corners[0], atol=0.0101)
    assert len(raw) == 312 + 6 * 16


def test_empty_table(tmp_path):
    none = np.array([], dtype=int)
    write_table(tmp_path / "t.lut", build_table(none, none, none, np.zeros((0, 8)), INFO))
    assert read_table(tmp_path / "t.lut").poses().shape == (0, 3)


def test_unsorted_entries_are_rejected(corners):
    with pytest.raises(ValueError, match="sorted"):
        build_table(IT[::-1], IX[::-1], IY[::-1], corners, INFO)


def test_other_files_and_truncated_files_are_rejected(tmp_path, corners):
    path = tmp_path / "t.lut"
    path.write_bytes(b"x" * 400)
    with pytest.raises(ValueError, match="not a"):
        read_table(path)
    write_table(path, build_table(IT, IX, IY, corners, INFO))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="size"):
        read_table(path)


def test_replacing_a_table_that_is_in_use(tmp_path, corners):
    """Windows doesn't allow replacing a memory-mapped file: say so clearly and keep the old table."""
    path = tmp_path / "t.lut"
    table = build_table(IT, IX, IY, corners, INFO)
    write_table(path, table)
    in_use = read_table(path)
    if sys.platform == "win32":
        with pytest.raises(OSError, match="in use"):
            write_table(path, table)
    else:
        write_table(path, table)
    np.testing.assert_array_equal(in_use.corners, table.corners)
    assert [p.name for p in tmp_path.iterdir()] == ["t.lut"]  # no temporary files left


def test_interrupted_writing_keeps_the_old_table(tmp_path, corners):
    path = tmp_path / "t.lut"
    table = build_table(IT, IX, IY, corners, INFO)
    write_table(path, table)
    before = path.read_bytes()
    with pytest.raises(AttributeError):
        write_table(path, dataclasses.replace(table, corners=None))  # fails after the first parts are written
    assert path.read_bytes() == before
