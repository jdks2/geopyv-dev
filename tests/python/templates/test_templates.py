"""
Phase 3 validation tests for geopyv_dev Mask (local, circle and square shapes).

Asserts golden values from the Rust implementation using the unified Mask API.
Coordinate convention: pixel_offsets[:, 0] = x-offset, pixel_offsets[:, 1] = y-offset.
"""

import numpy as np
import pytest

from geopyv_dev import Mask


# ---------------------------------------------------------------------------
# Tests: circle shape
# ---------------------------------------------------------------------------

def test_circle_shape_attr():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.shape == "circle"



def test_circle_size():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.size == 5


def test_circle_n_px():
    """81 lattice points within radius 5."""
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.pixel_count == 81


def test_circle_coords_shape():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.pixel_offsets.shape == (81, 2)


def test_circle_coords_dtype():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.pixel_offsets.dtype == np.float64


def test_circle_first_coord():
    """First coord in row-major scan: row=0, col=5 → [x=0, y=-5]."""
    t = Mask(mask_type="local", shape="circle", size=5)
    np.testing.assert_array_equal(t.pixel_offsets[0], [0.0, -5.0])


def test_circle_last_coord():
    """Last coord: row=10, col=5 → [x=0, y=5]."""
    t = Mask(mask_type="local", shape="circle", size=5)
    np.testing.assert_array_equal(t.pixel_offsets[-1], [0.0, 5.0])


def test_circle_coord_range():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert np.min(t.pixel_offsets) >= -5
    assert np.max(t.pixel_offsets) <= 5


def test_circle_subset_mask_shape():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.binary.shape == (11, 11)


def test_circle_subset_mask_centre():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.binary[5, 5] == 1


def test_circle_subset_mask_poles():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.binary[0, 5] == 1  # top pole
    assert t.binary[5, 0] == 1  # left pole


def test_circle_subset_mask_corners():
    t = Mask(mask_type="local", shape="circle", size=5)
    assert t.binary[0, 0] == 0
    assert t.binary[0, 10] == 0
    assert t.binary[10, 0] == 0
    assert t.binary[10, 10] == 0


def test_circle_repr():
    t = Mask(mask_type="local", shape="circle", size=10)
    assert "circle" in repr(t)
    assert "10" in repr(t)


def test_circle_default_size():
    t = Mask(mask_type="local", shape="circle")
    assert t.size == 25


# ---------------------------------------------------------------------------
# Tests: square shape
# ---------------------------------------------------------------------------

def test_square_shape_attr():
    t = Mask(mask_type="local", shape="square", size=5)
    assert t.shape == "square"



def test_square_size():
    t = Mask(mask_type="local", shape="square", size=5)
    assert t.size == 5


def test_square_n_px():
    t = Mask(mask_type="local", shape="square", size=5)
    assert t.pixel_count == 121


def test_square_coords_shape():
    t = Mask(mask_type="local", shape="square", size=5)
    assert t.pixel_offsets.shape == (121, 2)


def test_square_first_coord():
    """First entry: x=-5, y=-5."""
    t = Mask(mask_type="local", shape="square", size=5)
    np.testing.assert_array_equal(t.pixel_offsets[0], [-5.0, -5.0])


def test_square_last_coord():
    """Last entry: x=5, y=5."""
    t = Mask(mask_type="local", shape="square", size=5)
    np.testing.assert_array_equal(t.pixel_offsets[-1], [5.0, 5.0])


def test_square_subset_mask_all_ones():
    t = Mask(mask_type="local", shape="square", size=5)
    assert np.all(t.binary == 1)


def test_square_repr():
    t = Mask(mask_type="local", shape="square", size=7)
    assert "square" in repr(t)
    assert "7" in repr(t)


def test_square_default_size():
    t = Mask(mask_type="local", shape="square")
    assert t.size == 25


# ---------------------------------------------------------------------------
# Tests: unknown shape
# ---------------------------------------------------------------------------

def test_unknown_shape_raises():
    with pytest.raises(Exception):
        Mask(mask_type="local", shape="triangle", size=5)


