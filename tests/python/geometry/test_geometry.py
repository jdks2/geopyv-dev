"""
Phase 3 validation tests for geopyv_dev geometry (region, meshing).

Asserts the same golden values established by the Phase 1 fixtures in
geopyv/tests/geometry/*/fixtures.py against the Rust implementation.
"""

import numpy as np
import pytest

from geopyv_dev import CircleRegion, Mask, PathRegion
from geopyv_dev._geopyv_dev import _internal

region_mask = _internal.region_mask


# ===========================================================================
# Region
# ===========================================================================

class TestCircleRegion:
    def test_vertex_count(self):
        expected = max(6, int(2 * np.pi * 50.0 / 20.0))
        r = CircleRegion([100.0, 100.0], radius=50.0, vertex_spacing=20.0)
        assert r.positions.shape == (expected, 2)

    def test_vertices_on_circle(self):
        centre = np.array([50.0, 50.0])
        r = CircleRegion(centre.tolist(), radius=30.0, vertex_spacing=10.0)
        dists = np.sqrt(np.sum((r.positions - centre) ** 2, axis=1))
        np.testing.assert_allclose(dists, 30.0, rtol=1e-12)

    def test_minimum_six_vertices(self):
        r = CircleRegion([0.0, 0.0], radius=5.0, vertex_spacing=100.0)
        assert r.positions.shape[0] == 6

    def test_description_getters(self):
        r = CircleRegion([1.0, 2.0], radius=10.0, vertex_spacing=5.0, tracking="rigid",
                         region_mask_subsets=False)
        assert (r.centre, r.radius, r.vertex_spacing) == ([1.0, 2.0], 10.0, 5.0)
        assert r.tracking == "rigid" and r.region_mask_subsets is False
        assert r.tracking_local_mask.shape == "circle" and r.tracking_local_mask.size == 10

    def test_defaults(self):
        r = CircleRegion([0.0, 0.0])
        assert r.radius == 50.0 and r.tracking == "flexible" and r.region_mask_subsets is True

    def test_tracking_local_mask_given(self):
        r = CircleRegion([0.0, 0.0], tracking="rigid",
                         tracking_local_mask=Mask(mask_type="local", shape="square", size=12))
        assert r.tracking_local_mask.shape == "square" and r.tracking_local_mask.size == 12

    def test_bad_tracking_raises(self):
        with pytest.raises(Exception, match="tracking"):
            CircleRegion([0.0, 0.0], tracking="R")
        with pytest.raises(Exception, match="defined"):
            CircleRegion([0.0, 0.0], tracking="defined")

    def test_immutable(self):
        r = CircleRegion([0.0, 0.0])
        with pytest.raises(AttributeError):
            r.positions = np.zeros((6, 2))
        for gone in ("current_nodes", "history_nodes", "store_flexible", "update", "counter", "hard", "option"):
            assert not hasattr(r, gone)

    def test_repr(self):
        r = CircleRegion([0.0, 0.0])
        assert "CircleRegion" in repr(r) and "flexible" in repr(r)


class TestPathRegion:
    def test_auto_centre(self):
        nodes = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
        r = PathRegion(nodes)
        np.testing.assert_allclose(r.centre, [2.0, 2.0], atol=1e-12)
        np.testing.assert_array_equal(r.positions, nodes)

    def test_explicit_centre(self):
        nodes = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]])
        r = PathRegion(nodes, centre=[1.0, 0.5])
        np.testing.assert_allclose(r.centre, [1.0, 0.5], atol=1e-12)

    def test_defined_takes_a_polygon_per_image(self):
        nodes = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]])
        per_image = np.stack([nodes + k for k in range(3)])
        r = PathRegion(per_image, tracking="defined")
        assert r.tracking == "defined"
        np.testing.assert_array_equal(r.positions, per_image)
        with pytest.raises(TypeError, match="n_images"):
            PathRegion(nodes, tracking="defined")
        with pytest.raises(TypeError, match="N, 2"):
            PathRegion(per_image)

    def test_too_few_vertices_raises(self):
        with pytest.raises(Exception, match="N >= 3"):
            PathRegion(np.zeros((2, 2)))

    def test_repr(self):
        nodes = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]])
        assert "PathRegion" in repr(PathRegion(nodes))


# ===========================================================================
# Meshing
# ===========================================================================

class TestRegionMask:
    def test_shape(self):
        bn = np.array([[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]])
        m = region_mask((50, 50), bn)
        assert m.shape == (50, 50)

    def test_dtype(self):
        bn = np.array([[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]])
        m = region_mask((50, 50), bn)
        assert m.dtype == np.uint8

    def test_interior_is_one(self):
        bn = np.array([[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]])
        m = region_mask((50, 50), bn)
        assert m[25, 25] == 1

    def test_exterior_is_zero(self):
        bn = np.array([[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]])
        m = region_mask((50, 50), bn)
        assert m[2, 2] == 0

    def test_soft_boundary_fills_all(self):
        bn = np.array([[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]])
        m = region_mask((20, 20), bn, boundary_hard=False)
        assert np.all(m == 1)

    def test_exclusion_zeros_interior(self):
        boundary = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]])
        exclusion = np.array([[15.0, 15.0], [30.0, 15.0], [30.0, 30.0], [15.0, 30.0]])
        m = region_mask((50, 50), boundary, exclusion_positions=[exclusion], exclusions_hard=[True])
        assert m[22, 22] == 0  # well inside exclusion
        assert m[5, 5] == 1    # outside exclusion


