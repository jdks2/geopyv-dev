"""
Tests for geopyv_dev.Subset (images at construction, solve mutates in place).

Tolerance tiers (per plan):
  Tier B  rtol=1e-8   B-spline intensity interpolation
  Tier C  rtol=1e-5   Solver outputs (ZNCC, warp at convergence)

Golden values are captured from geopyv_dev.  They do NOT match the original
geopyv Python package: geopyv_dev's B-spline prefilter
(`image.rs::build_kernel`) corrects a one-sample kernel-phase error in
geopyv's `image.py::_get_C` that shifts every interpolated intensity by
(1, 1) px.  Reference-subset quantities (f_m, delta_f, sssig, ...) and the
converged translation therefore differ from geopyv by that one-pixel offset.
They also differ because geopyv_dev's spline gradient is taken at the query
point itself (`image.rs::qt_dpoly`, 2026-11-04); geopyv took it at the pixel
corner below (sssig 430193.49, ICGN p[0] 0.0338914761, FAGN p[0] 0.0334467004
before that fix).
"""

import os
import tempfile
import warnings

import cv2
import numpy as np
import pytest

from geopyv_dev import Image, Subset, Mask

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

TESTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "geopyv", "tests"
)
REF_JPG = os.path.join(TESTS_DIR, "ref.jpg")
TAR_JPG = os.path.join(TESTS_DIR, "tar.jpg")
IMAGES_AVAILABLE = os.path.exists(REF_JPG) and os.path.exists(TAR_JPG)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COORD = [200.43, 200.76]
# The goldens below were captured at max_update_norm=1e-3 (the old Subset
# default); the default is now 1e-5, so golden comparisons pass it explicitly.
GOLDEN_NORM = 1e-3
RADIUS = 25
BORDER = 20

GOLDEN_N_PX = 1961
GOLDEN_F_M = 72.4607678591
GOLDEN_DELTA_F = 3166.7538783369
GOLDEN_SSSIG = 436891.1726101164
GOLDEN_SIGMA_INT = 71.5114385032

GOLDEN_ICGN_O1_ZNCC = 0.9999868118
GOLDEN_ICGN_O1_ITERS = 3
GOLDEN_ICGN_O1_P = [
    3.37212712e-02, 3.48352532e-02,
    8.64913540e-05, -5.44238092e-05,
    1.92803733e-05, -6.03563472e-05,
]

GOLDEN_FAGN_O1_ZNCC = 0.9999868125
GOLDEN_FAGN_O1_ITERS = 3
GOLDEN_FAGN_O1_P = [
    3.37782191e-02, 3.46451578e-02,
    9.05262033e-05, -5.74550788e-05,
    1.94298350e-05, -5.87262168e-05,
]

pytestmark = pytest.mark.skipif(
    not IMAGES_AVAILABLE,
    reason="test images not found (geopyv/tests/ref.jpg, tar.jpg)",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def warp_of(s):
    """The solved result in the solver's warp layout (2, 6 or 12 terms), for
    comparison with the golden warp vectors."""
    u, v = s.displacement
    if s.subset_order == 0:
        return [u, v]
    g = np.asarray(s.displacement_gradient)
    w = [u, v, g[0, 0], g[1, 0], g[0, 1], g[1, 1]]
    if s.subset_order == 2:
        h = np.asarray(s.displacement_second_gradient)
        w += [h[0, 0, 0], h[1, 0, 0], h[0, 0, 1], h[1, 0, 1], h[0, 1, 1], h[1, 1, 1]]
    return w


def _preprocess(filepath):
    """BGR → greyscale → GaussianBlur (matches geopyv Image)."""
    img = cv2.imread(filepath, cv2.IMREAD_COLOR)
    gs = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gs, (5, 5), sigmaX=1.1, sigmaY=1.1)


# ---------------------------------------------------------------------------
# Module-scope fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ref_img():
    gs = _preprocess(REF_JPG).astype(np.float64)
    return Image(pixel_intensities=gs, border=BORDER)


@pytest.fixture(scope="module")
def tar_img():
    gs = _preprocess(TAR_JPG).astype(np.float64)
    return Image(pixel_intensities=gs, border=BORDER)


@pytest.fixture(scope="module")
def tmpl():
    return Mask(mask_type="local", shape="circle", size=RADIUS)


@pytest.fixture(scope="module")
def ref_img_with_path():
    """Image loaded from file — has a filepath attribute for save/load tests."""
    return Image(path=REF_JPG, border=BORDER)


@pytest.fixture(scope="module")
def tar_img_with_path():
    return Image(path=TAR_JPG, border=BORDER)


@pytest.fixture(scope="module")
def unsolved_subset(ref_img, tar_img, tmpl):
    """A fresh, unsolved Subset."""
    return Subset(COORD, tmpl, ref_img, tar_img)


# ---------------------------------------------------------------------------
# Construction and reference quantities (Tier B: rtol=1e-8)
# ---------------------------------------------------------------------------


class TestSubsetConstruction:
    def test_n_px(self, unsolved_subset):
        assert unsolved_subset.pixel_count == GOLDEN_N_PX

    def test_position(self, unsolved_subset):
        assert unsolved_subset.position[0] == pytest.approx(COORD[0], rel=1e-12)
        assert unsolved_subset.position[1] == pytest.approx(COORD[1], rel=1e-12)

    def test_local_mask(self, unsolved_subset):
        assert unsolved_subset.local_mask.shape == "circle"
        assert unsolved_subset.local_mask.size == RADIUS

    def test_order_default(self, unsolved_subset):
        assert unsolved_subset.subset_order == 1

    def test_solved_false_before_solve(self, unsolved_subset):
        assert unsolved_subset.solved is False

    def test_f_coords_shape(self, unsolved_subset):
        assert unsolved_subset._f_coords.shape == (GOLDEN_N_PX, 2)

    def test_f_coords_range(self, unsolved_subset):
        fc = unsolved_subset._f_coords
        assert float(fc[:, 0].min()) == pytest.approx(COORD[0] - RADIUS, rel=1e-12)
        assert float(fc[:, 0].max()) == pytest.approx(COORD[0] + RADIUS, rel=1e-12)

    def test_f_shape(self, unsolved_subset):
        assert unsolved_subset._f.shape == (GOLDEN_N_PX,)

    def test_f_m(self, unsolved_subset):
        assert unsolved_subset._f_m == pytest.approx(GOLDEN_F_M, rel=1e-8)

    def test_delta_f(self, unsolved_subset):
        assert unsolved_subset._delta_f == pytest.approx(GOLDEN_DELTA_F, rel=1e-8)

    def test_grad_f_shape(self, unsolved_subset):
        assert unsolved_subset._grad_f.shape == (GOLDEN_N_PX, 2)

    def test_grad_f_finite(self, unsolved_subset):
        assert np.all(np.isfinite(unsolved_subset._grad_f))

    def test_sssig(self, unsolved_subset):
        assert unsolved_subset._sssig == pytest.approx(GOLDEN_SSSIG, rel=1e-8)

    def test_pixel_intensity_std(self, unsolved_subset):
        assert unsolved_subset.pixel_intensity_std == pytest.approx(GOLDEN_SIGMA_INT, rel=1e-8)

    def test_reference_image_accessible(self, unsolved_subset):
        assert unsolved_subset.reference_image is not None

    def test_target_image_accessible(self, unsolved_subset):
        assert unsolved_subset.target_image is not None

    def test_order0_construction(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=0)
        assert s.subset_order == 0
        assert s.solved is False

    def test_order2_construction(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=2)
        assert s.subset_order == 2
        assert s.solved is False

    def test_invalid_order_raises(self, ref_img, tar_img, tmpl):
        with pytest.raises(ValueError):
            Subset(COORD, tmpl, ref_img, tar_img, subset_order=3)


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------


class TestResultsBeforeSolve:
    """Results raise until solved (as on every object); settings read None."""

    @pytest.mark.parametrize("name", ["displacement", "displacement_gradient", "displacement_second_gradient",
                                      "c_zncc", "c_znssd", "converged", "iterations", "update_norm", "history"])
    def test_result_raises(self, unsolved_subset, name):
        with pytest.raises(RuntimeError, match="not been solved"):
            getattr(unsolved_subset, name)

    def test_settings_read_none(self, unsolved_subset):
        assert unsolved_subset.min_c_zncc is None and unsolved_subset.max_update_norm is None


class TestRepr:
    def test_repr_unsolved(self, unsolved_subset):
        r = repr(unsolved_subset)
        assert "Subset" in r
        assert "solved=False" in r

    def test_repr_solved(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve()
        r = repr(s)
        assert "solved=True" in r
        assert "displacement=" in r

    def test_repr_contains_pixel_count(self, unsolved_subset):
        assert "pixel_count" in repr(unsolved_subset)


# ---------------------------------------------------------------------------
# ICGN solver (Tier C: rtol=1e-5)
# ---------------------------------------------------------------------------


class TestSolveICGN:
    @pytest.fixture(scope="class")
    def solved(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="icgn", max_update_norm=GOLDEN_NORM)
        return s

    def test_returns_none(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        rv = s.solve()
        assert rv is None

    def test_solved_true_after_solve(self, solved):
        assert solved.solved is True

    def test_converges_order1(self, solved):
        assert solved.converged is True

    def test_zncc_order1(self, solved):
        assert solved.c_zncc == pytest.approx(GOLDEN_ICGN_O1_ZNCC, rel=1e-5)

    def test_iterations_order1(self, solved):
        assert solved.iterations == GOLDEN_ICGN_O1_ITERS

    def test_p_order1(self, solved):
        for i, (got, exp) in enumerate(zip(warp_of(solved), GOLDEN_ICGN_O1_P)):
            assert got == pytest.approx(exp, rel=1e-5), f"p[{i}]: {got} != {exp}"

    def test_p_length_order1(self, solved):
        assert solved.displacement_second_gradient is None

    def test_znssd_range(self, solved):
        assert 0.0 <= solved.c_znssd <= 4.0

    def test_zncc_from_znssd(self, solved):
        assert solved.c_zncc == pytest.approx(1.0 - solved.c_znssd / 2.0, rel=1e-12)

    def test_history_length(self, solved):
        assert set(solved.history) == {"update_norm", "c_zncc", "c_znssd"}
        assert len(solved.history["update_norm"]) == solved.iterations
        assert solved.history["update_norm"][-1] == solved.update_norm

    def test_settings_recorded(self, solved):
        assert solved.solver == "icgn"
        assert solved.max_update_norm == GOLDEN_NORM
        assert solved.max_iterations == 50
        assert solved.min_c_zncc == 0.75
        assert solved.subset_adaptivity is False
        assert solved.rigid_grains is False
        assert solved.initial_displacement == [0.0, 0.0]

    def test_converges_order2(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=2)
        s.solve(solver="icgn")
        assert s.converged
        assert s.c_zncc > 0.999
        assert s.displacement_second_gradient is not None

    def test_max_iterations_respected(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(max_update_norm=1e-20, max_iterations=1)
        assert s.iterations == 1
        assert not s.converged


# ---------------------------------------------------------------------------
# FAGN solver (Tier C: rtol=1e-5)
# ---------------------------------------------------------------------------


class TestSolveFAGN:
    @pytest.fixture(scope="class")
    def solved(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="fagn", max_update_norm=GOLDEN_NORM)
        return s

    def test_solved_true(self, solved):
        assert solved.solved is True

    def test_converges_order1(self, solved):
        assert solved.converged is True

    def test_zncc_order1(self, solved):
        assert solved.c_zncc == pytest.approx(GOLDEN_FAGN_O1_ZNCC, rel=1e-5)

    def test_iterations_order1(self, solved):
        assert solved.iterations == GOLDEN_FAGN_O1_ITERS

    def test_p_order1(self, solved):
        for i, (got, exp) in enumerate(zip(warp_of(solved), GOLDEN_FAGN_O1_P)):
            assert got == pytest.approx(exp, rel=1e-5), f"p[{i}]: {got} != {exp}"

    def test_p_length_order1(self, solved):
        assert solved.displacement_second_gradient is None

    def test_converges_order2(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=2)
        s.solve(solver="fagn")
        assert s.converged
        assert s.c_zncc > 0.999

    def test_max_iterations_respected(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="fagn", max_update_norm=1e-20, max_iterations=1)
        assert s.iterations == 1
        assert not s.converged


# ---------------------------------------------------------------------------
# Unified solve() dispatcher
# ---------------------------------------------------------------------------


class TestSolveDispatcher:
    def test_icgn_solver(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="icgn", max_update_norm=GOLDEN_NORM)
        assert s.solved
        assert s.c_zncc == pytest.approx(GOLDEN_ICGN_O1_ZNCC, rel=1e-5)

    def test_fagn_solver(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="fagn", max_update_norm=GOLDEN_NORM)
        assert s.solved
        assert s.c_zncc == pytest.approx(GOLDEN_FAGN_O1_ZNCC, rel=1e-5)

    def test_default_solver_is_icgn(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(max_update_norm=GOLDEN_NORM)
        assert s.solver == "icgn"
        assert s.c_zncc == pytest.approx(GOLDEN_ICGN_O1_ZNCC, rel=1e-5)

    def test_unknown_solver_raises(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        with pytest.raises(ValueError, match="solver"):
            s.solve(solver="unknown_algo")
        assert not s.solved

    def test_unknown_argument_raises(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        for removed in ("method", "p_0", "max_norm", "tolerance", "solver_options"):
            with pytest.raises(TypeError):
                s.solve(**{removed: None})

    def test_default_max_update_norm(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve()
        assert s.max_update_norm == 1e-5
        assert s.c_zncc == pytest.approx(GOLDEN_ICGN_O1_ZNCC, rel=1e-5)


# ---------------------------------------------------------------------------
# Warp-adequacy diagnostic (eta_u/eta_v, residual_map) -- order-1 and order-2.
#
# Real photographed ref.jpg/tar.jpg at this coord/radius is a near-rigid,
# well-converged case (GOLDEN_ICGN_O1_ZNCC ~ 0.999987) -- i.e. the "adequate"
# side of the report's adequate/under-fit split, so both eta and the
# residual map should be small, not merely "some finite number". This
# doesn't exercise the "under-fit" side (that needs a manufactured
# quadratic/localised-displacement image pair, not the fixed real fixture
# images this test module uses) -- see the plan discussion for that gap.
#
# Order-2's omitted modes are cubic, not the report's own (order-1,
# quadratic) case -- see `omitted_mode_diagnostic`'s doc comment in
# `src/subset.rs` for the caveat that this extension isn't itself validated
# by the report.
# ---------------------------------------------------------------------------


class TestWarpAdequacyDiagnostic:
    def test_eta_present_for_order0(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=0)
        s.solve(solver="icgn")
        assert s._eta_u is not None
        assert s._eta_v is not None
        assert s._eta_u >= 0.0
        assert s._eta_v >= 0.0

    def test_eta_present_for_order1(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="icgn")
        assert s._eta_u is not None
        assert s._eta_v is not None
        assert s._eta_u >= 0.0
        assert s._eta_v >= 0.0

    def test_eta_present_for_order2(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=2)
        s.solve(solver="icgn")
        assert s._eta_u is not None
        assert s._eta_v is not None
        assert s._eta_u >= 0.0
        assert s._eta_v >= 0.0

    def test_eta_none_when_unsolved(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        assert s._eta_u is None
        assert s._eta_v is None

    def test_eta_small_for_well_converged_real_subset_order0(self, ref_img, tar_img, tmpl):
        # This fixture pair's true deformation is nearly rigid (order-1's
        # golden gradient terms are ~1e-4, see GOLDEN_ICGN_O1_P), so a
        # translation-only fit should still converge well here.
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=0)
        s.solve(solver="icgn")
        assert s._eta_u < 0.5
        assert s._eta_v < 0.5

    def test_eta_small_for_well_converged_real_subset(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="icgn")
        assert s._eta_u < 0.5
        assert s._eta_v < 0.5

    def test_eta_small_for_well_converged_real_subset_order2(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=2)
        s.solve(solver="icgn")
        assert s._eta_u < 0.5
        assert s._eta_v < 0.5

    def test_eta_fagn_also_populated(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="fagn")
        assert s._eta_u is not None
        assert s._eta_v is not None

    def test_residual_map_shape_matches_n_px(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="icgn")
        residual = s._residual_map()
        assert residual.shape == (s.pixel_count,)

    def test_residual_map_small_for_well_converged_real_subset(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="icgn")
        residual = s._residual_map()
        assert np.abs(residual).mean() < 0.1

    def test_residual_map_raises_when_unsolved(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        with pytest.raises(Exception):
            s._residual_map()

    def test_inspect_residual_does_not_raise(self, ref_img, tar_img, tmpl):
        import matplotlib.pyplot as plt
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(solver="icgn")
        fig, ax = s.inspect(residual=True, show=False, block=False)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Starting guess and result shape per order
# ---------------------------------------------------------------------------


class TestInitialDisplacement:
    @pytest.mark.parametrize("order, has_second", [(0, False), (1, False), (2, True)])
    def test_result_shape_per_order(self, ref_img, tar_img, tmpl, order, has_second):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=order)
        s.solve()
        assert s.solved
        assert len(s.displacement) == 2
        assert np.asarray(s.displacement_gradient).shape == (2, 2)
        assert (s.displacement_second_gradient is not None) == has_second

    def test_order0_gradient_is_zero(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img, subset_order=0)
        s.solve()
        assert np.all(np.asarray(s.displacement_gradient) == 0.0)

    def test_initial_guess_recorded(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        s.solve(initial_displacement=(0.03, 0.03), initial_displacement_gradient=[[1e-4, 0.0], [0.0, 1e-4]])
        assert s.initial_displacement == [0.03, 0.03]
        assert s.initial_displacement_gradient == [[1e-4, 0.0], [0.0, 1e-4]]
        assert s.c_zncc == pytest.approx(GOLDEN_ICGN_O1_ZNCC, rel=1e-5)


# ---------------------------------------------------------------------------
# Save / load (Section G)
# ---------------------------------------------------------------------------


class TestSaveLoad:
    def test_save_unsolved_raises(self, ref_img, tar_img, tmpl):
        s = Subset(COORD, tmpl, ref_img, tar_img)
        with tempfile.NamedTemporaryFile(suffix=".pyv") as f:
            with pytest.raises(RuntimeError):
                s.save(f.name)

    def test_save_load_roundtrip(self, ref_img_with_path, tar_img_with_path, tmpl):
        """Solve, save, load, assert key fields are preserved."""
        import geopyv_dev as gp
        s = Subset(COORD, tmpl, ref_img_with_path, tar_img_with_path)
        s.solve()

        with tempfile.NamedTemporaryFile(suffix=".pyv", delete=False) as f:
            path = f.name

        try:
            s.save(path)
            loaded = gp.load(path)

            assert loaded.position[0] == pytest.approx(s.position[0], rel=1e-12)
            assert loaded.position[1] == pytest.approx(s.position[1], rel=1e-12)
            assert loaded.local_mask.size == s.local_mask.size
            assert loaded.c_zncc == pytest.approx(s.c_zncc, rel=1e-12)
            for got, exp in zip(warp_of(loaded), warp_of(s)):
                assert got == pytest.approx(exp, rel=1e-12)
            assert loaded.solved is True
            assert loaded.max_update_norm == s.max_update_norm
            assert loaded._eta_u == pytest.approx(s._eta_u, rel=1e-12)
            assert loaded._eta_v == pytest.approx(s._eta_v, rel=1e-12)
        finally:
            os.unlink(path)

    def test_load_restores_images(self, ref_img_with_path, tar_img_with_path, tmpl):
        """After load, the reference image is available with its path."""
        import geopyv_dev as gp
        s = Subset(COORD, tmpl, ref_img_with_path, tar_img_with_path)
        s.solve()

        with tempfile.NamedTemporaryFile(suffix=".pyv", delete=False) as f:
            path = f.name

        try:
            s.save(path)
            loaded = gp.load(path)
            assert loaded.reference_image is not None
            assert loaded.reference_image_path is not None
            assert "ref" in loaded.reference_image_path.lower()
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Cross-solver consistency
# ---------------------------------------------------------------------------


class TestSolverConsistency:
    def test_icgn_fagn_zncc_close(self, ref_img, tar_img, tmpl):
        si = Subset(COORD, tmpl, ref_img, tar_img)
        si.solve(solver="icgn")
        sf = Subset(COORD, tmpl, ref_img, tar_img)
        sf.solve(solver="fagn")
        assert abs(si.c_zncc - sf.c_zncc) < 1e-4

    def test_icgn_fagn_displacement_close(self, ref_img, tar_img, tmpl):
        si = Subset(COORD, tmpl, ref_img, tar_img)
        si.solve(solver="icgn")
        sf = Subset(COORD, tmpl, ref_img, tar_img)
        sf.solve(solver="fagn")
        assert abs(si.displacement[0] - sf.displacement[0]) < 1e-3
        assert abs(si.displacement[1] - sf.displacement[1]) < 1e-3

