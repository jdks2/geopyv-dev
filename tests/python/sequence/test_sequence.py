"""
Phase 3 validation tests for geopyv_dev.sequence.

Mirrors the Phase 1 fixture tests in geopyv/tests/sequence/fixtures.py,
asserting the same golden values via geopyv_dev.

Tolerance tiers (per plan):
  Tier A  atol=1e-12  pure matrix algebra
  Tier B  rtol=1e-8   floating-point arithmetic chains
"""

import os
import shutil
import numpy as np
import pytest

from geopyv_dev import (
    Sequence,
    Mask,
    PathRegion,
)
from geopyv_dev import Mesh

# ---------------------------------------------------------------------------
# Boundary for sequence construction tests
# ---------------------------------------------------------------------------

_SQUARE_BOUNDARY = np.array(
    [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]],
    dtype=np.float64,
)


# Test image paths (relative to the repository root).
_HERE = os.path.dirname(__file__)
REF_IMG = os.path.abspath(os.path.join(_HERE, "../../../../geopyv/tests/ref.jpg"))
TAR_IMG = os.path.abspath(os.path.join(_HERE, "../../../../geopyv/tests/tar.jpg"))
IMAGE_DIR = os.path.dirname(REF_IMG)
IMAGES_AVAILABLE = os.path.isfile(REF_IMG) and os.path.isfile(TAR_IMG)

# ===========================================================================
# Tests: Sequence construction validation
# ===========================================================================


def test_sequence_too_few_images_raises(tmp_path):
    """Sequence with only one image in the directory raises an error."""
    (tmp_path / "img_001.jpg").touch()
    with pytest.raises(Exception):
        Sequence(
            image_dir=str(tmp_path),
            boundary=_SQUARE_BOUNDARY,
            target_number_subsets=20,
        )


def test_sequence_nonexistent_dir_raises():
    """Sequence raises an error when the image directory does not exist."""
    with pytest.raises(Exception):
        Sequence(
            image_dir="/no/such/directory",
            boundary=_SQUARE_BOUNDARY,
            target_number_subsets=20,
        )


def test_sequence_size_lower_ge_upper_raises(tmp_path):
    """size[0] >= size[1] raises an error."""
    (tmp_path / "img_001.jpg").touch()
    (tmp_path / "img_002.jpg").touch()
    with pytest.raises(Exception):
        Sequence(
            image_dir=str(tmp_path),
            boundary=_SQUARE_BOUNDARY,
            target_number_subsets=20,
            element_size=(100.0, 10.0),
        )


def test_sequence_zero_size_lower_raises(tmp_path):
    """size[0] = 0 raises an error."""
    (tmp_path / "img_001.jpg").touch()
    (tmp_path / "img_002.jpg").touch()
    with pytest.raises(Exception):
        Sequence(
            image_dir=str(tmp_path),
            boundary=_SQUARE_BOUNDARY,
            target_number_subsets=20,
            element_size=(0.0, 50.0),
        )


# ===========================================================================
# Tests: Sequence properties
# ===========================================================================


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_n_pairs_two_images():
    """Two images → n_pairs = 1."""
    seq = Sequence(
        image_dir=IMAGE_DIR,
        boundary=_SQUARE_BOUNDARY,
        target_number_subsets=10,
        element_size=(5.0, 50.0),
    )
    assert seq.n_pairs == 1


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_image_paths_round_trips():
    """image_paths getter includes the expected images from the directory."""
    seq = Sequence(
        image_dir=IMAGE_DIR,
        boundary=_SQUARE_BOUNDARY,
        target_number_subsets=10,
        element_size=(5.0, 50.0),
    )
    returned = seq.image_paths
    assert len(returned) >= 2
    assert REF_IMG in returned
    assert TAR_IMG in returned


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_repr():
    """Sequence.__repr__ mentions n_images and n_pairs."""
    seq = Sequence(
        image_dir=IMAGE_DIR,
        boundary=_SQUARE_BOUNDARY,
        target_number_subsets=10,
        element_size=(5.0, 50.0),
    )
    r = repr(seq)
    assert "2" in r   # n_images
    assert "1" in r   # n_pairs


# ===========================================================================
# Integration test: Sequence.solve with real DIC images (one pair)
# ===========================================================================


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_solve_one_pair_mutates_in_place():
    """Sequence.solve() returns None and marks the sequence as solved.

    Uses a small ROI (200×200 px) centred at (500, 500) with a 10-pixel
    template so the solve completes quickly.
    """
    cx, cy = 500.0, 500.0
    half = 100.0
    boundary = np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        dtype=np.float64,
    )

    seq = Sequence(
        image_dir=IMAGE_DIR,
        boundary=boundary,
        target_number_subsets=15,
        element_size=(10.0, 100.0),
        mesh_order=1,
    )

    template = Mask(mask_type="local", shape="circle", size=10)

    result = seq.solve(
        local_mask=template,
        seed_position=[cx, cy],
        max_update_norm=1e-3,
        max_iterations=20,
        subset_order=1,
        min_c_zncc=0.0,
    )

    assert result is None
    assert seq.solved is True


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_solve_one_pair_result_shape():
    """seq.n_pairs is 1 for a 2-image sequence."""
    cx, cy = 500.0, 500.0
    half = 100.0
    boundary = np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        dtype=np.float64,
    )

    seq = Sequence(
        image_dir=IMAGE_DIR,
        boundary=boundary,
        target_number_subsets=15,
        element_size=(10.0, 100.0),
    )

    template = Mask(mask_type="local", shape="circle", size=10)
    seq.solve(
        local_mask=template,
        seed_position=[cx, cy],
        max_update_norm=1e-3,
        # This test only checks pipeline shape (min_c_zncc=0.0 — correlation
        # quality is irrelevant), so pin subset_order=1: at the default
        # order-2, one subset in this real-image/soft-boundary mesh never
        # converges at all (still fails at 10000 iterations), which is a
        # genuine ICGN limitation, not something to chase with a bigger
        # budget — previously masked because `quality_ok` only checked
        # correlation, not convergence. order-1 converges cleanly by 103.
        max_iterations=200,
        subset_order=1,
        min_c_zncc=0.0,
    )

    assert seq.n_pairs == 1
    assert isinstance(seq.mesh_at(0), Mesh)


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_repr_after_solve():
    """repr(seq) includes 'Sequence' and 'solved' after solving."""
    cx, cy = 500.0, 500.0
    half = 100.0
    boundary = np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        dtype=np.float64,
    )

    seq = Sequence(
        image_dir=IMAGE_DIR,
        boundary=boundary,
        target_number_subsets=15,
        element_size=(10.0, 100.0),
    )

    template = Mask(mask_type="local", shape="circle", size=10)
    seq.solve(
        local_mask=template,
        seed_position=[cx, cy],
        max_update_norm=1e-3,
        max_iterations=20,
        min_c_zncc=0.0,
    )

    r = repr(seq)
    assert "Sequence" in r
    assert "all_converged" in r


# ===========================================================================
# Regression test: boundary region tracks displacement across a
# `sequential=True` reference update (rather than resetting to the original
# static polygon each time).
# ===========================================================================


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_boundary_tracks_displacement_across_reference_update(tmp_path):
    """Regression test for the Region-tracking wiring in Sequence::solve.

    Builds a 3-image sequence (ref -> tar -> tar again, the last two frames
    identical) so that pair 1 has zero true displacement and its mesh is
    built directly from whatever boundary polygon `Sequence::solve` hands
    `Mesh::new` after the `sequential` reference update following pair 0.
    """
    shutil.copy(REF_IMG, tmp_path / "frame_000.jpg")
    shutil.copy(TAR_IMG, tmp_path / "frame_001.jpg")
    shutil.copy(TAR_IMG, tmp_path / "frame_002.jpg")

    cx, cy = 500.0, 500.0
    half = 100.0
    boundary_pts = np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        dtype=np.float64,
    )
    boundary = PathRegion(boundary_pts)

    seq = Sequence(
        image_dir=str(tmp_path),
        boundary=boundary,
        target_number_subsets=15,
        element_size=(10.0, 100.0),
        mesh_order=1,
    )

    template = Mask(mask_type="local", shape="circle", size=10)
    seq.solve(
        local_mask=template,
        seed_position=[cx, cy],
        max_update_norm=1e-3,
        # 20 was insufficient for one subset in the ref->tar pair to
        # actually converge — previously masked because `quality_ok` only
        # checked correlation, not convergence.
        max_iterations=100,
        subset_order=1,
        min_c_zncc=0.0,
        reference_updating="every",
    )

    assert seq.n_pairs == 2

    positions = seq.boundary_positions
    assert positions.shape == (3, len(boundary_pts), 2)
    np.testing.assert_array_equal(positions[0], boundary_pts)
    # The boundary must have moved from its original static position (the
    # bug: it used to reset to `boundary_pts` on every reference update).
    assert not np.allclose(positions[1], boundary_pts)

    # Pair 1 (reference image 1) must be meshed over the tracked position,
    # not the original polygon.
    b_idx1 = seq.mesh_at(1).boundary_indices
    nodes1 = seq.mesh_at(1).positions
    np.testing.assert_allclose(nodes1[b_idx1], positions[1], atol=1e-6)

    # The caller's region is a description: solving never changes it.
    np.testing.assert_array_equal(boundary.positions, boundary_pts)


# ===========================================================================
# Solve settings: flat, named arguments, checked in Rust.
# ===========================================================================


def _small_sequence(**kwargs):
    cx, cy = 500.0, 500.0
    half = 100.0
    boundary = np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ],
        dtype=np.float64,
    )
    seq = Sequence(
        image_dir=IMAGE_DIR,
        boundary=boundary,
        target_number_subsets=15,
        element_size=(10.0, 100.0),
        mesh_order=1,
    )
    return seq, boundary, (cx, cy)


def _solve_kwargs(cx, cy):
    return dict(
        local_mask=Mask(mask_type="local", shape="circle", size=10),
        seed_position=[cx, cy],
        max_update_norm=1e-3,
        max_iterations=200,
        subset_order=1,
        min_c_zncc=0.0,
    )


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_solver_icgn_no_warning():
    import warnings
    seq, _, (cx, cy) = _small_sequence()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning -> test failure
        seq.solve(solver="icgn", **_solve_kwargs(cx, cy))
    assert seq.solved


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_settings_recorded():
    seq, _, (cx, cy) = _small_sequence()
    seq.solve(solver="fagn", warm_start="spatial", max_threads=2, **_solve_kwargs(cx, cy))
    assert seq.reference_updating == "correlation"
    assert seq.warm_start == "spatial"
    assert seq.reference_update_subset_regeneration is True
    assert seq.accept_low_correlation is False
    assert seq.mesh_dir is None
    assert seq.image_kwargs == {"blur": True, "border": 20}
    assert seq.element_size == (10.0, 100.0) and seq.target_number_subsets == 15
    mesh = seq.mesh_at(0)
    assert mesh.solver == "fagn" and mesh.max_threads == 2 and mesh.min_c_zncc == 0.0
    assert mesh.seed_position == [cx, cy]


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_sequence_unknown_solver_raises():
    seq, _, (cx, cy) = _small_sequence()
    with pytest.raises(ValueError, match="solver"):
        seq.solve(solver="fgan", **_solve_kwargs(cx, cy))
    assert not seq.solved


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
@pytest.mark.parametrize("removed", ["solver_options", "method", "preconditioning", "options",
                                     "border", "load_blur", "save", "trigger", "guidance"])
def test_sequence_removed_arguments_raise(removed):
    seq, _, (cx, cy) = _small_sequence()
    with pytest.raises(TypeError):
        seq.solve(**{removed: None}, **_solve_kwargs(cx, cy))


def test_image_kwargs_checked(tmp_path):
    from PIL import Image as PILImage
    rng = np.random.default_rng(0)
    for i in range(2):
        PILImage.fromarray(rng.integers(0, 255, (80, 80), dtype=np.uint8)).save(tmp_path / f"img_{i}.png")
    roi = np.array([[20.0, 20.0], [60.0, 20.0], [60.0, 60.0], [20.0, 60.0]])
    seq = Sequence(str(tmp_path) + "/", roi, 20, image_kwargs={"blur": False})
    assert seq.image_kwargs == {"blur": False, "border": 20}
    with pytest.raises(ValueError, match="image_kwargs"):
        Sequence(str(tmp_path) + "/", roi, 20, image_kwargs={"blurr": False})


# ---------------------------------------------------------------------------
# Reference-update trigger: correlation (default) vs residual
# ---------------------------------------------------------------------------

_SHEAR_S2 = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "geopyv_dev_images",
                         "original_paper", "n2.0", "shear")


@pytest.mark.skipif(not os.path.isdir(_SHEAR_S2), reason="paper shear set not generated")
def test_residual_trigger_updates_before_correlation_is_lost(tmp_path):
    """Pure shear, sigma = 2, frames 0, 1 (still) and 70-80 (strain ~0.005-0.02). The correlation
    trigger never fires here: every subset stays far above 0.75. The residual against frame 0
    passes 1.5 times the still pair's from frame 70-71 on, so the residual trigger moves the reference
    several times."""
    for i, j in enumerate([0, 1] + list(range(70, 81))):
        os.symlink(os.path.join(_SHEAR_S2, f"shear_{j}.png"), tmp_path / f"img_{i}.png")
    roi = np.array([[300.0, 300.0], [700.0, 300.0], [700.0, 700.0], [300.0, 700.0]])
    updates = {}
    for trigger in ("correlation", "residual"):
        seq = Sequence(str(tmp_path) + "/", PathRegion(roi, region_mask_subsets=False), 400, element_size=(10.0, 1000.0))
        seq.solve(local_mask=Mask(mask_type="local", shape="circle", size=25), seed_position=[501.0, 501.0],
                  subset_order=1, reference_updating=trigger)
        assert seq.all_converged
        assert seq.reference_updating == trigger
        updates[trigger] = len(set(seq.reference_image_indices)) - 1
    assert updates["correlation"] == 0
    assert updates["residual"] >= 3


def test_trigger_name_checked(tmp_path):
    from PIL import Image as PILImage
    rng = np.random.default_rng(0)
    for i in range(2):
        PILImage.fromarray(rng.integers(0, 255, (80, 80), dtype=np.uint8)).save(tmp_path / f"img_{i}.png")
    seq = Sequence(str(tmp_path) + "/", np.array([[20.0, 20.0], [60.0, 20.0], [60.0, 60.0], [20.0, 60.0]]), 20)
    with pytest.raises(ValueError):
        seq.solve(local_mask=Mask(mask_type="local", shape="circle", size=8), seed_position=[40.0, 40.0],
                  reference_updating="zncc")


# ---------------------------------------------------------------------------
# Warm start: temporal (default) vs spatial
# ---------------------------------------------------------------------------

def test_temporal_guidance_matches_spatial(tmp_path):
    """Pure shear, sigma = 2, frames 0, 1 (still) and 70-76: from its own previous warp plus the
    predicted increment every subset converges to the same answer as from its neighbours."""
    for i, j in enumerate([0, 1] + list(range(70, 77))):
        os.symlink(os.path.join(_SHEAR_S2, f"shear_{j}.png"), tmp_path / f"img_{i}.png")
    roi = np.array([[300.0, 300.0], [700.0, 300.0], [700.0, 700.0], [300.0, 700.0]])
    disp, stats = {}, {}
    for warm_start in ("spatial", "temporal"):
        seq = Sequence(str(tmp_path) + "/", PathRegion(roi, region_mask_subsets=False), 400, element_size=(10.0, 1000.0))
        seq.solve(local_mask=Mask(mask_type="local", shape="circle", size=25), seed_position=[501.0, 501.0],
                  subset_order=1,
                  subset_adaptivity=True, warm_start=warm_start)
        assert seq.all_converged
        disp[warm_start] = np.asarray(seq.mesh_at(seq.n_pairs - 1).displacements)
        stats[warm_start] = seq._solve_stats
    assert np.abs(disp["temporal"] - disp["spatial"]).max() < 1e-3
    # one record per pair solve; temporal from the second pair against the reference, however small
    # the first (still) pair's motion
    assert len(stats["temporal"]) == 8 and all(r["kept"] for r in stats["temporal"])
    assert not any(r["temporal"] for r in stats["spatial"])
    assert [r["temporal"] for r in stats["temporal"]] == [False] + [True] * 7


def test_guidance_name_checked(tmp_path):
    from PIL import Image as PILImage
    rng = np.random.default_rng(0)
    for i in range(2):
        PILImage.fromarray(rng.integers(0, 255, (80, 80), dtype=np.uint8)).save(tmp_path / f"img_{i}.png")
    seq = Sequence(str(tmp_path) + "/", np.array([[20.0, 20.0], [60.0, 20.0], [60.0, 60.0], [20.0, 60.0]]), 20)
    with pytest.raises(ValueError):
        seq.solve(local_mask=Mask(mask_type="local", shape="circle", size=8), seed_position=[40.0, 40.0],
                  warm_start="none")


@pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")
def test_loaded_sequence_keeps_its_image_list(tmp_path):
    """A loaded Sequence lists every image once, in order, even when a pair's
    reference repeats (it is not updated every image)."""
    from geopyv_dev import load
    for i, src in enumerate([REF_IMG, TAR_IMG, TAR_IMG]):
        shutil.copy(src, tmp_path / f"frame_{i:03d}.jpg")
    _, boundary, (cx, cy) = _small_sequence()
    seq = Sequence(image_dir=str(tmp_path), boundary=boundary, target_number_subsets=15,
                   element_size=(10.0, 100.0))
    seq.solve(**_solve_kwargs(cx, cy))
    assert seq.reference_image_indices == [0, 0, 0]  # pair 1 is measured from image 0 again
    path = tmp_path / "seq.pyv"
    seq.save(str(path))
    loaded = load(str(path))
    assert loaded.image_paths == seq.image_paths[:seq.n_pairs + 1]
    assert loaded.n_images == seq.n_pairs + 1
    assert loaded.reference_image_indices == seq.reference_image_indices
    assert len(loaded.reference_image_indices) == loaded.n_images
