"""Adaptive masking (subset_adaptivity=True) on Mesh and Sequence.

Synthetic images through gp.Speckle: a rigid translation over three frames, so
frames 0 -> 1 form a still pair (rigid motion is allowed) and nothing should
need correcting. These are pipeline tests; accuracy against a true field is
checked in the sandbox (geopyv_dev_pub/docs/screening_summary.pdf).
"""

import numpy as np
import pytest

import geopyv_dev as gp
import geopyv_dev._geopyv_dev as _core

_BOUNDARY = np.array([[60.0, 60.0], [240.0, 60.0], [240.0, 240.0], [60.0, 240.0]])
_SEED = [150.0, 150.0]


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    d = tmp_path_factory.mktemp("adaptive")
    sp = gp.Speckle(str(d), "frame", 3, material=gp.speckle.material.Synthetic(3.0, 4000),
                    deformation=gp.speckle.deformation.Uniform(displacement=(1.0, 0.0)),
                    image_size=(300, 300),
                    intensity_noise=0.01)          # fraction of full scale (~2 grey levels)
    sp.solve(seed=1)
    paths = sorted(str(p) for p in d.glob("frame_*.png"))
    assert len(paths) == 3
    return d, paths


def _mesh(f, g, still_pair=None):
    return gp.Mesh(_BOUNDARY, 40, gp.Image(path=f), gp.Image(path=g), time=(0, 1), still_pair=still_pair)


def _solve(m, masking="adaptive", **kw):
    m.solve(gp.Mask(mask_type="local", shape="circle", size=15), _SEED, min_c_zncc=0.5,
            subset_adaptivity=masking == "adaptive", **kw)


def test_mesh_defaults_to_three_node_elements(frames):
    _, p = frames
    assert np.asarray(_mesh(p[0], p[1]).elements).shape[1] == 3


def test_uniform_solve_has_no_record(frames):
    _, p = frames
    m = _mesh(p[0], p[2])
    _solve(m, "uniform")
    assert m._seams is None


def test_adaptive_with_still_pair(frames):
    _, p = frames
    still = _mesh(p[0], p[1])
    _solve(still, "uniform")
    m = _mesh(p[0], p[2], still_pair=still)
    _solve(m)
    s = m._seams
    n = len(m.positions)
    assert s["noise_source"] == "still pair"
    assert np.asarray(m._warps).shape == (n, 12)        # adaptive meshes hold order-2 subsets too
    assert np.asarray(s["sent"]).shape == (n,) and np.asarray(s["still_mismatch"]).shape == (n,)
    assert np.all(np.isfinite(np.asarray(m.displacements)))


def test_adaptive_forces_subset_order_one(frames):
    _, p = frames
    m = _mesh(p[0], p[2])
    with pytest.warns(UserWarning, match="subset_order=1"):
        _solve(m, subset_order=2)
    assert m._seams is not None


def test_old_masking_argument_rejected(frames):
    _, p = frames
    m = _mesh(p[0], p[2])
    with pytest.raises(TypeError):
        m.solve(gp.Mask(mask_type="local", shape="circle", size=15), _SEED, masking="adaptive")


def test_seed_patch_noise_without_still_pair(frames):
    _, p = frames
    m = _mesh(p[0], p[2])
    _solve(m)
    src = m._seams["noise_source"]
    assert src.startswith("seed patch")
    sigma = float(src.split("(")[1].split()[0])
    assert 1.0 < sigma < 3.5, src          # images carry ~2 grey levels


def test_plot_errors_without_adaptive_solve(frames):
    import matplotlib
    matplotlib.use("Agg")
    _, p = frames
    m = _mesh(p[0], p[2])
    _solve(m, "uniform")
    for q in ("_noise", "_still_mismatch", "_correction"):
        with pytest.raises(ValueError, match="subset_adaptivity"):
            m.contour(q, show=False)
    with pytest.raises(ValueError, match="subset_adaptivity"):
        m.inspect(seams="actions", show=False)
    m2 = _mesh(p[0], p[2])
    _solve(m2)                       # seed-patch noise: no still pair
    with pytest.raises(ValueError, match="still pair"):
        m2.contour("_still_mismatch", show=False)
    m2.contour("_noise", show=False)
    m2.inspect(seams="scores", show=False)


def test_subset_adaptive_and_order_two_rebuilt(frames):
    _, p = frames
    f, g = gp.Image(path=p[0]), gp.Image(path=p[2])
    m = gp.Mask(mask_type="local", shape="circle", size=15)
    s = gp.Subset([150.0, 150.0], m, f, g, time=(0, 1))
    s.solve(max_update_norm=1e-5, min_c_zncc=0.0)
    assert s._seams is None and s.subset_adaptivity is False
    s = gp.Subset([150.0, 150.0], m, f, g, subset_order=2, time=(0, 1))
    with pytest.warns(UserWarning, match="subset_order=1"):
        s.solve(max_update_norm=1e-5, min_c_zncc=0.0, subset_adaptivity=True)
    assert s._seams is not None and s.subset_adaptivity is True
    assert s.subset_order == 1
    import matplotlib
    matplotlib.use("Agg")
    s.inspect(seams=True, show=False)
    with pytest.raises(TypeError):
        s.solve(preconditioning="RG")


def test_sequence_uses_frames_zero_one_for_noise(frames):
    d, _ = frames
    seq = gp.Sequence(str(d), _BOUNDARY, 40, time=1.0)
    seq.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=15), seed_position=_SEED,
              min_c_zncc=0.5, subset_adaptivity=True)
    ms = [seq.mesh_at(i) for i in range(seq.n_pairs)]
    assert len(ms) == 2
    assert ms[0]._seams is None                      # the still pair: noise only
    assert ms[1]._seams["noise_source"] == "still pair"


# ---------------------------------------------------------------------------
# Golden test on full-size band images (images/adaptive): frame 0, a still
# frame 1 (same speckles, fresh noise of 2 grey levels), and frame 2 with a
# 10-speckle-wide horizontal shear band. The flagged and sent node sets were
# checked against the sandbox reference (screen_all.pkl, wd10 low noise) and
# matched exactly; re-based 2026-11-04 after the sub-pixel gradient fix
# (Image::eval_grad), which changes the screening: 1551 -> 1450 flagged,
# 1274 -> 1236 sent, 4 -> 6 rounds (old file: adaptive_wd10_golden_pre_gradfix.npz). A ~1e-13 px run-to-run wobble in the plain solve can flip a
# handful of borderline cut/leave decisions, so action counts get a margin.
# The action counts are those of cut -> move to the kept side's centre of area
# -> re-test (geopyv_dev_pub/docs/centroid_jolt_report.pdf).
# ---------------------------------------------------------------------------

import os

_IMG = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../images/adaptive"))
_GOLDEN = os.path.join(os.path.dirname(__file__), "data", "adaptive_wd10_golden.npz")


@pytest.mark.skipif(not os.path.isdir(_IMG), reason="images/adaptive not present")
def test_golden_band_sequence():
    import matplotlib
    matplotlib.use("Agg")
    gold = np.load(_GOLDEN)
    boundary = np.array([[301.0, 301.0], [1701.0, 301.0], [1701.0, 1701.0], [301.0, 1701.0]])
    seq = gp.Sequence(_IMG, gp.PathRegion(boundary, region_mask_subsets=False), 8000, time=1.0)
    seq.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=40), seed_position=[1651.0, 1651.0],
              min_c_zncc=0.75, subset_adaptivity=True)
    mesh = seq.mesh_at(1)
    s = mesh._seams
    assert len(s["sent"]) == int(gold["n"])
    assert np.array_equal(np.flatnonzero(s["flagged"]), gold["flagged"])
    assert np.array_equal(np.flatnonzero(s["sent"]), gold["sent"])
    assert s["rounds"] == int(gold["rounds"])
    counts = {k: 0 for k in gold["action_names"]}
    for a in s["action"]:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    for k, want in zip(gold["action_names"], gold["action_counts"]):
        assert abs(counts[k] - int(want)) <= 5, (k, counts[k], int(want))
    # The plots run on a real adaptive solve.
    for q in ("_noise", "_still_mismatch", "_correction"):
        mesh.contour(q, show=False)
    mesh.inspect(seams="actions", sent=True, show=False)
    mesh.inspect(seams="scores", show=False)
    k = int(np.flatnonzero([a == "cut" for a in s["action"]])[0])
    mesh.inspect(subset_index=k, show=False)
