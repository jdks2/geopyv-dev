"""Validation of a solved Field against its Speckle's applied displacement."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import geopyv_dev as gp

QUANTITIES = ["u", "v", "displacement_magnitude", "eps_xx", "eps_yy", "eps_xy", "eps_vol", "gamma_max", "rotation"]


def _make_speckle(image_dir="/tmp", image_no=4, u=1.0, gradient=None, size=(200, 200)):
    return gp.Speckle(str(image_dir), "test_vs", image_no, material=gp.speckle.material.Synthetic(4.0, 900),
                      deformation=gp.speckle.deformation.Uniform(displacement=(u, 0.0), displacement_gradient=gradient),
                      image_size=size)


class TestSpeckleDisplacement:

    def test_translation(self):
        sp = _make_speckle(image_no=3, u=2.0)
        c = np.array([[10.0, 20.0], [150.0, 30.0]])
        u = sp.displacement(2, c)
        assert u.shape == (2, 2)
        np.testing.assert_allclose(u[:, 0], 2.0, atol=1e-12)
        np.testing.assert_allclose(u[:, 1], 0.0, atol=1e-12)
        np.testing.assert_allclose(sp.displacement_gradient(2, c), 0.0, atol=1e-12)

    def test_reference_image_is_zero(self):
        sp = _make_speckle(image_no=3, u=2.0)
        np.testing.assert_allclose(sp.displacement(0, np.array([[10.0, 20.0]])), 0.0, atol=1e-12)

    def test_out_of_range_image(self):
        sp = _make_speckle(image_no=3)
        with pytest.raises(ValueError):
            sp.displacement(3, np.array([[10.0, 20.0]]))


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """A 3-image uniform stretch + shear, solved sequentially."""
    d = tmp_path_factory.mktemp("validation")
    sp = _make_speckle(d, image_no=3, u=1.5, gradient=[[0.004, 0.006], [0.0, -0.003]], size=(301, 301))
    sp.solve(seed=3)
    seq = gp.Sequence(image_dir=str(d), boundary=gp.PathRegion(np.array([[80.0, 80.0], [80.0, 220.0], [220.0, 220.0], [220.0, 80.0]])),
                      target_number_subsets=20, element_size=(15.0, 70.0), mesh_order=1)
    seq.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=20), seed_position=[150.0, 150.0],
              min_c_zncc=0.7)
    field = gp.Field(seq)
    field.solve()
    return sp, field


class TestValidation:

    def test_before_solve(self, solved):
        sp, field = solved
        v = gp.Validation(sp, field, label="a")
        assert not v.solved and v.basis is None and v.exclude_worst is None
        assert v.label == "a" and v.n_images == 3 and v.n_particles == field.n_particles
        with pytest.raises(RuntimeError):
            v.true_displacements
        with pytest.raises(RuntimeError):
            v.error("u")

    def test_getters(self, solved):
        sp, field = solved
        v = gp.Validation(sp, field)
        v.solve()
        n = v.n_particles
        assert v.true_displacements.shape == (n, 3, 2) == v.measured_displacements.shape
        assert v.true_displacement_gradients.shape == (n, 3, 2, 2) == v.measured_displacement_gradients.shape
        np.testing.assert_allclose(v.positions, field._positions())
        x0 = v.positions[:, 0, :]
        np.testing.assert_allclose(v.true_displacements[:, 2, :], sp.displacement(2, x0), atol=1e-12)
        np.testing.assert_allclose(v.true_displacement_gradients[:, 2], sp.displacement_gradient(2, x0), atol=1e-12)
        # a good solve: measured close to true
        assert np.abs(v.measured_displacements - v.true_displacements).max() < 0.1

    def test_step_basis(self, solved):
        sp, field = solved
        v = gp.Validation(sp, field)
        v.solve(basis="step")
        assert v.basis == "step"
        x0 = v.positions[:, 0, :]
        np.testing.assert_allclose(v.true_displacements[:, 2], sp.displacement(2, x0) - sp.displacement(1, x0), atol=1e-12)

    def test_error_statistics(self, solved):
        sp, field = solved
        v = gp.Validation(sp, field)
        v.solve()
        err = v.measured_displacements[:, :, 0] - v.true_displacements[:, :, 0]
        np.testing.assert_allclose(v._error("u", "mean"), err.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(v._error("u", "std"), err.std(axis=0), atol=1e-12)
        np.testing.assert_allclose(v._error("u", "rms"), np.sqrt((err ** 2).mean(axis=0)), atol=1e-12)
        for q in QUANTITIES:
            for m in ("true", "small", "green_lagrange", "hencky"):
                e = v._error(q, "rms", m)
                assert np.isfinite(e).all() and e[0] == 0.0, (q, m)
        # strain error is small next to the applied strain (~0.006)
        assert v._error("eps_xy", "rms")[2] < 2e-3

    def test_exclude_worst(self, solved):
        sp, field = solved
        v = gp.Validation(sp, field)
        v.solve(exclude_worst=3)
        assert v.exclude_worst == 3
        r = np.linalg.norm(v.measured_displacements - v.true_displacements, axis=2)
        kept = np.sort(r, axis=0)[:-3]
        np.testing.assert_allclose(v._error("displacement_magnitude", "mean")[1:], kept.mean(axis=0)[1:], atol=1e-12)
        with pytest.raises(ValueError):
            v.solve(exclude_worst=v.n_particles)

    def test_bad_arguments(self, solved):
        sp, field = solved
        v = gp.Validation(sp, field)
        with pytest.raises(ValueError):
            v.solve(basis="cumulative")
        v.solve()
        with pytest.raises(ValueError):
            v._error("jacobian")
        with pytest.raises(ValueError):
            v._error("u", "median")
        with pytest.raises(ValueError):
            v.error("u", style="bar", show=False)
        with pytest.raises(ValueError):
            v.contour("u", image_index=3, show=False)

    def test_mismatched_speckle(self, solved):
        sp, field = solved
        with pytest.raises(ValueError):
            gp.Validation(_make_speckle(image_no=4), field)

    def test_plots_stack(self, solved):
        sp, field = solved
        a = gp.Validation(sp, field, label="first")
        a.solve()
        b = gp.Validation(sp, field, label="second")
        b.solve(basis="step")
        fig, ax = a.error("gamma_max", show=False)
        b.error("gamma_max", ax=ax, show=False)
        b.error("gamma_max", ax=ax, style="line", label="third", show=False)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ["first", "second", "third"]
        colours = [np.asarray(c.get_facecolor()).ravel()[:3].tolist() for c in ax.collections]
        assert colours[0] != colours[1]
        assert "shear" not in ax.get_xlabel() and "gradient" in ax.get_xlabel()
        assert ax.get_xscale() == "log"
        plt.close(fig)
        fig, ax = a.error("u", log_axes=False, show=False)
        assert ax.get_xscale() == "linear"
        plt.close(fig)
        fig, ax = a.contour("rotation", image_index=2, show=False)
        plt.close(fig)
