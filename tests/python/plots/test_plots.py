import matplotlib
matplotlib.use("Agg")

import os
import warnings
import cv2
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from geopyv_dev import (
    Image, Subset, Mesh, Mask, Sequence,
    Field,
    Particle,
)
from geopyv_dev._geopyv_dev import _internal
from geopyv_dev.plots import (
    inspect_subset,
    inspect_mesh,
    inspect_particle,
    inspect_field,
    convergence_subset,
    convergence_mesh,
    convergence_sequence,
    contour_mesh,
    contour_sequence,
    contour_field,
    history_particle,
    trace_particle,
    history_field,
    trace_field,
)

distribute_particles = _internal.distribute_particles

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(__file__)
REF_JPG = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", "geopyv", "tests", "ref.jpg"))
TAR_JPG = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", "geopyv", "tests", "tar.jpg"))
IMAGE_DIR = os.path.dirname(REF_JPG)
IMAGES_AVAILABLE = os.path.isfile(REF_JPG) and os.path.isfile(TAR_JPG)

pytestmark = pytest.mark.skipif(not IMAGES_AVAILABLE, reason="test images not found")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
COORD = [200.43, 200.76]
RADIUS = 25
BORDER = 20


def _preprocess(fp):
    img = cv2.imread(fp, cv2.IMREAD_COLOR)
    gs = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gs, (5, 5), sigmaX=1.1, sigmaY=1.1)


def make_circle_template(radius):
    return Mask(mask_type="local", shape="circle", size=radius)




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
def solved_subset(ref_img, tar_img):
    tmpl = make_circle_template(RADIUS)
    s = Subset(COORD, tmpl, ref_img, tar_img)
    s.solve()
    return s


@pytest.fixture(scope="module")
def solved_mesh(ref_img, tar_img):
    tmpl = make_circle_template(20)
    boundary = np.array(
        [[150.0, 150.0], [250.0, 150.0], [250.0, 250.0], [150.0, 250.0]],
        dtype=np.float64,
    )
    mesh = Mesh(boundary, target_number_subsets=15, reference_image=ref_img, target_image=tar_img,
                element_size=(20.0, 40.0))
    mesh.solve(tmpl, seed_position=[200.0, 200.0], max_iterations=20)
    return mesh


@pytest.fixture(scope="module")
def solved_particle(solved_mesh):
    coords, vols = distribute_particles(solved_mesh.positions, solved_mesh.elements)
    p = Particle(solved_mesh, [float(coords[0, 0]), float(coords[0, 1])])
    p.solve()
    return p


@pytest.fixture(scope="module")
def solved_field(solved_mesh):
    field = Field(solved_mesh)
    field.solve()
    return field


# ---------------------------------------------------------------------------
# Unsolved-object fixtures — for guard tests below (plotting on data that has
# never had solve() called must raise, not silently plot garbage).
# ---------------------------------------------------------------------------

@pytest.fixture
def unsolved_subset(ref_img, tar_img):
    tmpl = make_circle_template(RADIUS)
    return Subset(COORD, tmpl, ref_img, tar_img)


@pytest.fixture
def unsolved_mesh(ref_img, tar_img):
    tmpl = make_circle_template(20)
    boundary = np.array(
        [[150.0, 150.0], [250.0, 150.0], [250.0, 250.0], [150.0, 250.0]],
        dtype=np.float64,
    )
    return Mesh(boundary, target_number_subsets=15, reference_image=ref_img, target_image=tar_img,
                element_size=(20.0, 40.0))


@pytest.fixture
def unsolved_sequence():
    boundary = np.array(
        [[150.0, 150.0], [250.0, 150.0], [250.0, 250.0], [150.0, 250.0]],
        dtype=np.float64,
    )
    return Sequence(image_dir=IMAGE_DIR, boundary=boundary, target_number_subsets=15,
                     element_size=(20.0, 40.0))


@pytest.fixture
def unsolved_particle(solved_mesh):
    coords, vols = distribute_particles(solved_mesh.positions, solved_mesh.elements)
    return Particle(solved_mesh, [float(coords[0, 0]), float(coords[0, 1])])


@pytest.fixture
def unsolved_field(solved_mesh):
    return Field(solved_mesh)


# ===========================================================================
# TestInspectSubset
# ===========================================================================

class TestInspectSubset:
    def test_returns_fig_ax(self, solved_subset):
        fig, ax = inspect_subset(solved_subset, show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_single_axes(self, solved_subset):
        fig, ax = inspect_subset(solved_subset, show=False)
        assert len(fig.axes) == 1

    def test_imshow_present(self, solved_subset):
        fig, ax = inspect_subset(solved_subset, show=False)
        assert len(ax.images) == 1

    def test_annotation_present(self, solved_subset):
        fig, ax = inspect_subset(solved_subset, show=False)
        texts = [c.get_text() for c in ax.get_children() if hasattr(c, "get_text")]
        assert any("SSSIG" in t for t in texts)

    def test_save_writes_file(self, solved_subset, tmp_path):
        out = str(tmp_path / "subset.png")
        inspect_subset(solved_subset, show=False, save=out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0

    def test_show_false_no_error(self, solved_subset):
        inspect_subset(solved_subset, show=False)

    def test_kwargs_forwarded(self, solved_subset):
        fig, ax = inspect_subset(solved_subset, show=False, cmap="plasma")
        assert ax.images[0].cmap.name == "plasma"


# ===========================================================================
# TestInspectMesh
# ===========================================================================

class TestInspectMesh:
    def test_returns_fig_ax(self, solved_mesh):
        fig, ax = inspect_mesh(solved_mesh, show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_single_axes(self, solved_mesh):
        fig, ax = inspect_mesh(solved_mesh, show=False)
        assert len(fig.axes) == 1

    def test_imshow_present(self, solved_mesh):
        fig, ax = inspect_mesh(solved_mesh, show=False)
        assert len(ax.images) == 1

    def test_edges_plotted(self, solved_mesh):
        # Element edges are one LineCollection (not per-edge ax.plot lines).
        fig, ax = inspect_mesh(solved_mesh, show=False)
        from matplotlib.collections import LineCollection
        assert any(isinstance(c, LineCollection) for c in ax.collections)

    def test_element_annotations(self, solved_mesh):
        fig, ax = inspect_mesh(solved_mesh, show=False)
        texts = [c.get_text() for c in ax.get_children() if hasattr(c, "get_text")]
        assert any(t.isdigit() for t in texts)

    def test_show_areas_adds_patches(self, solved_mesh):
        fig, ax = inspect_mesh(solved_mesh, show=False, show_areas=True)
        assert len(ax.patches) > 0

    def test_save_writes_file(self, solved_mesh, tmp_path):
        out = str(tmp_path / "mesh.png")
        inspect_mesh(solved_mesh, show=False, save=out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0

    def test_subset_index_renders_template_crop(self, solved_mesh):
        # With template metadata (schema 0x07+), inspect_mesh(subset_index=)
        # draws a crop of that node's subset template, not the whole mesh.
        fig, ax = inspect_mesh(solved_mesh, subset_index=2, show=False)
        assert len(ax.images) == 1
        # crop is far smaller than the full mesh bbox
        x0, x1 = ax.get_xlim()
        assert abs(x1 - x0) <= 2 * 20 + 2
        texts = [c.get_text() for c in ax.get_children() if hasattr(c, "get_text")]
        assert any("Subset 2" in t for t in texts)


# ===========================================================================
# ===========================================================================
# Template metadata (subset_index crops)
# ===========================================================================

class TestMeshTemplateMetadata:
    def test_template_recorded_after_solve(self, solved_mesh):
        assert solved_mesh.local_mask == "circle"
        assert np.all(np.asarray(solved_mesh.local_mask_sizes) == 20)

    def test_no_zonal_record_any_more(self, solved_mesh):
        assert not hasattr(solved_mesh._inner, "zonal_masking")


# ===========================================================================
# TestInspectParticle
# ===========================================================================

class TestInspectParticle:
    def test_returns_fig_ax(self, solved_particle):
        fig, ax = inspect_particle(solved_particle, show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_single_axes(self, solved_particle):
        fig, ax = inspect_particle(solved_particle, show=False)
        assert len(fig.axes) == 1

    def test_imshow_present(self, solved_particle):
        fig, ax = inspect_particle(solved_particle, show=False)
        assert len(ax.images) == 1

    def test_scatter_present(self, solved_particle):
        fig, ax = inspect_particle(solved_particle, show=False)
        assert len(ax.collections) > 0

    def test_save_writes_file(self, solved_particle, tmp_path):
        out = str(tmp_path / "particle.png")
        inspect_particle(solved_particle, show=False, save=out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0


# ===========================================================================
# TestInspectField
# ===========================================================================

class TestInspectField:
    def test_returns_fig_ax(self, solved_field):
        fig, ax = inspect_field(solved_field, show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_all_particles_plotted(self, solved_field):
        fig, ax = inspect_field(solved_field, show=False)
        n_particles = solved_field.n_particles
        offsets = ax.collections[0].get_offsets()
        assert offsets.shape[0] == n_particles

    def test_particle_index_highlights(self, solved_field):
        fig, ax = inspect_field(solved_field, particle_index=0, show=False)
        assert len(ax.collections) >= 2


# ===========================================================================
# TestConvergenceSubset
# ===========================================================================

class TestConvergenceSubset:
    def test_returns_fig_ax_array(self, solved_subset):
        fig, ax = convergence_subset(solved_subset, show=False)
        assert isinstance(ax, np.ndarray)
        assert len(ax) == 2

    def test_two_panels(self, solved_subset):
        fig, ax = convergence_subset(solved_subset, show=False)
        assert len(fig.axes) == 2

    def test_threshold_lines(self, solved_subset):
        fig, ax = convergence_subset(solved_subset, show=False)
        assert len(ax[0].lines) >= 2
        assert len(ax[1].lines) >= 2

    def test_save_writes_file(self, solved_subset, tmp_path):
        out = str(tmp_path / "conv_subset.png")
        convergence_subset(solved_subset, show=False, save=out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0


# ===========================================================================
# TestConvergenceMesh
# ===========================================================================

class TestConvergenceMesh:
    def test_returns_fig_ax(self, solved_mesh):
        fig, ax = convergence_mesh(solved_mesh, "c_zncc", show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_single_axes(self, solved_mesh):
        fig, ax = convergence_mesh(solved_mesh, "c_zncc", show=False)
        assert len(fig.axes) == 1

    def test_hist_present(self, solved_mesh):
        fig, ax = convergence_mesh(solved_mesh, "c_zncc", show=False)
        assert len(ax.patches) > 0

    def test_valid_quantities(self, solved_mesh):
        for q in ("c_zncc", "iterations", "update_norms"):
            convergence_mesh(solved_mesh, q, show=False)

    def test_invalid_quantity_raises(self, solved_mesh):
        with pytest.raises((ValueError, Exception)):
            convergence_mesh(solved_mesh, "bad_quantity", show=False)

    def test_threshold_lines_are_the_solve_settings(self, solved_mesh):
        fig, ax = convergence_mesh(solved_mesh, "c_zncc", show=False)
        assert [l.get_xdata()[0] for l in ax.lines] == [solved_mesh.min_c_zncc]
        fig, ax = convergence_mesh(solved_mesh, "update_norms", show=False)
        assert [l.get_xdata()[0] for l in ax.lines] == [solved_mesh.max_update_norm]
        fig, ax = convergence_mesh(solved_mesh, "iterations", show=False)
        assert len(ax.lines) == 0

    def test_old_quantity_names_raise(self, solved_mesh):
        for q in ("C_ZNCC", "norm", "R"):
            with pytest.raises(ValueError):
                convergence_mesh(solved_mesh, q, show=False)
            with pytest.raises(ValueError):
                contour_mesh(solved_mesh, q, show=False)

    def test_unrecognised_arguments_raise(self, solved_mesh):
        # one generic message, listing the plot's own arguments, whichever
        # matplotlib call the argument reached (contours only warn there)
        for call in (lambda: inspect_mesh(solved_mesh, subset_idx=2, show=False),
                     lambda: solved_mesh.inspect(subset_idx=2, show=False),
                     lambda: contour_mesh(solved_mesh, "u", mode="leapfrog", show=False),
                     lambda: convergence_mesh(solved_mesh, "c_zncc", bogus=1, show=False)):
            with pytest.raises(TypeError, match="not recognised. Recognised arguments: .*show") as e:
                call()
            assert "matplotlib" in str(e.value)
        # matplotlib's own arguments still pass through
        contour_mesh(solved_mesh, "u", levels=5, show=False)
        convergence_mesh(solved_mesh, "c_zncc", bins=7, show=False)

    def test_save_defaults_to_none(self):
        import inspect as _inspect
        import geopyv_dev.plots as plots
        for name in dir(plots):
            f = getattr(plots, name)
            if name.startswith("_") or not callable(f) or getattr(f, "__module__", "") != plots.__name__:
                continue
            p = _inspect.signature(f).parameters.get("save")
            assert p is None or p.default is None, name


# ===========================================================================
# TestContourMesh
# ===========================================================================

class TestContourMesh:
    def test_returns_fig_ax(self, solved_mesh):
        fig, ax = contour_mesh(solved_mesh, "c_zncc", show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_colorbar_present(self, solved_mesh):
        fig, ax = contour_mesh(solved_mesh, "c_zncc", show=False)
        assert len(fig.axes) == 2

    def test_colorbar_label(self, solved_mesh):
        fig, ax = contour_mesh(solved_mesh, "c_zncc", show=False)
        label = fig.axes[-1].get_ylabel()
        assert len(label) > 0

    def test_image_present(self, solved_mesh):
        fig, ax = contour_mesh(solved_mesh, "c_zncc", show=False)
        assert len(ax.images) == 1

    def test_tricontourf_present(self, solved_mesh):
        fig, ax = contour_mesh(solved_mesh, "c_zncc", show=False)
        assert len(ax.collections) > 0

    def test_all_valid_quantities(self, solved_mesh):
        for q in ("c_zncc", "iterations", "update_norms", "u", "v", "displacement_magnitude"):
            contour_mesh(solved_mesh, q, show=False)

    def test_invalid_quantity_raises(self, solved_mesh):
        with pytest.raises((ValueError, Exception)):
            contour_mesh(solved_mesh, "bad_quantity", show=False)

    def test_kwargs_forwarded(self, solved_mesh):
        fig, ax = contour_mesh(solved_mesh, "c_zncc", show=False, alpha=0.3)
        assert len(ax.collections) > 0

    def test_save_writes_file(self, solved_mesh, tmp_path):
        out = str(tmp_path / "contour_mesh.png")
        contour_mesh(solved_mesh, "c_zncc", show=False, save=out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0


# ===========================================================================
# TestContourField
# ===========================================================================

class TestContourField:
    def test_returns_fig_ax(self, solved_field):
        fig, ax = contour_field(solved_field, "u", show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_colorbar_present(self, solved_field):
        fig, ax = contour_field(solved_field, "u", show=False)
        assert len(fig.axes) == 2

    def test_colorbar_label(self, solved_field):
        fig, ax = contour_field(solved_field, "u", show=False)
        assert fig.axes[-1].get_ylabel() == "$u$ ($px$)"
        fig, ax = contour_field(solved_field, "eps_xx_accumulated", show=False)
        assert fig.axes[-1].get_ylabel() == r"accumulated $\epsilon_{xx}$ ($-$)"

    def test_image_range_no_error(self, solved_field):
        contour_field(solved_field, "u", image_range=(0, 1), show=False)

    def test_all_valid_quantities(self, solved_field):
        for q in ("u", "v", "displacement_magnitude", "eps_xx", "eps_yy", "eps_xy", "eps_vol"):
            contour_field(solved_field, q, show=False)

    def test_save_writes_file(self, solved_field, tmp_path):
        out = str(tmp_path / "contour_field.png")
        contour_field(solved_field, "u", show=False, save=out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0


# ===========================================================================
# TestContourFieldGammaMaxGradient
# ===========================================================================

@pytest.fixture(scope="module")
def solved_field_meshless(solved_mesh):
    field = Field(solved_mesh)
    field.solve()  # overlapping subsets (the gradient pass is meshless)
    return field


class TestContourFieldGammaMaxGradient:
    def test_runs_without_raising(self, solved_field_meshless):
        fig, ax = contour_field(solved_field_meshless, "gamma_max_gradient", show=False)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_principal_strain_quantities(self, solved_field_meshless):
        for q in ("eps_1", "eps_2", "gamma_max", "theta_principal"):
            contour_field(solved_field_meshless, q, show=False)
        contour_field(solved_field_meshless, "gamma_max_gradient", measure="hencky", show=False)

    def test_needs_the_field(self, solved_field_meshless):
        p = solved_field_meshless.particle_at(0)
        with pytest.raises(ValueError, match="gamma_max_gradient"):
            history_particle(p, "gamma_max_gradient", show=False)


# ===========================================================================
# TestContourFieldCore -- the core contour values against a numpy reference.
# ===========================================================================

def _reference_contour_values(field, quantity, image_range, accumulated, measure="true"):
    strain_col = {"eps_xx": 0, "eps_yy": 1, "eps_xy": 2, "eps_vol": 3}
    principal_col = {"eps_1": 0, "eps_2": 1, "gamma_max": 2, "theta_principal": 3}
    w = slice(None) if image_range is None else slice(*image_range)
    values = []
    for i in range(field.n_particles):
        p = field.particle_at(i)
        disp = np.asarray(p.displacements)
        if quantity == "u":
            v = disp[w, 0]
        elif quantity == "v":
            v = disp[w, 1]
        elif quantity == "displacement_magnitude":
            v = np.sqrt(disp[w, 0]**2 + disp[w, 1]**2)
        elif quantity in strain_col:
            v = np.asarray(p.strain(measure, "cartesian"))[w, strain_col[quantity]]
        else:
            v = np.asarray(p.strain(measure, "principal"))[w, principal_col[quantity]]
        if accumulated:
            values.append(float(np.sum(np.abs(np.diff(v)))) if len(v) > 1 else 0.0)
        else:
            values.append(float(v[-1] - v[0]) if len(v) > 1 else float(v[-1]))
    return np.array(values)


# gamma_max_gradient needs the neighbours -- checked above.
_ALL_FIELD_QUANTITIES = ("u", "v", "displacement_magnitude", "eps_xx", "eps_yy", "eps_xy", "eps_vol",
                         "eps_1", "eps_2", "gamma_max", "theta_principal")


class TestContourFieldCore:
    @pytest.mark.parametrize("image_range", [None, (0, 1), (1, 2), (0, 2)])
    @pytest.mark.parametrize("accumulated", [False, True])
    def test_core_values_match_numpy(self, solved_field_meshless, image_range, accumulated):
        field = solved_field_meshless
        for q in _ALL_FIELD_QUANTITIES:
            name = q + "_accumulated" if accumulated else q
            core = np.asarray(field._contour_values(name, image_range))
            ref = _reference_contour_values(field, q, image_range, accumulated)
            np.testing.assert_allclose(core, ref, rtol=1e-12, atol=1e-15, err_msg=q)

    @pytest.mark.parametrize("measure", ["small", "green_lagrange", "hencky"])
    def test_core_values_match_numpy_in_every_measure(self, solved_field_meshless, measure):
        field = solved_field_meshless
        for q in _ALL_FIELD_QUANTITIES:
            core = np.asarray(field._contour_values(q, None, measure))
            ref = _reference_contour_values(field, q, None, False, measure)
            np.testing.assert_allclose(core, ref, rtol=1e-12, atol=1e-15, err_msg=q)

    def test_rate_without_time_raises(self, solved_field_meshless):
        assert solved_field_meshless.time is None
        with pytest.raises(ValueError, match="time"):
            contour_field(solved_field_meshless, "u_rate", show=False)

    def test_region_stored_and_triangles_inside_it(self, solved_field_meshless):
        boundary = np.asarray(solved_field_meshless.boundary_positions)
        assert boundary.ndim == 3 and boundary.shape[0] == solved_field_meshless.n_images
        assert boundary.shape[2] == 2
        assert solved_field_meshless.exclusion_positions == []
        tris = np.asarray(solved_field_meshless._contour_triangles())
        assert tris.ndim == 2 and tris.shape[1] == 3 and len(tris) > 0
        assert tris.max() < solved_field_meshless.n_particles

    def test_deformed_positions(self, solved_field_meshless):
        field = solved_field_meshless
        ref = np.asarray(field._contour_positions())
        np.testing.assert_array_equal(ref, np.asarray(field.initial_positions))
        deformed = np.asarray(field._contour_positions(deformed=True))
        np.testing.assert_array_equal(deformed, np.asarray(field._positions())[:, -1])
        np.testing.assert_allclose(deformed, ref + np.asarray(field.displacements)[:, -1], atol=1e-9)

    def test_deformed_contour_plots(self, solved_field_meshless):
        fig, ax = contour_field(solved_field_meshless, "u", deformed=True, show=False)
        assert len(ax.collections) > 0

    def test_no_warning_on_fresh_solve(self, solved_field_meshless):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            contour_field(solved_field_meshless, "u", show=False)

    def test_bad_image_range_raises(self, solved_field_meshless):
        with pytest.raises(ValueError):
            solved_field_meshless._contour_values("u", (0, 5))

    def test_region_survives_save_load(self, solved_field_meshless, tmp_path):
        import geopyv_dev as gp
        path = str(tmp_path / "field.pyv")
        solved_field_meshless.save(path)
        loaded = gp.load(path)
        np.testing.assert_array_equal(np.asarray(solved_field_meshless.boundary_positions),
                                      np.asarray(loaded.boundary_positions))
        np.testing.assert_array_equal(np.asarray(loaded._contour_triangles()),
                                      np.asarray(solved_field_meshless._contour_triangles()))


# ===========================================================================
# TestUnsolvedGuards
#
# Plotting solve-dependent data on an object that has never had solve()
# called must raise, not silently plot near-empty/garbage data. In
# particular, a particle's displacement history used to read
# unconditionally-available (zero-filled) fields with no guard at all.
# ===========================================================================

class TestUnsolvedGuards:
    def test_convergence_subset_raises(self, unsolved_subset):
        with pytest.raises(RuntimeError, match="has not been solved"):
            convergence_subset(unsolved_subset, show=False)

    def test_convergence_mesh_raises(self, unsolved_mesh):
        with pytest.raises(RuntimeError, match="has not been solved"):
            convergence_mesh(unsolved_mesh, "c_zncc", show=False)

    def test_contour_mesh_raises(self, unsolved_mesh):
        with pytest.raises(RuntimeError, match="has not been solved"):
            contour_mesh(unsolved_mesh, "c_zncc", show=False)

    def test_convergence_sequence_raises(self, unsolved_sequence):
        with pytest.raises(RuntimeError, match="has not been solved"):
            convergence_sequence(unsolved_sequence, show=False)

    def test_contour_sequence_raises(self, unsolved_sequence):
        with pytest.raises(RuntimeError, match="has not been solved"):
            contour_sequence(unsolved_sequence, mesh_index=0, quantity="c_zncc")

    @pytest.mark.parametrize("quantity", ["u", "eps_xx"])
    def test_history_particle_raises(self, unsolved_particle, quantity):
        with pytest.raises(RuntimeError, match="has not been solved"):
            history_particle(unsolved_particle, quantity, show=False)

    def test_trace_particle_raises(self, unsolved_particle):
        with pytest.raises(RuntimeError, match="has not been solved"):
            trace_particle(unsolved_particle, "u", show=False)

    def test_history_field_raises(self, unsolved_field):
        with pytest.raises(RuntimeError, match="has not been solved"):
            history_field(unsolved_field, "u", 0, show=False)

    def test_trace_field_raises(self, unsolved_field):
        with pytest.raises(RuntimeError, match="has not been solved"):
            trace_field(unsolved_field, "u", show=False)

    def test_contour_field_raises(self, unsolved_field):
        with pytest.raises(RuntimeError, match="has not been solved"):
            contour_field(unsolved_field, "u", show=False)


# ===========================================================================
# Solve settings: flat named arguments, checked in Rust, read back as getters
# ===========================================================================

class TestSolveSettings:
    def test_solver_icgn_no_warning(self, unsolved_mesh):
        tmpl = make_circle_template(20)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning -> test failure
            unsolved_mesh.solve(tmpl, seed_position=[200.0, 200.0], max_iterations=20,
                                solver="icgn")
        assert unsolved_mesh.solved

    def test_unknown_solver_raises(self, unsolved_mesh):
        with pytest.raises(ValueError, match="solver"):
            unsolved_mesh.solve(make_circle_template(20), seed_position=[200.0, 200.0],
                                solver="fgan")
        assert not unsolved_mesh.solved

    @pytest.mark.parametrize("removed", ["solver_options", "method", "preconditioning",
                                         "masking", "texture", "override_active", "seed_coord",
                                         "layer_rg_max_workers", "centroid_correction"])
    def test_removed_arguments_raise(self, unsolved_mesh, removed):
        with pytest.raises(TypeError):
            unsolved_mesh.solve(make_circle_template(20), seed_position=[200.0, 200.0],
                                **{removed: None})

    def test_settings_are_keyword_only(self, unsolved_mesh):
        with pytest.raises(TypeError):
            unsolved_mesh.solve(make_circle_template(20), [200.0, 200.0], [0.0, 0.0])

    def test_adaptivity_solves_at_order_one(self, unsolved_mesh):
        with pytest.warns(UserWarning, match="subset_order=1"):
            unsolved_mesh.solve(make_circle_template(20), seed_position=[200.0, 200.0],
                                max_iterations=20, subset_order=2, subset_adaptivity=True)
        assert unsolved_mesh.subset_adaptivity is True

    def test_settings_recorded(self, ref_img, tar_img):
        tmpl = make_circle_template(20)
        boundary = np.array([[50.0, 50.0], [350.0, 50.0], [350.0, 350.0], [50.0, 350.0]])
        m = Mesh(boundary, 40, ref_img, tar_img, element_size=(5.0, 500.0))
        m.solve(tmpl, seed_position=[200.0, 200.0], seed_displacement=(0.03, 0.03),
                max_iterations=30, min_c_zncc=0.5, seed_min_c_zncc=0.8, max_threads=2)
        assert m.element_size == (5.0, 500.0) and m.target_number_subsets == 40
        assert m.seed_position == [200.0, 200.0]
        assert m.seed_displacement == [0.03, 0.03]
        assert m.seed_displacement_gradient == [[0.0, 0.0], [0.0, 0.0]]
        assert (m.max_iterations, m.min_c_zncc, m.seed_min_c_zncc) == (30, 0.5, 0.8)
        assert (m.solver, m.max_update_norm, m.max_threads) == ("icgn", 1e-5, 2)
        assert m.subset_adaptivity is False and m.rigid_grains is False
        assert m.local_mask == "circle"
        assert np.asarray(m.displacement_gradients).shape == (len(np.asarray(m.positions)), 2, 2)
        assert m.displacement_second_gradients is None


# ===========================================================================
# TestStrainMeasures -- strains derived on request from each particle's
# increments, in any measure and frame.
# ===========================================================================

class TestStrainMeasures:
    def test_shapes_and_frames(self, solved_field_meshless):
        field = solved_field_meshless
        p = field.particle_at(0)
        n = p.n_images
        assert np.asarray(p.deformation_gradients).shape == (n, 2, 2)
        np.testing.assert_allclose(np.asarray(p.deformation_gradients)[0], np.eye(2))
        assert np.asarray(p.displacements).shape == (n, 2)
        assert np.asarray(field.displacements).shape == (field.n_particles, n, 2)
        np.testing.assert_array_equal(np.asarray(field.displacements)[0], np.asarray(p.displacements))
        for measure in ("true", "small", "green_lagrange", "hencky"):
            cart = np.asarray(p.strain(measure, "cartesian"))
            pr = np.asarray(p.strain(measure, frame="principal"))
            assert cart.shape == (n, 4) and pr.shape == (n, 5)
            np.testing.assert_array_equal(cart[:, 3], pr[:, 4])
            np.testing.assert_allclose(pr[:, 0] + pr[:, 1], cart[:, 0] + cart[:, 1], atol=1e-14)
        full = np.asarray(field.strain("hencky", "principal"))
        assert full.shape == (field.n_particles, n, 5)
        np.testing.assert_array_equal(full[0], np.asarray(p.strain("hencky", "principal")))

    def test_bad_names_raise(self, solved_field_meshless):
        p = solved_field_meshless.particle_at(0)
        for bad in ("log", "engineering"):
            with pytest.raises(ValueError, match="measure"):
                p.strain(bad)
        with pytest.raises(ValueError, match="frame"):
            p.strain("true", "polar")
        with pytest.raises(ValueError, match="measure"):
            solved_field_meshless._contour_values("eps_xx", None, "log")

    def test_history_and_trace_take_measure(self, solved_field_meshless):
        p = solved_field_meshless.particle_at(0)
        _, ax = history_particle(p, ["eps_1", "eps_2", "gamma_max", "eps_vol"], measure="small", show=False)
        assert len(ax.lines) == 4
        g = np.asarray(p.strain("small", "principal"))[:, 2]
        np.testing.assert_allclose(ax.lines[2].get_ydata(), g - g[0], atol=1e-14)
        trace_field(solved_field_meshless, "gamma_max", measure="hencky", show=False)

    def test_strains_survive_save_load(self, solved_field_meshless, tmp_path):
        import geopyv_dev as gp
        solved_field_meshless.save(str(tmp_path / "f.pyv"))
        loaded = gp.load(str(tmp_path / "f.pyv"))
        np.testing.assert_array_equal(
            np.asarray(loaded.strain("green_lagrange", "cartesian")),
            np.asarray(solved_field_meshless.strain("green_lagrange", "cartesian")),
        )


# ---------------------------------------------------------------------------
# Calibrated fields draw in image pixels; the rotation quantity
# ---------------------------------------------------------------------------

def _half_scale_camera():
    """A camera model with image_to_object(pt) == 0.5 * pt."""
    from geopyv_dev import CameraModel
    from geopyv_dev.calibration import Plane
    extrinsic = np.eye(4)
    extrinsic[2, 3] = 1.0
    return CameraModel(np.diag([2.0, 2.0, 1.0]), [0.0] * 5, Plane(extrinsic), units="mm")


class TestCalibratedFieldPlots:
    @pytest.fixture(scope="class")
    def fields(self, solved_mesh):
        plain = Field(solved_mesh)
        plain.solve()
        calibrated = Field(solved_mesh)
        calibrated.solve(calibration=_half_scale_camera())
        return plain, calibrated

    def test_contour_triangles_survive(self, fields):
        plain, calibrated = fields
        np.testing.assert_array_equal(calibrated._contour_triangles(), plain._contour_triangles())
        assert len(calibrated._contour_triangles()) > 0

    def test_positions_drawn_in_pixels(self, fields):
        plain, calibrated = fields
        np.testing.assert_allclose(calibrated._contour_positions(deformed=True),
                                   plain._contour_positions(deformed=True), atol=1e-9)
        np.testing.assert_allclose(calibrated._positions(), plain._positions(), atol=1e-9)

    def test_values_in_calibrated_units(self, fields):
        plain, calibrated = fields
        np.testing.assert_allclose(calibrated._contour_values("u"), 0.5 * np.asarray(plain._contour_values("u")),
                                   atol=1e-9)
        fig, ax = contour_field(calibrated, "u", show=False)
        assert len(ax.collections) > 0


class TestRotationQuantity:
    def test_history_and_trace(self, solved_particle, solved_field):
        fig, ax = history_particle(solved_particle, ["rotation", "eps_xx"], show=False)
        assert any("omega" in line.get_label() for line in ax.get_lines())
        trace_particle(solved_particle, "rotation", show=False)
        contour_field(solved_field, "rotation", show=False)

    def test_small_for_a_translation(self, solved_field):
        # the test images are a translation: next to no rigid rotation
        assert np.nanmax(np.abs(solved_field._contour_values("rotation"))) < 1.0
