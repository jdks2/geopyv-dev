import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os

import numpy as np
import pytest

import geopyv_dev as gp
from geopyv_dev import Calibration, CameraModel
from geopyv_dev.calibration import Plane

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(__file__)
SHEAR_DIR = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "images", "shear"))
CALIB_DIR = os.path.abspath(
    os.path.join(_HERE, "..", "..", "..", "..", "geopyv", "images", "calibration")
)
SHEAR_AVAILABLE = os.path.isdir(SHEAR_DIR)
CALIB_AVAILABLE = os.path.isdir(CALIB_DIR) and len(os.listdir(CALIB_DIR)) > 0

BOUNDARY_NODES = np.array(
    [[300.0, 300.0], [300.0, 700.0], [700.0, 700.0], [700.0, 300.0]]
)


# ---------------------------------------------------------------------------
# Calibration-math helpers (no image data needed)
# ---------------------------------------------------------------------------

def _camera(intrinsic, distortion=(0.0, 0.0, 0.0, 0.0, 0.0), depth=1.0, units="mm"):
    """A camera looking straight at the plane z = depth in front of it."""
    extrinsic = np.eye(4)
    extrinsic[2, 3] = depth
    return CameraModel(np.asarray(intrinsic, float), list(distortion), Plane(extrinsic), units=units)


def _identity_calibration_params():
    """A camera model whose image_to_object/object_to_image is exactly the
    identity map (unit focal length, plane at depth 1)."""
    return _camera(np.eye(3))


def _half_scale_calibration_params():
    """Same as identity, but the focal length is doubled: image_to_object(pt) == 0.5 * pt."""
    return _camera(np.diag([2.0, 2.0, 1.0]))


class TestCameraModel:
    def test_identity_roundtrip(self):
        cal = _identity_calibration_params()
        pts = np.array([[300.0, 200.0], [700.0, 600.0]])
        assert np.allclose(cal.image_to_object(pts), pts)
        assert np.allclose(cal.object_to_image(pts), pts)

    def test_half_scale(self):
        cal = _half_scale_calibration_params()
        pts = np.array([[300.0, 200.0], [700.0, 600.0]])
        assert np.allclose(cal.image_to_object(pts), pts * 0.5)

    def test_getters(self):
        cal = _camera(np.diag([2.0, 2.0, 1.0]), distortion=(-0.1, 0.01, 0.0, 0.0, 0.0), depth=3.0, units="cm")
        np.testing.assert_array_equal(cal.intrinsic_matrix, np.diag([2.0, 2.0, 1.0]))
        np.testing.assert_array_equal(cal.distortion_coefficients, [-0.1, 0.01, 0.0, 0.0, 0.0])
        assert isinstance(cal.surface, Plane) and cal.surface.extrinsic_matrix[2, 3] == 3.0
        assert cal.units == "cm"

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError, match="intrinsic_matrix"):
            CameraModel(np.eye(2), [0.0] * 5, Plane(np.eye(4)))
        with pytest.raises(ValueError, match="distortion_coefficients"):
            CameraModel(np.eye(3), [0.0] * 4, Plane(np.eye(4)))
        with pytest.raises(ValueError, match="extrinsic_matrix"):
            Plane(np.eye(3))
        with pytest.raises(ValueError, match="units"):
            CameraModel(np.eye(3), [0.0] * 5, Plane(np.eye(4)), units="")

    def test_save_load(self, tmp_path):
        cal = _tilted_calibration_params()
        path = str(tmp_path / "camera.pyv")
        cal.save(path)
        back = gp.load(path)
        assert isinstance(back, CameraModel) and back.units == cal.units
        np.testing.assert_array_equal(back.surface.extrinsic_matrix, cal.surface.extrinsic_matrix)
        pts = np.array([[300.0, 200.0], [700.0, 600.0]])
        np.testing.assert_array_equal(back.image_to_object(pts), cal.image_to_object(pts))


class TestPlaneAdjusted:
    def test_does_not_change_the_original(self):
        plane = _half_scale_calibration_params().surface
        before = np.array(plane.extrinsic_matrix)
        moved = plane.adjusted(rotation=(0.0, 0.0, 0.05), origin=(4.0, 3.0))
        assert not np.allclose(moved.extrinsic_matrix, before)
        np.testing.assert_array_equal(plane.extrinsic_matrix, before)

    def test_same_plane_new_axes_on_a_tilted_pose(self):
        """The point at old coordinates origin + R(a) q is the point at new
        coordinates q: the shift goes through the pose's rotation."""
        cal = _tilted_calibration_params()
        origin, a = np.array([12.0, -7.5]), 0.3
        q = np.array([[0.0, 0.0], [10.0, 0.0], [-4.0, 9.0]])
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        moved = CameraModel(cal.intrinsic_matrix, list(cal.distortion_coefficients),
                            cal.surface.adjusted(rotation=(0.0, 0.0, a), origin=tuple(origin)))
        np.testing.assert_allclose(moved.object_to_image(q), cal.object_to_image(origin + q @ turn.T), atol=1e-9)

    def test_result_still_roundtrips(self):
        cal = _tilted_calibration_params()
        pts = np.array([[300.0, 200.0], [700.0, 600.0]])
        np.testing.assert_allclose(cal.object_to_image(cal.image_to_object(pts)), pts, atol=1e-4)


def _board_dir(tmp_path, n=3, extension=".png"):
    for k in range(n):
        (tmp_path / f"board_{k}{extension}").write_bytes(b"")
    return str(tmp_path)


class TestCalibrationSettings:
    """Settings checks and getters, without a ChArUco solve."""

    def _calibration(self, tmp_path, **kwargs):
        args = dict(board_columns=7, board_rows=5, square_length=10.0, marker_length=8.0)
        args.update(kwargs)
        with pytest.warns(UserWarning, match="at least 10"):
            return Calibration(_board_dir(tmp_path), "board", **args)

    def test_getters_before_solve(self, tmp_path):
        cal = self._calibration(tmp_path, units="cm")
        assert (cal.board_columns, cal.board_rows, cal.square_length, cal.marker_length) == (7, 5, 10.0, 8.0)
        assert cal.prefix == "board" and cal.extension == ".png" and cal.units == "cm"
        assert cal.aruco_dictionary == "5X5_1000" and not cal.solved
        assert cal.object_plane_image_index is None and cal.min_corners is None
        assert len(cal._image_paths) == 3
        for name in ("camera_model", "accepted_images", "image_size"):
            with pytest.raises(RuntimeError, match="solve"):
                getattr(cal, name)

    def test_rejects_bad_settings(self, tmp_path):
        d = _board_dir(tmp_path)
        args = dict(board_columns=7, board_rows=5, square_length=10.0, marker_length=8.0)
        with pytest.raises(ValueError, match="marker_length"):
            Calibration(d, **{**args, "marker_length": 12.0})
        with pytest.raises(ValueError, match="aruco_dictionary"):
            Calibration(d, **args, aruco_dictionary="5X5_999")
        with pytest.raises(ValueError, match="board_columns"):
            Calibration(d, **{**args, "board_columns": 1})
        with pytest.raises(ValueError, match="no images"):
            Calibration(str(tmp_path), "other", board_columns=7, board_rows=5, square_length=10.0, marker_length=8.0)

    def test_jpeg_warns(self, tmp_path):
        with pytest.warns(UserWarning, match="JPEG"):
            Calibration(_board_dir(tmp_path, n=10, extension=".jpg"), board_columns=7, board_rows=5,
                        square_length=10.0, marker_length=8.0, extension=".jpg")

    def test_board_plot_before_solve(self, tmp_path):
        pytest.importorskip("cv2")
        fig, ax = self._calibration(tmp_path).board(show=False)
        plt.close(fig)

    def test_solved_calibration_as_calibration_argument(self, tmp_path):
        """A solved Calibration stands for its camera model; an unsolved one
        or anything else is refused."""
        cal = self._calibration(tmp_path)
        camera = _half_scale_calibration_params()
        corners = [np.array([[1.0, 2.0]])]
        cal._inner._set_solution(camera, 0, None, 50, corners, [np.array([0], np.int32)],
                                 ["board_0.png"], (10, 10), corners)
        assert cal.solved and cal.object_plane_image_index == 0
        np.testing.assert_array_equal(cal.camera_model.intrinsic_matrix, camera.intrinsic_matrix)
        with pytest.raises(ValueError, match="out of range"):
            cal._inner._set_solution(camera, 1, None, 50, corners, [np.array([0], np.int32)],
                                     ["board_0.png"], (10, 10), corners)


@pytest.mark.skipif(not SHEAR_AVAILABLE, reason="images/shear not found")
class TestRegionsStayInPixels:
    """Regions are pixel-space descriptions; calibrated region positions come
    from a calibrated Field (``boundary_positions``), never by changing the
    region."""

    def _boundary(self):
        return gp.PathRegion(BOUNDARY_NODES.copy(), region_mask_subsets=False)

    def _images(self):
        f_img = gp.Image(path=os.path.join(SHEAR_DIR, "shear_0.jpg"))
        g_img = gp.Image(path=os.path.join(SHEAR_DIR, "shear_4.jpg"))
        return f_img, g_img

    def _mesh(self, boundary):
        f_img, g_img = self._images()
        return gp.Mesh(boundary=boundary, target_number_subsets=30, reference_image=f_img, target_image=g_img,
                        element_size=(15.0, 70.0), mesh_order=1)

    def test_uncalibrated_region_builds_mesh_normally(self):
        mesh = self._mesh(self._boundary())
        assert mesh.positions.shape[0] > 0

    def test_region_unchanged_by_mesh(self):
        boundary = self._boundary()
        before = np.array(boundary.positions)
        self._mesh(boundary)
        np.testing.assert_array_equal(boundary.positions, before)


@pytest.mark.skipif(not SHEAR_AVAILABLE, reason="images/shear not found")
class TestMeshContourCalibration:
    @pytest.fixture(scope="class")
    def solved_mesh(self):
        f_img = gp.Image(path=os.path.join(SHEAR_DIR, "shear_0.jpg"))
        g_img = gp.Image(path=os.path.join(SHEAR_DIR, "shear_4.jpg"))
        boundary = gp.PathRegion(BOUNDARY_NODES.copy(), region_mask_subsets=False)
        local_mask = gp.Mask(mask_type="local", shape="circle", size=25)
        mesh = gp.Mesh(boundary=boundary, target_number_subsets=30, reference_image=f_img, target_image=g_img,
                        element_size=(15.0, 70.0), mesh_order=1)
        mesh.solve(local_mask=local_mask, seed_position=[500.0, 500.0],
                   subset_order=1, min_c_zncc=0.75, seed_min_c_zncc=0.9, solver="icgn")
        return mesh

    def test_calibrated_u_values_match_manual_i2o(self, solved_mesh, monkeypatch):
        cal = _half_scale_calibration_params()
        nodes = np.asarray(solved_mesh.positions)
        disps = np.asarray(solved_mesh.displacements)
        expected_u = (cal.image_to_object(nodes + disps) - cal.image_to_object(nodes))[:, 0]

        captured = {}
        import matplotlib.axes
        original = matplotlib.axes.Axes.tricontourf

        def spy(self_ax, *args, **kwargs):
            captured["values"] = np.asarray(args[-1])
            return original(self_ax, *args, **kwargs)

        monkeypatch.setattr(matplotlib.axes.Axes, "tricontourf", spy)
        fig, ax = solved_mesh.contour("u", calibration=cal, show=False)
        label = fig.axes[-1].get_ylabel()
        plt.close(fig)

        assert np.allclose(captured["values"], expected_u)
        assert "mm" in label

    def test_uncalibrated_positions_unchanged(self, solved_mesh, monkeypatch):
        # Node positions used for the triangulation must stay in pixel space
        # even when calibration= is supplied — only the value changes.
        nodes = np.asarray(solved_mesh.positions)
        captured = {}
        import matplotlib.tri as tri
        original = tri.Triangulation.__init__

        def spy(self_tri, x, y, *args, **kwargs):
            captured["x"] = np.asarray(x)
            captured["y"] = np.asarray(y)
            return original(self_tri, x, y, *args, **kwargs)

        monkeypatch.setattr(tri.Triangulation, "__init__", spy)
        cal = _half_scale_calibration_params()
        fig, ax = solved_mesh.contour("displacement_magnitude", calibration=cal, show=False)
        plt.close(fig)

        assert np.allclose(captured["x"], nodes[:, 0])
        assert np.allclose(captured["y"], nodes[:, 1])

    def test_calibration_with_non_spatial_quantity_raises(self, solved_mesh):
        cal = _half_scale_calibration_params()
        with pytest.raises(ValueError):
            solved_mesh.contour("c_zncc", calibration=cal, show=False)


@pytest.mark.skipif(
    not CALIB_AVAILABLE,
    reason="geopyv calibration images not found (sibling ../geopyv checkout)",
)
class TestCalibrationSolveAndPlots:
    @pytest.fixture(scope="class")
    def solved_cal(self):
        with pytest.warns(UserWarning, match="JPEG"):
            cal = Calibration(CALIB_DIR, "MAR_", board_columns=29, board_rows=18, square_length=10,
                              marker_length=8, extension=".jpg")
        cal.solve(object_plane_image_index=11, binarisation_threshold=110)   # MAR_2068
        return cal

    def test_solved(self, solved_cal):
        assert solved_cal.solved
        assert os.path.basename(solved_cal.accepted_images[11]) == "MAR_2068.jpg"
        assert solved_cal.object_plane_image_index == 11 and solved_cal.binarisation_threshold == 110
        assert solved_cal.camera_model.units == "mm"
        err = solved_cal._reprojection_error()
        assert np.hypot(err[:, 0], err[:, 1]).mean() < 2.0

    def test_object_plane_is_the_board(self, solved_cal):
        """The object-plane photo's corners map onto the board's 10 mm grid."""
        obj = solved_cal.camera_model.image_to_object(solved_cal._corners[11])
        off = np.abs(obj - 10.0 * np.round(obj / 10.0))          # mm from the nearest grid point
        assert np.median(off) < 0.1 and off.max() < 1.0

    def test_index_out_of_range(self, solved_cal):
        cal = Calibration(CALIB_DIR, "MAR_2054", board_columns=29, board_rows=18, square_length=10,
                          marker_length=8, extension=".jpg")
        with pytest.raises(ValueError, match="out of range"):
            cal.solve(object_plane_image_index=5, binarisation_threshold=110)

    def test_inspect(self, solved_cal):
        fig, ax = solved_cal.inspect(image_index=0, show=False)
        plt.close(fig)

    def test_coverage(self, solved_cal):
        fig, ax = solved_cal.coverage(show=False)
        plt.close(fig)

    @pytest.mark.parametrize("quantity", ["distortion_u", "distortion_v", "distortion_magnitude",
                                          "reprojection_error_u", "reprojection_error_v",
                                          "reprojection_error_magnitude"])
    def test_contour(self, solved_cal, quantity):
        fig, ax = solved_cal.contour(quantity=quantity, points=False, show=False)
        plt.close(fig)

    def test_contour_invalid_quantity_raises(self, solved_cal):
        with pytest.raises(ValueError):
            solved_cal.contour(quantity="R", show=False)

    def test_board(self, solved_cal):
        fig, ax = solved_cal.board(show=False)
        plt.close(fig)

    def test_save_load_round_trip(self, solved_cal, tmp_path):
        path = str(tmp_path / "calibration.pyv")
        solved_cal.save(path)
        loaded = gp.load(path)

        assert isinstance(loaded, Calibration)
        assert loaded.solved and loaded.board_columns == 29 and loaded.extension == ".jpg"
        for name in ("intrinsic_matrix", "distortion_coefficients"):
            np.testing.assert_array_equal(getattr(loaded.camera_model, name), getattr(solved_cal.camera_model, name))
        np.testing.assert_array_equal(loaded.camera_model.surface.extrinsic_matrix,
                                      solved_cal.camera_model.surface.extrinsic_matrix)
        assert loaded.accepted_images == solved_cal.accepted_images

        # Plots still work on the reloaded object, without a fresh solve.
        fig, ax = loaded.inspect(image_index=0, show=False)
        plt.close(fig)
        fig, ax = loaded.contour(points=False, show=False)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Calibrated Field solves: every strain method
# ---------------------------------------------------------------------------

def _tilted_calibration_params():
    """A tilted camera with lens distortion and ~0.25 units/px, so
    image_to_object is non-linear and stretches x and y differently."""
    cam = _camera([[2000.0, 0.0, 500.0], [0.0, 2000.0, 500.0], [0.0, 0.0, 1.0]],
                  distortion=(-0.1, 0.01, 0.0, 0.0, 0.0), depth=500.0)
    plane = cam.surface.adjusted(rotation=(0.15, -0.1, 0.05))
    return CameraModel(cam.intrinsic_matrix, list(cam.distortion_coefficients), plane)


def _jacobian_i2o(cp, x, h=0.01):
    """d(object)/d(image) at image point x, by central differences."""
    j = np.empty((2, 2))
    for c in range(2):
        a, b = np.array(x, float), np.array(x, float)
        a[c] -= h
        b[c] += h
        o = cp.image_to_object(np.array([a, b]))
        j[:, c] = (o[1] - o[0]) / (2 * h)
    return j


_STRAIN_METHODS = ["overlapping_subsets", "element_subsets"]


@pytest.mark.skipif(not SHEAR_AVAILABLE, reason="images/shear not found")
class TestCalibratedFieldEveryStrainMethod:
    @pytest.fixture(scope="class")
    def sequence(self, tmp_path_factory):
        d = tmp_path_factory.mktemp("shear3")
        for i in range(3):
            os.symlink(os.path.join(SHEAR_DIR, f"shear_{i}.jpg"), d / f"shear_{i}.jpg")
        seq = gp.Sequence(image_dir=str(d), boundary=gp.PathRegion(BOUNDARY_NODES.copy(), region_mask_subsets=False),
                          target_number_subsets=30, element_size=(15.0, 70.0), mesh_order=1)
        seq.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=25),
                  seed_position=[500.0, 500.0], subset_order=1, min_c_zncc=0.75)
        return seq

    @pytest.mark.parametrize("method", _STRAIN_METHODS)
    def test_calibrated_matches_mapped_uncalibrated(self, sequence, method):
        """A calibrated solve is the uncalibrated (px) solve carried into
        object space: positions through i2o, the deformation gradient through
        the local stretch of i2o at its start and end."""
        cp = _tilted_calibration_params()
        px = gp.Field(sequence)
        px.solve(strain_method=method)
        obj = gp.Field(sequence)
        obj.solve(calibration=cp, strain_method=method)
        assert obj.calibration is not None and px.calibration is None
        assert obj.strain_method == method
        np.testing.assert_allclose(obj.calibration.intrinsic_matrix, cp.intrinsic_matrix)
        for k in range(0, px.n_particles, 7):
            a, b = px.particle_at(k), obj.particle_at(k)
            pos_px = np.asarray(a.initial_position) + a.displacements
            pos_obj = np.asarray(b.initial_position) + b.displacements
            np.testing.assert_allclose(pos_obj, cp.image_to_object(pos_px), atol=1e-9)
            f_px, f_obj = np.asarray(a.deformation_gradients), np.asarray(b.deformation_gradients)
            j0 = np.linalg.inv(_jacobian_i2o(cp, pos_px[0]))
            for r in range(1, f_px.shape[0]):
                expected = _jacobian_i2o(cp, pos_px[r]) @ f_px[r] @ j0
                np.testing.assert_allclose(f_obj[r], expected, atol=1e-7)

    def test_region_positions_in_object_units(self, sequence):
        cp = _tilted_calibration_params()
        px = np.asarray(sequence.boundary_positions)
        f = gp.Field(sequence)
        f.solve(calibration=cp)
        obj = np.asarray(f.boundary_positions)
        assert obj.shape == px.shape
        for k in range(px.shape[0]):
            np.testing.assert_allclose(obj[k], cp.image_to_object(px[k]), atol=1e-9)

    def test_solve_accepts_calibration_object(self, sequence, tmp_path):
        """solve(calibration=...) takes a solved Calibration (its camera
        model) as well as a CameraModel, and refuses anything else."""
        cp = _tilted_calibration_params()
        with pytest.warns(UserWarning, match="at least 10"):
            cal = Calibration(_board_dir(tmp_path), board_columns=7, board_rows=5, square_length=10.0,
                              marker_length=8.0)
        with pytest.raises(RuntimeError, match="solve"):
            gp.Field(sequence).solve(calibration=cal)
        corners = [np.array([[1.0, 2.0]])]
        cal._inner._set_solution(cp, 0, None, 50, corners, [np.array([0], np.int32)], ["board_0.png"],
                                 (10, 10), corners)
        a = gp.Field(sequence)
        a.solve(calibration=cal)
        b = gp.Field(sequence)
        b.solve(calibration=cp)
        np.testing.assert_array_equal(a.particle_at(0).deformation_gradients, b.particle_at(0).deformation_gradients)
        with pytest.raises(TypeError, match="CameraModel"):
            gp.Field(sequence).solve(calibration="mm")

    def test_plot_labels_use_the_units(self, sequence):
        f = gp.Field(sequence)
        f.solve(calibration=_camera(np.diag([2.0, 2.0, 1.0]), units="cm"))
        fig, ax = f.contour("u", image_range=(0, 2), show=False)
        label = fig.axes[-1].get_ylabel()
        plt.close(fig)
        assert "cm" in label

    def test_calibration_survives_save_load(self, sequence, tmp_path):
        cp = _tilted_calibration_params()
        f = gp.Field(sequence)
        f.solve(calibration=cp)
        path = str(tmp_path / "field.pyv")
        f.save(path)
        g = gp.load(path)
        assert g.calibration is not None
        np.testing.assert_array_equal(g.calibration.surface.extrinsic_matrix, cp.surface.extrinsic_matrix)
        np.testing.assert_array_equal(g.calibration.distortion_coefficients, cp.distortion_coefficients)
        assert g.calibration.units == cp.units
