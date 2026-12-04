//! PyO3 wrapper for `geopyv_dev::calibration`: `CameraModel` and `Plane`
//! (used directly from Python) and the compiled half of `Calibration` (its
//! settings and results; the OpenCV board solve is in
//! `geopyv_dev/calibration.py`).

use std::path::PathBuf;

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use numpy::PyArrayMethods;

use geopyv_dev::calibration::{Calibration, CalibrationSolution, CameraModel, Plane, Surface};
use geopyv_dev::io::{save as io_save, GeopyvObject};

use crate::Error;

/// A bad setting, as ``ValueError``.
fn value_error(e: geopyv_dev::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn matrix(a: PyReadonlyArray2<f64>, rows: usize, cols: usize, name: &str) -> PyResult<Array2<f64>> {
    let a = a.as_array().to_owned();
    if a.dim() != (rows, cols) {
        return Err(PyValueError::new_err(format!("{name} must be {rows}x{cols}, got {:?}", a.dim())));
    }
    Ok(a)
}

// ---------------------------------------------------------------------------
// Plane
// ---------------------------------------------------------------------------

/// A flat object surface, for :class:`geopyv_dev.CameraModel`.
///
/// Parameters
/// ----------
/// extrinsic_matrix : numpy.ndarray
///     ``(4, 4)`` pose ``[[R, t], [0, 0, 0, 1]]``: object coordinates
///     ``[x, y, 0]`` on the plane map to the camera frame as ``R [x, y, 0] + t``.
#[gen_stub_pyclass]
#[pyclass(name = "Plane", module = "geopyv_dev.calibration", frozen)]
#[derive(Clone)]
pub struct PyPlane {
    pub(crate) inner: Plane,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyPlane {
    #[new]
    fn new(extrinsic_matrix: Bound<'_, PyArray2<f64>>) -> PyResult<Self> {
        let e = matrix(extrinsic_matrix.try_readonly()?, 4, 4, "extrinsic_matrix")?;
        Ok(Self { inner: Plane::new(e).map_err(value_error)? })
    }

    /// The ``(4, 4)`` pose of the plane in the camera frame.
    #[getter]
    fn extrinsic_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.extrinsic_matrix.clone().into_pyarray_bound(py)
    }

    /// The same physical plane with new object axes (this plane is not
    /// changed).
    ///
    /// Parameters
    /// ----------
    /// rotation : tuple of float
    ///     Axis-angle vector (rad), in this plane's axes, that turns the new
    ///     axes relative to these about ``origin``: ``(0, 0, a)`` turns them in
    ///     the plane by ``a``; a rotation about an in-plane axis tilts the
    ///     plane.
    /// origin : tuple of float
    ///     Point of this plane, in its object coordinates, that becomes the
    ///     new ``(0, 0)``.
    ///
    /// Returns
    /// -------
    /// Plane
    #[pyo3(signature = (*, rotation=(0.0, 0.0, 0.0), origin=(0.0, 0.0)))]
    fn adjusted(&self, rotation: (f64, f64, f64), origin: (f64, f64)) -> PyResult<Self> {
        let inner = self.inner.adjusted([rotation.0, rotation.1, rotation.2], [origin.0, origin.1]).map_err(value_error)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        let e = &self.inner.extrinsic_matrix;
        format!("Plane(t=[{:.4}, {:.4}, {:.4}])", e[[0, 3]], e[[1, 3]], e[[2, 3]])
    }
}

// ---------------------------------------------------------------------------
// CameraModel
// ---------------------------------------------------------------------------

/// A calibrated camera: the lens and the object surface it looks at. Pass
/// it (or a solved :class:`geopyv_dev.Calibration`) as ``calibration=`` to
/// ``Particle.solve`` / ``Field.solve`` to report results in ``units``.
///
/// Parameters
/// ----------
/// intrinsic_matrix : numpy.ndarray
///     ``(3, 3)`` camera matrix ``[[fx, s, cx], [0, fy, cy], [0, 0, 1]]`` (px).
/// distortion_coefficients : array_like
///     ``[k1, k2, p1, p2, k3]`` (OpenCV's lens model).
/// surface : Plane
///     The object surface (``geopyv_dev.calibration.Plane``).
/// units : str
///     Unit of object coordinates, used in plot labels.
#[gen_stub_pyclass]
#[pyclass(name = "CameraModel", module = "geopyv_dev", frozen)]
#[derive(Clone)]
pub struct PyCameraModel {
    pub(crate) inner: CameraModel,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyCameraModel {
    #[new]
    #[pyo3(signature = (intrinsic_matrix, distortion_coefficients, surface, units="mm"))]
    fn new(
        intrinsic_matrix: Bound<'_, PyArray2<f64>>,
        distortion_coefficients: Vec<f64>,
        surface: PyRef<'_, PyPlane>,
        units: &str,
    ) -> PyResult<Self> {
        let k = matrix(intrinsic_matrix.try_readonly()?, 3, 3, "intrinsic_matrix")?;
        let d: [f64; 5] = distortion_coefficients
            .try_into()
            .map_err(|_| PyValueError::new_err("distortion_coefficients must have 5 values [k1, k2, p1, p2, k3]"))?;
        let inner = CameraModel::new(k, d, Surface::Plane(surface.inner.clone()), units.to_string()).map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Image points ``(N, 2)`` ``[u, v]`` (px) mapped onto the surface,
    /// ``(N, 2)`` ``[x, y]`` in ``units``.
    fn image_to_object<'py>(&self, py: Python<'py>, points: Bound<'py, PyArray2<f64>>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.inner.image_to_object(points.try_readonly()?.as_array()).into_pyarray_bound(py))
    }

    /// Surface points ``(N, 2)`` ``[x, y]`` (``units``) mapped into the
    /// image, ``(N, 2)`` ``[u, v]`` (px).
    fn object_to_image<'py>(&self, py: Python<'py>, points: Bound<'py, PyArray2<f64>>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.inner.object_to_image(points.try_readonly()?.as_array()).into_pyarray_bound(py))
    }

    /// Save to a ``.pyv`` file.
    fn save(&self, path: &str) -> PyResult<()> {
        io_save(path, &GeopyvObject::CameraModel(self.inner.clone())).map_err(Error::from)?;
        Ok(())
    }

    /// The ``(3, 3)`` camera matrix (px).
    #[getter]
    fn intrinsic_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.intrinsic_matrix.clone().into_pyarray_bound(py)
    }

    /// ``[k1, k2, p1, p2, k3]``.
    #[getter]
    fn distortion_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.inner.distortion_coefficients.to_vec()).into_pyarray_bound(py)
    }

    /// The object surface, a ``Plane``.
    #[getter]
    fn surface(&self) -> PyPlane {
        match &self.inner.surface {
            Surface::Plane(p) => PyPlane { inner: p.clone() },
        }
    }

    /// Unit of object coordinates.
    #[getter]
    fn units(&self) -> String {
        self.inner.units.clone()
    }

    fn __repr__(&self) -> String {
        let k = &self.inner.intrinsic_matrix;
        format!(
            "CameraModel(fx={:.1}, fy={:.1}, cx={:.1}, cy={:.1}, units={:?})",
            k[[0, 0]], k[[1, 1]], k[[0, 2]], k[[1, 2]], self.inner.units
        )
    }
}

/// The camera model behind a ``calibration=`` argument: a ``CameraModel``,
/// or a solved ``Calibration`` (compiled or its Python class).
pub(crate) fn camera_model_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<CameraModel>> {
    let Some(obj) = obj else { return Ok(None) };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(c) = obj.downcast::<PyCameraModel>() {
        return Ok(Some(c.get().inner.clone()));
    }
    if let Ok(c) = obj.downcast::<PyCalibration>() {
        return Ok(Some(c.borrow().require_solved()?.camera_model.clone()));
    }
    if let Ok(inner) = obj.getattr("_inner") {
        if inner.downcast::<PyCalibration>().is_ok() {
            return camera_model_arg(Some(&inner));
        }
    }
    Err(PyTypeError::new_err("calibration must be a CameraModel or a solved Calibration"))
}

// ---------------------------------------------------------------------------
// Calibration (compiled half)
// ---------------------------------------------------------------------------

/// Camera calibration from photos of a ChArUco board.
///
/// Parameters
/// ----------
/// image_dir : str
///     Folder holding the board photos.
/// prefix : str
///     Use the images whose names start with this (``""``: all).
/// board_columns, board_rows : int
///     Squares across and down the board.
/// square_length, marker_length : float
///     Side of a chessboard square and of an ArUco marker, in ``units``.
/// extension : str
///     Image file extension.
/// units : str
///     Unit of the two lengths and of every calibrated result.
/// aruco_dictionary : str
///     The board's ArUco dictionary, OpenCV's ``DICT_<name>`` (e.g.
///     ``"5X5_1000"``).
#[gen_stub_pyclass]
#[pyclass(name = "Calibration", module = "geopyv_dev")]
pub struct PyCalibration {
    pub(crate) inner: Calibration,
}

impl PyCalibration {
    fn require_solved(&self) -> PyResult<&CalibrationSolution> {
        self.inner
            .solution
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Calibration has not been solved; call solve() first"))
    }
}

#[gen_stub_pymethods]

#[pymethods]
impl PyCalibration {
    #[new]
    #[pyo3(signature = (image_dir, prefix="", *, board_columns, board_rows, square_length, marker_length,
                        extension=".png", units="mm", aruco_dictionary="5X5_1000"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        image_dir: &str,
        prefix: &str,
        board_columns: usize,
        board_rows: usize,
        square_length: f64,
        marker_length: f64,
        extension: &str,
        units: &str,
        aruco_dictionary: &str,
    ) -> PyResult<Self> {
        let inner = Calibration::new(
            image_dir.to_string(),
            prefix.to_string(),
            extension.to_string(),
            board_columns,
            board_rows,
            square_length,
            marker_length,
            units.to_string(),
            aruco_dictionary.to_string(),
        )
        .map_err(value_error)?;
        crate::py_speckle::warn_if_jpeg(py, &inner.extension)?;
        if inner.image_paths.len() < 10 {
            PyErr::warn_bound(
                py,
                &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
                &format!("{} board images found; at least 10 are recommended", inner.image_paths.len()),
                1,
            )?;
        }
        Ok(Self { inner })
    }

    /// Store the results of the OpenCV solve (used by ``Calibration.solve``).
    #[pyo3(signature = (camera_model, object_plane_image_index, binarisation_threshold, min_corners, corners, ids,
                        accepted_images, image_size, reprojected_corners))]
    #[allow(clippy::too_many_arguments)]
    fn _set_solution(
        &mut self,
        camera_model: PyRef<'_, PyCameraModel>,
        object_plane_image_index: usize,
        binarisation_threshold: Option<f64>,
        min_corners: usize,
        corners: Vec<Bound<'_, PyArray2<f64>>>,
        ids: Vec<Bound<'_, numpy::PyArray1<i32>>>,
        accepted_images: Vec<String>,
        image_size: (usize, usize),
        reprojected_corners: Vec<Bound<'_, PyArray2<f64>>>,
    ) -> PyResult<()> {
        let owned2 = |v: &[Bound<'_, PyArray2<f64>>]| -> PyResult<Vec<ndarray::Array2<f64>>> {
            v.iter().map(|a| Ok(a.try_readonly()?.as_array().to_owned())).collect()
        };
        let ids = ids.iter().map(|a| Ok(a.try_readonly()?.as_array().to_owned())).collect::<PyResult<Vec<_>>>()?;
        let solution = CalibrationSolution {
            camera_model: camera_model.inner.clone(),
            object_plane_image_index,
            binarisation_threshold,
            min_corners,
            corners: owned2(&corners)?,
            ids,
            accepted_images: accepted_images.into_iter().map(PathBuf::from).collect(),
            image_size,
            reprojected_corners: owned2(&reprojected_corners)?,
        };
        self.inner.set_solution(solution).map_err(value_error)?;
        Ok(())
    }

    /// Save to a ``.pyv`` file.
    fn save(&self, path: &str) -> PyResult<()> {
        io_save(path, &GeopyvObject::Calibration(self.inner.clone())).map_err(Error::from)?;
        Ok(())
    }

    /// Folder holding the board photos.
    #[getter] fn image_dir(&self) -> String { self.inner.image_dir.clone() }
    /// Use the photos whose names start with this (``""``: all).
    #[getter] fn prefix(&self) -> String { self.inner.prefix.clone() }
    /// Photo file extension.
    #[getter] fn extension(&self) -> String { self.inner.extension.clone() }
    /// Squares across and down the board.
    #[getter] fn board_columns(&self) -> usize { self.inner.board_columns }
    /// Squares across and down the board.
    #[getter] fn board_rows(&self) -> usize { self.inner.board_rows }
    /// Side of a chessboard square and of an ArUco marker, in ``units``.
    #[getter] fn square_length(&self) -> f64 { self.inner.square_length }
    /// Side of a chessboard square and of an ArUco marker, in ``units``.
    #[getter] fn marker_length(&self) -> f64 { self.inner.marker_length }
    /// Unit of the two lengths and of every calibrated result.
    #[getter] fn units(&self) -> String { self.inner.units.clone() }
    /// The board's ArUco dictionary, OpenCV's ``DICT_<name>`` (e.g.
    /// ``"5X5_1000"``).
    #[getter] fn aruco_dictionary(&self) -> String { self.inner.aruco_dictionary.clone() }
    /// Whether :meth:`solve` has run (or a solved object was loaded).
    #[getter] fn solved(&self) -> bool { self.inner.solution.is_some() }

    /// The board photos found at construction, sorted by name.
    #[getter]
    fn _image_paths(&self) -> Vec<String> {
        self.inner.image_paths.iter().map(|p| p.display().to_string()).collect()
    }

    /// Position among :attr:`accepted_images` of the photo whose board sets
    /// the object plane (``None`` before :meth:`solve`).
    #[getter]
    fn object_plane_image_index(&self) -> Option<usize> {
        self.inner.solution.as_ref().map(|s| s.object_plane_image_index)
    }

    /// Grey level the photos were binarised at before detection (``None``:
    /// not binarised, or before :meth:`solve`).
    #[getter]
    fn binarisation_threshold(&self) -> Option<f64> {
        self.inner.solution.as_ref().and_then(|s| s.binarisation_threshold)
    }

    /// Fewest corners a photo needed to be used (``None`` before :meth:`solve`).
    #[getter]
    fn min_corners(&self) -> Option<usize> {
        self.inner.solution.as_ref().map(|s| s.min_corners)
    }

    /// The solved :class:`geopyv_dev.CameraModel`; its plane is the board in
    /// photo :attr:`object_plane_image_index`.
    #[getter]
    fn camera_model(&self) -> PyResult<PyCameraModel> {
        Ok(PyCameraModel { inner: self.require_solved()?.camera_model.clone() })
    }

    /// The photos with enough corners detected to be used.
    #[getter]
    fn accepted_images(&self) -> PyResult<Vec<String>> {
        Ok(self.require_solved()?.accepted_images.iter().map(|p| p.display().to_string()).collect())
    }

    /// ``(height, width)`` of the photos (px).
    #[getter]
    fn image_size(&self) -> PyResult<(usize, usize)> {
        Ok(self.require_solved()?.image_size)
    }

    /// Per accepted image: detected corners ``(N, 2)`` px.
    #[getter]
    fn _corners<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        Ok(self.require_solved()?.corners.iter().map(|c| c.clone().into_pyarray_bound(py)).collect())
    }

    /// Per accepted image: ChArUco ids of the corners.
    #[getter]
    fn _ids<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray1<i32>>>> {
        Ok(self.require_solved()?.ids.iter().map(|i| i.clone().into_pyarray_bound(py)).collect())
    }

    /// Per accepted image: the model's reprojection of each corner ``(N, 2)`` px.
    #[getter]
    fn _reprojected_corners<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        Ok(self.require_solved()?.reprojected_corners.iter().map(|r| r.clone().into_pyarray_bound(py)).collect())
    }

    /// Every corner's lens displacement ``(N, 2)`` px (corner minus its
    /// undistorted position), all images stacked.
    fn _distortion<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.require_solved()?.undistortion().into_pyarray_bound(py))
    }

    /// Every corner's reprojection error ``(N, 2)`` px (reprojection minus
    /// detection), all images stacked.
    fn _reprojection_error<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.require_solved()?.reprojection_error().into_pyarray_bound(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "Calibration({:?}, {:?}, board {}x{}, solved={})",
            self.inner.image_dir,
            self.inner.prefix,
            self.inner.board_columns,
            self.inner.board_rows,
            self.inner.solution.is_some()
        )
    }
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCameraModel>()?;
    m.add_class::<PyCalibration>()?;
    let calibration = PyModule::new_bound(m.py(), "_calibration")?;
    calibration.add_class::<PyPlane>()?;
    m.add_submodule(&calibration)?;
    Ok(())
}
