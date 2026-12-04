//! PyO3 wrappers for `geopyv_dev::geometry` (region, meshing).

use ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use geopyv_dev::geometry::{meshing, region};
use geopyv_dev::masks::{LocalMask, MaskShape};

use crate::{py_mask::PyMask, Error};

// ===========================================================================
// Region classes
// ===========================================================================

/// Getters shared by the two region classes (a region is a description: it
/// has no setters, and solving never changes it).
macro_rules! impl_region_pymethods {
    ($ty:ty, $repr_name:literal) => {
        #[gen_stub_pymethods]
        #[pymethods]
        impl $ty {
            /// ``"flexible"``, ``"rigid"``, ``"static"`` or ``"defined"``.
            #[getter]
            fn tracking(&self) -> &'static str {
                self.inner.tracking.name()
            }

            /// Whether the region's pixels are masked out of the subsets
            /// (outside a boundary, inside an exclusion).
            #[getter]
            fn region_mask_subsets(&self) -> bool {
                self.inner.region_mask_subsets
            }

            /// Centre ``[x, y]`` in the first image.
            #[getter]
            fn centre(&self) -> [f64; 2] {
                self.inner.centre
            }

            /// Vertices ``(N, 2)`` in the first image, or ``(n_images, N, 2)``
            /// for a ``"defined"`` region.
            #[getter]
            fn positions<'py>(&self, py: Python<'py>) -> PyObject {
                match &self.inner.defined_positions {
                    Some(d) => d.clone().into_pyarray_bound(py).into_any().unbind(),
                    None => self.inner.positions.clone().into_pyarray_bound(py).into_any().unbind(),
                }
            }

            /// The local Mask of the subset that registers a rigid region.
            #[getter]
            fn tracking_local_mask(&self) -> PyResult<PyMask> {
                let (shape, size) = self.inner.tracking_mask.clone();
                Ok(PyMask::from_local(LocalMask::new(shape, size).map_err(Error::from)?))
            }

            fn __repr__(&self) -> String {
                format!(
                    concat!($repr_name, "(vertices={}, tracking='{}', region_mask_subsets={})"),
                    self.inner.n_vertices(),
                    self.inner.tracking.name(),
                    if self.inner.region_mask_subsets { "True" } else { "False" },
                )
            }
        }
    };
}

/// The shape and size of a local Mask given as ``tracking_local_mask``.
fn tracking_mask(mask: Option<PyRef<'_, PyMask>>) -> PyResult<Option<(MaskShape, usize)>> {
    mask.map(|m| m.local_mask_ref().map(|lm| (lm.shape.clone(), lm.size))).transpose()
}

/// A circular region: the boundary of a mesh or an exclusion from it.
///
/// Parameters
/// ----------
/// centre : (float, float)
///     Centre ``[x, y]`` in px.
/// radius : float, optional
///     Radius in px. Default 50.
/// vertex_spacing : float, optional
///     Distance between the polygon's vertices in px (at least 6
///     vertices). Default 20.
/// tracking : {"flexible", "rigid", "static"}, optional
///     How it follows the specimen through a sequence: every vertex with
///     the measured displacement (``"flexible"``, default), translating and
///     rotating as one body (``"rigid"``, registered by its own subset at the
///     centre), or not at all (``"static"``).
/// region_mask_subsets : bool, optional
///     Mask its pixels out of the subsets (outside a boundary, inside an
///     exclusion). Default True.
/// tracking_local_mask : Mask, optional
///     The local Mask of the subset that registers a ``"rigid"`` region.
///     Default: a circle of the region's radius.
#[gen_stub_pyclass]
#[pyclass(name = "CircleRegion")]
pub struct PyCircleRegion {
    pub(crate) inner: region::Region,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyCircleRegion {
    #[new]
    #[pyo3(signature = (centre, radius=50.0, *, vertex_spacing=20.0, tracking="flexible", region_mask_subsets=true, tracking_local_mask=None))]
    fn new(
        centre: [f64; 2],
        radius: f64,
        vertex_spacing: f64,
        tracking: &str,
        region_mask_subsets: bool,
        tracking_local_mask: Option<PyRef<'_, PyMask>>,
    ) -> PyResult<Self> {
        let tracking: region::Tracking = tracking.parse().map_err(Error::from)?;
        let inner = region::Region::circle(
            centre, radius, vertex_spacing, tracking, region_mask_subsets, tracking_mask(tracking_local_mask)?,
        )
        .map_err(Error::from)?;
        Ok(PyCircleRegion { inner })
    }

    /// Radius in px. Default 50.
    #[getter]
    fn radius(&self) -> Option<f64> {
        match self.inner.shape {
            region::RegionShape::Circle { radius, .. } => Some(radius),
            region::RegionShape::Path => None,
        }
    }

    /// Distance between the polygon's vertices in px (at least 6
    /// vertices). Default 20.
    #[getter]
    fn vertex_spacing(&self) -> Option<f64> {
        match self.inner.shape {
            region::RegionShape::Circle { vertex_spacing, .. } => Some(vertex_spacing),
            region::RegionShape::Path => None,
        }
    }
}

impl_region_pymethods!(PyCircleRegion, "CircleRegion");

/// A polygonal region: the boundary of a mesh or an exclusion from it.
///
/// Parameters
/// ----------
/// positions : numpy.ndarray
///     Vertices ``(N, 2)`` ``[x, y]`` in px; or, with
///     ``tracking="defined"``, the polygon in every image of the sequence,
///     ``(n_images, N, 2)``.
/// centre : (float, float), optional
///     Centre for ``"rigid"`` tracking. Default: the vertices' mean.
/// tracking : {"flexible", "rigid", "static", "defined"}, optional
///     As for :class:`CircleRegion`, plus ``"defined"``: the position in every
///     image is given. Default ``"flexible"``.
/// region_mask_subsets : bool, optional
///     Mask its pixels out of the subsets. Default True.
/// tracking_local_mask : Mask, optional
///     The local Mask of the subset that registers a ``"rigid"`` region.
///     Default: a circle of radius 25.
#[gen_stub_pyclass]
#[pyclass(name = "PathRegion")]
pub struct PyPathRegion {
    pub(crate) inner: region::Region,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyPathRegion {
    #[new]
    #[pyo3(signature = (positions, *, centre=None, tracking="flexible", region_mask_subsets=true, tracking_local_mask=None))]
    fn new(
        positions: &Bound<'_, PyAny>,
        centre: Option<[f64; 2]>,
        tracking: &str,
        region_mask_subsets: bool,
        tracking_local_mask: Option<PyRef<'_, PyMask>>,
    ) -> PyResult<Self> {
        let tracking: region::Tracking = tracking.parse().map_err(Error::from)?;
        let inner = if tracking == region::Tracking::Defined {
            let p: PyReadonlyArray3<f64> = positions.extract().map_err(|_| {
                PyTypeError::new_err("tracking='defined' needs positions of shape (n_images, N, 2)")
            })?;
            region::Region::defined(p.as_array().to_owned(), region_mask_subsets)
        } else {
            let p: PyReadonlyArray2<f64> = positions.extract().map_err(|_| {
                PyTypeError::new_err("positions must be an array of shape (N, 2)")
            })?;
            region::Region::path(p.as_array().to_owned(), centre, tracking, region_mask_subsets, tracking_mask(tracking_local_mask)?)
        }
        .map_err(Error::from)?;
        Ok(PyPathRegion { inner })
    }
}

impl_region_pymethods!(PyPathRegion, "PathRegion");

// ===========================================================================
// Extraction helper (used by py_mesh, py_mask and py_sequence)
// ===========================================================================

/// A region argument as a [`region::Region`]: a CircleRegion or PathRegion
/// as described, or a raw ``(N, 2)`` array as a static region that does not
/// mask subsets.
pub(crate) fn extract_region(obj: &Bound<'_, PyAny>) -> PyResult<region::Region> {
    if let Ok(r) = obj.extract::<PyRef<PyCircleRegion>>() {
        return Ok(r.inner.clone());
    }
    if let Ok(r) = obj.extract::<PyRef<PyPathRegion>>() {
        return Ok(r.inner.clone());
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray2<f64>>() {
        return region::Region::static_path(a.as_array().to_owned()).map_err(|e| Error::from(e).into());
    }
    Err(PyTypeError::new_err(
        "must be a CircleRegion, PathRegion, or numpy array (N, 2)",
    ))
}

// ===========================================================================
// Meshing free functions
// ===========================================================================

/// Build a binary image mask from a boundary polygon and optional exclusions.
///
/// Parameters
/// ----------
/// img_shape : (int, int)
///     ``(height, width)`` of the output mask.
/// boundary_positions : np.ndarray (N, 2)
///     Boundary polygon ``[x, y]`` vertices.
/// boundary_hard : bool
///     If ``True``, fill inside the boundary polygon.
///     If ``False``, fill the entire image.
/// exclusion_positions : list[np.ndarray (K, 2)], optional
///     Exclusion polygons whose interiors are zeroed out.
///
/// Returns
/// -------
/// np.ndarray (H, W), dtype uint8
#[pyfunction]
#[pyo3(signature = (img_shape, boundary_positions, boundary_hard=true, exclusion_positions=None, exclusions_hard=None))]
pub fn region_mask<'py>(
    py: Python<'py>,
    img_shape: (usize, usize),
    boundary_positions: PyReadonlyArray2<f64>,
    boundary_hard: bool,
    exclusion_positions: Option<Vec<PyReadonlyArray2<f64>>>,
    exclusions_hard: Option<Vec<bool>>,
) -> Bound<'py, PyArray2<u8>> {
    let bn = boundary_positions.as_array();
    let excl_list = exclusion_positions.unwrap_or_default();
    let excl_owned: Vec<Array2<f64>> = excl_list
        .iter()
        .map(|a| a.as_array().to_owned())
        .collect();
    let excl_views: Vec<ArrayView2<f64>> =
        excl_owned.iter().map(|a: &Array2<f64>| a.view()).collect();
    let excl_hard = exclusions_hard.unwrap_or_else(|| vec![false; excl_owned.len()]);
    let mask = meshing::region_mask(img_shape, bn, boundary_hard, &excl_views, &excl_hard);
    mask.into_pyarray_bound(py)
}

// ===========================================================================
// Module registration
// ===========================================================================

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCircleRegion>()?;
    m.add_class::<PyPathRegion>()?;
    Ok(())
}

/// Helpers for the package's own tests, in the private ``_internal`` module.
pub fn register_internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(region_mask, m)?)?;
    Ok(())
}
