//! PyO3 wrapper for `geopyv_dev::image::Image`.

use std::sync::Arc;

use numpy::{IntoPyArray, PyArray2}; // IntoPyArray brings into_pyarray_bound into scope
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use numpy::PyArrayMethods;
use pyo3::types::PyDict;

use geopyv_dev::image::{Image, ImageConfig};

use crate::Error;

// ---------------------------------------------------------------------------
// Python class
// ---------------------------------------------------------------------------

/// Greyscale image with pre-computed bi-quintic B-spline interpolation data.
///
/// Parameters
/// ----------
/// path : str or pathlib.Path, optional
///     Image file to load. It is converted to greyscale (OpenCV BGR2GRAY
///     weights) and, unless ``blur`` is False, smoothed with a 5×5 Gaussian
///     (σ = 1.1).
/// pixel_intensities : numpy.ndarray of shape (H, W), optional
///     Greyscale values (0–255) to use as they are, instead of a file.
/// blur : bool, optional
///     Apply the Gaussian load blur to a file. Default True; not applied to
///     ``pixel_intensities``.
/// border : int, optional
///     Padding border for the B-spline coefficients. Default 20.
///
/// Exactly one of ``path`` or ``pixel_intensities`` must be supplied.
#[gen_stub_pyclass]
#[pyclass(name = "Image")]
pub struct PyImage {
    pub(crate) inner: Arc<Image>,
    pub(crate) path: Option<String>,
}

/// An `image_kwargs` dict as an [`ImageConfig`]: missing keys take the
/// defaults, unknown keys are an error.
pub(crate) fn image_config(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<ImageConfig> {
    let mut cfg = ImageConfig::default();
    if let Some(d) = kwargs {
        for (k, v) in d.iter() {
            match k.extract::<String>()?.as_str() {
                "blur" => cfg.blur = v.extract()?,
                "border" => cfg.border = v.extract()?,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "image_kwargs: unknown key {other:?}; Image takes 'blur' and 'border'"
                    )))
                }
            }
        }
    }
    Ok(cfg)
}

#[gen_stub_pymethods]

#[pymethods]
impl PyImage {
    #[new]
    #[pyo3(signature = (path=None, pixel_intensities=None, *, blur=true, border=20))]
    fn new(
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
        pixel_intensities: Option<Bound<'_, numpy::PyArray2<f64>>>,
        blur: bool,
        border: usize,
    ) -> PyResult<Self> {
        let pixel_intensities = pixel_intensities.map(|a| a.try_readonly()).transpose()?;
        match (path, pixel_intensities) {
            (Some(fp), None) => {
                crate::py_speckle::warn_if_jpeg(py, &fp.to_string_lossy())?;
                let img = Image::load(&fp, &ImageConfig { blur, border }).map_err(Error::from)?;
                Ok(PyImage { inner: Arc::new(img), path: Some(fp.to_string_lossy().into_owned()) })
            }
            (None, Some(arr)) => {
                let owned = arr.as_array().to_owned();
                Ok(PyImage { inner: Arc::new(Image::from_array(owned, border)), path: None })
            }
            (Some(_), Some(_)) => Err(PyValueError::new_err(
                "supply exactly one of `path` or `pixel_intensities`, not both",
            )),
            (None, None) => Err(PyValueError::new_err(
                "one of `path` or `pixel_intensities` is required",
            )),
        }
    }

    /// Greyscale pixel values, shape ``(H, W)``, float64 (after the load blur).
    #[getter]
    fn pixel_intensities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.image_gs.clone().into_pyarray_bound(py)
    }

    /// Whether the Gaussian load blur was applied.
    #[getter]
    fn blur(&self) -> bool {
        self.inner.blur
    }

    /// Padding border used for the B-spline coefficients.
    #[getter]
    fn border(&self) -> usize {
        self.inner.border
    }

    /// File the image was loaded from, or ``None`` if built from pixel values.
    #[getter]
    fn path(&self) -> Option<String> {
        self.path.clone()
    }

    fn __repr__(&self) -> String {
        let (h, w) = self.inner.image_gs.dim();
        format!("Image(shape=({h}, {w}), border={})", self.inner.border)
    }
}

/// The B-spline blocks Q·C·Qᵀ of every pixel, shape ``(H*6, W*6)``: the
/// block for pixel ``(i, j)`` is ``[i*6:i*6+6, j*6:j*6+6]``. Built on
/// request (the image stores only the coefficients). For the package's own
/// tests.
#[pyfunction]
fn image_qcqt<'py>(py: Python<'py>, image: PyRef<'py, PyImage>) -> Bound<'py, PyArray2<f64>> {
    let q3 = image.inner.qcqt(); // (rows, cols, 36), block-contiguous
    let (rows, cols, _) = q3.dim();
    let mut out = numpy::ndarray::Array2::<f64>::zeros((rows * 6, cols * 6));
    for i in 0..rows {
        for j in 0..cols {
            for r in 0..6 {
                for c in 0..6 {
                    out[[i * 6 + r, j * 6 + c]] = q3[[i, j, r * 6 + c]];
                }
            }
        }
    }
    out.into_pyarray_bound(py)
}

// ---------------------------------------------------------------------------
// Module registration helper
// ---------------------------------------------------------------------------

/// Register the `Image` class into the given (sub)module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyImage>()?;
    Ok(())
}

/// Helpers for the package's own tests, in the private ``_internal`` module.
pub fn register_internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(image_qcqt, m)?)?;
    Ok(())
}
