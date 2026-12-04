use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use geopyv_dev::validation::{Basis, Statistic, Validation, ValidationQuantity};

use crate::{py_field::PyField, py_particle::parse_measure, py_speckle::PySpeckle, Error};

fn parse<T: std::str::FromStr<Err = geopyv_dev::Error>>(s: &str) -> PyResult<T> {
    s.parse().map_err(|e: geopyv_dev::Error| PyValueError::new_err(e.to_string()))
}

/// Validation of a solved Field against the displacement its Speckle applied.
///
/// Parameters
/// ----------
/// speckle : Speckle
///     The Speckle whose images the field was solved on.
/// field : Field
///     A solved, uncalibrated Field with one image per Speckle image.
/// label : str, optional
///     Legend label of this validation's series in the plots.
#[gen_stub_pyclass]
#[pyclass(name = "Validation")]
pub struct PyValidation {
    inner: Validation,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyValidation {
    #[new]
    #[pyo3(signature = (speckle, field, label=None))]
    fn new(speckle: &Bound<'_, PySpeckle>, field: &Bound<'_, PyField>, label: Option<String>) -> PyResult<Self> {
        let speckle = Arc::clone(&speckle.borrow().inner);
        let field = field.borrow().inner.solution().cloned().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("Field has not been solved; call solve() first")
        })?;
        let inner = Validation::new(speckle, field, label).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyValidation { inner })
    }

    /// Compare the field with the applied displacement.
    ///
    /// Parameters
    /// ----------
    /// basis : {"total", "step"}
    ///     Measure every image from image 0 (``"total"``) or from the
    ///     previous image (``"step"``). Applies to every getter and plot.
    /// exclude_worst : int
    ///     In each image, leave the particles with this many largest
    ///     displacement errors out of :meth:`error`'s statistic.
    #[pyo3(signature = (*, basis="total", exclude_worst=0))]
    fn solve(&mut self, basis: &str, exclude_worst: usize) -> PyResult<()> {
        let basis: Basis = parse(basis)?;
        self.inner.solve(basis, exclude_worst).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Legend label of this validation's series in the plots.
    ///
    /// Each measured particle is compared with a true twin: the Speckle's exact
    /// displacement over the same image pairs (same reference images), passed
    /// through the same strain code, so a difference is DIC error alone.
    #[getter] fn label(&self) -> Option<String> { self.inner.label().map(str::to_string) }
    /// Whether :meth:`solve` has run (or a solved object was loaded).
    #[getter] fn solved(&self) -> bool { self.inner.solution().is_some() }
    /// Number of images (the Speckle's and the field's).
    #[getter] fn n_images(&self) -> usize { self.inner.n_images() }
    /// Number of particles in the field.
    #[getter] fn n_particles(&self) -> usize { self.inner.n_particles() }

    /// The solve's ``basis`` (``None`` before :meth:`solve`).
    #[getter]
    fn basis(&self) -> Option<&'static str> { self.inner.solution().map(|s| s.basis.name()) }

    /// The solve's ``exclude_worst`` (``None`` before :meth:`solve`).
    #[getter]
    fn exclude_worst(&self) -> Option<usize> { self.inner.solution().map(|s| s.exclude_worst) }

    /// Applied displacement ``(n_particles, n_images, 2)``, px, in the solve's basis.
    #[getter]
    fn true_displacements<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        Ok(self.inner.displacements(true).map_err(Error::from)?.into_pyarray_bound(py))
    }

    /// Measured displacement ``(n_particles, n_images, 2)``, px, in the solve's basis.
    #[getter]
    fn measured_displacements<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        Ok(self.inner.displacements(false).map_err(Error::from)?.into_pyarray_bound(py))
    }

    /// Applied displacement gradient ``(n_particles, n_images, 2, 2)``,
    /// ``[..., i, j] = du_i/dx_j``, in the solve's basis.
    #[getter]
    fn true_displacement_gradients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        Ok(self.inner.displacement_gradients(true).map_err(Error::from)?.into_pyarray_bound(py))
    }

    /// Measured displacement gradient ``(n_particles, n_images, 2, 2)``,
    /// ``[..., i, j] = du_i/dx_j``, in the solve's basis.
    #[getter]
    fn measured_displacement_gradients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray4<f64>>> {
        Ok(self.inner.displacement_gradients(false).map_err(Error::from)?.into_pyarray_bound(py))
    }

    /// Measured particle positions ``(n_particles, n_images, 2)``, px.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.inner.positions().into_pyarray_bound(py)
    }

    /// The nominal applied value per image and its axis label.
    fn _nominal<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, String) {
        let (v, label) = self.inner.speckle().nominal_values();
        (ndarray::Array1::from(v).into_pyarray_bound(py), label)
    }

    /// ``statistic`` of the error over the kept particles, per image.
    #[pyo3(signature = (quantity, statistic="std", measure="true"))]
    fn _error<'py>(&self, py: Python<'py>, quantity: &str, statistic: &str, measure: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let q: ValidationQuantity = parse(quantity)?;
        let s: Statistic = parse(statistic)?;
        Ok(self.inner.error(q, s, parse_measure(measure)?).map_err(Error::from)?.into_pyarray_bound(py))
    }

    /// Every particle's error, measured minus true, ``(n_particles, n_images)``.
    #[pyo3(signature = (quantity, measure="true"))]
    fn _errors<'py>(&self, py: Python<'py>, quantity: &str, measure: &str) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let q: ValidationQuantity = parse(quantity)?;
        Ok(self.inner.errors(q, parse_measure(measure)?).map_err(Error::from)?.into_pyarray_bound(py))
    }

    /// The field's contour triangles ``(M, 3)`` (see ``Field``).
    fn _contour_triangles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        self.inner.field().contour_triangles().mapv(|i| i as i64).into_pyarray_bound(py)
    }

    /// The first image's file (plot backdrop), or ``None``.
    #[getter(_first_image_path)]
    fn first_image_path(&self) -> Option<String> {
        self.inner.field().image_0_path.as_ref().map(|p| p.to_string_lossy().into_owned()).filter(|p| !p.is_empty())
    }

    fn __repr__(&self) -> String {
        format!(
            "Validation(label={:?}, n_particles={}, n_images={}, solved={})",
            self.inner.label().unwrap_or(""), self.inner.n_particles(), self.inner.n_images(),
            self.inner.solution().is_some(),
        )
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyValidation>()?;
    Ok(())
}
