//! PyO3 wrapper for `geopyv_dev::particle`.

use std::sync::Arc;

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};

use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use pyo3::types::PyTuple;

use geopyv_dev::particle::{
    self, Particle, ParticleConfig, ParticleSource, StrainFrame, StrainMeasure,
};
use geopyv_dev::field::QuantitySpec;
use geopyv_dev::displacement::PointDisplacement;
use geopyv_dev::mesh;

use crate::{
    py_calibration::{camera_model_arg, PyCameraModel},
    py_mesh::PyMesh,
    py_sequence::PySequence,
    Error,
};

/// A strain measure / frame name, as a Python `ValueError` when unknown.
pub(crate) fn parse_measure(measure: &str) -> PyResult<StrainMeasure> {
    measure.parse().map_err(|e: geopyv_dev::Error| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

pub(crate) fn parse_frame(frame: &str) -> PyResult<StrainFrame> {
    frame.parse().map_err(|e: geopyv_dev::Error| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// `strain_method=`: ``"overlapping_subsets"`` (default) or ``"element_subsets"``.
pub(crate) fn parse_strain_method(name: &str) -> PyResult<particle::StrainMethod> {
    match name {
        "overlapping_subsets" => Ok(particle::StrainMethod::Subsets),
        "element_subsets" => Ok(particle::StrainMethod::ElementWarps),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "strain_method must be 'overlapping_subsets' or 'element_subsets', got {other:?}"
        ))),
    }
}

/// The Python name of a solve's strain method (the methods kept in Rust for
/// comparison report their internal names).
pub(crate) fn strain_method_name(m: &particle::StrainMethod) -> &'static str {
    match m {
        particle::StrainMethod::Subsets => "overlapping_subsets",
        particle::StrainMethod::ElementWarps => "element_subsets",
        particle::StrainMethod::Meshless(_) => "meshless",
        particle::StrainMethod::Mesh => "mesh",
    }
}

/// ``"lagrangian"`` (the particle moves with the material) or ``"eulerian"``
/// (it stays where it was placed).
pub(crate) fn parse_description(description: &str) -> PyResult<bool> {
    match description {
        "lagrangian" => Ok(true),
        "eulerian" => Ok(false),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "description must be 'lagrangian' or 'eulerian', got {other:?}"
        ))),
    }
}

pub(crate) fn description_name(track: bool) -> &'static str {
    if track { "lagrangian" } else { "eulerian" }
}

/// A plot quantity name (see `QuantitySpec`), as a Python `ValueError` when unknown.
pub(crate) fn parse_quantity(quantity: &str) -> PyResult<QuantitySpec> {
    quantity.parse().map_err(|e: geopyv_dev::Error| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// For every image, the image it was measured against (image 0: itself).
pub(crate) fn reference_image_indices(register: &[usize], n_images: usize) -> Vec<usize> {
    (0..n_images).map(|k| geopyv_dev::sequence::reference_row(register, k)).collect()
}

// ---------------------------------------------------------------------------
// Particle class
// ---------------------------------------------------------------------------

/// A particle followed through a solved Sequence or Mesh: its position,
/// displacement and strain path.
///
/// Parameters
/// ----------
/// source : Sequence or Mesh
///     A solved Sequence or Mesh.
/// initial_position : (float, float)
///     Position ``[x, y]`` in the first image, px.
/// initial_displacement_gradient : 2x2 array, optional
///     Displacement gradient the particle starts with,
///     ``[i][j] = du_i/dx_j``. Default zero.
/// description : {"lagrangian", "eulerian"}, optional
///     ``"lagrangian"`` (default): the particle moves with the material;
///     ``"eulerian"``: it stays where it was placed.
#[gen_stub_pyclass]
#[pyclass(name = "Particle")]
pub struct PyParticle {
    pub(crate) inner: Particle,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyParticle {
    #[new]
    #[pyo3(signature = (source, initial_position, *, initial_displacement_gradient=None, description="lagrangian"))]
    fn new(
        source: &Bound<'_, PyAny>,
        initial_position: [f64; 2],
        initial_displacement_gradient: Option<[[f64; 2]; 2]>,
        description: &str,
    ) -> PyResult<Self> {
        let track = parse_description(description)?;
        let ps: ParticleSource = if let Ok(seq) = source.downcast::<PySequence>() {
            let borrowed = seq.borrow();
            let sol = borrowed.inner.solution().ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("Sequence has not been solved")
            })?;
            ParticleSource::Sequence(Arc::new(sol.clone()))
        } else if let Ok(mesh) = source.downcast::<PyMesh>() {
            let borrowed = mesh.borrow();
            let sol = borrowed.inner.solution().ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("Mesh has not been solved")
            })?;
            ParticleSource::Mesh(Arc::clone(sol))
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "source must be a solved Sequence or Mesh",
            ));
        };
        let start = PointDisplacement {
            displacement: [0.0; 2],
            gradient: initial_displacement_gradient.unwrap_or([[0.0; 2]; 2]),
            second_gradient: None,
        };
        let warp = start.to_warp(6 * ps.mesh_order() as usize);
        let p = Particle::new(ps, initial_position, &warp, 1.0, track).map_err(Error::from)?;
        Ok(PyParticle { inner: p })
    }

    /// Follow the particle through every image. Mutates it; returns ``None``.
    ///
    /// Parameters
    /// ----------
    /// strain_method : {"overlapping_subsets", "element_subsets"}, optional
    ///     Which subsets give the particle its displacement and gradient at
    ///     each step. ``"overlapping_subsets"`` (default): every subset whose
    ///     local mask holds the particle, each subset's own result evaluated
    ///     at the particle and averaged (nearer subsets weigh more).
    ///     ``"element_subsets"``: the subsets at the corners of the
    ///     particle's mesh element, blended with the element weights (lower
    ///     displacement error; see
    ///     ``geopyv_dev_pub/docs/particle_interp_report.pdf``). Both skip
    ///     subsets cut away from the particle by subset adaptivity.
    /// calibration : CameraModel or Calibration, optional
    ///     Report positions, displacements and strains in its object units.
    #[pyo3(signature = (*, strain_method="overlapping_subsets", calibration=None))]
    fn solve(
        &mut self,
        strain_method: &str,
        calibration: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let cfg = ParticleConfig { strain_method: parse_strain_method(strain_method)?, ..Default::default() };
        let cal = camera_model_arg(calibration)?;
        let cal = cal.as_ref();
        Ok(self.inner.solve(&cfg, cal).map_err(Error::from)?)
    }

    /// Save the solved particle to a ``.pyv`` file.
    fn save(&self, path: &str) -> PyResult<()> {
        let sol = self.require_solved()?;
        geopyv_dev::io::save(path, &geopyv_dev::io::GeopyvObject::Particle((**sol).clone())).map_err(Error::from)?;
        Ok(())
    }

    /// Position ``[x, y]`` in the first image.
    #[getter]
    fn initial_position(&self) -> [f64; 2] {
        match self.inner.solution() {
            Some(sol) => sol.coordinate_0,
            None => [self.inner.coordinates[[0, 0]], self.inner.coordinates[[0, 1]]],
        }
    }

    /// The displacement gradient the particle started with.
    #[getter]
    fn initial_displacement_gradient(&self) -> [[f64; 2]; 2] {
        self.inner.accumulated_displacements.get(0).gradient
    }

    /// ``"lagrangian"`` or ``"eulerian"``.
    #[getter]
    fn description(&self) -> &'static str { description_name(self.inner.track) }

    /// Mesh order of the source the particle follows: 1 or 2.
    #[getter]
    fn mesh_order(&self) -> u8 { self.inner.mesh_order() }

    /// Number of images.
    #[getter]
    fn n_images(&self) -> usize { self.inner.inc_no() }

    /// Whether :meth:`solve` has run (or a solved object was loaded).
    #[getter]
    fn solved(&self) -> bool { self.inner.solved() }

    /// The strain method the solve used.
    #[getter]
    fn strain_method(&self) -> PyResult<Option<&'static str>> {
        Ok(self.require_solved()?.config.as_ref().map(|c| strain_method_name(&c.strain_method)))
    }

    /// The camera model the solve used (positions, displacements and volumes
    /// are in its object units), or ``None`` when solved uncalibrated.
    #[getter]
    fn calibration(&self) -> PyResult<Option<PyCameraModel>> {
        Ok(self.require_solved()?.calibration.clone().map(|inner| PyCameraModel { inner }))
    }

    /// Time of each image in seconds, ``(n_images,)``, or ``None``.
    #[getter]
    fn time<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        Ok(self.require_solved()?.time.clone().map(|t| PyArray1::from_vec_bound(py, t)))
    }

    /// For every image, the image it was measured against (image 0: itself).
    #[getter]
    fn reference_image_indices(&self) -> PyResult<Vec<usize>> {
        let sol = self.require_solved()?;
        Ok(reference_image_indices(&sol.reference_update_register, sol.inc_no()))
    }

    /// Displacement ``[u, v]`` since the first image, ``(n_images, 2)``.
    #[getter]
    fn displacements<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.require_solved()?.displacements().into_pyarray_bound(py))
    }

    /// Deformation gradient since the first image, ``(n_images, 2, 2)``:
    /// ``F = I + du/dX``, ``[k, i, j] = dx_i/dX_j``.
    #[getter]
    fn deformation_gradients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let f = self.require_solved()?.deformation_gradients();
        let n = f.nrows();
        Ok(f.into_shape_with_order((n, 2, 2)).expect("4 columns").into_pyarray_bound(py))
    }

    /// Strain in every image, compression positive, in ``measure``
    /// (``"true"``, ``"small"``, ``"green_lagrange"`` or ``"hencky"``).
    /// ``frame="cartesian"``: ``(n_images, 4)`` ``[eps_xx, eps_yy, eps_xy,
    /// eps_vol]`` (tensor shear); ``frame="principal"``: ``(n_images, 5)``
    /// ``[eps_1, eps_2, gamma_max, theta_principal, eps_vol]``.
    #[pyo3(signature = (measure="true", frame="cartesian"))]
    fn strain<'py>(&self, py: Python<'py>, measure: &str, frame: &str) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let sol = self.require_solved()?;
        Ok(sol.strain(parse_measure(measure)?, parse_frame(frame)?).into_pyarray_bound(py))
    }

    // -----------------------------------------------------------------------
    // Private members used by the plots
    // -----------------------------------------------------------------------

    /// Positions in every image in pixels (drawn over the image), ``(n_images, 2)``.
    fn _coordinates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.require_solved()?.image_coordinates().into_pyarray_bound(py))
    }

    /// ``(images, values)`` of a quantity for a history plot.
    #[pyo3(signature = (quantity, image_range=None, measure="true"))]
    fn _history_values<'py>(&self, py: Python<'py>, quantity: &str, image_range: Option<(usize, usize)>, measure: &str)
        -> PyResult<(Vec<usize>, Bound<'py, PyArray1<f64>>)> {
        let (rows, v) = self.require_solved()?
            .history_values(parse_quantity(quantity)?, parse_measure(measure)?, image_range)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok((rows, v.into_pyarray_bound(py)))
    }

    /// A quantity for each step of ``image_range`` (path colours).
    #[pyo3(signature = (quantity, image_range=None, measure="true"))]
    fn _step_values<'py>(&self, py: Python<'py>, quantity: &str, image_range: Option<(usize, usize)>, measure: &str)
        -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.require_solved()?
            .step_values(parse_quantity(quantity)?, parse_measure(measure)?, image_range)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(v.into_pyarray_bound(py))
    }

    /// The first image's file (plot backdrop), or ``None``.
    #[getter(_first_image_path)]
    fn first_image_path(&self) -> Option<String> {
        let s = self.inner.image_0_path()?.to_string_lossy().into_owned();
        if s.is_empty() { None } else { Some(s) }
    }

    fn __repr__(&self) -> String {
        format!(
            "Particle(n_images={}, mesh_order={}, description='{}', solved={})",
            self.inner.inc_no(),
            self.inner.mesh_order(),
            description_name(self.inner.track),
            self.inner.solved(),
        )
    }
}

impl PyParticle {
    fn require_solved(&self) -> PyResult<&Arc<geopyv_dev::particle::ParticleSolution>> {
        self.inner.solution().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Particle has not been solved; call solve() first",
            )
        })
    }

    pub fn from_solution(sol: geopyv_dev::particle::ParticleSolution) -> PyResult<Self> {
        Ok(PyParticle { inner: geopyv_dev::particle::Particle::from_solution(sol) })
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(name = "barycentric_coordinates")]
fn particle_local_coordinates(
    coordinate: [f64; 2],
    element_nodes: PyReadonlyArray2<f64>,
) -> (f64, f64, f64, f64) {
    particle::barycentric_coordinates(coordinate, element_nodes.as_array())
}

#[pyfunction]
#[pyo3(name = "shape_functions")]
fn particle_shape_function(
    py: Python<'_>,
    mesh_order: u8,
    zeta: f64,
    eta: f64,
    theta: f64,
) -> PyResult<Bound<'_, PyTuple>> {
    let (n, dn, d2n_opt) = mesh::shape_functions(mesh_order, zeta, eta, theta);
    let n_any = n.into_pyarray_bound(py).into_any();
    let dn_any = dn.into_pyarray_bound(py).into_any();
    let d2n_any = match d2n_opt {
        Some(d2n) => d2n.into_pyarray_bound(py).into_any(),
        None => py.None().into_bound(py),
    };
    Ok(PyTuple::new_bound(py, [n_any, dn_any, d2n_any]))
}

#[pyfunction]
#[pyo3(name = "warp_increment")]
fn particle_warp_increment<'py>(
    py: Python<'py>,
    coordinate: [f64; 2],
    element_nodes: PyReadonlyArray2<f64>,
    element_disps: PyReadonlyArray2<f64>,
    mesh_order: u8,
) -> Bound<'py, PyArray1<f64>> {
    let d = particle::displacement_increment(coordinate, element_nodes.as_array(), element_disps.as_array(), mesh_order);
    Array1::from(d.to_warp(6 * mesh_order as usize)).into_pyarray_bound(py)
}

#[pyfunction]
#[pyo3(name = "locate_element")]
fn particle_element_locator(
    coordinate: [f64; 2],
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    centroids: PyReadonlyArray2<f64>,
) -> i64 {
    let n = nodes.as_array().to_owned();
    let e: Array2<usize> = elements.as_array().map(|&x| x as usize);
    let c = centroids.as_array().to_owned();
    let (idx, _) = particle::locate_element(coordinate, &n, &e, &c);
    idx as i64
}

#[pyfunction]
#[pyo3(name = "element_centroid_positions")]
fn particle_compute_centroids<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
) -> Bound<'py, PyArray2<f64>> {
    let n = nodes.as_array().to_owned();
    let e: Array2<usize> = elements.as_array().map(|&x| x as usize);
    mesh::element_centroid_positions(&n, &e).into_pyarray_bound(py)
}

#[pyfunction]
#[pyo3(name = "accumulated_strains", signature = (warps, factor=1.0, true_incs=true))]
fn particle_strain_def<'py>(
    py: Python<'py>,
    warps: PyReadonlyArray2<f64>,
    factor: f64,
    true_incs: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let w = warps.as_array().to_owned();
    let (strains, strain_incs) = particle::accumulated_strains(&geopyv_dev::displacement::Displacements::from_warps(w.view()), factor, true_incs);
    let s_any = strains.into_pyarray_bound(py).into_any();
    let si_any = strain_incs.into_pyarray_bound(py).into_any();
    Ok(PyTuple::new_bound(py, [s_any, si_any]))
}

#[pyfunction]
#[pyo3(name = "volumetric_strains")]
fn particle_vol_strains<'py>(
    py: Python<'py>,
    volumes: PyReadonlyArray1<f64>,
) -> Bound<'py, PyArray1<f64>> {
    let v = volumes.as_array().to_owned();
    particle::volumetric_strains(&v).into_pyarray_bound(py)
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyParticle>()?;
    Ok(())
}

/// Helpers for the package's own tests, in the private ``_internal`` module.
pub fn register_internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(particle_local_coordinates, m)?)?;
    m.add_function(wrap_pyfunction!(particle_shape_function, m)?)?;
    m.add_function(wrap_pyfunction!(particle_warp_increment, m)?)?;
    m.add_function(wrap_pyfunction!(particle_element_locator, m)?)?;
    m.add_function(wrap_pyfunction!(particle_compute_centroids, m)?)?;
    m.add_function(wrap_pyfunction!(particle_strain_def, m)?)?;
    m.add_function(wrap_pyfunction!(particle_vol_strains, m)?)?;
    Ok(())
}
