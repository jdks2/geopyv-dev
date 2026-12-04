//! PyO3 wrapper for `geopyv_dev::field`.

use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyArray3};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use numpy::PyArrayMethods;

use geopyv_dev::field::{self, ContourReduction, Field, FieldDistribution};
use ndarray::Array2;

use geopyv_dev::sequence::SequenceSolution;

use crate::{
    py_calibration::{camera_model_arg, PyCameraModel},
    py_mesh::PyMesh,
    py_particle::{description_name, parse_description, parse_frame, parse_measure, parse_quantity, parse_strain_method, reference_image_indices, strain_method_name, PyParticle},
    py_sequence::PySequence,
    Error,
};

// ---------------------------------------------------------------------------
// Field class
// ---------------------------------------------------------------------------

/// Particles spread over a solved Sequence (or Mesh), each followed through
/// every image.
///
/// Parameters
/// ----------
/// sequence : Sequence or Mesh
///     A solved Sequence, or a solved Mesh (one pair).
/// description : {"lagrangian", "eulerian"}, optional
///     ``"lagrangian"`` (default): particles move with the material;
///     ``"eulerian"``: they stay where they were placed.
/// depth : float, optional
///     Out-of-plane depth giving each particle its volume (area × depth).
///     Default 1.
/// initial_positions : numpy.ndarray (N, 2), optional
///     Where to place the particles in the first image. Default: one at the
///     centroid of every element of the first mesh.
/// volumes : numpy.ndarray (N,), optional
///     Their volumes; give both or neither.
#[gen_stub_pyclass]
#[pyclass(name = "Field")]
pub struct PyField {
    pub(crate) inner: Field,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyField {
    #[new]
    #[pyo3(signature = (sequence, *, description="lagrangian", depth=1.0, initial_positions=None, volumes=None))]
    fn new(
        sequence: &Bound<'_, PyAny>,
        description: &str,
        depth: f64,
        initial_positions: Option<Bound<'_, numpy::PyArray2<f64>>>,
        volumes: Option<Bound<'_, numpy::PyArray1<f64>>>,
    ) -> PyResult<Self> {
        let initial_positions = initial_positions.map(|a| a.try_readonly()).transpose()?;
        let volumes = volumes.map(|a| a.try_readonly()).transpose()?;
        let track = parse_description(description)?;
        let source: Arc<SequenceSolution> =
            if let Ok(seq) = sequence.extract::<PyRef<PySequence>>() {
                let sol = seq.inner.solution().ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("Sequence has not been solved")
                })?;
                Arc::new(sol.clone())
            } else if let Ok(mesh) = sequence.extract::<PyRef<PyMesh>>() {
                let mesh_sol = mesh.inner.solution().ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("Mesh has not been solved")
                })?;
                Arc::new(SequenceSolution::from_mesh_solution(mesh_sol.clone()))
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "sequence must be a solved Sequence or a solved Mesh",
                ));
            };
        let distribution = match (initial_positions, volumes) {
            (Some(c), Some(v)) => FieldDistribution::Explicit {
                coordinates: c.as_array().to_owned(),
                volumes: v.as_array().to_owned(),
            },
            (None, None) => FieldDistribution::FromSequence,
            _ => return Err(pyo3::exceptions::PyValueError::new_err(
                "initial_positions and volumes must both be given or both left out",
            )),
        };
        let f = Field::new(source, distribution, track, depth).map_err(Error::from)?;
        Ok(PyField { inner: f })
    }

    /// Follow every particle through every image. Mutates the field; returns
    /// ``None``. Arguments as for :meth:`Particle.solve`.
    #[pyo3(signature = (*, strain_method="overlapping_subsets", calibration=None))]
    fn solve(
        &mut self,
        strain_method: &str,
        calibration: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let cal = camera_model_arg(calibration)?;
        let cal = cal.as_ref();
        let sm = parse_strain_method(strain_method)?;
        Ok(self.inner.solve(0.0, true, cal, sm).map_err(Error::from)?)
    }

    /// Save the solved field to a ``.pyv`` file.
    fn save(&self, path: &str) -> PyResult<()> {
        let sol = self.require_solved()?;
        geopyv_dev::io::save(path, &geopyv_dev::io::GeopyvObject::Field(sol.clone())).map_err(Error::from)?;
        Ok(())
    }

    /// Particle ``i``'s solved :class:`Particle`.
    fn particle_at(&self, i: usize) -> PyResult<PyParticle> {
        let sol = self.require_solved()?;
        let p = sol.particles.get(i).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("particle index {i} out of range (n_particles = {})", sol.particles.len()))
        })?;
        PyParticle::from_solution((**p).clone())
    }

    /// Particle positions in the first image, ``(n_particles, 2)``.
    #[getter]
    fn initial_positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.coordinates.clone().into_pyarray_bound(py)
    }

    /// Particle volumes in the first image, ``(n_particles,)``.
    #[getter]
    fn volumes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.volumes.clone().into_pyarray_bound(py)
    }

    /// Number of particles.
    #[getter]
    fn n_particles(&self) -> usize { self.inner.n_particles() }

    /// Number of images.
    #[getter]
    fn n_images(&self) -> usize { self.inner.inc_no() }

    /// ``"lagrangian"`` or ``"eulerian"``.
    #[getter]
    fn description(&self) -> &'static str { description_name(self.inner.track) }

    /// The ``depth`` given at construction: the out-of-plane thickness used for the particles' volumes.
    #[getter]
    fn depth(&self) -> f64 { self.inner.depth }

    /// Whether :meth:`solve` has run (or a solved object was loaded).
    #[getter]
    fn solved(&self) -> bool { self.inner.solved() }

    /// The strain method the solve used.
    #[getter]
    fn strain_method(&self) -> PyResult<Option<&'static str>> {
        Ok(self.require_solved()?.particles.first()
            .and_then(|p| p.config.as_ref())
            .map(|c| strain_method_name(&c.strain_method)))
    }

    /// The camera model the solve used, or ``None`` when solved in pixels.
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

    /// Total particle volume in every image, ``(n_images,)``.
    #[getter]
    fn vol_totals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.require_solved()?.vol_totals.clone().into_pyarray_bound(py))
    }

    /// Every particle's displacement since the first image,
    /// ``(n_particles, n_images, 2)``.
    #[getter]
    fn displacements<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        Ok(self.require_solved()?.displacements().into_pyarray_bound(py))
    }

    /// The boundary's vertices in every image, ``(n_images, N, 2)``, in the
    /// field's units (object units when calibrated), or ``None`` without a
    /// stored boundary.
    #[getter]
    fn boundary_positions<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
        Ok(self.require_solved()?.boundary_positions.clone().map(|a| a.into_pyarray_bound(py)))
    }

    /// Each exclusion's vertices in every image, ``(n_images, K, 2)``, in the
    /// field's units.
    #[getter]
    fn exclusion_positions<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray3<f64>>>> {
        Ok(self.require_solved()?.exclusion_positions.iter().map(|a| a.clone().into_pyarray_bound(py)).collect())
    }

    /// Every particle's strain in ``measure`` and ``frame``,
    /// ``(n_particles, n_images, k)`` -- see :meth:`Particle.strain`.
    #[pyo3(signature = (measure="true", frame="cartesian"))]
    fn strain<'py>(&self, py: Python<'py>, measure: &str, frame: &str) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let sol = self.require_solved()?;
        Ok(sol.strain(parse_measure(measure)?, parse_frame(frame)?).into_pyarray_bound(py))
    }

    // -----------------------------------------------------------------------
    // Private members used by the plots
    // -----------------------------------------------------------------------

    /// One value of ``quantity`` per particle over ``image_range``: the
    /// change from its first to its last image (the sum of the step sizes if
    /// ``_accumulated``; per second if ``_rate``); one image gives its own
    /// value. Under a rate ``displacement_magnitude`` is the speed and the
    /// principal quantities are those of the strain-rate tensor.
    #[pyo3(signature = (quantity, image_range=None, measure="true"))]
    fn _contour_values<'py>(&self, py: Python<'py>, quantity: &str, image_range: Option<(usize, usize)>, measure: &str)
        -> PyResult<Bound<'py, PyArray1<f64>>> {
        let spec = parse_quantity(quantity)?;
        let v = self.require_solved()?
            .contour_values(spec.base, parse_measure(measure)?, &spec.reduction(image_range))
            .map_err(value_error)?;
        Ok(v.into_pyarray_bound(py))
    }

    /// Particle positions to contour at: initial, or (``deformed``) at the
    /// last image of ``image_range``.
    #[pyo3(signature = (deformed=false, image_range=None))]
    fn _contour_positions<'py>(&self, py: Python<'py>, deformed: bool, image_range: Option<(usize, usize)>)
        -> PyResult<Bound<'py, PyArray2<f64>>> {
        let red = ContourReduction { window: image_range, ..Default::default() };
        let c = self.require_solved()?.contour_coordinates(deformed, &red).map_err(value_error)?;
        Ok(c.into_pyarray_bound(py))
    }

    /// Delaunay triangles ``(M, 3)`` over the initial particle positions,
    /// restricted to the field's region.
    fn _contour_triangles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let t = self.require_solved()?.contour_triangles();
        Ok(t.mapv(|i| i as i64).into_pyarray_bound(py))
    }

    /// Every particle's position in every image in pixels (drawn over the
    /// image), ``(n_particles, n_images, 2)``.
    fn _positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        Ok(self.require_solved()?.image_positions().into_pyarray_bound(py))
    }

    /// A quantity for each step of ``image_range``, ``(n_particles, n_steps)``.
    #[pyo3(signature = (quantity, image_range=None, measure="true"))]
    fn _step_values<'py>(&self, py: Python<'py>, quantity: &str, image_range: Option<(usize, usize)>, measure: &str)
        -> PyResult<Bound<'py, PyArray2<f64>>> {
        let v = self.require_solved()?
            .step_values(parse_quantity(quantity)?, parse_measure(measure)?, image_range)
            .map_err(value_error)?;
        Ok(v.into_pyarray_bound(py))
    }

    /// The first image's file (plot backdrop), or ``None``.
    #[getter(_first_image_path)]
    fn first_image_path(&self) -> Option<String> {
        self.inner.image_0_path().map(|p| p.to_string_lossy().into_owned()).filter(|p| !p.is_empty())
    }

    fn __repr__(&self) -> String {
        format!(
            "Field(n_particles={}, n_images={}, description='{}', solved={})",
            self.inner.n_particles(),
            self.inner.inc_no(),
            description_name(self.inner.track),
            self.inner.solved(),
        )
    }
}

/// Contour-argument errors (bad quantity/window, missing stored array) are
/// the caller's input, so they surface as ``ValueError``.
fn value_error(e: geopyv_dev::Error) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

impl PyField {
    fn require_solved(&self) -> PyResult<&geopyv_dev::field::FieldSolution> {
        self.inner.solution().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "Field has not been solved; call solve() first",
            )
        })
    }

    pub fn from_solution(sol: geopyv_dev::field::FieldSolution) -> PyResult<Self> {
        Ok(PyField { inner: geopyv_dev::field::Field::from_solution(sol) })
    }
}

// ---------------------------------------------------------------------------
// Free function
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(name = "distribute_particles", signature = (nodes, elements, depth=1.0))]
fn field_distribute_particles<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    depth: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let n = nodes.as_array().to_owned();
    let e: Array2<usize> = elements.as_array().map(|&x| x as usize);
    let (coords, vols) = field::distribute_particles(&n, &e, depth);
    Ok((coords.into_pyarray_bound(py), vols.into_pyarray_bound(py)))
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

/// Helpers for the package's own tests, in the private ``_internal`` module.
pub fn register_internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(field_distribute_particles, m)?)?;
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyField>()?;
    Ok(())
}
