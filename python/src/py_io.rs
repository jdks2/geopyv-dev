use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use geopyv_dev::io::{self, GeopyvObject};

use std::sync::Arc;

use crate::{
    py_calibration::{PyCalibration, PyCameraModel},
    py_field::PyField,
    py_mesh::PyMesh,
    py_particle::PyParticle,
    py_sequence::PySequence,
    py_speckle::PySpeckle,
    py_subset::PySubset,
    Error,
};

// ---------------------------------------------------------------------------
// load
// ---------------------------------------------------------------------------

/// Load a ``Subset``, ``Mesh``, ``Sequence``, ``Particle``, or ``Field`` from a
/// ``.pyv`` file.
///
/// Returns the appropriate Python object depending on the type tag embedded in
/// the file.
///
/// Raises ``RuntimeError`` if the file does not have the expected magic header,
/// uses an unsupported version, or the data is malformed.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn load(py: Python<'_>, path: &str) -> PyResult<PyObject> {
    let obj = io::load(path).map_err(Error::from)?;
    match obj {
        GeopyvObject::Mesh(m) => Ok(Py::new(py, PyMesh::from_solution(py, Arc::new(m))?)?.into_py(py)),
        GeopyvObject::Field(f) => Ok(Py::new(py, PyField::from_solution(f)?)?.into_py(py)),
        GeopyvObject::Sequence(s) => Ok(Py::new(py, PySequence::from_solution(s)?)?.into_py(py)),
        GeopyvObject::Subset(s) => {
            Ok(Py::new(py, PySubset::from_solution(py, s)?)?.into_py(py))
        }
        GeopyvObject::Particle(p) => Ok(Py::new(py, PyParticle::from_solution(p)?)?.into_py(py)),
        GeopyvObject::Speckle(s) => Ok(Py::new(py, PySpeckle { inner: Arc::new(s) })?.into_py(py)),
        GeopyvObject::Calibration(c) => Ok(Py::new(py, PyCalibration { inner: c })?.into_py(py)),
        GeopyvObject::CameraModel(c) => Ok(Py::new(py, PyCameraModel { inner: c })?.into_py(py)),
    }
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load, m)?)?;
    Ok(())
}
