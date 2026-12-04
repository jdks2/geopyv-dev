mod py_calibration;
mod py_image;
mod utils;
mod py_speckle;
mod py_mask;
mod py_geometry;
mod py_subset;
mod py_mesh;
mod py_particle;
mod py_field;
mod py_sequence;
mod py_io;
mod py_validation;
#[cfg(feature = "gui")]
#[cfg(feature = "gui")]
mod py_gui;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// Newtype that bridges `geopyv_dev::Error` → `PyErr`.
///
/// The orphan rule prevents `impl From<geopyv_dev::Error> for PyErr` directly
/// (neither type is local to this crate). Every PyO3 wrapper method converts
/// with `.map_err(Error::from)?` which chains
/// `geopyv_dev::Error → Error → PyErr` in two cheap steps.
pub(crate) struct Error(pub geopyv_dev::Error);

impl From<geopyv_dev::Error> for Error {
    fn from(e: geopyv_dev::Error) -> Self {
        Error(e)
    }
}

impl From<Error> for PyErr {
    fn from(e: Error) -> Self {
        PyRuntimeError::new_err(e.0.to_string())
    }
}

/// geopyv_dev extension module.
#[pymodule]
fn _geopyv_dev(m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_calibration::register(m)?;
    py_image::register(m)?;
    py_mask::register(m)?;
    py_geometry::register(m)?;
    py_subset::register(m)?;
    py_mesh::register(m)?;
    py_particle::register(m)?;
    py_field::register(m)?;
    py_sequence::register(m)?;
    py_io::register(m)?;
    py_validation::register(m)?;
    py_speckle::register(m)?;
    // Helper functions for the package's own tests; not part of the API.
    let internal = PyModule::new_bound(m.py(), "_internal")?;
    py_image::register_internal(&internal)?;
    py_geometry::register_internal(&internal)?;
    py_mesh::register_internal(&internal)?;
    py_particle::register_internal(&internal)?;
    py_field::register_internal(&internal)?;
    m.add_submodule(&internal)?;
    #[cfg(feature = "gui")]
    py_gui::register(m)?;
    Ok(())
}

// Typed description of every class and function above, for the `.pyi`
// stubs (see `src/bin/stub_gen.rs` and `tools/generate_stubs.py`).
// The macro `define_stub_info_gatherer!` looks for pyproject.toml beside this
// crate's manifest; ours is one level up.
pub fn stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    pyo3_stub_gen::StubInfo::from_pyproject_toml(manifest.join("../pyproject.toml"))
}
