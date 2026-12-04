//! Desktop GUI launcher — exposes `geopyv_gui::run_with` so the Python package
//! can ship the `geopyv-gui` console script without a separate binary, and
//! hands the GUI the calibration solve (`geopyv_dev.calibration.Calibration`,
//! which runs ChArUco detection and the camera fit in OpenCV).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use pyo3::types::PyDict;

use geopyv_dev::calibration::Calibration;
use geopyv_gui::{CalibrationBackend, CalibrationRequest};

use crate::py_calibration::PyCalibration;

/// Solve `req` with `gp.Calibration`, as a script would.
fn solve_calibration(py: Python<'_>, req: &CalibrationRequest) -> PyResult<Calibration> {
    let module = py.import_bound("geopyv_dev.calibration")?;
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("board_columns", req.columns)?;
    kwargs.set_item("board_rows", req.rows)?;
    kwargs.set_item("square_length", req.square_length)?;
    kwargs.set_item("units", &req.units)?;
    kwargs.set_item("marker_length", req.marker_length)?;
    kwargs.set_item("extension", &req.extension)?;
    let cal = module
        .getattr("Calibration")?
        .call((req.dir.to_string_lossy().into_owned(), &req.prefix), Some(&kwargs))?;
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("object_plane_image_index", req.object_plane_image_index)?;
    kwargs.set_item("binarisation_threshold", req.binarisation_threshold)?;
    kwargs.set_item("min_corners", req.min_corners)?;
    cal.call_method("solve", (), Some(&kwargs))?;
    let inner = cal.getattr("_inner")?;
    let inner = inner.downcast::<PyCalibration>()?;
    let calibration = inner.borrow().inner.clone();
    Ok(calibration)
}

fn backend() -> CalibrationBackend {
    CalibrationBackend {
        available: Box::new(|| {
            Python::with_gil(|py| py.import_bound("cv2").map(|_| ()))
                .map_err(|_| "Solving calibrations needs OpenCV: pip install \"geopyv_dev[calibration]\"".to_string())
        }),
        solve: Box::new(|req| Python::with_gil(|py| solve_calibration(py, req)).map_err(|e| e.to_string())),
    }
}

/// Open the geopyv desktop GUI and block until its window is closed.
///
/// Releases the GIL while the window is open. Must be called from the main
/// thread, at most once per process. Normally launched via the
/// ``geopyv-gui`` command rather than called directly.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn run_gui(py: Python<'_>) -> PyResult<()> {
    py.allow_threads(|| geopyv_gui::run_with(Some(backend())).map_err(|e| e.to_string()))
        .map_err(|e| PyRuntimeError::new_err(format!("geopyv-gui failed: {e}")))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_gui, m)?)?;
    Ok(())
}
