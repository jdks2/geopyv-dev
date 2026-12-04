//! PyO3 wrapper for `geopyv_dev::subset`.

use std::path::PathBuf;
use std::sync::Arc;

use ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::types::{PyDict, PyList};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use geopyv_dev::{
    displacement::PointDisplacement,
    image::Image,
    mesh::{SolveMethod, Texture},
    io::{self as gp_io, GeopyvObject},
    subset::{Subset, SubsetSolution, SolveResult},
    masks::{LocalMask, MaskShape},
    seam::{EdgeKind, PassLevels, SeamConfig, SeamDecision, SeamLine, SeamPass, SeamRecord},
};

use crate::{
    py_image::PyImage,
    py_mask::PyMask,
    Error,
};

// ---------------------------------------------------------------------------
// Python class
// ---------------------------------------------------------------------------

#[gen_stub_pyclass]

#[pyclass(name = "Subset")]
pub struct PySubset {
    // Always present; image-dependent fields within inner may be None.
    // Solve state (SolveResult wrapped in a SubsetSolution) lives on `inner`
    // itself — see Subset::solved()/Subset::solution().
    pub(crate) inner: Subset,

    // Python object handles (not in Rust core).
    local_mask: Option<Py<PyMask>>,
    /// Global (image) mask the subset was built with, if any.
    global_mask: Option<Py<PyMask>>,
    pub(crate) f_img: Option<Py<PyImage>>,
    pub(crate) g_img: Option<Py<PyImage>>,
}

// ---------------------------------------------------------------------------
// Non-pymethods impl (Rust-internal helpers)
// ---------------------------------------------------------------------------

impl PySubset {
    /// Reconstruct a `PySubset` from a loaded `SubsetSolution`.
    pub(crate) fn from_solution(py: Python<'_>, sol: SubsetSolution) -> PyResult<Self> {
        let order = (sol.result.warp.len() / 6).max(1);

        // Reconstruct LocalMask from template summary; the subset itself uses
        // the template with any seam cuts reapplied.
        let template = LocalMask::new(sol.mask.shape.clone(), sol.mask.size).map_err(Error::from)?;
        let py_mask: Py<PyMask> = Py::new(py, PyMask::from_local(template.clone()))?;
        let mut local_mask = template;
        if let Some(rec) = &sol.seams {
            for l in &rec.lines {
                local_mask.cut_half_plane(l.theta, l.c, rec.gap);
            }
        }

        // Attempt to load reference image.
        let py_f_img: Option<Py<PyImage>> =
            Image::from_file(&sol.ref_image, 20).ok().map(|img| {
                Py::new(py, PyImage {
                    inner: Arc::new(img),
                    path: Some(sol.ref_image.to_string_lossy().into_owned()),
                })
            }).transpose()?;

        // Attempt to load target image.
        let py_g_img: Option<Py<PyImage>> =
            Image::from_file(&sol.target_image, 20).ok().map(|img| {
                Py::new(py, PyImage {
                    inner: Arc::new(img),
                    path: Some(sol.target_image.to_string_lossy().into_owned()),
                })
            }).transpose()?;

        // Build inner — always Subset. Reconstruct with live image data when
        // available (for potential re-solving), but always mark it solved
        // with the loaded solution.
        let mut inner = if let (Some(ref f_py), Some(ref g_py)) = (&py_f_img, &py_g_img) {
            let f_ref = f_py.bind(py).borrow();
            let g_ref = g_py.bind(py).borrow();
            Subset::new(
                sol.coord, &local_mask, None,
                Arc::clone(&f_ref.inner), Arc::clone(&g_ref.inner), order,
            ).unwrap_or_else(|_| Subset::from_subset_solution(&sol, &local_mask))
        } else {
            Subset::from_subset_solution(&sol, &local_mask)
        };
        inner.time = sol.time;
        inner.set_solution(sol);

        Ok(PySubset {
            inner,
            local_mask: Some(py_mask),
            global_mask: None,
            f_img: py_f_img,
            g_img: py_g_img,
        })
    }

    /// Build a `SubsetSolution` for serialisation.
    pub(crate) fn to_subset_solution(&self, py: Python<'_>) -> PyResult<SubsetSolution> {
        let mut sol = self.inner.solution().cloned().ok_or_else(|| {
            PyRuntimeError::new_err("Subset has not been solved")
        })?;
        // Prefer the wrapper's own image handles (may have been swapped since
        // the solve) over whatever was baked into the stored solution.
        if let Some(f_img_path) = self.f_img.as_ref()
            .and_then(|img| img.bind(py).borrow().path.clone())
        {
            sol.ref_image = PathBuf::from(f_img_path);
        }
        if let Some(g_img_path) = self.g_img.as_ref()
            .and_then(|img| img.bind(py).borrow().path.clone())
        {
            sol.target_image = PathBuf::from(g_img_path);
        }
        Ok(sol)
    }

    /// The full template this subset was built from.
    fn template_mask(&self, py: Python<'_>) -> PyResult<LocalMask> {
        let lm = self.local_mask.as_ref().ok_or_else(|| PyRuntimeError::new_err("Subset has no local mask"))?;
        let r = lm.bind(py).borrow();
        Ok(r.local_mask_ref()?.clone())
    }

    /// Seam investigation and correction of the plain order-1 solve, at the
    /// package's settings (see `geopyv_dev::seam`).
    fn correct_seams(&mut self, py: Python<'_>) -> PyResult<()> {
        let lm = self.template_mask(py)?;
        let gm_guard = self.global_mask.as_ref().map(|gm| gm.bind(py).borrow());
        let gm_view = gm_guard.as_ref().and_then(|g| g.global_view());
        self.inner.solve_seams(&lm, gm_view, None, &SeamConfig::default()).map_err(Error::from)?;
        Ok(())
    }

    /// The underlying `SolveResult`, if solved.
    fn result(&self) -> Option<&SolveResult> {
        self.inner.solution().map(|s| &s.result)
    }
}

fn not_solved() -> PyErr {
    PyRuntimeError::new_err("Subset has not been solved; call solve() first")
}

// ---------------------------------------------------------------------------
// pymethods
// ---------------------------------------------------------------------------

#[gen_stub_pymethods]

#[pymethods]
impl PySubset {
    /// A subset: the pixels of ``local_mask`` around ``position`` in
    /// ``reference_image``, to be found in ``target_image`` by :meth:`solve`.
    ///
    /// Parameters
    /// ----------
    /// position : (float, float)
    ///     Subset centre ``[x, y]`` in px.
    /// local_mask : Mask
    ///     A local Mask (shape and size of the subset).
    /// reference_image, target_image : Image
    /// subset_order : int, optional
    ///     0 (translation), 1 (affine, default) or 2 (quadratic).
    /// global_mask : Mask, optional
    ///     A global Mask: pixels it excludes are left out of the subset.
    /// time : float or (float, float), optional
    ///     Seconds between the images, or each image's time; ``None`` reads
    ///     timestamps from the file names when every name has one.
    /// soil_properties : Sand or Clay, optional
    ///     The soil, as ``gp.speckle.material.Sand`` or ``Clay`` (its grain
    ///     settings are used by ``rigid_grains``).
    #[new]
    #[pyo3(signature = (position, local_mask, reference_image, target_image, *, subset_order = 1, global_mask = None, time = None, soil_properties = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        position: [f64; 2],
        local_mask: &Bound<'_, PyAny>,
        reference_image: &Bound<'_, PyImage>,
        target_image: &Bound<'_, PyImage>,
        subset_order: usize,
        global_mask: Option<Py<PyMask>>,
        time: Option<&Bound<'_, PyAny>>,
        soil_properties: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let time = crate::utils::extract_time_input(time)?;
        let soil = crate::py_speckle::soil_properties_arg(soil_properties)?;
        if subset_order > 2 {
            return Err(PyValueError::new_err(format!(
                "subset_order must be 0, 1, or 2, got {subset_order}"
            )));
        }

        let lm_bound = local_mask
            .downcast::<PyMask>()
            .map_err(|_| PyTypeError::new_err("local_mask must be a Mask"))?;

        let mut inner = {
            let lm_ref = lm_bound.borrow();
            let lm = lm_ref.local_mask_ref()?;
            let gm_guard = global_mask.as_ref().map(|gm| gm.bind(py).borrow());
            let gm_view = gm_guard.as_ref().and_then(|g| g.global_view());
            let f_img_ref = reference_image.borrow();
            let g_img_ref = target_image.borrow();
            Subset::new(
                position,
                lm,
                gm_view,
                Arc::clone(&f_img_ref.inner),
                Arc::clone(&g_img_ref.inner),
                subset_order,
            ).map_err(Error::from)?
        };
        inner.set_time(time.as_ref()).map_err(Error::from)?;
        inner.soil_properties = soil;

        Ok(PySubset {
            inner,
            local_mask: Some(lm_bound.clone().unbind()),
            global_mask,
            f_img: Some(reference_image.clone().unbind()),
            g_img: Some(target_image.clone().unbind()),
        })
    }

    // -----------------------------------------------------------------------
    // Solve
    // -----------------------------------------------------------------------

    /// Find the subset in the target image. Mutates the subset; returns ``None``.
    ///
    /// Parameters
    /// ----------
    /// initial_displacement : (float, float), optional
    ///     Starting guess for ``[u, v]`` in px. Default zero.
    /// initial_displacement_gradient : 2x2 array, optional
    ///     Starting guess for the displacement gradient, ``[i][j] = du_i/dx_j``.
    ///     Default zero.
    /// solver : {"icgn", "fagn"}, optional
    ///     Inverse compositional (default) or forward additive Gauss-Newton.
    /// max_update_norm : float, optional
    ///     Converged when the size of an update falls below this. Default 1e-5.
    /// max_iterations : int, optional
    ///     Iteration limit. Default 50.
    /// min_c_zncc : float, optional
    ///     Lowest C_ZNCC accepted as a good match. Default 0.75.
    /// subset_adaptivity : bool, optional
    ///     After the solve, look for a band edge or bending the order-1 warp
    ///     misses and correct for it (move the subset off a line through its
    ///     centre, cut along the line, or re-solve at order 2). Lossless
    ///     images only. Needs ``subset_order=1``: another order is rebuilt
    ///     at order 1, with a warning. Default False.
    /// rigid_grains : bool, optional
    ///     The speckles are rigid grains (moving with the material but
    ///     keeping their shape) rather than painted speckle; the reference is
    ///     corrected for the mismatch this leaves. Default False.
    #[pyo3(signature = (*, initial_displacement = None, initial_displacement_gradient = None, solver = "icgn", max_update_norm = 1e-5, max_iterations = 50, min_c_zncc = 0.75, subset_adaptivity = false, rigid_grains = false))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        py: Python<'_>,
        initial_displacement: Option<[f64; 2]>,
        initial_displacement_gradient: Option<[[f64; 2]; 2]>,
        solver: &str,
        max_update_norm: f64,
        max_iterations: usize,
        min_c_zncc: f64,
        subset_adaptivity: bool,
        rigid_grains: bool,
    ) -> PyResult<()> {
        let method = crate::py_mesh::check_solver(solver)?;
        if subset_adaptivity && self.inner.subset_order != 1 {
            PyErr::warn_bound(
                py,
                &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
                "subset_adaptivity needs subset_order=1; rebuilding the subset at order 1 \
                 (order 2 is applied where bending is found)",
                1,
            )?;
            self.rebuild_at_order(py, 1)?;
        }
        let texture = if rigid_grains { Texture::Rigid } else { Texture::Deformable };
        let initial = (initial_displacement.is_some() || initial_displacement_gradient.is_some()).then(|| {
            let d = PointDisplacement {
                displacement: initial_displacement.unwrap_or([0.0; 2]),
                gradient: initial_displacement_gradient.unwrap_or([[0.0; 2]; 2]),
                second_gradient: None,
            };
            d.to_warp(warp_len(self.inner.subset_order))
        });
        let p_0 = initial.as_deref();
        match method {
            SolveMethod::Fagn => self.inner.solve_fagn(p_0, min_c_zncc, max_update_norm, max_iterations, texture),
            SolveMethod::Icgn => self.inner.solve_icgn(p_0, min_c_zncc, max_update_norm, max_iterations, texture),
        }
        .map_err(Error::from)?;
        if subset_adaptivity {
            self.correct_seams(py)?;
        }
        Ok(())
    }

    /// Save the solved subset to a ``.pyv`` file.
    fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        if !self.inner.solved() {
            return Err(PyRuntimeError::new_err(
                "Subset has not been solved; cannot save.",
            ));
        }
        let sol = self.to_subset_solution(py)?;
        gp_io::save(path, &GeopyvObject::Subset(sol)).map_err(Error::from)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Construction settings
    // -----------------------------------------------------------------------

    /// Subset centre ``[x, y]`` in px.
    #[getter]
    fn position(&self) -> [f64; 2] { self.inner.coord }

    /// The local Mask (shape and size of the subset).
    #[getter]
    fn local_mask(&self, py: Python<'_>) -> Option<PyObject> {
        self.local_mask.as_ref().map(|m| m.clone_ref(py).into_any())
    }

    /// The global Mask given at construction, or ``None``.
    #[getter]
    fn global_mask(&self, py: Python<'_>) -> Option<PyObject> {
        self.global_mask.as_ref().map(|m| m.clone_ref(py).into_any())
    }

    /// The reference Image (read from its path on first use for a loaded subset; ``None`` if the file is gone).
    #[getter]
    fn reference_image(&self, py: Python<'_>) -> Option<PyObject> {
        self.f_img.as_ref().map(|img| img.clone_ref(py).into_any())
    }

    /// The target Image (read from its path on first use for a loaded subset; ``None`` if the file is gone).
    #[getter]
    fn target_image(&self, py: Python<'_>) -> Option<PyObject> {
        self.g_img.as_ref().map(|img| img.clone_ref(py).into_any())
    }

    /// File of the reference image, or ``None``.
    #[getter]
    fn reference_image_path(&self, py: Python<'_>) -> Option<String> {
        self.f_img.as_ref().and_then(|img| img.bind(py).borrow().path.clone())
    }

    /// File of the target image, or ``None``.
    #[getter]
    fn target_image_path(&self, py: Python<'_>) -> Option<String> {
        self.g_img.as_ref().and_then(|img| img.bind(py).borrow().path.clone())
    }

    /// 0, 1 or 2.
    #[getter]
    fn subset_order(&self) -> usize { self.inner.subset_order }

    /// ``(reference, target)`` image times in seconds, or ``None``.
    #[getter]
    fn time(&self) -> Option<(f64, f64)> { self.inner.time }

    /// Where ``time`` came from: ``"given"``, ``"filename (<format>)"`` or ``"none"``.
    #[getter]
    fn time_source(&self) -> String { self.inner.time_source.describe() }

    /// The soil properties given at construction (as a dict), or ``None``.
    #[getter]
    fn soil_properties(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        self.inner.soil_properties.as_ref().map(|c| crate::py_speckle::soil_properties_object(py, c)).transpose()
    }

    /// Number of pixels in the subset.
    #[getter]
    fn pixel_count(&self) -> usize { self.inner.n_px() }

    /// Standard deviation of the reference pixel intensities in the subset,
    /// or ``None`` without image data.
    #[getter]
    fn pixel_intensity_std(&self) -> Option<f64> { self.inner.sigma_intensity }

    // -----------------------------------------------------------------------
    // Solve settings (what was used; None until solved)
    // -----------------------------------------------------------------------

    /// Whether :meth:`solve` has run (or a solved object was loaded).
    #[getter]
    fn solved(&self) -> bool { self.inner.solved() }

    /// The ``initial_displacement`` the solve started from.
    #[getter]
    fn initial_displacement(&self) -> Option<[f64; 2]> {
        self.initial().map(|d| d.displacement)
    }

    /// The ``initial_displacement_gradient`` the solve started from.
    #[getter]
    fn initial_displacement_gradient(&self) -> Option<[[f64; 2]; 2]> {
        self.initial().map(|d| d.gradient)
    }

    /// ``"icgn"`` or ``"fagn"``.
    #[getter]
    fn solver(&self) -> Option<&'static str> {
        self.result().map(|r| match r.method { SolveMethod::Fagn => "fagn", SolveMethod::Icgn => "icgn" })
    }

    /// The ``max_update_norm`` the solve used (``None`` before :meth:`solve`).
    #[getter]
    fn max_update_norm(&self) -> Option<f64> { self.result().map(|r| r.max_norm) }

    /// The ``max_iterations`` the solve used (``None`` before :meth:`solve`).
    #[getter]
    fn max_iterations(&self) -> Option<usize> { self.result().map(|r| r.max_iterations) }

    /// The ``min_c_zncc`` the solve used (``None`` before :meth:`solve`).
    #[getter]
    fn min_c_zncc(&self) -> Option<f64> { self.result().map(|r| r.tolerance) }

    /// Whether subset adaptivity ran.
    #[getter]
    fn subset_adaptivity(&self) -> Option<bool> {
        self.inner.solution().map(|s| s.seams.is_some())
    }

    /// Whether the rigid-grain correction was used (``False`` when a rigid
    /// solve fell back: order 0, or no measurable speckle).
    #[getter]
    fn rigid_grains(&self) -> Option<bool> { self.result().map(|r| r.texture == Texture::Rigid) }

    // -----------------------------------------------------------------------
    // Results (raise until solved)
    // -----------------------------------------------------------------------

    /// ``[u, v]`` in px.
    #[getter]
    fn displacement(&self) -> PyResult<[f64; 2]> { Ok(self.require_point()?.displacement) }

    /// ``[i][j] = du_i/dx_j`` (``[0][1]`` is du/dy).
    #[getter]
    fn displacement_gradient(&self) -> PyResult<[[f64; 2]; 2]> { Ok(self.require_point()?.gradient) }

    /// ``[i][j][k] = d2u_i/dx_j dx_k`` for ``subset_order=2``, else ``None``.
    #[getter]
    fn displacement_second_gradient(&self) -> PyResult<Option<[[[f64; 2]; 2]; 2]>> {
        Ok(self.require_point()?.second_gradient)
    }

    /// Zero-normalised cross-correlation of the solved subset (1 = perfect match).
    #[getter]
    fn c_zncc(&self) -> PyResult<f64> { Ok(self.require_result()?.c_zncc) }

    /// Zero-normalised sum of squared differences of the solved subset (0 = perfect match).
    #[getter]
    fn c_znssd(&self) -> PyResult<f64> { Ok(self.require_result()?.c_znssd) }

    /// Whether an update fell below ``max_update_norm`` within ``max_iterations``.
    #[getter]
    fn converged(&self) -> PyResult<bool> { Ok(self.require_result()?.converged) }

    /// Iterations the solve took.
    #[getter]
    fn iterations(&self) -> PyResult<usize> { Ok(self.require_result()?.iterations) }

    /// Size of the last update (NaN if the solve made none).
    #[getter]
    fn update_norm(&self) -> PyResult<f64> {
        Ok(self.require_result()?.history.last().map_or(f64::NAN, |h| h.1))
    }

    /// Per-iteration trace: ``{"update_norm", "c_zncc", "c_znssd"}`` arrays.
    #[getter]
    fn history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.require_result()?;
        let d = PyDict::new_bound(py);
        let col = |f: fn(&(usize, f64, f64, f64)) -> f64| Array1::from(r.history.iter().map(f).collect::<Vec<f64>>());
        d.set_item("update_norm", col(|h| h.1).into_pyarray_bound(py))?;
        d.set_item("c_zncc", col(|h| h.2).into_pyarray_bound(py))?;
        d.set_item("c_znssd", col(|h| h.3).into_pyarray_bound(py))?;
        Ok(d)
    }

    // -----------------------------------------------------------------------
    // Private members used by the plots
    // -----------------------------------------------------------------------

    #[getter(_f_coords)]
    fn f_coords<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner.f_coords.clone().map(|fc| fc.into_pyarray_bound(py))
    }

    #[getter(_f)]
    fn f<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.f.clone().map(|f| f.into_pyarray_bound(py))
    }

    #[getter(_sssig)]
    fn sssig(&self) -> f64 { self.inner.sssig }

    #[getter(_f_m)]
    fn f_m(&self) -> Option<f64> { self.inner.f_m }

    #[getter(_delta_f)]
    fn delta_f(&self) -> f64 { self.inner.delta_f }

    #[getter(_grad_f)]
    fn grad_f<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner.grad_f.clone().map(|gf| gf.into_pyarray_bound(py))
    }

    #[getter(_eta_u)]
    fn eta_u(&self) -> Option<f64> { self.result().and_then(|r| r.eta_omitted).map(|(u, _)| u) }

    #[getter(_eta_v)]
    fn eta_v(&self) -> Option<f64> { self.result().and_then(|r| r.eta_omitted).map(|(_, v)| v) }

    /// Seam record of an adaptive solve as a dict, or ``None``.
    #[getter(_seams)]
    fn seams<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.solution().and_then(|s| s.seams.as_ref()) {
            Some(rec) => Ok(Some(record_dict(py, rec)?)),
            None => Ok(None),
        }
    }

    /// The converged per-pixel zero-normalised residual, recomputed from the
    /// stored solution (backs ``inspect(residual=True)``).
    #[pyo3(name = "_residual_map")]
    fn residual_map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let residual = self.inner.residual_map().map_err(Error::from)?;
        Ok(residual.into_pyarray_bound(py))
    }

    fn __repr__(&self) -> String {
        let shape_str = match &self.inner.mask.shape {
            MaskShape::Circle => "circle",
            MaskShape::Square => "square",
            MaskShape::Semicircle => "semicircle",
        };
        let mask_str = format!("{}({})", shape_str, self.inner.mask.size);
        let head = format!(
            "Subset(position=[{:.2}, {:.2}], pixel_count={}, local_mask={}",
            self.inner.coord[0], self.inner.coord[1], self.inner.n_px(), mask_str,
        );
        match (self.solved_point(), self.result()) {
            (Some(d), Some(r)) => format!(
                "{head},\n       solved=True, c_zncc={:.5}, displacement=[{:.6}, {:.6}])",
                r.c_zncc, d.displacement[0], d.displacement[1],
            ),
            _ => format!("{head}, solved=False)"),
        }
    }
}

impl PySubset {
    /// Split form of the solved warp.
    fn solved_point(&self) -> Option<PointDisplacement> {
        self.inner.solution().map(|s| s.point_displacement())
    }

    fn require_point(&self) -> PyResult<PointDisplacement> {
        self.solved_point().ok_or_else(not_solved)
    }

    fn require_result(&self) -> PyResult<&SolveResult> {
        self.result().ok_or_else(not_solved)
    }

    /// Split form of the starting warp (zero when none was given).
    fn initial(&self) -> Option<PointDisplacement> {
        let sol = self.inner.solution()?;
        Some(match &sol.initial_warp {
            Some(w) => PointDisplacement::from_warp(ndarray::ArrayView1::from(w)),
            None => PointDisplacement::zeros(1),
        })
    }

    /// Rebuild the subset at `order` from its own images and masks.
    fn rebuild_at_order(&mut self, py: Python<'_>, order: usize) -> PyResult<()> {
        let (Some(f), Some(g), Some(lm)) = (&self.f_img, &self.g_img, &self.local_mask) else {
            return Err(PyRuntimeError::new_err("the subset's images are not available to rebuild it"));
        };
        let lm_ref = lm.bind(py).borrow();
        let gm_guard = self.global_mask.as_ref().map(|gm| gm.bind(py).borrow());
        let gm_view = gm_guard.as_ref().and_then(|g| g.global_view());
        let mut inner = Subset::new(
            self.inner.coord,
            lm_ref.local_mask_ref()?,
            gm_view,
            Arc::clone(&f.bind(py).borrow().inner),
            Arc::clone(&g.bind(py).borrow().inner),
            order,
        ).map_err(Error::from)?;
        inner.time = self.inner.time;
        inner.time_source = self.inner.time_source.clone();
        inner.soil_properties = self.inner.soil_properties.clone();
        self.inner = inner;
        Ok(())
    }
}

/// Warp length for a subset order (2, 6 or 12).
fn warp_len(order: usize) -> usize {
    match order { 0 => 2, 1 => 6, _ => 12 }
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySubset>()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Seam records as Python dicts
// ---------------------------------------------------------------------------

fn kind_str(k: EdgeKind) -> &'static str {
    match k {
        EdgeKind::Hinge => "hinge",
        EdgeKind::Jump => "jump",
    }
}

fn line_dict<'py>(py: Python<'py>, l: &SeamLine) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("kind", kind_str(l.kind))?;
    d.set_item("theta", l.theta)?;
    d.set_item("c", l.c)?;
    d.set_item("T", l.t)?;
    Ok(d)
}

fn decision_str(d: SeamDecision) -> &'static str {
    match d {
        SeamDecision::Nothing => "nothing",
        SeamDecision::Order2 => "order2",
        SeamDecision::Cut(EdgeKind::Hinge) => "cut_hinge",
        SeamDecision::Cut(EdgeKind::Jump) => "cut_jump",
    }
}

fn pass_dict<'py>(py: Python<'py>, p: &SeamPass) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("stage", format!("{:?}", p.stage).to_lowercase())?;
    d.set_item("T_bend", p.t_bend)?;
    d.set_item("hinge", p.hinge.as_ref().map(|l| line_dict(py, l)).transpose()?)?;
    d.set_item("jump", p.jump.as_ref().map(|l| line_dict(py, l)).transpose()?)?;
    d.set_item("decision", decision_str(p.decision))?;
    Ok(d)
}

fn levels_dict<'py>(py: Python<'py>, lv: &PassLevels) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("bend", lv.bend)?;
    d.set_item("hinge", lv.hinge)?;
    d.set_item("jump", lv.jump)?;
    d.set_item("edge", lv.edge)?;
    d.set_item("margin", lv.margin)?;
    Ok(d)
}

pub(crate) fn record_dict<'py>(py: Python<'py>, r: &SeamRecord) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("plain_coord", r.plain_coord)?;
    d.set_item("plain_p", r.plain_warp.clone())?;
    d.set_item("moved", r.moved)?;
    d.set_item("action", format!("{:?}", r.action).to_lowercase())?;
    let lines = PyList::empty_bound(py);
    for l in &r.lines {
        lines.append(line_dict(py, l)?)?;
    }
    d.set_item("lines", lines)?;
    d.set_item("gap", r.gap)?;
    let passes = PyList::empty_bound(py);
    for p in &r.passes {
        passes.append(pass_dict(py, p)?)?;
    }
    d.set_item("passes", passes)?;
    d.set_item("h", r.h)?;
    let lv = PyDict::new_bound(py);
    lv.set_item("pass1", levels_dict(py, &r.levels.pass1)?)?;
    lv.set_item("pass2", levels_dict(py, &r.levels.pass2)?)?;
    d.set_item("levels", lv)?;
    d.set_item("flags", r.flags.iter().map(|f| format!("{f:?}")).collect::<Vec<_>>())?;
    Ok(d)
}
