//! PyO3 wrapper for `geopyv_dev::sequence`.
//!
//! Exposes the `Sequence` class: constructed with an image folder and mesh
//! settings, `solve` mutates it in place (the solution is stored on it).

use std::path::PathBuf;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use geopyv_dev::{
    image::ImageConfig,
    sequence::{self, Sequence, SequenceMeshConfig, SequenceOptions, SequenceSolveConfig, Topology, Trigger, Guidance},
    masks::LocalMask,
};
use pyo3::types::PyDict;

use crate::{
    py_geometry::extract_region,
    py_image::image_config,
    py_mesh::{adaptive_subset_order, seed_config, solve_config, with_max_threads, PyMesh, SolveSettings},
    py_mask::PyMask,
    Error,
};

// ---------------------------------------------------------------------------
// Sequence class
// ---------------------------------------------------------------------------

/// A sequence of images solved pair by pair.
#[gen_stub_pyclass]
#[pyclass(name = "Sequence")]
pub struct PySequence {
    pub(crate) inner: Sequence,
    /// How every image is loaded (`image_kwargs`).
    image_config: ImageConfig,
}

#[gen_stub_pymethods]

#[pymethods]
impl PySequence {
    /// A sequence over every image in a folder.
    ///
    /// Parameters
    /// ----------
    /// image_dir : str
    ///     Folder of images (``.png``, ``.jpg``, ``.jpeg``), ordered by the
    ///     last number in each file name.
    /// boundary : CircleRegion, PathRegion or numpy.ndarray (N, 2)
    ///     The region of interest (a raw array does not mask the subsets).
    /// target_number_subsets : int
    ///     Number of subsets each mesh aims for.
    /// element_size : (float, float), optional
    ///     ``(min, max)`` element edge length in px. Default ``(1.0, 1000.0)``.
    /// exclusions : list of CircleRegion, PathRegion or numpy.ndarray, optional
    ///     Regions left out of the meshes.
    /// mesh_order : int, optional
    ///     1 (linear elements, default) or 2 (quadratic).
    /// time : float or sequence of float, optional
    ///     Seconds between images, or each image's time; ``None`` reads
    ///     timestamps from the file names when every name has one.
    /// soil_properties : Sand or Clay, optional
    ///     The soil, as ``gp.speckle.material.Sand`` or ``Clay``, handed to
    ///     every subset.
    /// image_kwargs : dict, optional
    ///     Passed to every :class:`Image` the sequence loads: ``blur``
    ///     (default True) and ``border`` (default 20).
    #[new]
    #[pyo3(signature = (image_dir, boundary, target_number_subsets, *,
                         element_size=(1.0, 1000.0), exclusions=None, mesh_order=1, time=None,
                         soil_properties=None, image_kwargs=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        image_dir: &str,
        boundary: &Bound<'_, PyAny>,
        target_number_subsets: usize,
        element_size: (f64, f64),
        exclusions: Option<Vec<Bound<'_, PyAny>>>,
        mesh_order: u8,
        time: Option<&Bound<'_, PyAny>>,
        soil_properties: Option<&Bound<'_, PyAny>>,
        image_kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let image_config = image_config(image_kwargs)?;
        let time = crate::utils::extract_time_input(time)?;
        let soil = crate::py_speckle::soil_properties_arg(soil_properties)?;
        let boundary_region = extract_region(boundary)?;
        let excl_regions = exclusions
            .unwrap_or_default()
            .iter()
            .map(|obj| extract_region(obj))
            .collect::<PyResult<Vec<_>>>()?;
        let mesh_cfg = SequenceMeshConfig {
            boundary: boundary_region,
            exclusions: excl_regions,
            size: element_size,
            target_nodes: target_number_subsets,
            mesh_order,
        };
        let mut seq = Sequence::from_dir(std::path::Path::new(image_dir), mesh_cfg)
            .map_err(Error::from)?;
        if let Some(jpeg) = seq.image_paths.iter().map(|p| p.to_string_lossy()).find(|p| {
            let p = p.to_ascii_lowercase();
            p.ends_with(".jpg") || p.ends_with(".jpeg")
        }) {
            crate::py_speckle::warn_if_jpeg(py, &jpeg)?;
        }
        seq.set_time(time.as_ref()).map_err(Error::from)?;
        seq.soil_properties = soil;
        Ok(PySequence { inner: seq, image_config })
    }

    /// Solve every image pair. Mutates the sequence; returns ``None``.
    ///
    /// Takes every argument of :meth:`Mesh.solve` (each pair is a Mesh;
    /// read a pair's settings back with ``sequence.mesh_at(i)``), plus:
    ///
    /// reference_updating : {"correlation", "every", "residual"}, optional
    ///     When the reference image moves on. ``"correlation"`` (default,
    ///     GeoPIV-RG): only when a pair against an older reference cannot be
    ///     solved (a subset below ``min_c_zncc``). ``"every"``: after every
    ///     pair. ``"residual"``: also when a solved pair has a subset whose
    ///     residual is more than 1.5 times the still pair's (images 0 -> 1),
    ///     allowing at least ``camera_noise`` grey levels of noise per image.
    /// camera_noise : float, optional
    ///     Raw camera noise (grey levels) for ``reference_updating="residual"``.
    ///     Default 1.0.
    /// warm_start : {"temporal", "spatial"}, optional
    ///     Where each subset's starting guess comes from. ``"temporal"``
    ///     (default): from its own history (its previous displacement plus the
    ///     trend of the last increments), all subsets solved at once; those
    ///     that fail are solved from their solved neighbours. A pair with no
    ///     earlier pair against its reference starts spatially.
    ///     ``"spatial"``: reliability-guided from the seed, each subset from
    ///     its best solved neighbour.
    /// reference_update_subset_regeneration : bool, optional
    ///     At a reference update, ``True`` (default) builds a fresh mesh over
    ///     the tracked region; ``False`` carries the same subsets forward
    ///     (each moved by its own displacement, the elements re-triangulated),
    ///     so every subset keeps its history. ``False`` needs ``mesh_order=1``.
    /// accept_low_correlation : bool, optional
    ///     After a reference update, accept a pair whose subsets stay below
    ///     ``min_c_zncc`` rather than stopping the sequence; the pairs are
    ///     listed in ``low_correlation_pairs``. Default False.
    /// mesh_dir : str, optional
    ///     Write each pair's mesh to this folder instead of keeping it in
    ///     memory (``mesh_at`` then reads it back).
    #[pyo3(signature = (local_mask, seed_position, *, seed_displacement=None,
                         seed_displacement_gradient=None, subset_order=1, solver="icgn",
                         max_update_norm=1e-5, max_iterations=50, min_c_zncc=0.75,
                         seed_min_c_zncc=0.9, subset_adaptivity=false, rigid_grains=false,
                         max_threads=None, reference_updating="correlation", camera_noise=1.0,
                         warm_start="temporal", reference_update_subset_regeneration=true,
                         accept_low_correlation=false, mesh_dir=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        py: Python<'_>,
        local_mask: &Bound<'_, PyAny>,
        seed_position: [f64; 2],
        seed_displacement: Option<[f64; 2]>,
        seed_displacement_gradient: Option<[[f64; 2]; 2]>,
        subset_order: usize,
        solver: &str,
        max_update_norm: f64,
        max_iterations: usize,
        min_c_zncc: f64,
        seed_min_c_zncc: f64,
        subset_adaptivity: bool,
        rigid_grains: bool,
        max_threads: Option<usize>,
        reference_updating: &str,
        camera_noise: f64,
        warm_start: &str,
        reference_update_subset_regeneration: bool,
        accept_low_correlation: bool,
        mesh_dir: Option<PathBuf>,
    ) -> PyResult<()> {
        let (sequential, trigger) = match reference_updating {
            "correlation" => (false, Trigger::Correlation),
            "every" => (true, Trigger::Correlation),
            "residual" => (false, Trigger::Residual { ratio: sequence::RESIDUAL_RATIO, camera_noise }),
            other => {
                return Err(PyValueError::new_err(format!(
                    "reference_updating must be 'correlation', 'every' or 'residual', got {other:?}"
                )))
            }
        };
        let guidance = match warm_start {
            "temporal" => Guidance::Temporal,
            "spatial" => Guidance::Spatial,
            other => {
                return Err(PyValueError::new_err(format!(
                    "warm_start must be 'temporal' or 'spatial', got {other:?}"
                )))
            }
        };
        let topology = if reference_update_subset_regeneration { Topology::Uniform } else { Topology::Tracked };
        let mask = local_mask
            .extract::<PyRef<'_, PyMask>>()
            .map_err(|_| PyTypeError::new_err("local_mask must be a Mask"))?;
        let local_mask: LocalMask = mask.local_mask_ref()?.clone();
        let subset_order = adaptive_subset_order(py, subset_adaptivity, subset_order)?;
        let mesh_cfg = solve_config(SolveSettings {
            subset_order, solver, max_update_norm, max_iterations, min_c_zncc,
            subset_adaptivity, rigid_grains, max_threads,
        })?;
        let cfg = SequenceSolveConfig {
            mesh_cfg,
            local_mask,
            seed: seed_config(seed_position, seed_displacement, seed_displacement_gradient, seed_min_c_zncc, subset_order),
            options: SequenceOptions { guide: true, sequential, sync: true, override_: accept_low_correlation },
            border: self.image_config.border,
            load_blur: self.image_config.blur,
            save: mesh_dir,
            topology,
            trigger,
            guidance,
        };
        let inner = &mut self.inner;
        py.allow_threads(|| with_max_threads(max_threads, || inner.solve(&cfg, None)))
            .map_err(Error::from)?;
        Ok(())
    }

    /// Save the solved sequence to a ``.pyv`` file.
    fn save(&self, path: &str) -> PyResult<()> {
        let sol = self.require_solved()?;
        geopyv_dev::io::save(path, &geopyv_dev::io::GeopyvObject::Sequence(sol.clone())).map_err(Error::from)?;
        Ok(())
    }

    /// Pair ``i``'s solved Mesh (images ``reference_image_indices[i + 1]``
    /// -> ``i + 1``). Its images are read only when asked for.
    fn mesh_at(&self, py: Python<'_>, i: usize) -> PyResult<Py<PyMesh>> {
        let sol = self.require_solved()?;
        if i >= sol.n_meshes() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "mesh index {i} out of range (n_pairs = {})", sol.n_meshes()
            )));
        }
        let ms = sol.load_mesh_at(i).map_err(Error::from)?;
        let mut mesh = PyMesh::from_solution(py, ms)?;
        mesh.image_config = self.image_config;
        Py::new(py, mesh)
    }

    // -----------------------------------------------------------------------
    // Construction settings (always available)
    // -----------------------------------------------------------------------

    /// Image files, in order.
    #[getter]
    fn image_paths(&self) -> Vec<String> {
        self.inner.image_paths.iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }

    /// Number of images.
    #[getter]
    fn n_images(&self) -> usize {
        match self.inner.solution() {
            Some(sol) if self.inner.image_paths.is_empty() => sol.n_meshes() + 1,
            _ => self.inner.image_paths.len(),
        }
    }

    /// Number of image pairs (one mesh each).
    #[getter]
    fn n_pairs(&self) -> usize {
        if self.inner.image_paths.is_empty() {
            return self.inner.solution().map(|s| s.n_meshes()).unwrap_or(0);
        }
        self.inner.n_pairs()
    }

    /// ``(min, max)`` element edge length, px, given at construction.
    #[getter]
    fn element_size(&self) -> (f64, f64) {
        self.settings().map_or(self.inner.mesh_cfg.size, |s| s.element_size)
    }

    /// The ``target_number_subsets`` given at construction.
    #[getter]
    fn target_number_subsets(&self) -> usize {
        self.settings().map_or(self.inner.mesh_cfg.target_nodes, |s| s.target_number_subsets)
    }

    /// The ``mesh_order`` given at construction: 1 or 2.
    #[getter]
    fn mesh_order(&self) -> u8 {
        self.inner.solution().map_or(self.inner.mesh_cfg.mesh_order, |s| s.mesh_order)
    }

    /// ``{"blur": bool, "border": int}`` used for every image.
    #[getter]
    fn image_kwargs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = self.settings().map_or(self.image_config, |s| s.image_config);
        let d = PyDict::new_bound(py);
        d.set_item("blur", c.blur)?;
        d.set_item("border", c.border)?;
        Ok(d)
    }

    /// Time of each image in seconds, ``(n_images,)``, or ``None``.
    #[getter]
    fn time<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.time.clone().map(|t| PyArray1::from_vec_bound(py, t))
    }

    /// Where ``time`` came from: ``"given"``, ``"filename (<format>)"`` or ``"none"``.
    #[getter]
    fn time_source(&self) -> String {
        self.inner.time_source.describe()
    }

    /// The soil properties given at construction (as a dict), or ``None``.
    #[getter]
    fn soil_properties(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        self.inner.soil_properties.as_ref().map(|c| crate::py_speckle::soil_properties_object(py, c)).transpose()
    }

    /// ``True`` once :meth:`solve` has run (see ``all_converged``).
    #[getter]
    fn solved(&self) -> bool {
        self.inner.solved()
    }

    // -----------------------------------------------------------------------
    // Solve settings (what was used; raise before solve)
    // -----------------------------------------------------------------------

    /// The ``reference_updating`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn reference_updating(&self) -> PyResult<Option<&'static str>> {
        let sol = self.require_solved()?;
        let sequential = sol.options.as_ref().map(|o| o.sequential);
        Ok(match (sequential, self.settings().map(|s| s.trigger)) {
            (Some(true), _) => Some("every"),
            (_, Some(Trigger::Residual { .. })) => Some("residual"),
            (Some(false), _) | (_, Some(Trigger::Correlation)) => Some("correlation"),
            _ => None,
        })
    }

    /// The ``camera_noise`` of a ``reference_updating="residual"`` solve, else ``None`` (raises before :meth:`solve`).
    #[getter]
    fn camera_noise(&self) -> PyResult<Option<f64>> {
        self.require_solved()?;
        Ok(match self.settings().map(|s| s.trigger) {
            Some(Trigger::Residual { camera_noise, .. }) => Some(camera_noise),
            _ => None,
        })
    }

    /// The ``warm_start`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn warm_start(&self) -> PyResult<Option<&'static str>> {
        self.require_solved()?;
        Ok(self.settings().map(|s| match s.guidance {
            Guidance::Temporal => "temporal",
            Guidance::Spatial => "spatial",
        }))
    }

    /// The ``reference_update_subset_regeneration`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn reference_update_subset_regeneration(&self) -> PyResult<Option<bool>> {
        self.require_solved()?;
        Ok(self.settings().map(|s| s.topology == Topology::Uniform))
    }

    /// The ``accept_low_correlation`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn accept_low_correlation(&self) -> PyResult<Option<bool>> {
        Ok(self.require_solved()?.options.as_ref().map(|o| o.override_))
    }

    /// Folder the meshes were written to, or ``None`` (kept in memory).
    #[getter]
    fn mesh_dir(&self) -> PyResult<Option<String>> {
        self.require_solved()?;
        Ok(self.settings().and_then(|s| s.mesh_dir.as_ref()).map(|p| p.to_string_lossy().into_owned()))
    }

    // -----------------------------------------------------------------------
    // Results (raise before solve)
    // -----------------------------------------------------------------------

    /// ``True`` when every image pair solved.
    #[getter]
    fn all_converged(&self) -> PyResult<bool> {
        Ok(self.require_solved()?.all_converged)
    }

    /// ``True`` when a pair could not be solved even against the previous
    /// image, and the sequence stopped there.
    #[getter]
    fn unsolvable(&self) -> PyResult<bool> {
        Ok(self.require_solved()?.unsolvable)
    }

    /// Images (1-based target indices) whose pair was accepted with low
    /// correlation (``accept_low_correlation``).
    #[getter]
    fn low_correlation_pairs(&self) -> PyResult<Vec<i64>> {
        Ok(self.require_solved()?.override_log.iter().map(|&x| x as i64).collect())
    }

    /// The boundary's vertices in every image, ``(n_images, N, 2)`` px.
    #[getter]
    fn boundary_positions<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
        Ok(self.require_solved()?.boundary_positions.clone().map(|a| a.into_pyarray_bound(py)))
    }

    /// Each exclusion's vertices in every image, ``(n_images, K, 2)`` px.
    #[getter]
    fn exclusion_positions<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray3<f64>>>> {
        Ok(self.require_solved()?.exclusion_positions.iter().map(|a| a.clone().into_pyarray_bound(py)).collect())
    }

    /// For every image reached, the image it was measured against (image 0:
    /// itself). Shorter than ``n_images`` when the sequence was curtailed.
    #[getter]
    fn reference_image_indices(&self) -> PyResult<Vec<usize>> {
        let sol = self.require_solved()?;
        let register: Vec<usize> = sol.reference_updates.iter().enumerate()
            .filter(|(_, &u)| u).map(|(m, _)| m).collect();
        Ok((0..=sol.n_meshes()).map(|k| sequence::reference_row(&register, k)).collect())
    }

    // -----------------------------------------------------------------------
    // Private members used by the plots and Field
    // -----------------------------------------------------------------------

    /// Pair ``mesh_index``'s step from the previous image ``(N, 2)`` and its
    /// time step (``None`` without times); see `SequenceSolution::increment_displacements`.
    fn _increment_displacements<'py>(
        &self,
        py: Python<'py>,
        mesh_index: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<f64>)> {
        let sol = self.require_solved()?;
        let (_, disp, dt) = sol
            .increment_displacements(mesh_index)
            .map_err(Error::from)?;
        Ok((disp.into_pyarray_bound(py), dt))
    }

    /// What the safety net did in each pair solve of the last ``solve()``
    /// (development diagnostics; not saved).
    #[getter(_solve_stats)]
    fn solve_stats<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.require_solved()?;
        self.inner
            .solve_stats
            .iter()
            .map(|r| {
                let d = PyDict::new_bound(py);
                d.set_item("reference", r.reference)?;
                d.set_item("target", r.target)?;
                d.set_item("kept", r.kept)?;
                let s = &r.stats;
                d.set_item("temporal", s.temporal)?;
                d.set_item("start_failed", s.start_failed)?;
                d.set_item("start_rescued", s.start_rescued)?;
                d.set_item("improve_tried", s.improve_tried)?;
                d.set_item("improve_kept", s.improve_kept)?;
                d.set_item("awvc", s.awvc)?;
                d.set_item("awvc_quality_ok", s.awvc_quality_ok)?;
                d.set_item("awvc_shift_max", s.awvc_shift_max)?;
                d.set_item("awvc_shift_sum", s.awvc_shift_sum)?;
                d.set_item("gate_failed", s.gate_failed)?;
                Ok(d)
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        if let Some(sol) = self.inner.solution() {
            let n = sol.n_meshes();
            let n_images = if self.inner.image_paths.is_empty() { n + 1 } else { self.inner.image_paths.len() };
            format!("Sequence(images={}, pairs={}, all_converged={})", n_images, n, sol.all_converged)
        } else {
            format!(
                "Sequence(images={}, pairs={})",
                self.inner.image_paths.len(),
                self.inner.n_pairs(),
            )
        }
    }
}

impl PySequence {
    fn require_solved(&self) -> PyResult<&geopyv_dev::sequence::SequenceSolution> {
        self.inner.solution().ok_or_else(|| {
            PyRuntimeError::new_err("Sequence has not been solved; call solve() first")
        })
    }

    /// Reconstruct a `PySequence` shell from a deserialised `SequenceSolution`.
    ///
    /// Used by `load()` in `py_io.rs`. `SequenceMeshConfig` cannot be fully recovered
    /// from the solution (boundary polygon is not stored), so a minimal placeholder is
    /// used — it is never consulted once a solution is already present.
    pub(crate) fn from_solution(
        sol: geopyv_dev::sequence::SequenceSolution,
    ) -> PyResult<Self> {
        // Pair m's target is image m + 1, so the first reference plus every
        // target lists the images in order (a pair's reference is not: it
        // repeats until the reference is updated).
        let image_paths: Vec<PathBuf> = match sol.mesh_solutions.first() {
            Some(first) => std::iter::once(first.f_img_path.clone())
                .chain(sol.mesh_solutions.iter().map(|m| m.g_img_path.clone()))
                .collect(),
            None => vec![],
        };
        let mesh_cfg = SequenceMeshConfig {
            boundary: sol.boundary.clone().unwrap_or_else(|| {
                geopyv_dev::geometry::region::Region::static_path(ndarray::array![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
                    .expect("a valid placeholder triangle")
            }),
            exclusions: sol.exclusions.clone(),
            size: (1.0, 1000.0),
            target_nodes: 0,
            mesh_order: sol.mesh_order,
        };
        let image_config = sol.settings.as_ref().map(|s| s.image_config).unwrap_or_default();
        let inner = Sequence::from_solution(image_paths, mesh_cfg, sol);
        Ok(PySequence { inner, image_config })

    }

    /// The stored solve settings, once solved (or loaded).
    fn settings(&self) -> Option<&geopyv_dev::sequence::SequenceSettings> {
        self.inner.solution().and_then(|s| s.settings.as_ref())
    }
}


// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySequence>()?;
    Ok(())
}
