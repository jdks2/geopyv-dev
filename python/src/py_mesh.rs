//! PyO3 wrapper for `geopyv_dev::mesh`.
//!
//! Exposes:
//! - `Mesh` class: single mutable object, constructed with images, mutated in
//!   place by `solve()` which returns `None`.
//! - Helper functions mirroring the pure-math helpers in `mesh.rs`, in the
//!   private `_internal` module (tests only).

use std::path::PathBuf;
use std::sync::Arc;

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use geopyv_dev::displacement::PointDisplacement;
use geopyv_dev::image::{Image, ImageConfig};
use geopyv_dev::io::{save as io_save, GeopyvObject};
use geopyv_dev::masks::MaskShape;
use geopyv_dev::mesh::{
    self, LayerRgConfig, Masking, Mesh, MeshSeams, MeshSolution, Preconditioning, SeedConfig, SolveConfig,
    SolveMethod, Texture,
};
use geopyv_dev::screen::{NoiseSource, StillPair};
use pyo3::types::{PyDict, PyList};

use crate::{
    py_geometry::extract_region,
    py_image::PyImage,
    py_mask::PyMask,
    utils::{arc_array1, arc_array2},
    Error,
};

// ---------------------------------------------------------------------------
// Mesh class
// ---------------------------------------------------------------------------

/// DIC mesh: geometry + reliability-guided solver.
///
/// Construct with ``Mesh(boundary, target_nodes, f_img, g_img, ...)``;
/// then call ``mesh.solve(template, seed_coord)`` which mutates in place.
#[gen_stub_pyclass]
#[pyclass(name = "Mesh")]
pub struct PyMesh {
    pub(crate) inner: Mesh,
    pub(crate) f_img: Option<Py<PyImage>>,
    pub(crate) g_img: Option<Py<PyImage>>,
    /// How the images are read when a loaded mesh is asked for them.
    pub(crate) image_config: ImageConfig,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyMesh {
    /// Construct a mesh of subsets over a region: triangulate the boundary,
    /// build the region mask, and keep the two images.
    ///
    /// Parameters
    /// ----------
    /// boundary : CircleRegion, PathRegion or numpy.ndarray (N, 2)
    ///     The region of interest (a raw array does not mask the subsets).
    /// target_number_subsets : int
    ///     Number of subsets the mesh generation aims for.
    /// reference_image, target_image : Image
    /// element_size : (float, float), optional
    ///     ``(min, max)`` element edge length in px. Default ``(1.0, 1000.0)``.
    /// exclusions : list of CircleRegion, PathRegion or numpy.ndarray, optional
    ///     Regions left out of the mesh; each region's ``region_mask_subsets``
    ///     says whether its pixels are also masked out of the subsets (a raw
    ///     array: not).
    /// mesh_order : int, optional
    ///     1 (linear elements, default) or 2 (quadratic).
    /// time : float or (float, float), optional
    ///     Seconds between the images, or each image's time; ``None`` reads
    ///     timestamps from the file names when every name has one.
    /// still_pair : Mesh, optional
    ///     A solved still pair (images with no mechanical movement; rigid
    ///     motion allowed) whose residuals give the noise level for
    ///     ``subset_adaptivity``. Default ``None``: estimated from a small
    ///     patch around the seed, assumed to move only rigidly.
    /// soil_properties : Sand or Clay, optional
    ///     The soil, as ``gp.speckle.material.Sand`` or ``Clay``, handed to
    ///     every subset.
    #[new]
    #[pyo3(signature = (boundary, target_number_subsets, reference_image, target_image, *,
                         element_size=(1.0, 1000.0), exclusions=None,
                         mesh_order=1, time=None, still_pair=None, soil_properties=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        boundary: &Bound<'_, PyAny>,
        target_number_subsets: usize,
        reference_image: &Bound<'_, PyImage>,
        target_image: &Bound<'_, PyImage>,
        element_size: (f64, f64),
        exclusions: Option<Vec<Bound<'_, PyAny>>>,
        mesh_order: u8,
        time: Option<&Bound<'_, PyAny>>,
        still_pair: Option<PyRef<'_, PyMesh>>,
        soil_properties: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let time = crate::utils::extract_time_input(time)?;
        let soil = crate::py_speckle::soil_properties_arg(soil_properties)?;
        let still = still_pair
            .map(|m| -> PyResult<StillPair> {
                let solution = m.inner.solution().cloned().ok_or_else(|| {
                    PyValueError::new_err("still_pair mesh has not been solved")
                })?;
                Ok(StillPair { solution, f_img: Arc::clone(&m.inner.f_img), g_img: Arc::clone(&m.inner.g_img) })
            })
            .transpose()?;
        let boundary = extract_region(boundary)?;
        let excl_regions = exclusions
            .unwrap_or_default()
            .iter()
            .map(|obj| extract_region(obj))
            .collect::<PyResult<Vec<_>>>()?;
        let excl_views: Vec<_> = excl_regions.iter().map(|r| r.positions.view()).collect();
        let excl_hard: Vec<bool> = excl_regions.iter().map(|r| r.region_mask_subsets).collect();

        let mut inner = Mesh::new(
            boundary.positions.view(),
            boundary.region_mask_subsets,
            &excl_views,
            &excl_hard,
            element_size,
            target_number_subsets,
            mesh_order,
            Arc::clone(&reference_image.borrow().inner),
            Arc::clone(&target_image.borrow().inner),
        )
        .map_err(Error::from)?;
        inner.set_time(time.as_ref()).map_err(Error::from)?;
        inner.set_noise(still);
        inner.soil_properties = soil;

        Ok(PyMesh {
            inner,
            f_img: Some(reference_image.clone().unbind()),
            g_img: Some(target_image.clone().unbind()),
            image_config: ImageConfig::default(),
        })
    }

    /// Solve every subset, guided outward from the seed (reliability-guided).
    /// Mutates the mesh; returns ``None``.
    ///
    /// Parameters
    /// ----------
    /// local_mask : Mask
    ///     A local Mask: the shape and size of every subset.
    /// seed_position : (float, float)
    ///     Image position ``[x, y]`` near a region of low deformation; the
    ///     nearest subset is solved first.
    /// seed_displacement : (float, float), optional
    ///     Starting guess for the seed subset's ``[u, v]``. Default zero.
    /// seed_displacement_gradient : 2x2 array, optional
    ///     Starting guess for the seed subset's gradient,
    ///     ``[i][j] = du_i/dx_j``. Default zero.
    /// subset_order : int, optional
    ///     0, 1 (default) or 2.
    /// solver : {"icgn", "fagn"}, optional
    ///     Inverse compositional (default) or forward additive Gauss-Newton.
    /// max_update_norm : float, optional
    ///     A subset has converged when an update is smaller than this.
    ///     Default 1e-5.
    /// max_iterations : int, optional
    ///     Iteration limit per subset. Default 50.
    /// min_c_zncc : float, optional
    ///     Lowest C_ZNCC accepted for a subset. Default 0.75.
    /// seed_min_c_zncc : float, optional
    ///     Lowest C_ZNCC accepted for the seed subset. Default 0.9.
    /// subset_adaptivity : bool, optional
    ///     After the plain solve, subsets whose neighbours disagree beyond
    ///     noise are investigated and corrected (moved off a line through
    ///     their centre, cut along it, or re-solved at order 2). Lossless
    ///     images only; needs ``subset_order=1``. Default False.
    /// rigid_grains : bool, optional
    ///     The speckles are rigid grains (moving with the material but
    ///     keeping their shape) rather than painted speckle; each reference
    ///     subset is corrected for the mismatch this leaves. Default False.
    /// max_threads : int, optional
    ///     Most CPU threads the solve may use. Default ``None``: all.
    #[pyo3(signature = (local_mask, seed_position, *, seed_displacement=None,
                        seed_displacement_gradient=None, subset_order=1, solver="icgn",
                        max_update_norm=1e-5, max_iterations=50, min_c_zncc=0.75,
                        seed_min_c_zncc=0.9, subset_adaptivity=false, rigid_grains=false,
                        max_threads=None))]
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
    ) -> PyResult<()> {
        let mask = local_mask
            .extract::<PyRef<'_, PyMask>>()
            .map_err(|_| PyTypeError::new_err("local_mask must be a Mask"))?;
        let local_mask_ref = mask.local_mask_ref()?;
        let subset_order = adaptive_subset_order(py, subset_adaptivity, subset_order)?;
        let cfg = solve_config(SolveSettings {
            subset_order, solver, max_update_norm, max_iterations, min_c_zncc,
            subset_adaptivity, rigid_grains, max_threads,
        })?;
        let seed = seed_config(seed_position, seed_displacement, seed_displacement_gradient, seed_min_c_zncc, subset_order);
        let inner = &mut self.inner;
        py.allow_threads(|| with_max_threads(max_threads, || inner.solve(local_mask_ref, &seed, &cfg, None)))
            .map_err(Error::from)?;
        Ok(())
    }

    /// Trial (rigid-grain textures, order 1 only): move each subset's
    /// estimate from its texture-weighted centroid back to its centre using
    /// the neighbourhood-averaged gradient. Not part of the public API.
    fn _centroid_correction(&mut self, local_mask: &Bound<'_, PyAny>) -> PyResult<()> {
        let mask = local_mask
            .extract::<PyRef<'_, PyMask>>()
            .map_err(|_| PyTypeError::new_err("local_mask must be a Mask"))?;
        self.inner.centroid_correct(mask.local_mask_ref()?).map_err(Error::from)?;
        Ok(())
    }

    /// Save the solved mesh to a ``.pyv`` file.
    fn save(&self, path: &str) -> PyResult<()> {
        let sol = self.require_solved_arc()?;
        io_save(path, &GeopyvObject::Mesh((**sol).clone())).map_err(Error::from)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Construction settings and geometry (always available)
    // -----------------------------------------------------------------------

    /// Subset centres, ``(N, 2)`` px.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.nodes().clone().into_pyarray_bound(py)
    }

    /// Element connectivity, ``(M, 3)`` or ``(M, 6)``: rows index ``positions``.
    #[getter]
    fn elements<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let e: Array2<i64> = self.inner.elements().map(|&x| x as i64);
        e.into_pyarray_bound(py)
    }

    /// Indices of the subsets on the boundary.
    #[getter]
    fn boundary_indices(&self) -> Vec<i64> {
        self.inner.boundary().iter().map(|&x| x as i64).collect()
    }

    /// Indices of the subsets on each exclusion.
    #[getter]
    fn exclusion_indices(&self) -> Vec<Vec<i64>> {
        self.inner.exclusions().iter().map(|g| g.iter().map(|&x| x as i64).collect()).collect()
    }

    /// 1 or 2.
    #[getter]
    fn mesh_order(&self) -> u8 {
        self.inner.mesh_order()
    }

    /// ``(min, max)`` element edge length the mesh was generated with.
    #[getter]
    fn element_size(&self) -> (f64, f64) {
        self.inner.element_size
    }

    /// Number of subsets the mesh generation aimed for.
    #[getter]
    fn target_number_subsets(&self) -> usize {
        self.inner.target_number_subsets
    }

    /// ``(reference, target)`` image times in seconds, or ``None``.
    #[getter]
    fn time(&self) -> Option<(f64, f64)> {
        self.inner.time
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

    /// The reference Image. A mesh from a Sequence or a file reads it from
    /// its path on first use (``None`` if the file is gone).
    #[getter]
    fn reference_image(slf: &Bound<'_, Self>) -> Option<Py<PyImage>> {
        lazy_image(slf, true)
    }

    /// The target Image, read on first use like ``reference_image``.
    #[getter]
    fn target_image(slf: &Bound<'_, Self>) -> Option<Py<PyImage>> {
        lazy_image(slf, false)
    }

    /// File of the reference image, or ``None``.
    #[getter]
    fn reference_image_path(&self, py: Python<'_>) -> Option<String> {
        image_path(py, &self.f_img, self.inner.solution().map(|s| &s.f_img_path))
    }

    /// File of the target image, or ``None``.
    #[getter]
    fn target_image_path(&self, py: Python<'_>) -> Option<String> {
        image_path(py, &self.g_img, self.inner.solution().map(|s| &s.g_img_path))
    }

    /// ``True`` once :meth:`solve` has run.
    #[getter]
    fn solved(&self) -> bool {
        self.inner.solved()
    }

    // -----------------------------------------------------------------------
    // Solve settings (what was used; raise before solve)
    // -----------------------------------------------------------------------

    /// The local Mask's shape (``"circle"``, ``"square"`` or ``"semicircle"``).
    #[getter]
    fn local_mask(&self) -> PyResult<Option<String>> {
        Ok(self.require_solved()?.template_shape.as_ref().map(mask_shape_name))
    }

    /// Each subset's local mask size (radius or half side), ``(N,)``.
    #[getter]
    fn local_mask_sizes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<u32>>>> {
        Ok(self.require_solved()?.template_sizes.as_ref().map(|a| a.clone().into_pyarray_bound(py)))
    }

    /// The ``seed_position`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn seed_position(&self) -> PyResult<Option<[f64; 2]>> {
        Ok(self.require_solved()?.seed.as_ref().map(|s| s.coord))
    }

    /// The ``seed_displacement`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn seed_displacement(&self) -> PyResult<Option<[f64; 2]>> {
        Ok(self.seed_point()?.map(|d| d.displacement))
    }

    /// The ``seed_displacement_gradient`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn seed_displacement_gradient(&self) -> PyResult<Option<[[f64; 2]; 2]>> {
        Ok(self.seed_point()?.map(|d| d.gradient))
    }

    /// The ``seed_min_c_zncc`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn seed_min_c_zncc(&self) -> PyResult<Option<f64>> {
        Ok(self.require_solved()?.seed.as_ref().map(|s| s.tolerance))
    }

    /// 0, 1 or 2.
    #[getter]
    fn subset_order(&self) -> PyResult<u8> {
        Ok(self.require_solved()?.subset_order)
    }

    /// ``"icgn"`` or ``"fagn"``.
    #[getter]
    fn solver(&self) -> PyResult<Option<&'static str>> {
        Ok(self.config()?.map(|c| solver_name(c.method)))
    }

    /// The ``max_update_norm`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn max_update_norm(&self) -> PyResult<Option<f64>> {
        Ok(self.config()?.map(|c| c.max_norm))
    }

    /// The ``max_iterations`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn max_iterations(&self) -> PyResult<Option<usize>> {
        Ok(self.config()?.map(|c| c.max_iterations))
    }

    /// The ``min_c_zncc`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn min_c_zncc(&self) -> PyResult<Option<f64>> {
        Ok(self.config()?.map(|c| c.tolerance))
    }

    /// The ``subset_adaptivity`` the solve used (raises before :meth:`solve`).
    #[getter]
    fn subset_adaptivity(&self) -> PyResult<Option<bool>> {
        Ok(self.config()?.map(|c| c.masking == Masking::Adaptive))
    }

    /// Whether the rigid-grain correction was used.
    #[getter]
    fn rigid_grains(&self) -> PyResult<Option<bool>> {
        Ok(self.config()?.map(|c| c.texture == Texture::Rigid))
    }

    /// The ``max_threads`` the solve was limited to, or ``None`` (all).
    #[getter]
    fn max_threads(&self) -> PyResult<Option<usize>> {
        Ok(self.config()?.and_then(|c| c.layer_rg.max_workers))
    }

    // -----------------------------------------------------------------------
    // Results (raise before solve)
    // -----------------------------------------------------------------------

    /// ``[u, v]`` of every subset, ``(N, 2)`` px.
    #[getter]
    fn displacements<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        arc_array2(py, self.require_solved_arc()?, |s| &s.displacements)
    }

    /// Every subset's displacement gradient, ``(N, 2, 2)``: ``[n, i, j] = du_i/dx_j``.
    #[getter]
    fn displacement_gradients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        Ok(self.require_solved()?.node_displacements().gradients.into_pyarray_bound(py))
    }

    /// Every subset's second gradient, ``(N, 2, 2, 2)``, or ``None`` below order 2.
    #[getter]
    fn displacement_second_gradients<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray4<f64>>>> {
        Ok(self.require_solved()?.node_displacements().second_gradients.map(|h| h.into_pyarray_bound(py)))
    }

    /// Per-subset C_ZNCC, ``(N,)``.
    #[getter]
    fn c_zncc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        arc_array1(py, self.require_solved_arc()?, |s| &s.c_zncc)
    }

    /// Per-subset iteration counts, ``(N,)``.
    #[getter]
    fn iterations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        arc_array1(py, self.require_solved_arc()?, |s| &s.iterations)
    }

    /// Per-subset size of the last update, ``(N,)``.
    #[getter]
    fn update_norms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        arc_array1(py, self.require_solved_arc()?, |s| &s.norms)
    }

    /// Index of the seed subset.
    #[getter]
    fn seed_subset_index(&self) -> PyResult<i64> {
        Ok(self.require_solved()?.seed_node as i64)
    }

    /// Element areas, ``(M,)`` px².
    #[getter]
    fn element_areas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        arc_array1(py, self.require_solved_arc()?, |s| &s.areas)
    }

    // -----------------------------------------------------------------------
    // Private members used by the plots
    // -----------------------------------------------------------------------

    /// Adaptive-subset record (dict of per-subset arrays), or ``None``.
    #[getter(_seams)]
    fn seams<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.require_solved_arc()?.seams.as_ref() {
            Some(m) => Ok(Some(seams_dict(py, m)?)),
            None => Ok(None),
        }
    }

    /// Each subset's history when subsets are carried between reference
    /// images, or ``None``.
    #[getter(_tracks)]
    fn tracks<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.require_solved_arc()?.tracks.as_ref() {
            Some(t) => Ok(Some(tracks_dict(py, t)?)),
            None => Ok(None),
        }
    }

    /// The node warps ``(N, 6 or 12)`` (the subset solves' own vectors).
    #[getter(_warps)]
    fn warps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        arc_array2(py, self.require_solved_arc()?, |s| &s.warps)
    }

    /// Element results in the warp layout ``(M, 12)``.
    #[getter(_element_warps)]
    fn element_warps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.require_solved_arc()?.element_displacements.to_warps().into_pyarray_bound(py))
    }

    fn __repr__(&self) -> String {
        if let Some(sol) = self.inner.solution() {
            let zncc_min = sol.c_zncc.iter().cloned().fold(f64::INFINITY, f64::min);
            let zncc_max = sol.c_zncc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            format!(
                "Mesh(subsets={}, elements={}, mesh_order={}, subset_order={}, solved=True, c_zncc=[{:.4}..{:.4}])",
                self.inner.nodes().nrows(),
                self.inner.elements().nrows(),
                self.inner.mesh_order(),
                sol.subset_order,
                zncc_min,
                zncc_max,
            )
        } else {
            format!(
                "Mesh(subsets={}, elements={}, mesh_order={}, solved=False)",
                self.inner.nodes().nrows(),
                self.inner.elements().nrows(),
                self.inner.mesh_order(),
            )
        }
    }
}

/// The settings `Mesh.solve` and `Sequence.solve` share.
pub(crate) struct SolveSettings<'a> {
    pub subset_order: usize,
    pub solver: &'a str,
    pub max_update_norm: f64,
    pub max_iterations: usize,
    pub min_c_zncc: f64,
    pub subset_adaptivity: bool,
    pub rigid_grains: bool,
    pub max_threads: Option<usize>,
}

/// `subset_adaptivity` needs order-1 subsets: another order is replaced by
/// 1, with a warning (order 2 is applied where bending is found).
pub(crate) fn adaptive_subset_order(py: Python<'_>, subset_adaptivity: bool, subset_order: usize) -> PyResult<usize> {
    if subset_adaptivity && subset_order != 1 {
        PyErr::warn_bound(
            py,
            &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
            "subset_adaptivity needs subset_order=1; solving at order 1 \
             (order 2 is applied where bending is found)",
            1,
        )?;
        return Ok(1);
    }
    Ok(subset_order)
}

/// Validate the shared settings into a core [`SolveConfig`] (layered RG walk).
pub(crate) fn solve_config(s: SolveSettings<'_>) -> PyResult<SolveConfig> {
    if s.subset_order > 2 {
        return Err(PyValueError::new_err(format!("subset_order must be 0, 1 or 2, got {}", s.subset_order)));
    }
    if s.max_threads == Some(0) {
        return Err(PyValueError::new_err("max_threads must be at least 1"));
    }
    Ok(SolveConfig {
        max_norm: s.max_update_norm,
        max_iterations: s.max_iterations,
        subset_order: s.subset_order,
        tolerance: s.min_c_zncc,
        method: check_solver(s.solver)?,
        override_active: false,
        preconditioning: Preconditioning::LayerRg,
        layer_rg: LayerRgConfig { max_workers: s.max_threads, ..LayerRgConfig::default() },
        masking: if s.subset_adaptivity { Masking::Adaptive } else { Masking::Uniform },
        texture: if s.rigid_grains { Texture::Rigid } else { Texture::Deformable },
    })
}

/// The seed: its position, starting guess (as a warp of the subset order)
/// and C_ZNCC floor.
pub(crate) fn seed_config(
    position: [f64; 2],
    displacement: Option<[f64; 2]>,
    gradient: Option<[[f64; 2]; 2]>,
    min_c_zncc: f64,
    subset_order: usize,
) -> SeedConfig {
    let d = PointDisplacement {
        displacement: displacement.unwrap_or([0.0; 2]),
        gradient: gradient.unwrap_or([[0.0; 2]; 2]),
        second_gradient: None,
    };
    SeedConfig { coord: position, warp: d.to_warp(6 * subset_order.max(1)), tolerance: min_c_zncc }
}

/// Run `f` on at most `max_threads` threads (`None`: the global pool).
pub(crate) fn with_max_threads<T: Send>(max_threads: Option<usize>, f: impl FnOnce() -> T + Send) -> T {
    match max_threads.and_then(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()) {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

fn mask_shape_name(shape: &MaskShape) -> String {
    match shape {
        MaskShape::Circle => "circle",
        MaskShape::Square => "square",
        MaskShape::Semicircle => "semicircle",
    }
    .to_string()
}

pub(crate) fn solver_name(m: SolveMethod) -> &'static str {
    match m {
        SolveMethod::Fagn => "fagn",
        SolveMethod::Icgn => "icgn",
    }
}

/// The reference (`reference`) or target image of a mesh, read from the
/// solution's stored path (with the mesh's image settings) on first use.
fn lazy_image(slf: &Bound<'_, PyMesh>, reference: bool) -> Option<Py<PyImage>> {
    let py = slf.py();
    let mut this = slf.borrow_mut();
    let held = if reference { &this.f_img } else { &this.g_img };
    if let Some(img) = held {
        return Some(img.clone_ref(py));
    }
    let sol = this.inner.solution()?;
    let path = if reference { sol.f_img_path.clone() } else { sol.g_img_path.clone() };
    if path.as_os_str().is_empty() {
        return None;
    }
    let img = Image::load(&path, &this.image_config).ok()?;
    let py_img = Py::new(py, PyImage { inner: Arc::new(img), path: Some(path.to_string_lossy().into_owned()) }).ok()?;
    if reference {
        this.f_img = Some(py_img.clone_ref(py));
    } else {
        this.g_img = Some(py_img.clone_ref(py));
    }
    Some(py_img)
}

/// A wrapper image's path, else the path stored in the solution.
fn image_path(py: Python<'_>, img: &Option<Py<PyImage>>, stored: Option<&PathBuf>) -> Option<String> {
    img.as_ref()
        .and_then(|i| i.bind(py).borrow().path.clone())
        .or_else(|| stored.map(|p| p.to_string_lossy().into_owned()).filter(|p| !p.is_empty()))
}

impl PyMesh {
    fn require_solved(&self) -> PyResult<&MeshSolution> {
        self.inner.solution().map(|arc| arc.as_ref()).ok_or_else(|| {
            PyRuntimeError::new_err("Mesh has not been solved; call solve() first")
        })
    }

    fn require_solved_arc(&self) -> PyResult<&Arc<MeshSolution>> {
        self.inner.solution().ok_or_else(|| {
            PyRuntimeError::new_err("Mesh has not been solved; call solve() first")
        })
    }

    /// The stored solve settings (`None`: a file without them).
    fn config(&self) -> PyResult<Option<&SolveConfig>> {
        Ok(self.require_solved()?.solve_config.as_ref())
    }

    /// The seed's starting guess, split.
    fn seed_point(&self) -> PyResult<Option<PointDisplacement>> {
        Ok(self.require_solved()?.seed.as_ref().map(|s| PointDisplacement::from_warp(ndarray::ArrayView1::from(&s.warp))))
    }

    /// Restore a solved `PyMesh` from a serialised `MeshSolution`.
    ///
    /// Images are NOT loaded — only geometry and solution arrays are restored.
    /// `f_img` / `g_img` will be `None`; `f_img_path` / `g_img_path` remain
    /// accessible for display purposes.  Call `reload_images()` explicitly if
    /// the full `Image` (with B-spline coefficients) is needed for re-solving.
    pub(crate) fn from_solution(_py: Python<'_>, sol: Arc<MeshSolution>) -> PyResult<Self> {
        let dummy = Arc::new(Image::from_array(ndarray::Array2::<f64>::zeros((10, 10)), 3));
        let inner = Mesh::from_solution(sol, Arc::clone(&dummy), dummy);
        Ok(PyMesh {
            inner,
            f_img: None,
            g_img: None,
            image_config: ImageConfig::default(),
        })
    }

}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(name = "element_areas")]
fn mesh_element_area<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
) -> Bound<'py, PyArray1<f64>> {
    let n = nodes.as_array().to_owned();
    let e: Array2<usize> = elements.as_array().map(|&x| x as usize);
    mesh::element_areas(&n, &e).into_pyarray_bound(py)
}

#[pyfunction]
#[pyo3(name = "element_strains")]
fn mesh_element_strains<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    displacements: PyReadonlyArray2<f64>,
    mesh_order: u8,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = nodes.as_array().to_owned();
    let e: Array2<usize> = elements.as_array().map(|&x| x as usize);
    let d = displacements.as_array().to_owned();
    mesh::element_displacements(&n, &e, &d, mesh_order).map(|d| d.to_warps())
        .map(|w| w.into_pyarray_bound(py))
        .map_err(|e| PyErr::from(Error::from(e)))
}

#[pyfunction]
#[pyo3(name = "nearest_node")]
fn mesh_find_seed_node(nodes: PyReadonlyArray2<f64>, seed_coord: [f64; 2]) -> i64 {
    let n = nodes.as_array().to_owned();
    mesh::nearest_node(&n, seed_coord) as i64
}

#[pyfunction]
#[pyo3(name = "low_correlation_outliers")]
fn mesh_corr<'py>(
    py: Python<'py>,
    c_zncc: PyReadonlyArray1<f64>,
) -> Bound<'py, PyArray1<i64>> {
    let vals = c_zncc.as_array().to_owned();
    let ids = mesh::low_correlation_outliers(vals.view());
    let ids_i64: Vec<i64> = ids.into_iter().map(|x| x as i64).collect();
    Array1::from(ids_i64).into_pyarray_bound(py)
}


/// `solver=`: `"icgn"` or `"fagn"`.
pub(crate) fn check_solver(solver: &str) -> PyResult<SolveMethod> {
    match solver {
        "icgn" => Ok(SolveMethod::Icgn),
        "fagn" => Ok(SolveMethod::Fagn),
        other => Err(PyValueError::new_err(format!("solver must be 'icgn' or 'fagn', got {other:?}"))),
    }
}

/// An adaptive-masking record as a dict of per-node arrays.
/// `NodeTracks` as a dict of numpy arrays.
pub(crate) fn tracks_dict<'py>(py: Python<'py>, t: &geopyv_dev::mesh::NodeTracks) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("id", Array1::from(t.id.clone()).into_pyarray_bound(py))?;
    d.set_item("origin", t.origin.clone().into_pyarray_bound(py))?;
    d.set_item("position", t.position.clone().into_pyarray_bound(py))?;
    d.set_item("reference_warp", t.reference_warp.clone().into_pyarray_bound(py))?;
    d.set_item("increment", t.increment.clone().into_pyarray_bound(py))?;
    d.set_item("warp", t.warp.clone().into_pyarray_bound(py))?;
    Ok(d)
}

pub(crate) fn seams_dict<'py>(py: Python<'py>, m: &MeshSeams) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("plain_nodes", m.plain_nodes.clone().into_pyarray_bound(py))?;
    d.set_item("plain_p", m.plain_warps.clone().into_pyarray_bound(py))?;
    d.set_item("flagged", Array1::from(m.flagged.clone()).into_pyarray_bound(py))?;
    d.set_item("sent", Array1::from(m.sent.clone()).into_pyarray_bound(py))?;
    d.set_item("rounds", m.rounds)?;
    match m.noise_source {
        NoiseSource::StillPair => d.set_item("noise_source", "still pair")?,
        NoiseSource::SeedPatch { sigma } => d.set_item("noise_source", format!("seed patch ({sigma:.2} grey levels)"))?,
        NoiseSource::Default { sigma } => d.set_item("noise_source", format!("default ({sigma} grey levels)"))?,
    }
    d.set_item("noise_scale", m.noise_scale.clone().into_pyarray_bound(py))?;
    d.set_item("still_mismatch", m.still_mismatch.clone().map(|a| a.into_pyarray_bound(py)))?;
    d.set_item("h", m.h)?;
    let action: Vec<Option<String>> = m.records.iter()
        .map(|r| r.as_ref().map(|r| format!("{:?}", r.action).to_lowercase()))
        .collect();
    d.set_item("action", action)?;
    let records = PyList::empty_bound(py);
    for r in &m.records {
        match r {
            Some(r) => records.append(crate::py_subset::record_dict(py, r)?)?,
            None => records.append(py.None())?,
        }
    }
    d.set_item("records", records)?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMesh>()?;
    // PyMeshSolution intentionally NOT registered — serialisation boundary only.
    Ok(())
}

/// Helpers for the package's own tests, in the private ``_internal`` module.
pub fn register_internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mesh_element_area, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_element_strains, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_find_seed_node, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_corr, m)?)?;
    Ok(())
}
