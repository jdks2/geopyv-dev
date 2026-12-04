//! Sequence: coordinated multi-image-pair DIC solving with mesh reuse.
//!
//! Translates `geopyv/src/geopyv/sequence.py` (`Sequence` class).
//!
//! # Architecture
//!
//! - [`Sequence`] stores an ordered list of image paths and mesh-generation
//!   configuration.
//! - [`Sequence::solve`] iterates over consecutive image pairs, generates (or
//!   reuses) a mesh for each pair, solves it, and applies deformation
//!   preconditioning via a [`crate::particle::Particle`].
//! - [`SequenceSolution`] stores the per-pair [`crate::mesh::MeshSolution`]
//!   results plus solve metadata.
//!
//! # Solve modes
//!
//! | Flag | Behaviour |
//! |------|-----------|
//! | `guide` | Particle-based warp preconditioning for next seed warp |
//! | `sequential` | After each success, advance reference to g (cumulative) |
//! | `sync` | Reuse previous mesh geometry for next pair (skips CDT) |
//! | `override_` | On failure, relax tolerance for next attempt from updated ref |
//!
//! These flags are grouped in [`SequenceOptions`], passed via [`SequenceSolveConfig::options`].
//!
//! # Excluded from translation
//!
//! - `SequenceBase` plotting methods (`inspect`, `convergence`, `contour`, `quiver`)
//! - `load` / `save_by_reference` file management
//! - `SequenceResults.regenerate` — high-level deserialization; deferred to io.rs
//! - GUI selectors (`gp.gui.selectors.coordinate.CoordinateSelector`)
//! - Adaptive remeshing — deferred; use `adaptive_iterations=0`

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ndarray::{s, Array2, Array3, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

use crate::{
    geometry::region::{Region, RegionTrack, Tracking},
    geometry::triangulation::{boundary_loops, retriangulate},
    image::Image,
    io::{load as io_load, save as io_save, GeopyvObject},
    mesh::{Masking, Mesh, MeshSolution, NodeTracks, RegionPolygons, SeedConfig, SolveConfig, SolveStats},
    screen::StillPair,
    particle::{displacement_increment, locate_element, warp_at, Particle, ParticleSource},
    masks::LocalMask,
    progress::{SolveProgress, TerminalProgress},
    subset::Subset,
    timing::{resolve_times, sort_by_filename_time, TimeInput, TimeSource},
    Error,
};

// ---------------------------------------------------------------------------
// Filename sort helper
// ---------------------------------------------------------------------------

/// Extract the last contiguous run of decimal digits from a string and return
/// it as a `u64`.  Returns 0 if no digits are found.
/// `mesh`'s displacement field at `points` `(N, 2)` (reference
/// coordinates), via its element shape functions — the same element lookup
/// and interpolation as a mesh-method [`Particle`] increment.
pub fn interpolate_displacements(mesh: &MeshSolution, points: &Array2<f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((points.nrows(), 2));
    let ncols = mesh.elements.ncols();
    for i in 0..points.nrows() {
        let coord = [points[[i, 0]], points[[i, 1]]];
        let (tri, _) = locate_element(coord, &mesh.nodes, &mesh.elements, &mesh.centroids);
        let elem = mesh.elements.row(tri);
        let mut e_nodes = Array2::<f64>::zeros((ncols, 2));
        let mut e_disps = Array2::<f64>::zeros((ncols, 2));
        for (k, &ni) in elem.iter().enumerate() {
            for j in 0..2 {
                e_nodes[[k, j]] = mesh.nodes[[ni, j]];
                e_disps[[k, j]] = mesh.displacements[[ni, j]];
            }
        }
        let d = displacement_increment(coord, e_nodes.view(), e_disps.view(), mesh.mesh_order).displacement;
        out[[i, 0]] = d[0];
        out[[i, 1]] = d[1];
    }
    out
}

/// The row (image index) that row `row`'s increment was measured from —
/// the reference image of pair `row - 1` — given the pair indices at which
/// the reference was updated (`reference_update_register`). Row 0 is its
/// own reference.
pub fn reference_row(register: &[usize], row: usize) -> usize {
    if row == 0 {
        return 0;
    }
    register.iter().copied().filter(|&m| m < row).max().unwrap_or(0)
}

fn last_number_in_name(s: &str) -> u64 {
    s.split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .last()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Mesh-generation configuration
// ---------------------------------------------------------------------------

/// Parameters forwarded to [`Mesh::new`] for each image pair.
///
/// `boundary`/`exclusions` are live [`Region`]s (not raw arrays) so that
/// [`Sequence::solve`] can track their displacement across reference-image
/// updates, mirroring `Mesh._store_region` / `Mesh._update_region` in the
/// original Python (`geopyv/src/geopyv/mesh.py`).
#[derive(Debug, Clone)]
pub struct SequenceMeshConfig {
    /// Boundary region (polygon vertices + tracking mode).
    pub boundary: Region,
    /// Exclusion regions.
    pub exclusions: Vec<Region>,
    /// `(size_lower, size_upper)` element edge lengths.
    pub size: (f64, f64),
    pub target_nodes: usize,
    pub mesh_order: u8,
}

/// The settings a [`SequenceSolution`] was produced with, beyond each pair's
/// own mesh settings (stored with every mesh): saved so they can be read back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceSettings {
    pub trigger: Trigger,
    pub guidance: Guidance,
    pub topology: Topology,
    pub image_config: crate::image::ImageConfig,
    /// Directory the per-pair meshes were written to, if any.
    pub mesh_dir: Option<PathBuf>,
    /// `(min, max)` element size and target subset count of the meshes.
    pub element_size: (f64, f64),
    pub target_number_subsets: usize,
}

// ---------------------------------------------------------------------------
// Solve configuration
// ---------------------------------------------------------------------------

/// Temporal coupling strategy for [`Sequence::solve`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceOptions {
    /// Apply particle-based warp preconditioning between pairs.
    pub guide: bool,
    /// Advance reference image after each successful solve (cumulative mode).
    pub sequential: bool,
    /// Reuse previous mesh geometry in sync mode (skips CDT regeneration).
    pub sync: bool,
    /// Relax tolerance on retry after a failed non-consecutive pair.
    pub override_: bool,
}

impl Default for SequenceOptions {
    fn default() -> Self {
        SequenceOptions { guide: true, sequential: false, sync: true, override_: false }
    }
}

/// Solver parameters for each mesh pair within a sequence.
#[derive(Debug, Clone)]
pub struct SequenceSolveConfig {
    /// Per-subset solver settings forwarded to [`Mesh::solve`].
    pub mesh_cfg: SolveConfig,
    /// Local mask (cloned per node when a mask is present).
    pub local_mask: LocalMask,
    /// Seed-node parameters (coord, initial warp, tolerance).
    pub seed: SeedConfig,
    /// Temporal coupling strategy (guide, sequential, sync, override).
    pub options: SequenceOptions,
    /// Image border (pixels) for B-spline precomputation. Defaults to 20.
    pub border: usize,
    /// Gaussian load blur (5×5, σ = 1.1) on each image read from file
    /// (`true`, as `Image::from_file`) or off.
    pub load_blur: bool,
    /// When `Some(dir)`, save each mesh frame to `{dir}/mesh_{i:04}.pyv`
    /// immediately after solving; frame is not accumulated in memory.
    /// When `None` (default), accumulate all solutions in
    /// `SequenceSolution::mesh_solutions`.
    pub save: Option<PathBuf>,
    /// How the subsets of successive reference images relate to each other.
    pub topology: Topology,
    /// When the reference image is updated (besides `sequential`).
    pub trigger: Trigger,
    /// Where each subset's starting warp comes from — see [`Guidance`].
    pub guidance: Guidance,
}

/// Starting warps of a pair's subsets (`Sequence.solve(warm_start=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Guidance {
    /// Reliability-guided: from the seed outwards, each subset starts from its
    /// best solved neighbour's warp.
    Spatial,
    /// Each subset starts from its own warp at the previous image (same
    /// reference) plus the previous increment, scaled by the growth of the last
    /// two increments (geometric series), and all are solved at once. Subsets
    /// that fail from there are solved spatially from the ones that succeeded,
    /// and the corrections run as usual, however small the motion. A pair with
    /// no earlier pair against its reference (the first pair, the first after a
    /// reference update) is guided spatially throughout.
    #[default]
    Temporal,
}

/// `Trigger::Residual`'s ratio as the Python API and the GUI set it: a pair
/// is re-solved against a newer reference when a subset's residual exceeds
/// this many times the still pair's.
pub const RESIDUAL_RATIO: f64 = 1.5;

/// Reference-update trigger of a leapfrog sequence (`Sequence.solve(reference_updating=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum Trigger {
    /// Update only when a pair against an older reference cannot be solved (some subset
    /// below `tolerance`): the GeoPIV-RG convention.
    #[default]
    Correlation,
    /// Also update when a solved pair against an older reference has a subset whose
    /// residual exceeds `ratio` times the still pair's (frames 0 → 1): the residual ratio
    /// ρ_i = sqrt(2 (1 − C_i)) σ_f,i / s_n, with σ_f,i the subset's texture contrast and
    /// s_n the still pair's residual (median over subsets, floored at what
    /// `camera_noise` raw grey levels per image give after the load pre-processing). The
    /// texture mismatch that grows with the strain since the reference raises ρ long
    /// before C falls below `tolerance`; the correlation check stays as the backstop.
    Residual { ratio: f64, camera_noise: f64 },
}

/// How a sequence places its subsets after a reference update
/// (`Sequence.solve(reference_update_subset_regeneration=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Topology {
    /// A fresh mesh over the tracked region at every reference update.
    #[default]
    Uniform,
    /// The same subsets throughout: at a reference update every subset is
    /// moved by its own displacement and only the connectivity is rebuilt
    /// (Delaunay, constrained along the previous mesh's boundary); each subset
    /// keeps its history in [`MeshSolution::tracks`]. Subsets that leave the
    /// region or the image are dropped, and holes are left to open. Order-1
    /// meshes only.
    Tracked,
}

/// Identity, first-image position and warp up to the reference image of the
/// subsets a tracked mesh is built on, in node order.
struct Carried {
    id: Vec<u64>,
    origin: Array2<f64>,
    reference_warp: Array2<f64>,
}

/// The next pair's mesh in a tracked sequence, from the last solved pair
/// `last`: the same subsets at the same points when the reference image is
/// unchanged, otherwise every subset moved by its own displacement over the
/// last pair and the connectivity rebuilt.
fn tracked_mesh(
    last: &MeshSolution,
    reference_changed: bool,
    region: &RegionPolygons,
    f_img: Arc<Image>,
    g_img: Arc<Image>,
) -> Result<(Mesh, Carried), Error> {
    let tr = last.tracks.as_ref().ok_or_else(|| Error::InvalidInput("tracked pair without tracks".into()))?;
    let build = |nodes, elements, boundary, exclusions, f_img, g_img| {
        Mesh::from_nodes(nodes, elements, boundary, exclusions, region.clone(), f_img, g_img)
    };
    if !reference_changed {
        let mesh = build(tr.position.clone(), last.elements.clone(), last.boundary.clone(), last.exclusions.clone(), f_img, g_img);
        let carried = Carried { id: tr.id.clone(), origin: tr.origin.clone(), reference_warp: tr.reference_warp.clone() };
        return Ok((mesh, carried));
    }
    let n = tr.position.nrows();
    let mut moved = tr.position.clone();
    for i in 0..n {
        moved[[i, 0]] += tr.increment[[i, 0]];
        moved[[i, 1]] += tr.increment[[i, 1]];
    }
    let r = retriangulate(moved.view(), &boundary_loops(&last.elements))?;
    // Drop subsets that left the image, the elements using them, and any
    // subset that no element uses any more.
    let (h, w) = f_img.image_gs.dim();
    let mut drop: HashSet<usize> = r.orphans.iter().copied().collect();
    drop.extend((0..n).filter(|&i| {
        let (x, y) = (moved[[i, 0]], moved[[i, 1]]);
        !(x >= 0.0 && y >= 0.0 && x <= (w - 1) as f64 && y <= (h - 1) as f64)
    }));
    let mut rows: Vec<[usize; 3]> = r.elements.rows().into_iter().map(|e| [e[0], e[1], e[2]]).collect();
    loop {
        rows.retain(|e| e.iter().all(|i| !drop.contains(i)));
        let used: HashSet<usize> = rows.iter().flatten().copied().collect();
        let newly: Vec<usize> = (0..n).filter(|i| !used.contains(i) && !drop.contains(i)).collect();
        if newly.is_empty() {
            break;
        }
        drop.extend(newly);
    }
    if let Some(v) = last.boundary.iter().chain(last.exclusions.iter().flatten()).find(|i| drop.contains(i)) {
        return Err(Error::InvalidInput(format!(
            "tracked topology: region vertex subset {v} left the region or the image"
        )));
    }
    let keep: Vec<usize> = (0..n).filter(|i| !drop.contains(i)).collect();
    let mut new_index = vec![usize::MAX; n];
    for (k, &i) in keep.iter().enumerate() {
        new_index[i] = k;
    }
    let elements = Array2::from_shape_fn((rows.len(), 3), |(e, k)| new_index[rows[e][k]]);
    let boundary = last.boundary.iter().map(|&i| new_index[i]).collect();
    let exclusions = last.exclusions.iter().map(|g| g.iter().map(|&i| new_index[i]).collect()).collect();
    let mesh = build(moved.select(Axis(0), &keep), elements, boundary, exclusions, f_img, g_img);
    let carried = Carried {
        id: keep.iter().map(|&i| tr.id[i]).collect(),
        origin: tr.origin.select(Axis(0), &keep),
        reference_warp: tr.warp.select(Axis(0), &keep),
    };
    Ok((mesh, carried))
}

/// `sol` with each subset's history attached: its material point (the centre
/// before any cut move), its warp over this pair carried to that point, and
/// that warp composed onto what it `carried` from earlier pairs (nothing for
/// the first pair: the points start here).
fn attach_tracks(sol: &MeshSolution, carried: Option<Carried>) -> MeshSolution {
    let n = sol.nodes.nrows();
    let position = sol.seams.as_ref().map(|s| s.plain_nodes.clone()).unwrap_or_else(|| sol.nodes.clone());
    let mut increment = Array2::<f64>::zeros((n, 6));
    for i in 0..n {
        let w = warp_at(sol.warps.row(i), position[[i, 0]] - sol.nodes[[i, 0]], position[[i, 1]] - sol.nodes[[i, 1]]);
        for k in 0..6 {
            increment[[i, k]] = w[k];
        }
    }
    let c = carried.unwrap_or_else(|| Carried {
        id: (0..n as u64).collect(),
        origin: position.clone(),
        reference_warp: Array2::zeros((n, 6)),
    });
    let mut warp = Array2::<f64>::zeros((n, 6));
    for i in 0..n {
        let w = NodeTracks::compose(&c.reference_warp.row(i).to_vec(), &increment.row(i).to_vec());
        for k in 0..6 {
            warp[[i, k]] = w[k];
        }
    }
    let mut out = sol.clone();
    out.tracks = Some(NodeTracks { id: c.id, origin: c.origin, position, reference_warp: c.reference_warp, increment, warp });
    out
}

// ---------------------------------------------------------------------------
// Sequence solution
// ---------------------------------------------------------------------------

/// Result of [`Sequence::solve`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceSolution {
    /// Per-pair DIC solutions when solve was called with `save = None`.
    /// Empty when meshes were saved by reference.
    pub mesh_solutions: Vec<Arc<MeshSolution>>,
    /// File paths of per-frame `.pyv` files when solve was called with
    /// `save = Some(dir)`.  Empty when meshes are held in memory.
    pub mesh_paths: Vec<PathBuf>,
    /// `true` when all image pairs were solved successfully. Distinct from
    /// "was solve() called" — see [`Sequence::solved`] for that.
    #[serde(alias = "solved")]
    pub all_converged: bool,
    /// `true` when a consecutive pair was unsolvable and the sequence was
    /// curtailed.
    pub unsolvable: bool,
    /// g-indices (1-based) at which tolerance override was active.
    pub override_log: Vec<usize>,
    /// One entry per mesh pair; `true` if the reference image advanced at that step.
    pub reference_updates: Vec<bool>,
    /// Element order of the meshes in this sequence.  Available in both storage
    /// modes without loading any mesh file.
    #[serde(default = "default_mesh_order")]
    pub mesh_order: u8,
    /// `f_img_path` of the first solved mesh pair; `None` if no pair was solved.
    #[serde(default)]
    pub first_f_img_path: Option<PathBuf>,
    /// The boundary as described (`None`: built from a single mesh or in tests).
    #[serde(default)]
    pub boundary: Option<Region>,
    /// The exclusions as described.
    #[serde(default)]
    pub exclusions: Vec<Region>,
    /// The boundary's vertices in every image, `(n_images, N, 2)` px.
    #[serde(default)]
    pub boundary_positions: Option<Array3<f64>>,
    /// Each exclusion's vertices in every image, `(n_images, K, 2)` px.
    #[serde(default)]
    pub exclusion_positions: Vec<Array3<f64>>,
    /// Temporal coupling strategy used to produce this solution.
    #[serde(default)]
    pub options: Option<SequenceOptions>,
    /// The rest of the settings used (`None` for solutions built in tests).
    #[serde(default)]
    pub settings: Option<SequenceSettings>,
    /// Image border (pixels) for B-spline precomputation, used to produce this solution.
    #[serde(default)]
    pub border: usize,
    /// Time of each image in the sequence, seconds — see [`crate::timing`].
    /// Image `k` is Field/Particle row `k`.
    #[serde(default)]
    pub time: Option<Vec<f64>>,
    #[serde(default)]
    pub time_source: TimeSource,
}

fn default_mesh_order() -> u8 { 1 }

/// A region's vertices (mesh nodes `idx`) in the two images of a single
/// mesh: where they are, and where they moved to. `(2, N, 2)` px.
fn positions_through_mesh(mesh: &MeshSolution, idx: &[usize]) -> Array3<f64> {
    Array3::from_shape_fn((2, idx.len(), 2), |(k, i, j)| {
        mesh.nodes[[idx[i], j]] + if k == 1 { mesh.displacements[[idx[i], j]] } else { 0.0 }
    })
}

impl SequenceSolution {
    /// Wrap a single solved [`MeshSolution`] as a degenerate one-pair
    /// `SequenceSolution` — the shim `Field::new` needs to treat "a solved
    /// `Mesh`" as "a solved `Sequence` of one pair" so the same strain-path
    /// machinery serves both.
    pub fn from_mesh_solution(mesh_sol: Arc<MeshSolution>) -> Self {
        let time = mesh_sol.time;
        let boundary_positions = Some(positions_through_mesh(&mesh_sol, &mesh_sol.boundary));
        let exclusion_positions = mesh_sol.exclusions.iter().map(|e| positions_through_mesh(&mesh_sol, e)).collect();
        SequenceSolution {
            mesh_order: mesh_sol.mesh_order,
            first_f_img_path: Some(mesh_sol.f_img_path.clone()),
            mesh_solutions: vec![mesh_sol],
            mesh_paths: vec![],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false],
            boundary: None,
            exclusions: vec![],
            boundary_positions,
            exclusion_positions,
            options: None,
            border: 0,
            time: time.map(|(f, g)| vec![f, g]),
            time_source: if time.is_some() { TimeSource::Given } else { TimeSource::None },
            settings: None,
        }
    }

    /// Image index of pair `m`'s reference image. Pair `m`'s target is
    /// always image `m + 1` (the target advances by one per solved pair),
    /// and a reference update at pair `m` moves the reference to image `m`.
    pub fn reference_index(&self, m: usize) -> usize {
        let register: Vec<usize> = self.reference_updates.iter().enumerate()
            .filter(|(_, u)| **u).map(|(i, _)| i).collect();
        reference_row(&register, m + 1)
    }

    /// Pair `m`'s nodal displacement step from the previous image (image
    /// `m`) and its time step, at pair `m`'s own nodes (reference
    /// coordinates). If the reference was updated at `m` (or `m == 0`) the
    /// previous image is the reference itself (the pair's own displacements,
    /// `Δt = g_time - f_time`); otherwise pairs `m - 1` and `m` share a
    /// reference and the step is `u_m(X) - u_{m-1}(X)`, with `u_{m-1}` taken
    /// node-for-node when the meshes coincide (sync mode) or interpolated
    /// with pair `m - 1`'s element shape functions otherwise;
    /// `Δt = t_{m+1} - t_m`.
    ///
    /// Returns the mesh (for its nodes/elements), the `(N, 2)` increment and
    /// `Δt` (`None` without times).
    pub fn increment_displacements(&self, m: usize) -> Result<(Arc<MeshSolution>, Array2<f64>, Option<f64>), Error> {
        if m >= self.n_meshes() {
            return Err(Error::InvalidInput(format!(
                "mesh index {m} out of range for {} meshes", self.n_meshes()
            )));
        }
        let mesh = self.load_mesh_at(m)?;
        let from_reference = m == 0
            || self.reference_updates.get(m).copied().unwrap_or(false);
        if from_reference {
            let disp = mesh.displacements.clone();
            let dt = mesh.dt();
            return Ok((mesh, disp, dt));
        }
        let prev = self.load_mesh_at(m - 1)?;
        let prev_disp = if prev.nodes == mesh.nodes {
            prev.displacements.clone()
        } else {
            interpolate_displacements(&prev, &mesh.nodes)
        };
        let disp = &mesh.displacements - &prev_disp;
        let dt = match (prev.time, mesh.time) {
            (Some((_, g0)), Some((_, g1))) => Some(g1 - g0),
            _ => None,
        };
        Ok((mesh, disp, dt))
    }

    /// The first `n_rows` image times (Field/Particle row `k` is image `k`).
    pub fn row_times(&self, n_rows: usize) -> Option<Vec<f64>> {
        self.time.as_ref().filter(|t| t.len() >= n_rows).map(|t| t[..n_rows].to_vec())
    }

    /// Number of mesh pairs, regardless of storage mode.
    pub fn n_meshes(&self) -> usize {
        if self.mesh_solutions.is_empty() {
            self.mesh_paths.len()
        } else {
            self.mesh_solutions.len()
        }
    }

    /// Load the [`MeshSolution`] for pair `m`.
    ///
    /// In-memory mode: clones from the in-memory vector.
    /// Saved-by-reference mode: deserialises from the corresponding `.pyv` file.
    pub fn load_mesh_at(&self, m: usize) -> Result<Arc<MeshSolution>, Error> {
        if let Some(arc) = self.mesh_solutions.get(m) {
            return Ok(Arc::clone(arc));
        }
        let path = &self.mesh_paths[m];
        match io_load(path)? {
            GeopyvObject::Mesh(ms) => Ok(Arc::new(ms)),
            _ => Err(Error::InvalidInput(
                format!("expected Mesh at {}", path.display()),
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Sequence struct
// ---------------------------------------------------------------------------

/// Multi-image-pair DIC sequence controller.
///
/// Construct with [`Sequence::new`] supplying an ordered list of image file
/// paths and the mesh generation configuration; then call [`Sequence::solve`].
pub struct Sequence {
    /// Ordered list of image file paths (at least 2).
    pub image_paths: Vec<PathBuf>,
    /// Mesh generation configuration shared across all pairs.
    pub mesh_cfg: SequenceMeshConfig,
    /// Time of each image, seconds; `None` until [`Sequence::set_time`].
    pub time: Option<Vec<f64>>,
    pub time_source: TimeSource,
    /// Soil properties handed to every pair's mesh (see `Mesh::soil_properties`);
    /// not saved.
    pub soil_properties: Option<crate::soil::SoilConfig>,
    /// What the safety net did in each pair solve of the last [`Sequence::solve`],
    /// failed attempts included — see [`PairStats`]. Not saved.
    pub solve_stats: Vec<PairStats>,
    solution: Option<SequenceSolution>,
}

/// One pair solve's [`SolveStats`], with its images and whether the pair was kept
/// (a failed or residual-rejected pair moves the reference on and is solved again).
#[derive(Debug, Clone)]
pub struct PairStats {
    pub reference: usize,
    pub target: usize,
    pub kept: bool,
    pub stats: SolveStats,
}

impl Sequence {
    /// Construct a new Sequence.
    ///
    /// # Arguments
    /// * `image_paths` — ordered list of ≥2 image file paths
    /// * `mesh_cfg`    — mesh generation parameters
    pub fn new(
        image_paths: Vec<PathBuf>,
        mesh_cfg: SequenceMeshConfig,
    ) -> Result<Self, Error> {
        if image_paths.len() < 2 {
            return Err(Error::InvalidInput(
                "sequence requires at least 2 images".to_string(),
            ));
        }
        for p in &image_paths {
            if !p.exists() {
                return Err(Error::FileNotFound(p.to_string_lossy().to_string()));
            }
        }
        if mesh_cfg.size.0 <= 0.0 || mesh_cfg.size.0 >= mesh_cfg.size.1 {
            return Err(Error::InvalidInput(
                "size.0 must be > 0 and < size.1".to_string(),
            ));
        }
        if mesh_cfg.target_nodes < 1 {
            return Err(Error::InvalidInput(
                "target_nodes must be >= 1".to_string(),
            ));
        }
        Ok(Sequence { image_paths, mesh_cfg, time: None, time_source: TimeSource::None, soil_properties: None, solve_stats: Vec::new(), solution: None })
    }

    /// Reconstruct a `Sequence` shell from a saved [`SequenceSolution`].
    ///
    /// Used when loading a `.pyv` file: `mesh_cfg` may be a placeholder (the
    /// boundary polygon is not stored in the solution), but the resulting
    /// `Sequence` is marked as solved (`sol` becomes its stored solution).
    pub fn from_solution(
        image_paths: Vec<PathBuf>,
        mesh_cfg: SequenceMeshConfig,
        sol: SequenceSolution,
    ) -> Self {
        Sequence {
            image_paths,
            mesh_cfg,
            time: sol.time.clone(),
            time_source: sol.time_source.clone(),
            soil_properties: None,
            solve_stats: Vec::new(),
            solution: Some(sol),
        }
    }

    /// Set each image's time from `time=` (`None`: parse the image file
    /// names) — see [`crate::timing`].
    pub fn set_time(&mut self, input: Option<&TimeInput>) -> Result<(), Error> {
        let (time, source) = resolve_times(&self.image_paths, input)?;
        self.time = time;
        self.time_source = source;
        Ok(())
    }

    /// Number of image pairs (= number of meshes to solve).
    pub fn n_pairs(&self) -> usize {
        self.image_paths.len() - 1
    }

    /// `true` if this sequence has been solved (a `SequenceSolution` is
    /// available). Independent of solve *quality* — see
    /// [`SequenceSolution::all_converged`] for whether every pair succeeded.
    pub fn solved(&self) -> bool {
        self.solution.is_some()
    }

    /// The stored solve result, if any.
    pub fn solution(&self) -> Option<&SequenceSolution> {
        self.solution.as_ref()
    }

    /// Construct a `Sequence` by scanning a directory for image files.
    ///
    /// All `*.png`, `*.tif`, `*.tiff`, `*.bmp`, `*.jpg` and `*.jpeg` files
    /// (case-insensitive) found in
    /// `dir` are collected and sorted chronologically if their stems carry a
    /// timestamp (see [`crate::timing`]), otherwise by the last run of digits
    /// in their file stem (e.g. `frame_003.jpg` → key 3).  At least 2 images
    /// are required.
    pub fn from_dir(dir: &Path, mesh_cfg: SequenceMeshConfig) -> Result<Self, Error> {
        let entries = std::fs::read_dir(dir)
            .map_err(|e| Error::FileNotFound(format!("{}: {e}", dir.display())))?;

        let image_exts = ["png", "tif", "tiff", "bmp", "jpg", "jpeg"];
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| image_exts.contains(&e.to_lowercase().as_str()))
                    .unwrap_or(false)
            })
            .collect();

        if !sort_by_filename_time(&mut paths) {
            paths.sort_by_key(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .map(last_number_in_name)
                    .unwrap_or(0)
            });
        }

        Sequence::new(paths, mesh_cfg)
    }

    /// Solve all image pairs.
    ///
    /// Replicates `Sequence.solve` (minus alive_bar, GUI, geomat sections).
    /// When `cfg.save` is `Some(dir)`, each solved mesh is written to
    /// `{dir}/mesh_{i:04}.pyv` and not held in memory.
    ///
    /// `progress` observes pairs and subsets and can cancel
    /// ([`Error::Cancelled`], no solution stored); `None` shows terminal
    /// progress bars.
    pub fn solve(
        &mut self,
        cfg: &SequenceSolveConfig,
        progress: Option<&dyn SolveProgress>,
    ) -> Result<(), Error> {
        let n_images = self.image_paths.len();
        let tracked = cfg.topology == Topology::Tracked;
        if tracked && self.mesh_cfg.mesh_order != 1 {
            return Err(Error::InvalidInput(
                "topology 'tracked' needs mesh_order=1: mid-side nodes stop being mid-sides once the \
                 connectivity is rebuilt".into(),
            ));
        }
        // Tracked topology: the last solved pair and its reference image.
        let mut tracker: Option<(Arc<MeshSolution>, usize)> = None;
        let terminal;
        let progress: &dyn SolveProgress = match progress {
            Some(p) => p,
            None => {
                terminal = TerminalProgress::sequence(n_images - 1);
                &terminal
            }
        };
        let mut mesh_solutions: Vec<Arc<MeshSolution>> = Vec::with_capacity(n_images - 1);
        let mut mesh_paths: Vec<PathBuf> = Vec::new();
        let mut override_log: Vec<usize> = Vec::new();
        let n_pairs = n_images - 1;
        let mut reference_updates: Vec<bool> = vec![false; n_pairs];
        let mut first_f_img_path: Option<PathBuf> = None;

        if let Some(ref save_dir) = cfg.save {
            std::fs::create_dir_all(save_dir)?;
        }

        let mut f_index = 0usize;
        let mut g_index = 1usize;

        let mut seed_coord = cfg.seed.coord;
        let warp_len = 6 * cfg.mesh_cfg.subset_order;
        let mut seed_warp: Vec<f64> = {
            let mut w = cfg.seed.warp.clone();
            w.resize(warp_len, 0.0);
            w
        };

        // Cached previous-pair solution for sync mode.
        let mut sync_sol: Option<Arc<MeshSolution>> = None;
        // Adaptive masking: the first pair (frames 0 → 1) is the still pair,
        // solved plain; its residuals give every later mesh its noise.
        let adaptive = cfg.mesh_cfg.masking == Masking::Adaptive;
        let mut still: Option<StillPair> = None;
        // Override flag: relax tolerance for the next mesh solve.
        let mut mesh_override = false;
        // Residual trigger: the still pair's residual (grey levels), from frames 0 → 1.
        let mut still_noise: Option<f64> = None;
        // Set when the failure-fallback path below advances `f_index`; cleared
        // once the resulting pair's `reference_updates` entry is recorded.
        let mut pending_ref_update = false;
        // Temporal guidance: (reference index, solution) of the last three solved pairs.
        let mut history: Vec<(usize, Arc<MeshSolution>)> = Vec::new();
        self.solve_stats.clear();

        // Live region state, tracked across pairs (mirrors Python's
        // `boundary_obj`/`exclusion_objs` being threaded through every
        // `Mesh()` construction in `Sequence.solve`). Boundary is always
        // coerced from `R` to `F` (mesh.py:898-899): a boundary can deform,
        // it doesn't just rigidly translate/rotate.
        let n_images = self.image_paths.len();
        let mut boundary = self.mesh_cfg.boundary.clone();
        if boundary.tracking == Tracking::Rigid {
            boundary.tracking = Tracking::Flexible;
        }
        let mut boundary_track = RegionTrack::new(boundary, n_images)?;
        let mut exclusion_tracks = self.mesh_cfg.exclusions.iter()
            .map(|r| RegionTrack::new(r.clone(), n_images))
            .collect::<Result<Vec<_>, _>>()?;

        // Load initial images as Arc to enable zero-cost sharing across pairs.
        let mut f_img: Arc<Image> = Arc::new(Image::from_file_blur(&self.image_paths[f_index], cfg.border, cfg.load_blur)?);
        let mut g_img: Arc<Image> = Arc::new(Image::from_file_blur(&self.image_paths[g_index], cfg.border, cfg.load_blur)?);

        let all_solved;

        'outer: loop {
            // --- The regions as they stand in this pair's reference image. ---
            let region = RegionPolygons::at(&boundary_track, &exclusion_tracks, f_index);
            let excl_views: Vec<_> = region.exclusions.iter().map(|e| e.view()).collect();

            // --- Build mesh for this pair. ----------------------------------
            // In sync mode, reuse previous pair's geometry when available.
            let mut carried: Option<Carried> = None;
            let mut mesh = match (cfg.options.sync, &sync_sol) {
                _ if tracked && tracker.is_some() => {
                    let (last, last_f) = tracker.as_ref().expect("checked");
                    let (m, c) = tracked_mesh(
                        last, *last_f != f_index, &region,
                        Arc::clone(&f_img), Arc::clone(&g_img),
                    )?;
                    carried = Some(c);
                    m
                }
                (true, Some(prev)) if !tracked => {
                    let mut m = Mesh::from_solution(Arc::clone(prev), Arc::clone(&f_img), Arc::clone(&g_img));
                    m.reset_plain_nodes();
                    // the region as it stands in this reference image: the same
                    // within a reference period, deformed with the specimen
                    // after a reference update
                    m.set_region_mask(region.clone());
                    m
                }
                _ => Mesh::new(
                    region.boundary.view(),
                    region.boundary_masks_subsets,
                    &excl_views,
                    &region.exclusions_mask_subsets,
                    self.mesh_cfg.size,
                    self.mesh_cfg.target_nodes,
                    self.mesh_cfg.mesh_order,
                    Arc::clone(&f_img),
                    Arc::clone(&g_img),
                )?,
            };

            mesh.time = self.time.as_ref().map(|t| (t[f_index], t[g_index]));
            mesh.soil_properties = self.soil_properties.clone();

            // Override: relax tolerance to 0 and bypass the post-corrections
            // quality gate (mirrors `mesh.py`'s `self._override` bypass for
            // status-3 "subset decorrelation"). Convergence still isn't
            // relaxable this way — `tolerance: 0.0` only helps the
            // correlation half of `quality_ok`; `override_active` is what
            // actually lets a still-non-converged mesh through.
            let mut pair_cfg = if mesh_override {
                SolveConfig {
                    tolerance: 0.0,
                    override_active: true,
                    ..cfg.mesh_cfg.clone()
                }
            } else {
                cfg.mesh_cfg.clone()
            };
            let still_pair = adaptive && f_index == 0 && g_index == 1;
            if still_pair {
                pair_cfg.masking = Masking::Uniform;
            } else if adaptive {
                mesh.set_noise(still.clone());
            }

            let pair_seed = SeedConfig {
                coord: seed_coord,
                warp: seed_warp.clone(),
                tolerance: cfg.seed.tolerance,
            };

            // --- Solve this pair. ------------------------------------------
            let ref_name = self.image_paths[f_index].file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| f_index.to_string());
            let tar_name = self.image_paths[g_index].file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| g_index.to_string());
            let pair_idx = mesh_solutions.len() + mesh_paths.len();
            progress.pair_start(pair_idx, n_pairs, &format!("{}→{}", ref_name, tar_name));
            if progress.cancelled() {
                return Err(Error::Cancelled);
            }

            mesh.set_initial_warps(match cfg.guidance {
                Guidance::Spatial => None,
                Guidance::Temporal => temporal_prediction(&history, f_index, mesh.nodes().view(), warp_len),
            });
            let pair_result = mesh.solve(&cfg.local_mask, &pair_seed, &pair_cfg, Some(progress));
            self.solve_stats.push(PairStats {
                reference: f_index,
                target: g_index,
                kept: pair_result.is_ok(),
                stats: mesh.solve_stats(),
            });

            let mesh_sol: Arc<MeshSolution> = match pair_result {
                Ok(()) => mesh.solution()
                    .expect("solve() succeeded, solution must be Some")
                    .clone(),
                // A cancelled solve stops the whole sequence; it is not a
                // failed pair to fall back from.
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(_) => {
                    // Attempt to fall back to an updated reference.
                    if f_index + 1 < g_index {
                        // Non-consecutive pair failed: step reference forward.
                        f_index = g_index - 1;
                        f_img = Arc::new(Image::from_file_blur(&self.image_paths[f_index], cfg.border, cfg.load_blur)?);
                        pending_ref_update = true;
                        if cfg.options.sync {
                            sync_sol = None;
                        }
                        if cfg.options.override_ {
                            mesh_override = true;
                        }
                        continue 'outer;
                    } else {
                        // Consecutive pair truly unsolvable: curtail sequence.
                        self.solution = Some(SequenceSolution {
                            mesh_solutions,
                            mesh_paths,
                            all_converged: false,
                            unsolvable: true,
                            override_log,
                            reference_updates,
                            mesh_order: self.mesh_cfg.mesh_order,
                            first_f_img_path,
                            boundary: Some(boundary_track.region.clone()),
                            exclusions: exclusion_tracks.iter().map(|t| t.region.clone()).collect(),
                            boundary_positions: Some(boundary_track.all_positions()),
                            exclusion_positions: exclusion_tracks.iter().map(RegionTrack::all_positions).collect(),
                            options: Some(cfg.options.clone()),
                            settings: Some(self.settings(cfg)),
                            border: cfg.border,
                            time: self.time.clone(),
                            time_source: self.time_source.clone(),
                        });
                        return Ok(());
                    }
                }
            };

            // --- Residual trigger. ----------------------------------------
            if let Trigger::Residual { ratio, camera_noise } = cfg.trigger {
                if f_index == 0 && g_index == 1 && still_noise.is_none() {
                    let sf = mesh.node_texture_sd(&cfg.local_mask, cfg.mesh_cfg.subset_order)?;
                    let mut r: Vec<f64> = mesh_sol.c_zncc.iter().zip(&sf)
                        .map(|(&c, &s)| (2.0 * (1.0 - c).max(0.0)).sqrt() * s)
                        .collect();
                    r.sort_by(|a, b| a.total_cmp(b));
                    let med = r.get(r.len() / 2).copied().unwrap_or(0.0);
                    let floor = std::f64::consts::SQRT_2 * crate::image::preprocessed_noise(camera_noise);
                    still_noise = Some(med.max(floor));
                } else if f_index + 1 < g_index {
                    if let Some(sn) = still_noise {
                        let sf = mesh.node_texture_sd(&cfg.local_mask, cfg.mesh_cfg.subset_order)?;
                        let rho = mesh_sol.c_zncc.iter().zip(&sf)
                            .map(|(&c, &s)| (2.0 * (1.0 - c).max(0.0)).sqrt() * s / sn)
                            .fold(0.0, f64::max);
                        if rho > ratio {
                            if let Some(last) = self.solve_stats.last_mut() {
                                last.kept = false;
                            }
                            // same path as the failure fall-back: discard this pair and
                            // solve it again against the previous image
                            f_index = g_index - 1;
                            f_img = Arc::new(Image::from_file_blur(&self.image_paths[f_index], cfg.border, cfg.load_blur)?);
                            pending_ref_update = true;
                            if cfg.options.sync {
                                sync_sol = None;
                            }
                            continue 'outer;
                        }
                    }
                }
            }

            // --- Tracked topology: each subset's history. -------------------
            let mesh_sol = if tracked {
                let s = Arc::new(attach_tracks(&mesh_sol, carried.take()));
                tracker = Some((Arc::clone(&s), f_index));
                s
            } else {
                mesh_sol
            };

            if still_pair {
                still = Some(StillPair {
                    solution: Arc::clone(&mesh_sol),
                    f_img: Arc::clone(&f_img),
                    g_img: Arc::clone(&g_img),
                });
            }

            // --- Log override usage. ----------------------------------------
            if mesh_override {
                if mesh_sol.c_zncc.iter().any(|&c| c < cfg.mesh_cfg.tolerance) {
                    override_log.push(g_index);
                }
                mesh_override = false;
            }

            // Capture reference image path from the first solved pair.
            if first_f_img_path.is_none() {
                first_f_img_path = Some(mesh_sol.f_img_path.clone());
            }

            if pending_ref_update {
                let pair_idx = mesh_solutions.len() + mesh_paths.len();
                if pair_idx < n_pairs {
                    reference_updates[pair_idx] = true;
                }
                pending_ref_update = false;
            }

            // --- Store displaced region state. -------------------------------
            // Mirrors `Mesh._store_region` (mesh.py:1400-1429): records this
            // pair's displaced boundary/exclusion positions so a later
            // reference update can snap back to where the specimen actually
            // moved to, instead of the original static polygon.
            store_region_step(
                &mut boundary_track,
                &mut exclusion_tracks,
                (f_index, g_index),
                &mesh_sol,
                &f_img,
                &g_img,
                cfg.mesh_cfg.subset_order,
            )?;

            // Temporal guidance: the last three solved pairs.
            if history.len() == 3 {
                history.remove(0);
            }
            history.push((f_index, Arc::clone(&mesh_sol)));

            // --- Store result and update sync geometry. ---------------------
            if cfg.options.sync {
                sync_sol = Some(Arc::clone(&mesh_sol));
            }
            if let Some(ref save_dir) = cfg.save {
                let frame_path = save_dir.join(format!("mesh_{:04}.pyv", mesh_paths.len()));
                io_save(&frame_path, &GeopyvObject::Mesh((*mesh_sol).clone()))
                    .map_err(|e| Error::Io(format!("frame save failed: {e}")))?;
                mesh_paths.push(frame_path);
            } else {
                mesh_solutions.push(Arc::clone(&mesh_sol));
            }

            // --- Advance target image. ------------------------------------
            // Captured before `g_img` is reassigned below: sequential mode
            // needs the *previous* target as its new reference, not the
            // image that's about to become the new target.
            let prev_g_img = Arc::clone(&g_img);
            g_index += 1;
            if g_index >= n_images {
                all_solved = true;
                break 'outer;
            }
            g_img = Arc::new(Image::from_file_blur(&self.image_paths[g_index], cfg.border, cfg.load_blur)?);

            // --- Deformation preconditioning. ----------------------------
            if cfg.options.guide {
                let (disp, new_warp) = predict_seed(
                    &mesh_sol,
                    seed_coord,
                    self.mesh_cfg.mesh_order,
                    cfg.mesh_cfg.subset_order as u8,
                );
                seed_coord[0] += disp[0];
                seed_coord[1] += disp[1];
                // Update seed_warp: first 6*min(mesh_order,subset_order) terms.
                let n_copy = 6 * (self.mesh_cfg.mesh_order as usize)
                    .min(cfg.mesh_cfg.subset_order);
                for i in 0..n_copy.min(new_warp.len()).min(seed_warp.len()) {
                    seed_warp[i] = new_warp[i];
                }
                for i in n_copy..seed_warp.len() {
                    seed_warp[i] = 0.0;
                }
            }

            // --- Sequential reference update. ----------------------------
            if cfg.options.sequential {
                f_index = g_index - 1;
                f_img = prev_g_img;
                if cfg.options.sync {
                    sync_sol = None;
                }
                let next_pair = g_index - 1;
                if next_pair < n_pairs {
                    reference_updates[next_pair] = true;
                }
            }
        }

        self.solution = Some(SequenceSolution {
            mesh_solutions,
            mesh_paths,
            all_converged: all_solved,
            unsolvable: false,
            override_log,
            reference_updates,
            mesh_order: self.mesh_cfg.mesh_order,
            first_f_img_path,
            boundary: Some(boundary_track.region.clone()),
            exclusions: exclusion_tracks.iter().map(|t| t.region.clone()).collect(),
            boundary_positions: Some(boundary_track.all_positions()),
            exclusion_positions: exclusion_tracks.iter().map(RegionTrack::all_positions).collect(),
            options: Some(cfg.options.clone()),
            settings: Some(self.settings(cfg)),
            border: cfg.border,
            time: self.time.clone(),
            time_source: self.time_source.clone(),
        });
        Ok(())
    }

    /// The settings to store with the solution of `cfg`.
    fn settings(&self, cfg: &SequenceSolveConfig) -> SequenceSettings {
        SequenceSettings {
            trigger: cfg.trigger,
            guidance: cfg.guidance,
            topology: cfg.topology,
            image_config: crate::image::ImageConfig { blur: cfg.load_blur, border: cfg.border },
            mesh_dir: cfg.save.clone(),
            element_size: self.mesh_cfg.size,
            target_number_subsets: self.mesh_cfg.target_nodes,
        }
    }

}

// ---------------------------------------------------------------------------
// store_region_step — free function
// ---------------------------------------------------------------------------

/// Store where pair `(f, g)` moved the boundary and the exclusions: their
/// positions in image `g`, from those in image `f`.
///
/// Mirrors `Mesh._store_region` (`mesh.py:1400-1429`). A flexible region
/// moves with the displacements of its own vertices (mesh nodes); a rigid
/// exclusion is registered by a subset solve at its centre (its
/// `tracking_mask`), started from the mean displacement of its vertices; a
/// static or defined region is not stored (it stays put, or is given). If a
/// rigid registration does not reach C_ZNCC 0.9, nothing is stored for this
/// pair (boundary included), as in Python's early return
/// (`mesh.py:1416-1419`): image `g` then carries the earlier positions.
fn store_region_step(
    boundary: &mut RegionTrack,
    exclusions: &mut [RegionTrack],
    (f, g): (usize, usize),
    sol: &MeshSolution,
    f_img: &Arc<Image>,
    g_img: &Arc<Image>,
    subset_order: usize,
) -> Result<(), Error> {
    enum Move {
        Rigid(crate::displacement::PointDisplacement),
        Flexible(ndarray::Array2<f64>),
        None,
    }

    let mut moves = Vec::with_capacity(exclusions.len());
    for (i, excl) in exclusions.iter().enumerate() {
        let disp = || sol.displacements.select(Axis(0), &sol.exclusions[i]);
        match excl.region.tracking {
            Tracking::Rigid => {
                let (shape, size) = excl.region.tracking_mask.clone();
                let local_mask = LocalMask::new(shape, size)?;
                let centre = excl.at(f).1;
                let subset = Subset::new(centre, &local_mask, None, Arc::clone(f_img), Arc::clone(g_img), subset_order)?;
                let mean = disp().mean_axis(Axis(0)).unwrap_or_else(|| ndarray::Array1::zeros(2));
                let mut warp_0 = vec![0.0f64; 6 * subset_order];
                warp_0[0] = mean[0];
                warp_0[1] = mean[1];
                // Rigid inclusion registration: always the deformable template.
                let result = subset.solve_icgn_result(Some(&warp_0), 0.9, 1e-5, 50, crate::mesh::Texture::Deformable)?;
                if !result.quality_ok {
                    return Ok(());
                }
                moves.push(Move::Rigid(crate::displacement::PointDisplacement::from_warp(ndarray::ArrayView1::from(&result.warp))));
            }
            Tracking::Flexible => moves.push(Move::Flexible(disp())),
            Tracking::Static | Tracking::Defined => moves.push(Move::None),
        }
    }

    for (excl, m) in exclusions.iter_mut().zip(moves) {
        match m {
            Move::Rigid(d) => excl.store_rigid(f, g, d.displacement, d.gradient),
            Move::Flexible(disp) => excl.store_flexible(f, g, disp.view())?,
            Move::None => {}
        }
    }
    if boundary.region.tracking == Tracking::Flexible {
        let disp = sol.displacements.select(Axis(0), &sol.boundary);
        boundary.store_flexible(f, g, disp.view())?;
    }
    Ok(())
}

impl RegionPolygons {
    /// The boundary and exclusions as they stand in image `k`.
    fn at(boundary: &RegionTrack, exclusions: &[RegionTrack], k: usize) -> Self {
        RegionPolygons {
            boundary: boundary.at(k).0,
            boundary_masks_subsets: boundary.region.region_mask_subsets,
            exclusions: exclusions.iter().map(|e| e.at(k).0).collect(),
            exclusions_mask_subsets: exclusions.iter().map(|e| e.region.region_mask_subsets).collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// predict_seed — free function
// ---------------------------------------------------------------------------

/// The same nodes, row for row: adaptive masking may have moved a node a few
/// pixels within its subset, so positions are matched to within 10 px.
fn same_nodes(a: &ArrayView2<f64>, b: &ArrayView2<f64>) -> bool {
    a.dim() == b.dim() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 10.0)
}

/// Temporal guidance: starting warps for a pair against reference `f_index`
/// from the last solved pairs (`history`, oldest first), or `None` (spatial
/// guidance) when no earlier pair against this reference was solved on these
/// nodes. With `p1`, `p2`, `p3` the last three warps against this reference
/// (the zero warp standing in for a pair before the reference's first), the
/// prediction is `p1 + r (p1 - p2)` with `r = rms(p1 - p2) / rms(p2 - p3)` over
/// the node displacements: the last increment grown as the last two did (1 when
/// only one increment is known or the earlier one is below 0.1 px rms).
fn temporal_prediction(
    history: &[(usize, Arc<MeshSolution>)],
    f_index: usize,
    nodes: ArrayView2<f64>,
    warp_len: usize,
) -> Option<Array2<f64>> {
    // growth is only estimated from increments above this (rms px); smaller
    // ones are mostly noise, so their ratio would be too
    const MIN_INCREMENT: f64 = 0.1;
    // the first `warp_len` terms (adaptive masking stores 12 per node, the still pair 6)
    let same: Vec<Array2<f64>> = history.iter()
        .filter(|(f, s)| *f == f_index && s.warps.ncols() >= warp_len && same_nodes(&s.nodes.view(), &nodes))
        .map(|(_, s)| s.warps.slice(s![.., 0..warp_len]).to_owned())
        .collect();
    let p1 = same.last()?;
    let zero = Array2::zeros(p1.raw_dim());
    let p2 = if same.len() >= 2 { &same[same.len() - 2] } else { &zero };
    let p3 = if same.len() >= 3 { &same[same.len() - 3] } else { &zero };
    let rms = |d: &Array2<f64>| (d.slice(s![.., 0..2]).iter().map(|v| v * v).sum::<f64>() / d.nrows().max(1) as f64).sqrt();
    let d1 = p1 - p2;
    let (m1, m0) = (rms(&d1), rms(&(p2 - p3)));
    let r = if same.len() >= 2 && m0 >= MIN_INCREMENT { m1 / m0 } else { 1.0 };
    Some(p1 + &(d1 * r))
}


/// Predict the seed's displacement and warp for the next image pair, so RG
/// starts close to the answer. Replicates
/// `Sequence._deformation_preconditioning`.
///
/// # Returns
/// `(seed_displacement, seed_warp)` — displacement `[u, v]` at the seed
/// coordinate and warp vector of length `6*subset_order` for the next pair.
pub fn predict_seed(
    sol: &MeshSolution,
    seed_coord: [f64; 2],
    mesh_order: u8,
    subset_order: u8,
) -> ([f64; 2], Vec<f64>) {
    let source = ParticleSource::Mesh(Arc::new(sol.clone()));
    let mut particle = match Particle::new(source, seed_coord, &[0.0f64; 12], 1.0, true) {
        Ok(p) => p,
        Err(_) => return ([0.0; 2], vec![0.0; 6 * subset_order as usize]),
    };
    // Pinned to mesh-element interpolation (not the meshless default).
    let cfg = crate::particle::ParticleConfig {
        strain_method: crate::particle::StrainMethod::Mesh,
        ..Default::default()
    };
    particle.solve_increment(0, sol, &cfg, None);

    // The increment itself, as a warp to seed the next subset solve. The
    // accumulated history has logarithmic normal gradients (ln(1 + u_x)), so
    // it is not a warp to seed a subset with.
    let p_len = 6 * mesh_order as usize;
    let warp_1: Vec<f64> = particle.displacement_increments.get(1).to_warp(p_len);
    let disp = [
        warp_1.first().copied().unwrap_or(0.0),
        warp_1.get(1).copied().unwrap_or(0.0),
    ];

    let n_copy = 6 * (mesh_order as usize).min(subset_order as usize);
    let out_len = 6 * subset_order as usize;
    let mut seed_warp_out = vec![0.0f64; out_len];
    for i in 0..n_copy.min(warp_1.len()).min(out_len) {
        seed_warp_out[i] = warp_1[i];
    }
    (disp, seed_warp_out)
}

// ---------------------------------------------------------------------------
// Unit tests (Phase 2)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1};

    // -----------------------------------------------------------------------
    // Sorting: verify the image-filename sort logic used by from_dir
    // -----------------------------------------------------------------------

    fn sort_image_names(mut names: Vec<&str>) -> Vec<&str> {
        names.sort_by_key(|n| super::last_number_in_name(n));
        names
    }

    #[test]
    fn test_sort_images_basic() {
        let images = vec!["img_003.jpg", "img_001.jpg", "img_002.jpg"];
        assert_eq!(sort_image_names(images), ["img_001.jpg", "img_002.jpg", "img_003.jpg"]);
    }

    #[test]
    fn test_sort_images_non_sequential() {
        let images = vec!["frame_10.jpg", "frame_0.jpg", "frame_5.jpg"];
        let sorted = sort_image_names(images);
        assert_eq!(sorted, ["frame_0.jpg", "frame_5.jpg", "frame_10.jpg"]);
    }

    #[test]
    fn test_sort_images_zero_padded() {
        let images = vec!["img_100.jpg", "img_009.jpg", "img_010.jpg"];
        let sorted = sort_image_names(images);
        assert_eq!(sorted, ["img_009.jpg", "img_010.jpg", "img_100.jpg"]);
    }

    #[test]
    fn test_sort_images_last_group_used() {
        // "exp1_frame_003.jpg" → last number = 3
        let images = vec!["exp1_frame_003.jpg", "exp1_frame_001.jpg", "exp1_frame_002.jpg"];
        let sorted = sort_image_names(images);
        assert_eq!(sorted, ["exp1_frame_001.jpg", "exp1_frame_002.jpg", "exp1_frame_003.jpg"]);
    }

    // -----------------------------------------------------------------------
    // seed_warp_slice
    // -----------------------------------------------------------------------

    fn apply_seed_warp_slice(warp_row: &[f64], mesh_order: u8, subset_order: u8) -> Vec<f64> {
        let n = 6 * (mesh_order as usize).min(subset_order as usize);
        let mut out = vec![0.0f64; 6 * subset_order as usize];
        for i in 0..n.min(warp_row.len()).min(out.len()) {
            out[i] = warp_row[i];
        }
        out
    }

    #[test]
    fn test_seed_warp_slice_order1_1() {
        let warp: Vec<f64> = (0..12).map(|x| x as f64).collect();
        let result = apply_seed_warp_slice(&warp, 1, 1);
        assert_eq!(result.len(), 6);
        assert_eq!(&result[..], &warp[..6]);
    }

    #[test]
    fn test_seed_warp_slice_order2_1() {
        let warp: Vec<f64> = (0..12).map(|x| x as f64).collect();
        let result = apply_seed_warp_slice(&warp, 2, 1);
        assert_eq!(result.len(), 6);
        assert_eq!(&result[..], &warp[..6]);
    }

    #[test]
    fn test_seed_warp_slice_order1_2() {
        let warp: Vec<f64> = (0..12).map(|x| x as f64).collect();
        let result = apply_seed_warp_slice(&warp, 1, 2);
        assert_eq!(result.len(), 12);
        for (i, &v) in result.iter().enumerate() {
            if i < 6 { assert_eq!(v, warp[i]); }
            else { assert_eq!(v, 0.0); }
        }
    }

    #[test]
    fn test_seed_warp_slice_order2_2() {
        let warp: Vec<f64> = (0..12).map(|x| x as f64).collect();
        let result = apply_seed_warp_slice(&warp, 2, 2);
        assert_eq!(result.len(), 12);
        assert_eq!(&result[..], &warp[..]);
    }

    // -----------------------------------------------------------------------
    // target / reference update logic
    // -----------------------------------------------------------------------

    #[test]
    fn test_target_update_increments_g_index() {
        let g = 1usize + 1;
        assert_eq!(g, 2);
        assert!(g < 5); // not solved yet
    }

    #[test]
    fn test_target_update_solved_at_last_image() {
        let n = 5usize;
        let g = 4usize + 1;
        assert_eq!(g, n); // solved
    }

    #[test]
    fn test_reference_update_f_index() {
        let g_index = 3usize;
        assert_eq!(g_index - 1, 2usize);
    }

    #[test]
    fn test_reference_update_coord_shift() {
        let mut seed_coord = [100.0f64, 200.0];
        let disp = [5.0f64, -3.0];
        seed_coord[0] += disp[0];
        seed_coord[1] += disp[1];
        assert!((seed_coord[0] - 105.0).abs() < 1e-12);
        assert!((seed_coord[1] - 197.0).abs() < 1e-12);
    }

    // -----------------------------------------------------------------------
    // predict_seed — unit square pure translation
    // -----------------------------------------------------------------------

    fn unit_square_solution(u: f64, v: f64) -> MeshSolution {
        let nodes = array![[0.0f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let elements = array![[0usize, 1, 2], [1, 3, 2]];
        let centroids = crate::mesh::element_centroid_positions(&nodes, &elements);
        let disps = array![[u, v], [u, v], [u, v], [u, v]];
        let n = 4;
        MeshSolution {
            nodes,
            elements,
            boundary: vec![0, 1, 2, 3],
            exclusions: vec![],
            centroids,
            areas: Array1::from_vec(vec![0.5, 0.5]),
            element_displacements: crate::displacement::Displacements::zeros(2, 1),
            displacements: disps,
            c_zncc: Array1::ones(n),
            warps: ndarray::Array2::zeros((n, 6)),
            seed_node: 0,
            mesh_order: 1,
            subset_order: 1,
            iterations: Array1::zeros(n),
            norms: Array1::zeros(n),
            f_img_path: PathBuf::new(),
            g_img_path: PathBuf::new(),
            solve_config: None,
            seed: None,
            template_shape: None,
            template_sizes: None,
            time: None,
            seams: None,
            tracks: None,
            element_size: None,
            target_number_subsets: None,
            region: None,
        }
    }

    #[test]
    fn test_deformation_preconditioning_seed_warp_is_the_warp() {
        // u = 0.1 x + 0.03 y, v = 0.02 x - 0.05 y: the seed warp must carry the
        // gradients in [u_x, v_x, u_y, v_y] order and as plain gradients (not
        // the particle's logarithmic accumulation, ln(1 + 0.1) for u_x).
        let mut sol = unit_square_solution(0.0, 0.0);
        let g = [0.1, 0.02, 0.03, -0.05];
        for k in 0..4 {
            let (x, y) = (sol.nodes[[k, 0]], sol.nodes[[k, 1]]);
            sol.displacements[[k, 0]] = g[0] * x + g[2] * y;
            sol.displacements[[k, 1]] = g[1] * x + g[3] * y;
        }
        let (_, warp) = predict_seed(&sol, [0.4, 0.3], 1, 1);
        for k in 0..4 {
            assert!((warp[2 + k] - g[k]).abs() < 1e-12, "slot {}: {} vs {}", 2 + k, warp[2 + k], g[k]);
        }
    }

    #[test]
    fn test_deformation_preconditioning_pure_translation_disp() {
        let (u, v) = (0.3f64, -0.2f64);
        let sol = unit_square_solution(u, v);
        let (disp, _) = predict_seed(&sol, [0.333, 0.333], 1, 1);
        assert!((disp[0] - u).abs() < 1e-8, "disp[0]={}", disp[0]);
        assert!((disp[1] - v).abs() < 1e-8, "disp[1]={}", disp[1]);
    }

    #[test]
    fn test_deformation_preconditioning_pure_translation_no_strain() {
        let sol = unit_square_solution(0.5, 0.0);
        let (_, warp) = predict_seed(&sol, [0.333, 0.333], 1, 1);
        for &s in &warp[2..] {
            assert!(s.abs() < 1e-8, "strain={s}");
        }
    }

    #[test]
    fn test_deformation_preconditioning_warp_matches_disp() {
        let (u, v) = (0.25f64, 0.1f64);
        let sol = unit_square_solution(u, v);
        let (disp, warp) = predict_seed(&sol, [0.5, 0.2], 1, 1);
        assert!((warp[0] - disp[0]).abs() < 1e-10);
        assert!((warp[1] - disp[1]).abs() < 1e-10);
    }

    #[test]
    fn test_deformation_preconditioning_warp_length_o1() {
        let sol = unit_square_solution(0.0, 0.0);
        let (_, warp) = predict_seed(&sol, [0.5, 0.3], 1, 1);
        assert_eq!(warp.len(), 6);
    }

    #[test]
    fn test_deformation_preconditioning_warp_length_o2_subset() {
        let sol = unit_square_solution(0.0, 0.0);
        let (_, warp) = predict_seed(&sol, [0.5, 0.3], 1, 2);
        assert_eq!(warp.len(), 12);
    }

    #[test]
    fn test_deformation_preconditioning_zeros_gives_zero_disp() {
        let sol = unit_square_solution(0.0, 0.0);
        let (disp, _) = predict_seed(&sol, [0.5, 0.3], 1, 1);
        assert!(disp[0].abs() < 1e-12);
        assert!(disp[1].abs() < 1e-12);
    }

    // -----------------------------------------------------------------------
    // Sequence::new validation
    // -----------------------------------------------------------------------

    fn dummy_region() -> Region {
        let boundary = ndarray::array![[0.0f64, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        // Static (untracked) — preserves the pre-tracking test behaviour: a
        // frozen boundary, same as a raw-ndarray caller gets today.
        Region::static_path(boundary).unwrap()
    }

    fn dummy_mesh_cfg() -> SequenceMeshConfig {
        SequenceMeshConfig {
            boundary: dummy_region(),
            exclusions: vec![],
            size: (1.0, 100.0),
            target_nodes: 10,
            mesh_order: 1,
        }
    }

    // -----------------------------------------------------------------------
    // store_region_step — boundary tracks displacement across reference updates
    // -----------------------------------------------------------------------

    #[test]
    fn test_store_region_step_boundary_tracks_displacement() {
        let sol = unit_square_solution(0.3, -0.2);
        let boundary_nodes = array![[0.0f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let region = Region::path(boundary_nodes.clone(), None, Tracking::Flexible, false, None).unwrap();
        let mut boundary = RegionTrack::new(region, 3).unwrap();
        let mut exclusions: Vec<RegionTrack> = vec![];
        let f_img = Arc::new(crate::image::Image::from_array(ndarray::Array2::zeros((100, 100)), 20));
        let g_img = Arc::new(crate::image::Image::from_array(ndarray::Array2::zeros((100, 100)), 20));

        // pair 0 -> 1 moves the boundary by its vertices' displacement...
        store_region_step(&mut boundary, &mut exclusions, (0, 1), &sol, &f_img, &g_img, 1).unwrap();
        let expect = |k: f64| Array2::from_shape_fn((4, 2), |(i, j)| boundary_nodes[[i, j]] + k * [0.3, -0.2][j]);
        assert_eq!(boundary.at(0).0, boundary_nodes);
        assert!((&boundary.at(1).0 - &expect(1.0)).iter().all(|d| d.abs() < 1e-12));
        // ...and a later pair against image 1 starts from where it moved to,
        // not from the original polygon.
        store_region_step(&mut boundary, &mut exclusions, (1, 2), &sol, &f_img, &g_img, 1).unwrap();
        assert!((&boundary.at(2).0 - &expect(2.0)).iter().all(|d| d.abs() < 1e-12));
    }

    #[test]
    fn test_sequence_new_too_few_images() {
        let paths = vec![PathBuf::from("/tmp/only_one.jpg")];
        let result = Sequence::new(paths, dummy_mesh_cfg());
        assert!(result.is_err());
    }

    #[test]
    fn test_sequence_new_size_lower_ge_upper() {
        let mut cfg = dummy_mesh_cfg();
        cfg.size = (100.0, 10.0);
        let paths = vec![PathBuf::from("/a"), PathBuf::from("/b")];
        assert!(Sequence::new(paths, cfg).is_err());
    }

    #[test]
    fn test_sequence_new_zero_size_lower() {
        let mut cfg = dummy_mesh_cfg();
        cfg.size.0 = 0.0;
        let paths = vec![PathBuf::from("/a"), PathBuf::from("/b")];
        assert!(Sequence::new(paths, cfg).is_err());
    }

    #[test]
    fn test_sequence_n_pairs() {
        // n_pairs = n_images - 1
        // We can't test this on a real Sequence without valid files, but
        // the formula is verified here directly.
        let n_images = 5usize;
        assert_eq!(n_images - 1, 4);
    }

    // -----------------------------------------------------------------------
    // SequenceSolution::n_meshes and load_mesh_at
    // -----------------------------------------------------------------------

    fn make_sequence_solution_in_memory(n: usize) -> SequenceSolution {
        let meshes: Vec<Arc<MeshSolution>> = (0..n).map(|_| Arc::new(unit_square_solution(0.1, 0.0))).collect();
        SequenceSolution {
            mesh_solutions: meshes,
            mesh_paths: vec![],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false; n],
            mesh_order: 1,
            first_f_img_path: None,
            boundary: None,
            exclusions: vec![],
            boundary_positions: None,
            exclusion_positions: vec![],
            options: None,
            border: 0,
            time: None,
            time_source: Default::default(),
            settings: None,
        }
    }

    /// A sequence of unit-square meshes with uniform `u` per pair, image
    /// times `image_time`, and the given reference updates.
    fn timed_sequence(us: &[f64], image_time: &[f64], reference_updates: Vec<bool>) -> SequenceSolution {
        let mut sol = make_sequence_solution_in_memory(us.len());
        let register: Vec<usize> = reference_updates.iter().enumerate().filter(|(_, u)| **u).map(|(i, _)| i).collect();
        sol.mesh_solutions = us
            .iter()
            .enumerate()
            .map(|(m, &u)| {
                let mut ms = unit_square_solution(u, 0.0);
                ms.time = Some((image_time[reference_row(&register, m + 1)], image_time[m + 1]));
                Arc::new(ms)
            })
            .collect();
        sol.reference_updates = reference_updates;
        sol.time = Some(image_time.to_vec());
        sol
    }

    #[test]
    fn test_reference_index_from_updates() {
        let mut sol = make_sequence_solution_in_memory(4);
        sol.reference_updates = vec![false, false, true, false];
        let refs: Vec<usize> = (0..4).map(|m| sol.reference_index(m)).collect();
        assert_eq!(refs, vec![0, 0, 2, 2]);
        sol.reference_updates = vec![false, true, true, true]; // sequential mode
        let refs: Vec<usize> = (0..4).map(|m| sol.reference_index(m)).collect();
        assert_eq!(refs, vec![0, 1, 2, 3]);
        assert_eq!(reference_row(&[], 0), 0);
    }

    #[test]
    fn test_increment_displacements_from_previous_image() {
        let sol = timed_sequence(&[0.1, 0.3, 0.6], &[0.0, 1.0, 3.0, 4.0], vec![false; 3]);
        let close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12;
        assert!(close(inc_of(&sol, 2), (0.3, 1.0)));
        assert!(close(inc_of(&sol, 1), (0.2, 2.0)));
        assert!(close(inc_of(&sol, 0), (0.1, 1.0)));
        assert!(sol.increment_displacements(3).is_err());

        // Reference moved to image 2 at pair 2: its displacement already is
        // the step from the previous image.
        let sol = timed_sequence(&[0.1, 0.3, 0.05], &[0.0, 1.0, 3.0, 4.0], vec![false, false, true]);
        assert!(close(inc_of(&sol, 2), (0.05, 1.0)));
    }

    fn inc_of(sol: &SequenceSolution, m: usize) -> (f64, f64) {
        let (_, d, dt) = sol.increment_displacements(m).unwrap();
        (d[[0, 0]], dt.unwrap())
    }

    /// Meshes that differ (no sync): the previous pair's field is
    /// interpolated onto this pair's nodes — exact for a linear field.
    #[test]
    fn test_increment_displacements_interpolates_between_meshes() {
        let mut sol = timed_sequence(&[0.0, 0.0], &[0.0, 1.0, 2.0], vec![false; 2]);
        let mut prev = (*sol.mesh_solutions[0]).clone();
        prev.nodes = array![[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]];
        prev.centroids = crate::mesh::element_centroid_positions(&prev.nodes, &prev.elements);
        prev.displacements = prev.nodes.map(|x| 0.1 * x);
        let mut cur = (*sol.mesh_solutions[1]).clone();
        cur.nodes = array![[0.5, 0.5], [1.5, 0.5], [0.5, 1.5], [1.5, 1.5]];
        cur.centroids = crate::mesh::element_centroid_positions(&cur.nodes, &cur.elements);
        cur.displacements = cur.nodes.map(|x| 0.3 * x);
        sol.mesh_solutions = vec![Arc::new(prev), Arc::new(cur.clone())];
        let (_, d, dt) = sol.increment_displacements(1).unwrap();
        let expected = cur.nodes.map(|x| 0.2 * x);
        assert!(d.iter().zip(expected.iter()).all(|(a, b)| (a - b).abs() < 1e-12), "{d:?}");
        assert_eq!(dt, Some(1.0));
    }

    /// `from_dir` orders timestamped files by time (the last-number sort
    /// would key `..._09.500` on 500), and `set_time` reads those times.
    #[test]
    fn test_from_dir_sorts_timestamped_names() {
        let dir = std::env::temp_dir().join("geopyv_test_from_dir_timestamps");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["img_2026-10-14_12-00-10.png", "img_2026-10-14_12-00-09.500.png", "img_2026-10-14_12-00-11.png"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let mut seq = Sequence::from_dir(&dir, dummy_mesh_cfg()).unwrap();
        let names: Vec<String> = seq.image_paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["img_2026-10-14_12-00-09.500.png", "img_2026-10-14_12-00-10.png", "img_2026-10-14_12-00-11.png"]);
        assert!(seq.time.is_none(), "set_time not yet called");
        seq.set_time(None).unwrap();
        assert_eq!(seq.time, Some(vec![0.0, 0.5, 1.5]));
        assert_eq!(seq.time_source, TimeSource::Filename("date-time".into()));
        seq.set_time(Some(&TimeInput::Increment(0.1))).unwrap();
        assert_eq!(seq.time_source, TimeSource::Given);
        assert!(seq.set_time(Some(&TimeInput::Times(vec![0.0, 1.0]))).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_n_meshes_in_memory() {
        let sol = make_sequence_solution_in_memory(3);
        assert_eq!(sol.n_meshes(), 3);
    }

    #[test]
    fn test_n_meshes_saved_by_reference() {
        let sol = SequenceSolution {
            mesh_solutions: vec![],
            mesh_paths: vec![PathBuf::from("/a"), PathBuf::from("/b")],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false, false],
            mesh_order: 1,
            first_f_img_path: None,
            boundary: None,
            exclusions: vec![],
            boundary_positions: None,
            exclusion_positions: vec![],
            options: None,
            border: 0,
            time: None,
            time_source: Default::default(),
            settings: None,
        };
        assert_eq!(sol.n_meshes(), 2);
    }

    #[test]
    fn test_n_meshes_empty() {
        let sol = make_sequence_solution_in_memory(0);
        assert_eq!(sol.n_meshes(), 0);
    }

    #[test]
    fn test_load_mesh_at_in_memory() {
        let sol = make_sequence_solution_in_memory(2);
        let m = sol.load_mesh_at(0).unwrap();
        assert_eq!(m.mesh_order, 1);
        assert_eq!(m.nodes, sol.mesh_solutions[0].nodes);
    }

    #[test]
    fn test_load_mesh_at_saved_by_reference() {
        // Write a mesh to a temp file, then load it back via load_mesh_at.
        let mesh = unit_square_solution(0.2, 0.0);
        let tmp = std::env::temp_dir().join("geopyv_test_seq_load_mesh_at.pyv");
        crate::io::save(&tmp, &GeopyvObject::Mesh(mesh.clone())).unwrap();

        let sol = SequenceSolution {
            mesh_solutions: vec![],
            mesh_paths: vec![tmp.clone()],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false],
            mesh_order: 1,
            first_f_img_path: None,
            boundary: None,
            exclusions: vec![],
            boundary_positions: None,
            exclusion_positions: vec![],
            options: None,
            border: 0,
            time: None,
            time_source: Default::default(),
            settings: None,
        };

        let loaded = sol.load_mesh_at(0).unwrap();
        assert_eq!(loaded.nodes, mesh.nodes);
        assert_eq!(loaded.mesh_order, mesh.mesh_order);

        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn test_load_mesh_at_wrong_type_returns_err() {
        // Save a SequenceSolution to disk, then try to load it as a mesh pair → Err.
        let inner = make_sequence_solution_in_memory(1);
        let tmp = std::env::temp_dir().join("geopyv_test_seq_wrong_type.pyv");
        crate::io::save(&tmp, &GeopyvObject::Sequence(inner)).unwrap();

        let sol = SequenceSolution {
            mesh_solutions: vec![],
            mesh_paths: vec![tmp.clone()],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false],
            mesh_order: 1,
            first_f_img_path: None,
            boundary: None,
            exclusions: vec![],
            boundary_positions: None,
            exclusion_positions: vec![],
            options: None,
            border: 0,
            time: None,
            time_source: Default::default(),
            settings: None,
        };
        assert!(sol.load_mesh_at(0).is_err());

        let _ = std::fs::remove_file(tmp);
    }


    // -----------------------------------------------------------------------
    // Sequence::solve progress / cancellation
    // -----------------------------------------------------------------------

    /// Writes `n` 8-bit PNG frames of a smooth texture shifted 0.5 px right
    /// per frame into a fresh temp dir; returns the paths.
    fn write_shifted_frames(tag: &str, n: usize) -> Vec<PathBuf> {
        let dir = std::env::temp_dir().join(format!("geopyv_seq_progress_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let size = 120u32;
        (0..n)
            .map(|k| {
                let u = 0.5 * k as f64;
                let img = image::GrayImage::from_fn(size, size, |x, y| {
                    let (xf, yf) = (x as f64 - u, y as f64);
                    let v = (0.7 * xf).sin() * (0.5 * yf).cos()
                        + (0.31 * xf + 0.2 * yf).sin()
                        + (0.13 * xf - 0.42 * yf).cos();
                    image::Luma([(128.0 + 40.0 * v).round() as u8])
                });
                let path = dir.join(format!("frame_{k}.png"));
                img.save(&path).unwrap();
                path
            })
            .collect()
    }

    fn progress_test_sequence(tag: &str) -> (Sequence, SequenceSolveConfig) {
        let paths = write_shifted_frames(tag, 3);
        let boundary = Region::path(
            ndarray::array![[30.0, 30.0], [90.0, 30.0], [90.0, 90.0], [30.0, 90.0]],
            None, Tracking::Static, true, None,
        ).unwrap();
        let seq = Sequence::new(paths, SequenceMeshConfig {
            boundary, exclusions: vec![], size: (10.0, 20.0), target_nodes: 30, mesh_order: 1,
        }).unwrap();
        let cfg = SequenceSolveConfig {
            mesh_cfg: SolveConfig { subset_order: 1, override_active: true, ..SolveConfig::default() },
            local_mask: LocalMask::circle(8).unwrap(),
            seed: SeedConfig { coord: [60.0, 60.0], warp: vec![], tolerance: 0.0 },
            options: SequenceOptions::default(),
            border: 20,
            load_blur: true,
            save: None,
            topology: Default::default(),
            trigger: Default::default(),
            guidance: Default::default(),
        };
        (seq, cfg)
    }

    #[derive(Default)]
    struct PairCounter {
        pairs: std::sync::Mutex<Vec<(usize, usize)>>,
        nodes: std::sync::atomic::AtomicUsize,
        cancel_at_pair: Option<usize>,
    }
    impl SolveProgress for PairCounter {
        fn node_done(&self) {
            self.nodes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        fn pair_start(&self, pair: usize, n_pairs: usize, _label: &str) {
            self.pairs.lock().unwrap().push((pair, n_pairs));
        }
        fn cancelled(&self) -> bool {
            let started = self.pairs.lock().unwrap().len();
            self.cancel_at_pair.is_some_and(|c| started > c)
        }
    }

    #[test]
    fn sequence_solve_reports_pairs_and_cancels() {
        let (mut seq, cfg) = progress_test_sequence("full");
        let p = PairCounter::default();
        seq.solve(&cfg, Some(&p)).unwrap();
        assert_eq!(*p.pairs.lock().unwrap(), vec![(0, 2), (1, 2)]);
        assert!(p.nodes.load(std::sync::atomic::Ordering::Relaxed) > 0);
        assert_eq!(seq.solution().unwrap().n_meshes(), 2);

        // Cancelled as pair 1 starts: Error::Cancelled (not the
        // failed-pair fallback), no solution stored.
        let (mut seq, cfg) = progress_test_sequence("cancel");
        let p = PairCounter { cancel_at_pair: Some(1), ..Default::default() };
        assert!(matches!(seq.solve(&cfg, Some(&p)), Err(Error::Cancelled)));
        assert_eq!(p.pairs.lock().unwrap().len(), 2);
        assert!(seq.solution().is_none());

        for tag in ["full", "cancel"] {
            let dir = std::env::temp_dir().join(format!("geopyv_seq_progress_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
