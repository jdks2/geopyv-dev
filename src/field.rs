//! Field: distributed Lagrangian/Eulerian particle tracking and strain-path computation.
//!
//! Translates `geopyv/src/geopyv/field.py` (Field class; all `geomat`
//! sections are excluded — no stress path, no friction work).
//!
//! # Architecture
//!
//! - `grid_particles` — free function; regular-grid placement inside a
//!   boundary polygon (also used by front-ends to preview it).
//! - `distribute_particles` — free function; computes particle positions and
//!   volumes from mesh element data (replicates `Field._distribute_particles`).
//! - [`Field`] — stores initial particle positions, volumes and solve config.
//! - [`Field::solve`] — drives [`crate::particle::Particle`] instances in
//!   parallel (rayon) across all mesh increments.
//! - [`FieldSolution`] — collects all per-particle solutions and derived
//!   aggregate quantities.
//!
//! # Excluded from translation
//!
//! - `_stress_state`, `_stresses`, `_original_stresses` — geomat
//! - `stress()`, `model`/`state`/`parameters` args — geomat
//! - `_works`, `_friction_works` — geomat
//! - `FieldResults.regenerate` — high-level serialisation; deferred to io.rs
//! - `FieldBase` plotting methods — out of scope
//! - `_initial_mesh`, `_update_mesh`, gmsh calls — replaced by spade (triangulation.rs)
//!   at the mesh level; `Field` accepts pre-distributed coordinates or calls
//!   `distribute_particles` after building a triangulation mesh.

use std::path::PathBuf;
use std::sync::Arc;

use ndarray::{Array1, Array2, Array3, ArrayView2, Axis};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    calibration::CameraModel,
    geometry::utilities::point_in_polygon,
    particle::{
        meshless_scalar_gradient_batch, principal_2x2, MeshlessParams, Particle, ParticleConfig,
        ParticleSource, ParticleSolution, StrainFrame, StrainMeasure, StrainMethod,
    },
    sequence::SequenceSolution,
    Error,
};

// ---------------------------------------------------------------------------
// grid_particles — free function
// ---------------------------------------------------------------------------

/// Place particles on a regular square grid of pitch `spacing` inside
/// `boundary` and outside every polygon in `exclusions`.
///
/// Grid points sit at cell centres, starting half a pitch in from the
/// boundary's bounding-box minimum. Each particle represents one grid cell,
/// so its volume is `spacing² × depth` (the same area-times-depth convention
/// as [`distribute_particles`]). Front-ends call this directly to preview the
/// placement [`FieldDistribution::Grid`] will produce.
///
/// # Returns
/// `(coordinates, volumes)` — `(P, 2)` and `(P,)`. Empty when `boundary` has
/// fewer than 3 vertices or `spacing` is not positive.
pub fn grid_particles(
    boundary: ArrayView2<f64>,
    exclusions: &[ArrayView2<f64>],
    spacing: f64,
    depth: f64,
) -> (Array2<f64>, Array1<f64>) {
    let empty = || (Array2::zeros((0, 2)), Array1::zeros(0));
    if boundary.nrows() < 3 || !(spacing > 0.0) {
        return empty();
    }
    let fold = |col: usize, f: fn(f64, f64) -> f64, init: f64| {
        boundary.column(col).iter().copied().fold(init, f)
    };
    let (min_x, max_x) = (fold(0, f64::min, f64::INFINITY), fold(0, f64::max, f64::NEG_INFINITY));
    let (min_y, max_y) = (fold(1, f64::min, f64::INFINITY), fold(1, f64::max, f64::NEG_INFINITY));

    let nx = ((max_x - min_x) / spacing).floor() as usize;
    let ny = ((max_y - min_y) / spacing).floor() as usize;
    let mut points: Vec<f64> = Vec::new();
    for i in 0..=nx {
        let x = min_x + spacing * (i as f64 + 0.5);
        if x > max_x { break; }
        for j in 0..=ny {
            let y = min_y + spacing * (j as f64 + 0.5);
            if y > max_y { break; }
            if point_in_polygon([x, y], boundary)
                && !exclusions.iter().any(|ex| point_in_polygon([x, y], *ex))
            {
                points.extend_from_slice(&[x, y]);
            }
        }
    }
    let n = points.len() / 2;
    let coordinates = Array2::from_shape_vec((n, 2), points).expect("2 values pushed per point");
    (coordinates, Array1::from_elem(n, spacing * spacing * depth))
}

// ---------------------------------------------------------------------------
// distribute_particles — free function
// ---------------------------------------------------------------------------

/// Distribute particles at element centroids and compute representative volumes.
///
/// Replicates `Field._distribute_particles`.
///
/// # Arguments
/// * `nodes`    — `(N, 2)` mesh node coordinates
/// * `elements` — `(M, 3)` or `(M, 6)` element connectivity; only the first
///                3 columns (corner nodes) are used
/// * `depth`    — depth multiplier for volume (default 1.0 in Python)
///
/// # Returns
/// `(coordinates, volumes)` where
/// * `coordinates` has shape `(M, 2)` — element centroids
/// * `volumes`     has shape `(M,)`   — `|element area| × depth`
pub fn distribute_particles(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    depth: f64,
) -> (Array2<f64>, Array1<f64>) {
    let m = elements.nrows();
    let mut coordinates = Array2::<f64>::zeros((m, 2));
    let mut volumes = Array1::<f64>::zeros(m);

    for i in 0..m {
        let n0 = elements[[i, 0]];
        let n1 = elements[[i, 1]];
        let n2 = elements[[i, 2]];

        // Centroid = mean of 3 corner nodes
        coordinates[[i, 0]] = (nodes[[n0, 0]] + nodes[[n1, 0]] + nodes[[n2, 0]]) / 3.0;
        coordinates[[i, 1]] = (nodes[[n0, 1]] + nodes[[n1, 1]] + nodes[[n2, 1]]) / 3.0;

        // Volume = |det(M)| / 2 * depth, where
        // M = [[1, x0, y0], [1, x1, y1], [1, x2, y2]]
        // det = 1*(x1*y2 - x2*y1) - x0*(y2-y1) + y0*(x2-x1)  →  2×signed area
        let (x0, y0) = (nodes[[n0, 0]], nodes[[n0, 1]]);
        let (x1, y1) = (nodes[[n1, 0]], nodes[[n1, 1]]);
        let (x2, y2) = (nodes[[n2, 0]], nodes[[n2, 1]]);
        let det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        volumes[i] = det.abs() * 0.5 * depth;
    }

    (coordinates, volumes)
}

// ---------------------------------------------------------------------------
// FieldDistribution
// ---------------------------------------------------------------------------

/// How initial particle positions and volumes are determined.
pub enum FieldDistribution {
    /// Explicit initial positions and volumes — used as-is.
    Explicit {
        coordinates: Array2<f64>,
        volumes: Array1<f64>,
    },
    /// Generate by triangulating the supplied boundary/exclusion polygons.
    FromBoundary {
        boundary_nodes: Array2<f64>,
        exclusion_nodes: Vec<Array2<f64>>,
        target_particles: usize,
    },
    /// Derive from the SequenceSolution: place particles at element centroids
    /// of the first mesh in the sequence.
    FromSequence,
    /// Regular square grid of pitch `spacing` inside `boundary_nodes`,
    /// outside every `exclusion_nodes` polygon — see [`grid_particles`].
    Grid {
        boundary_nodes: Array2<f64>,
        exclusion_nodes: Vec<Array2<f64>>,
        spacing: f64,
    },
}

// ---------------------------------------------------------------------------
// FieldSolution
// ---------------------------------------------------------------------------

/// Result of [`Field::solve`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldSolution {
    /// Per-particle strain-path solutions.
    pub particles: Vec<Arc<ParticleSolution>>,
    /// Initial coordinates of all particles `(N, 2)`.
    pub initial_coordinates: Array2<f64>,
    /// Sum of volumes across all particles at each increment `(inc_no,)`.
    pub vol_totals: Array1<f64>,
    /// Increment indices at which the reference mesh was updated.
    pub reference_update_register: Vec<usize>,
    /// Path of the initial (reference) image.
    #[serde(default)]
    pub image_0_path: Option<PathBuf>,
    /// Whether calibration was applied during solve.
    #[serde(default)]
    pub calibrated: bool,
    /// The camera model the solve used, when calibrated (see
    /// [`ParticleSolution::calibration`]).
    #[serde(default)]
    pub calibration: Option<CameraModel>,
    /// Assumed out-of-plane depth used for volumetric strain calculations.
    #[serde(default)]
    pub depth: f64,
    /// Whether per-particle tracking (`Particle.track`) was enabled.
    #[serde(default)]
    pub track: bool,
    /// The region the particles were placed in, in the same (reference)
    /// space as `initial_coordinates` — used to drop contour triangles that
    /// bridge exclusions or concave boundary sections. `None` only for
    /// solutions predating this field (.pyv schema < 0x08).
    #[serde(default)]
    pub region: Option<FieldRegion>,
    /// The boundary's vertices in every image, `(inc_no, N, 2)`, in the field's
    /// units (object units when calibrated); `None` without a stored boundary.
    #[serde(default)]
    pub boundary_positions: Option<Array3<f64>>,
    /// Each exclusion's vertices in every image, as `boundary_positions`.
    #[serde(default)]
    pub exclusion_positions: Vec<Array3<f64>>,
    /// Time of each row (image), seconds, `(inc_no,)` — see
    /// [`crate::timing`]. `None` when the source images had no times.
    #[serde(default)]
    pub time: Option<Vec<f64>>,
}

/// Boundary and exclusion polygons of a [`Field`], each `(N, 2)` `[x, y]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldRegion {
    pub boundary: Array2<f64>,
    pub exclusions: Vec<Array2<f64>>,
}

impl FieldRegion {
    /// Inside the boundary and outside every exclusion.
    pub fn contains(&self, p: [f64; 2]) -> bool {
        point_in_polygon(p, self.boundary.view())
            && !self.exclusions.iter().any(|ex| point_in_polygon(p, ex.view()))
    }

    /// The reference-mesh boundary/exclusion polygons of `mesh`.
    fn from_mesh(mesh: &crate::mesh::MeshSolution) -> Self {
        let poly = |idx: &[usize]| {
            Array2::from_shape_fn((idx.len(), 2), |(i, j)| mesh.nodes[[idx[i], j]])
        };
        FieldRegion {
            boundary: poly(&mesh.boundary),
            exclusions: mesh.exclusions.iter().map(|e| poly(e)).collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Field struct
// ---------------------------------------------------------------------------

/// Distributed particle field for strain-path tracking.
///
/// Construct with [`Field::new`]; then call [`Field::solve`].
pub struct Field {
    pub source: Arc<SequenceSolution>,
    /// Initial particle coordinates `(n_particles, 2)`.
    pub coordinates: Array2<f64>,
    /// Initial particle volumes `(n_particles,)`.
    pub volumes: Array1<f64>,
    pub track: bool,
    pub depth: f64,
    /// Region the particles were placed in. Set by [`FieldDistribution::Grid`];
    /// otherwise taken from the first mesh's boundary/exclusions at solve time.
    pub region: Option<FieldRegion>,
    solution: Option<FieldSolution>,
}

impl Field {
    /// Construct a new Field.
    pub fn new(
        source: Arc<SequenceSolution>,
        distribution: FieldDistribution,
        track: bool,
        depth: f64,
    ) -> Result<Self, Error> {
        if depth <= 0.0 {
            return Err(Error::InvalidInput("depth must be > 0".to_string()));
        }
        if source.n_meshes() == 0 {
            return Err(Error::InvalidInput(
                "source sequence has no mesh solutions".to_string(),
            ));
        }

        let mut region = None;
        let (coordinates, volumes) = match distribution {
            FieldDistribution::Explicit { coordinates, volumes } => {
                if coordinates.ncols() != 2 {
                    return Err(Error::InvalidInput(
                        "coordinates must have 2 columns".to_string(),
                    ));
                }
                if volumes.len() != coordinates.nrows() {
                    return Err(Error::InvalidInput(format!(
                        "volumes length {} does not match coordinates rows {}",
                        volumes.len(), coordinates.nrows()
                    )));
                }
                if volumes.iter().any(|&v| v <= 0.0) {
                    return Err(Error::InvalidInput(
                        "all volumes must be > 0".to_string(),
                    ));
                }
                (coordinates, volumes)
            }
            FieldDistribution::FromBoundary { .. } => {
                return Err(Error::InvalidInput(
                    "FromBoundary distribution requires triangulation (not yet implemented at this level)".to_string(),
                ));
            }
            FieldDistribution::FromSequence => {
                let first = source.load_mesh_at(0)
                    .map_err(|e| Error::InvalidInput(
                        format!("failed to load first mesh: {e}"),
                    ))?;
                distribute_particles(&first.nodes, &first.elements, depth)
            }
            FieldDistribution::Grid { boundary_nodes, exclusion_nodes, spacing } => {
                let views: Vec<_> = exclusion_nodes.iter().map(|e| e.view()).collect();
                let (coordinates, volumes) =
                    grid_particles(boundary_nodes.view(), &views, spacing, depth);
                if coordinates.nrows() == 0 {
                    return Err(Error::InvalidInput(
                        "grid distribution placed no particles: check boundary and spacing".to_string(),
                    ));
                }
                region = Some(FieldRegion { boundary: boundary_nodes, exclusions: exclusion_nodes });
                (coordinates, volumes)
            }
        };

        Ok(Field { source, coordinates, volumes, track, depth, region, solution: None })
    }

    pub fn n_particles(&self) -> usize { self.coordinates.nrows() }
    pub fn inc_no(&self) -> usize {
        if let Some(sol) = &self.solution { return sol.vol_totals.len(); }
        self.source.n_meshes() + 1
    }
    pub fn image_0_path(&self) -> Option<&PathBuf> {
        if let Some(sol) = &self.solution {
            if sol.image_0_path.is_some() { return sol.image_0_path.as_ref(); }
        }
        self.source.first_f_img_path.as_ref()
    }
    pub fn solved(&self) -> bool { self.solution.is_some() }
    pub fn solution(&self) -> Option<&FieldSolution> { self.solution.as_ref() }

    /// Reconstruct a `Field` shell from a saved [`FieldSolution`].
    ///
    /// The resulting field is marked as solved.  The source is set to a dummy
    /// `SequenceSolution` (no mesh data); only solution getters work.
    pub fn from_solution(sol: FieldSolution) -> Self {
        let dummy_source = Arc::new(SequenceSolution {
            mesh_solutions: Vec::new(),
            mesh_paths: Vec::new(),
            all_converged: true,
            unsolvable: false,
            override_log: Vec::new(),
            reference_updates: Vec::new(),
            mesh_order: 1,
            first_f_img_path: sol.image_0_path.clone(),
            boundary: None,
            exclusions: vec![],
            boundary_positions: None,
            exclusion_positions: vec![],
            options: None,
            border: 0,
            time: None,
            time_source: Default::default(),
            settings: None,
        });
        let n = sol.initial_coordinates.nrows();
        let mut volumes = Array1::<f64>::zeros(n);
        for (i, p) in sol.particles.iter().enumerate().take(n) {
            volumes[i] = p.volume_0;
        }
        let coordinates = sol.initial_coordinates.clone();
        let region = sol.region.clone();
        Field { source: dummy_source, coordinates, volumes, track: true, depth: 1.0,
                region, solution: Some(sol) }
    }

    /// Solve strain paths for all particles.
    ///
    /// Iterates over increments sequentially, loading one mesh at a time.  For
    /// saved-by-reference sequences each mesh file is read exactly once; all
    /// particles advance their increment in parallel (rayon), then the mesh is
    /// dropped before the next file is opened.
    pub fn solve(&mut self, factor: f64, true_incs: bool, calibration: Option<&CameraModel>, strain_method: StrainMethod) -> Result<(), Error> {
        let n = self.n_particles();
        let n_meshes = self.source.n_meshes();
        let cfg = ParticleConfig { factor, true_incs, strain_method };
        let mesh_order = self.source.mesh_order;
        let initial_warp = vec![0.0f64; 6 * mesh_order as usize];
        let source = Arc::clone(&self.source);

        // Phase 1: create all particles with correctly-sized state arrays.
        let mut particles: Vec<Particle> = (0..n)
            .map(|pi| {
                Particle::new(
                    ParticleSource::Sequence(Arc::clone(&source)),
                    [self.coordinates[[pi, 0]], self.coordinates[[pi, 1]]],
                    &initial_warp,
                    self.volumes[pi],
                    self.track,
                )
            })
            .collect::<Result<_, _>>()?;

        // Phase 2: one mesh at a time — load, solve all particles, drop.
        let mut region = self.region.clone();
        for m in 0..n_meshes {
            let mesh = source.load_mesh_at(m)?;
            if m == 0 && region.is_none() {
                region = Some(FieldRegion::from_mesh(&mesh));
            }
            particles.par_iter_mut().for_each(|p| {
                p.solve_increment(m, &mesh, &cfg, calibration);
            });
        }

        // Phase 3: finalize strain paths.
        let calibrated = calibration.is_some();
        let solutions: Vec<ParticleSolution> = particles.iter()
            .map(|p| {
                p.finalize(&cfg, calibration)
            })
            .collect();

        let particle_solutions: Vec<Arc<ParticleSolution>> =
            solutions.into_iter().map(Arc::new).collect();

        let mut vol_totals = Array1::<f64>::zeros(n_meshes + 1);
        for sol in &particle_solutions {
            for (i, &v) in sol.volumes().iter().enumerate() {
                vol_totals[i] += v;
            }
        }

        let reference_update_register: Vec<usize> = source
            .reference_updates
            .iter()
            .enumerate()
            .filter(|(_, b)| **b)
            .map(|(i, _)| i)
            .collect();

        let rows = n_meshes + 1;
        let in_field_units = |a: &Array3<f64>| -> Array3<f64> {
            let a = a.slice(ndarray::s![..rows.min(a.len_of(Axis(0))), .., ..]).to_owned();
            match calibration {
                Some(params) => {
                    let mut out = a.clone();
                    for (k, img) in a.outer_iter().enumerate() {
                        out.index_axis_mut(Axis(0), k).assign(&params.image_to_object(img));
                    }
                    out
                }
                None => a,
            }
        };
        let boundary_positions = source.boundary_positions.as_ref().map(in_field_units);
        let exclusion_positions = source.exclusion_positions.iter().map(in_field_units).collect();

        self.solution = Some(FieldSolution {
            boundary_positions,
            exclusion_positions,
            particles: particle_solutions,
            initial_coordinates: self.coordinates.clone(),
            vol_totals,
            reference_update_register,
            image_0_path: self.image_0_path().cloned(),
            calibrated,
            calibration: calibration.cloned(),
            depth: self.depth,
            track: self.track,
            region,
            time: source.row_times(n_meshes + 1),
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Contour data — shared by the Python `Field.contour()` and the GUI
// ---------------------------------------------------------------------------

/// A per-particle scalar that [`FieldSolution::contour_values`] can plot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldQuantity {
    U,
    V,
    R,
    EpXx,
    EpYy,
    EpXy,
    EpVol,
    Ep1,
    Ep2,
    GammaMax,
    ThetaP,
    /// Rigid rotation of the material, deg, anticlockwise in image axes:
    /// the polar-decomposition angle of the deformation gradient F,
    /// `atan2(F21 - F12, F11 + F22)` (as `Validation`'s "rotation").
    Rotation,
    GammaMaxGrad,
}

impl FieldQuantity {
    pub const ALL: [FieldQuantity; 13] = [
        Self::U, Self::V, Self::R, Self::EpXx, Self::EpYy, Self::EpXy, Self::EpVol,
        Self::Ep1, Self::Ep2, Self::GammaMax, Self::ThetaP, Self::Rotation, Self::GammaMaxGrad,
    ];

    /// The strain frame and column of [`ParticleSolution::strain`] this
    /// quantity reads; `None` for displacements and the gradient.
    pub fn strain_column(self) -> Option<(StrainFrame, usize)> {
        match self {
            Self::EpXx => Some((StrainFrame::Cartesian, 0)),
            Self::EpYy => Some((StrainFrame::Cartesian, 1)),
            Self::EpXy => Some((StrainFrame::Cartesian, 2)),
            Self::EpVol => Some((StrainFrame::Cartesian, 3)),
            Self::Ep1 => Some((StrainFrame::Principal, 0)),
            Self::Ep2 => Some((StrainFrame::Principal, 1)),
            Self::GammaMax => Some((StrainFrame::Principal, 2)),
            Self::ThetaP => Some((StrainFrame::Principal, 3)),
            Self::U | Self::V | Self::R | Self::Rotation | Self::GammaMaxGrad => None,
        }
    }

    /// The Python-facing quantity name (`"u"`, `"eps_xx"`, `"gamma_max_gradient"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Self::U => "u",
            Self::V => "v",
            Self::R => "displacement_magnitude",
            Self::EpXx => "eps_xx",
            Self::EpYy => "eps_yy",
            Self::EpXy => "eps_xy",
            Self::EpVol => "eps_vol",
            Self::Ep1 => "eps_1",
            Self::Ep2 => "eps_2",
            Self::GammaMax => "gamma_max",
            Self::ThetaP => "theta_principal",
            Self::Rotation => "rotation",
            Self::GammaMaxGrad => "gamma_max_gradient",
        }
    }
}

impl std::str::FromStr for FieldQuantity {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::ALL.into_iter().find(|q| q.name() == s).ok_or_else(|| {
            let names: Vec<_> = Self::ALL.iter().map(|q| q.name()).collect();
            Error::InvalidInput(format!("quantity must be one of {names:?}, got {s:?}"))
        })
    }
}

/// A quantity as the plots name it: a [`FieldQuantity`], optionally
/// `_accumulated` (the sum of the size of every step instead of the net
/// change) and/or `_rate` (per second), in that order, e.g.
/// `"gamma_max_accumulated_rate"`. Every step is measured from the previous
/// image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantitySpec {
    pub base: FieldQuantity,
    pub accumulated: bool,
    pub rate: bool,
}

impl QuantitySpec {
    /// The contour reduction over `image_range` (`None`: every image).
    pub fn reduction(self, image_range: Option<(usize, usize)>) -> ContourReduction {
        ContourReduction { window: image_range, rate: self.rate, accumulated: self.accumulated }
    }
}

impl std::str::FromStr for QuantitySpec {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        let (rest, rate) = s.strip_suffix("_rate").map_or((s, false), |r| (r, true));
        let (rest, accumulated) = rest.strip_suffix("_accumulated").map_or((rest, false), |r| (r, true));
        let base: FieldQuantity = rest.parse().map_err(|_| {
            let names: Vec<_> = FieldQuantity::ALL.iter().map(|q| q.name()).collect();
            Error::InvalidInput(format!(
                "quantity must be one of {names:?}, optionally followed by \"_accumulated\" \
                 and/or \"_rate\", got {s:?}"
            ))
        })?;
        Ok(QuantitySpec { base, accumulated, rate })
    }
}

/// How a per-image series is collapsed to one contour value.
///
/// The rows reduced are `window` (half-open `[start, stop)`; `None` = all).
/// Over more than one row the value is last-minus-first (or, if
/// `accumulated`, the sum of |row-to-row changes|); a single row gives that
/// row's value. With `rate` it is divided by the time elapsed between the
/// first and last rows (for a single row `k`: since row 0), from the
/// solution's stored `time`. Under `rate`, `R` is the speed `|Δ(u, v)| / Δt`,
/// and `ep1`, `ep2`, `gamma_max`, `theta_p` are the principal values/angle of
/// the strain-rate tensor `Δε / Δt`, not the change in the principal strains.
/// A zero time step gives NaN.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ContourReduction {
    pub window: Option<(usize, usize)>,
    pub rate: bool,
    pub accumulated: bool,
}

impl ContourReduction {
    /// The concrete `[start, stop)` rows for a solution of `inc_no` rows.
    pub fn range(&self, inc_no: usize) -> Result<(usize, usize), Error> {
        let (start, stop) = self.window.unwrap_or((0, inc_no));
        if start >= stop || stop > inc_no {
            return Err(Error::InvalidInput(format!(
                "window [{start}, {stop}) is empty or exceeds the {inc_no} images"
            )));
        }
        Ok((start, stop))
    }
}

/// `Δt` between rows `a` and `b`; NaN for a zero step.
fn elapsed(time: &[f64], a: usize, b: usize) -> f64 {
    let dt = time[b] - time[a];
    if dt == 0.0 { f64::NAN } else { dt }
}

/// The stored row times, or an error explaining how to supply them.
fn require_time(time: Option<&Vec<f64>>, inc_no: usize) -> Result<&[f64], Error> {
    match time {
        Some(t) if t.len() >= inc_no => Ok(&t[..inc_no]),
        _ => Err(Error::InvalidInput(
            "rates need image times, and this solution has none: pass time= (a time \
             increment, or one time per image) to the Sequence/Mesh, or use image file \
             names that carry a timestamp, then re-solve"
                .to_string(),
        )),
    }
}

impl ParticleSolution {
    /// The image range `image_range` (`None`: every image) checked against
    /// this solution's `inc_no` images.
    fn image_range(&self, image_range: Option<(usize, usize)>) -> Result<(usize, usize), Error> {
        ContourReduction { window: image_range, ..Default::default() }.range(self.inc_no())
    }

    /// `spec` for each step into images `start + 1 .. stop` of `image_range`
    /// (each from the previous image): the change, its size if accumulated,
    /// per second if a rate. Used to colour a particle's path segment by
    /// segment. Principal quantities under a rate are those of the
    /// strain-rate tensor (see [`ContourReduction`]).
    pub fn step_values(&self, spec: QuantitySpec, measure: StrainMeasure, image_range: Option<(usize, usize)>) -> Result<Array1<f64>, Error> {
        if spec.base == FieldQuantity::GammaMaxGrad {
            return Err(Error::InvalidInput("gamma_max_gradient needs the neighbouring particles: contour it from the Field".into()));
        }
        let (start, stop) = self.image_range(image_range)?;
        let red = spec.reduction(None);
        let time = if spec.rate { Some(require_time(self.time.as_ref(), self.inc_no())?) } else { None };
        (start + 1..stop)
            .map(|k| self.reduce(spec.base, measure, &red, (k - 1, k + 1), time, None))
            .collect::<Result<Vec<f64>, Error>>()
            .map(Array1::from)
    }

    /// `spec` through `image_range` for a history plot: the images it is
    /// given at and its values there. Without a rate, every image of the
    /// range: the change since the range's first image (the sum of the step
    /// sizes if accumulated), 0 there. With a rate, every step (the images
    /// it ends at): as [`Self::step_values`].
    pub fn history_values(&self, spec: QuantitySpec, measure: StrainMeasure, image_range: Option<(usize, usize)>) -> Result<(Vec<usize>, Array1<f64>), Error> {
        let (start, stop) = self.image_range(image_range)?;
        if spec.rate {
            return Ok(((start + 1..stop).collect(), self.step_values(spec, measure, Some((start, stop)))?));
        }
        if spec.base == FieldQuantity::GammaMaxGrad {
            return Err(Error::InvalidInput("gamma_max_gradient needs the neighbouring particles: contour it from the Field".into()));
        }
        let red = spec.reduction(None);
        let values = (start..stop)
            .map(|k| if k == start { Ok(0.0) } else { self.reduce(spec.base, measure, &red, (start, k + 1), None, None) })
            .collect::<Result<Vec<f64>, Error>>()?;
        Ok(((start..stop).collect(), Array1::from(values)))
    }

    /// One reduced value of `q` in `measure` over rows `[start, stop)` — see
    /// [`ContourReduction`]. `time` is required when `red.rate`; `grad` is
    /// this particle's `gamma_max` gradient `(inc_no, 2)` (needed only for
    /// [`FieldQuantity::GammaMaxGrad`]).
    fn reduce(
        &self,
        q: FieldQuantity,
        measure: StrainMeasure,
        red: &ContourReduction,
        (start, stop): (usize, usize),
        time: Option<&[f64]>,
        grad: Option<&Array2<f64>>,
    ) -> Result<f64, Error> {
        // Rows reduced and the time they span: a single row `k` under a rate
        // is its change since row 0.
        let (a, b) = if red.rate && stop - start == 1 { (0, start) } else { (start, stop - 1) };
        let reduce_scalar = |v: &dyn Fn(usize) -> f64| -> f64 {
            if a == b {
                return if red.rate { f64::NAN } else if red.accumulated { 0.0 } else { v(b) };
            }
            if red.accumulated {
                (a + 1..=b).map(|i| (v(i) - v(i - 1)).abs()).sum()
            } else {
                v(b) - v(a)
            }
        };
        let per_second = |x: f64| match time {
            Some(t) if red.rate => x / elapsed(t, a, b),
            _ => x,
        };

        let scalar = |v: &dyn Fn(usize) -> f64| -> f64 {
            if !red.rate && stop - start == 1 {
                // A single row's own (cumulative) value, or 0 if absolute.
                return if red.accumulated { 0.0 } else { v(start) };
            }
            per_second(reduce_scalar(v))
        };

        Ok(match q {
            FieldQuantity::U | FieldQuantity::V => {
                let d = self.displacements();
                let c = if q == FieldQuantity::U { 0 } else { 1 };
                scalar(&|m| d[[m, c]])
            }
            FieldQuantity::R => {
                let d = self.displacements();
                if !red.rate {
                    scalar(&|m| d[[m, 0]].hypot(d[[m, 1]]))
                } else {
                    // Speed: magnitude of the displacement change.
                    let du = |i: usize, j: usize| (d[[j, 0]] - d[[i, 0]]).hypot(d[[j, 1]] - d[[i, 1]]);
                    if a == b {
                        f64::NAN
                    } else if red.accumulated {
                        per_second((a + 1..=b).map(|i| du(i - 1, i)).sum())
                    } else {
                        per_second(du(a, b))
                    }
                }
            }
            FieldQuantity::Ep1 | FieldQuantity::Ep2 | FieldQuantity::GammaMax | FieldQuantity::ThetaP
                if red.rate =>
            {
                // Principal value/angle of the strain-rate tensor.
                let c = q.strain_column().map_or(0, |(_, c)| c);
                let e = self.strain(measure, StrainFrame::Cartesian);
                let of_delta = |i: usize, j: usize| {
                    let d = |col: usize| e[[j, col]] - e[[i, col]];
                    let (ep1, ep2, theta) = principal_2x2(d(0), d(1), d(2));
                    [ep1, ep2, ep1 - ep2, theta][c]
                };
                if c == 3 {
                    if red.accumulated {
                        return Err(Error::InvalidInput(
                            "theta_p is an angle: absolute=True has no meaning for its rate".to_string(),
                        ));
                    }
                    if a == b { f64::NAN } else { of_delta(a, b) }
                } else if a == b {
                    f64::NAN
                } else if red.accumulated {
                    per_second((a + 1..=b).map(|i| of_delta(i - 1, i).abs()).sum())
                } else {
                    per_second(of_delta(a, b))
                }
            }
            FieldQuantity::Rotation => {
                let f = self.deformation_gradients();
                scalar(&|m| (f[[m, 2]] - f[[m, 1]]).atan2(f[[m, 0]] + f[[m, 3]]).to_degrees())
            }
            FieldQuantity::GammaMaxGrad => {
                let g = grad.ok_or_else(|| Error::InvalidInput(
                    "gamma_max_gradient needs the neighbouring particles: use Field.contour()".to_string(),
                ))?;
                // Each component reduced separately, then the magnitude.
                scalar(&|m| g[[m, 0]]).hypot(scalar(&|m| g[[m, 1]]))
            }
            _ => {
                let (frame, c) = q.strain_column().expect("every other quantity is a strain column");
                let e = self.strain(measure, frame);
                scalar(&|m| e[[m, c]])
            }
        })
    }
}

/// The rows [`ParticleSolution::reduce`] reads for `red` over `[start, stop)`.
fn rows_read(red: &ContourReduction, (start, stop): (usize, usize)) -> Vec<usize> {
    if !red.rate && stop - start == 1 {
        return vec![start];
    }
    let (a, b) = if red.rate && stop - start == 1 { (0, start) } else { (start, stop - 1) };
    if red.accumulated { (a..=b).collect() } else { vec![a, b] }
}

impl FieldSolution {
    /// Number of increments (rows) in every particle's history.
    pub fn inc_no(&self) -> usize {
        self.particles.first().map_or(0, |p| p.inc_no())
    }

    /// The `[start, stop)` rows `red` reduces over.
    pub fn contour_range(&self, red: &ContourReduction) -> Result<(usize, usize), Error> {
        red.range(self.inc_no())
    }

    /// One reduced value of `q` in `measure` per particle — see
    /// [`ContourReduction`]. Strains are derived from each particle's
    /// increments on the spot.
    ///
    /// Errors if `q` is `gamma_max_grad` and the field was solved with
    /// `StrainMethod::Mesh` (no meshless radius to take the gradient over),
    /// or if `red.rate` and the solution has no `time`.
    pub fn contour_values(&self, q: FieldQuantity, measure: StrainMeasure, red: &ContourReduction) -> Result<Array1<f64>, Error> {
        let range = self.contour_range(red)?;
        let time = if red.rate { Some(require_time(self.time.as_ref(), self.inc_no())?) } else { None };
        let grads = if q == FieldQuantity::GammaMaxGrad {
            Some(self.gamma_max_gradients(measure, &rows_read(red, range))?)
        } else {
            None
        };
        self.particles
            .par_iter()
            .enumerate()
            .map(|(i, p)| p.reduce(q, measure, red, range, time, grads.as_ref().map(|g| &g[i])))
            .collect::<Result<Vec<f64>, Error>>()
            .map(Array1::from)
    }

    /// [`ParticleSolution::step_values`] for every particle,
    /// `(n_particles, n_steps)`.
    pub fn step_values(&self, spec: QuantitySpec, measure: StrainMeasure, image_range: Option<(usize, usize)>) -> Result<Array2<f64>, Error> {
        let rows: Vec<Array1<f64>> = self.particles
            .par_iter()
            .map(|p| p.step_values(spec, measure, image_range))
            .collect::<Result<_, _>>()?;
        let n_steps = rows.first().map_or(0, |r| r.len());
        Ok(Array2::from_shape_fn((rows.len(), n_steps), |(i, k)| rows[i][k]))
    }

    /// Every particle's displacement in every image, `(n_particles, inc_no, 2)`.
    pub fn displacements(&self) -> ndarray::Array3<f64> {
        let per: Vec<Array2<f64>> = self.particles.par_iter().map(|p| p.displacements()).collect();
        ndarray::Array3::from_shape_fn((per.len(), self.inc_no(), 2), |(i, m, c)| per[i][[m, c]])
    }

    /// Every particle's position in every image, `(n_particles, inc_no, 2)`.
    pub fn positions(&self) -> ndarray::Array3<f64> {
        let per: Vec<Array2<f64>> = self.particles.par_iter().map(|p| p.coordinates()).collect();
        ndarray::Array3::from_shape_fn((per.len(), self.inc_no(), 2), |(i, m, c)| per[i][[m, c]])
    }

    /// [`Self::positions`] in image pixels (see
    /// [`ParticleSolution::image_coordinates`]), for drawing over the image.
    pub fn image_positions(&self) -> ndarray::Array3<f64> {
        let per: Vec<Array2<f64>> = self.particles.par_iter().map(|p| p.image_coordinates()).collect();
        ndarray::Array3::from_shape_fn((per.len(), self.inc_no(), 2), |(i, m, c)| per[i][[m, c]])
    }

    /// Every particle's strain in `measure` and `frame`,
    /// `(n_particles, inc_no, k)` — see [`ParticleSolution::strain`].
    pub fn strain(&self, measure: StrainMeasure, frame: StrainFrame) -> ndarray::Array3<f64> {
        let (n, rows, k) = (self.particles.len(), self.inc_no(), frame.width());
        let per: Vec<Array2<f64>> = self.particles.par_iter().map(|p| p.strain(measure, frame)).collect();
        ndarray::Array3::from_shape_fn((n, rows, k), |(i, m, c)| per[i][[m, c]])
    }

    /// The meshless radius the gradient of `gamma_max` is taken over: the
    /// solve's own (meshless), or the default (subset average / element
    /// warps). `None` under `StrainMethod::Mesh` or without stored settings.
    fn gradient_params(&self) -> Option<MeshlessParams> {
        match &self.particles.first()?.config.as_ref()?.strain_method {
            StrainMethod::Meshless(params) => Some(params.clone()),
            StrainMethod::Subsets | StrainMethod::ElementWarps => Some(MeshlessParams::default()),
            StrainMethod::Mesh => None,
        }
    }

    /// Spatial gradient `[dγ/dx, dγ/dy]` of `gamma_max` in `measure`, per
    /// particle `(inc_no, 2)`, at the particles' positions in each of `rows`
    /// (NaN elsewhere).
    fn gamma_max_gradients(&self, measure: StrainMeasure, rows: &[usize]) -> Result<Vec<Array2<f64>>, Error> {
        let params = self.gradient_params().ok_or_else(|| Error::InvalidInput(
            "gamma_max_gradient is not available under the mesh (shape-function) strain method"
                .to_string(),
        ))?;
        let n = self.particles.len();
        let inc_no = self.inc_no();
        let gamma: Vec<Array2<f64>> = self.particles.par_iter().map(|p| p.strain(measure, StrainFrame::Principal)).collect();
        let coords: Vec<Array2<f64>> = self.particles.par_iter().map(|p| p.coordinates()).collect();
        let mut grads = vec![Array2::<f64>::from_elem((inc_no, 2), f64::NAN); n];
        for &m in rows {
            let xy = Array2::from_shape_fn((n, 2), |(i, j)| coords[i][[m, j]]);
            let values = Array1::from_shape_fn(n, |i| gamma[i][[m, 2]]);
            let g = meshless_scalar_gradient_batch(xy.view(), xy.view(), values.view(), &params);
            for i in 0..n {
                grads[i][[m, 0]] = g[[i, 0]];
                grads[i][[m, 1]] = g[[i, 1]];
            }
        }
        Ok(grads)
    }

    /// Particle positions to draw a contour at, `(N, 2)`: the initial
    /// coordinates, or (`deformed`) the positions at the last increment of
    /// `red`'s window.
    pub fn contour_coordinates(&self, deformed: bool, red: &ContourReduction) -> Result<Array2<f64>, Error> {
        if !deformed {
            return Ok(self.initial_coordinates.clone());
        }
        let (_, stop) = self.contour_range(red)?;
        let mut out = Array2::<f64>::zeros((self.particles.len(), 2));
        for (i, p) in self.particles.iter().enumerate() {
            let c = p.image_coordinates();
            out[[i, 0]] = c[[stop - 1, 0]];
            out[[i, 1]] = c[[stop - 1, 1]];
        }
        Ok(out)
    }

    /// Delaunay triangulation of the initial coordinates, `(M, 3)` particle
    /// indices, with every triangle that leaves the field's [`FieldRegion`]
    /// removed (its centroid or any edge midpoint lies outside the boundary
    /// or inside an exclusion). Without a stored region (pre-0x08 files) the
    /// full convex hull is returned.
    ///
    /// Always built in the reference configuration, so the same triangles
    /// stay valid when drawn at deformed positions.
    pub fn contour_triangles(&self) -> Array2<usize> {
        let tris = delaunay(self.initial_coordinates.view());
        let Some(region) = &self.region else { return tris };
        let c = &self.initial_coordinates;
        let pt = |i: usize| [c[[i, 0]], c[[i, 1]]];
        let mid = |a: [f64; 2], b: [f64; 2]| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let kept: Vec<usize> = tris
            .rows()
            .into_iter()
            .filter(|t| {
                let (a, b, d) = (pt(t[0]), pt(t[1]), pt(t[2]));
                let centroid = [(a[0] + b[0] + d[0]) / 3.0, (a[1] + b[1] + d[1]) / 3.0];
                [centroid, mid(a, b), mid(b, d), mid(d, a)].iter().all(|&p| region.contains(p))
            })
            .flat_map(|t| [t[0], t[1], t[2]])
            .collect();
        Array2::from_shape_vec((kept.len() / 3, 3), kept).expect("3 indices pushed per triangle")
    }
}

/// Unconstrained Delaunay triangulation of `points` `(N, 2)`, as `(M, 3)`
/// indices into `points`. Duplicate points share the first one's index;
/// non-finite points are skipped.
pub fn delaunay(points: ArrayView2<f64>) -> Array2<usize> {
    use spade::{DelaunayTriangulation, Point2, Triangulation};
    let mut dt = DelaunayTriangulation::<Point2<f64>>::new();
    // spade vertex index -> input row (duplicates are merged into one vertex).
    let mut original = Vec::with_capacity(points.nrows());
    for i in 0..points.nrows() {
        let (x, y) = (points[[i, 0]], points[[i, 1]]);
        if !(x.is_finite() && y.is_finite()) {
            continue;
        }
        if let Ok(h) = dt.insert(Point2::new(x, y)) {
            if h.index() == original.len() {
                original.push(i);
            }
        }
    }
    let idx: Vec<usize> = dt
        .inner_faces()
        .flat_map(|f| f.vertices().map(|v| original[v.fix().index()]))
        .collect();
    Array2::from_shape_vec((idx.len() / 3, 3), idx).expect("3 vertices per face")
}

// ---------------------------------------------------------------------------
// Unit tests (Phase 6 — updated for new API)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        mesh::element_centroid_positions, particle::MeshlessParams, sequence::SequenceSolution,
    };
    use ndarray::array;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn unit_square_mesh() -> (Array2<f64>, Array2<usize>) {
        let nodes = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let elems = array![[0usize, 1, 2], [1, 3, 2]];
        (nodes, elems)
    }

    fn pure_translation_disps(u: f64, v: f64) -> Array2<f64> {
        array![[u, v], [u, v], [u, v], [u, v]]
    }

    fn make_mesh_sol(nodes: &Array2<f64>, elems: &Array2<usize>, disps: &Array2<f64>)
        -> crate::mesh::MeshSolution
    {
        let centroids = element_centroid_positions(nodes, elems);
        let n = nodes.nrows();
        crate::mesh::MeshSolution {
            nodes: nodes.clone(),
            elements: elems.clone(),
            boundary: (0..n).collect(),
            exclusions: vec![],
            centroids,
            areas: Array1::from_vec(vec![0.5; elems.nrows()]),
            element_displacements: crate::displacement::Displacements::zeros(elems.nrows(), 2),
            displacements: disps.clone(),
            c_zncc: Array1::ones(n),
            warps: Array2::zeros((n, 6)),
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

    fn make_seq(mesh_sols: Vec<crate::mesh::MeshSolution>, ref_updates: Vec<bool>)
        -> Arc<SequenceSolution>
    {
        let mesh_solutions: Vec<Arc<crate::mesh::MeshSolution>> =
            mesh_sols.into_iter().map(Arc::new).collect();
        Arc::new(SequenceSolution {
            mesh_solutions,
            mesh_paths: vec![],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: ref_updates,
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
        })
    }

    // -----------------------------------------------------------------------
    // distribute_particles — Tier A (atol = 1e-12)
    // -----------------------------------------------------------------------

    #[test]
    fn test_distribute_particles_centroids() {
        let (nodes, elems) = unit_square_mesh();
        let (coords, _) = distribute_particles(&nodes, &elems, 1.0);
        let c0 = [
            (nodes[[0, 0]] + nodes[[1, 0]] + nodes[[2, 0]]) / 3.0,
            (nodes[[0, 1]] + nodes[[1, 1]] + nodes[[2, 1]]) / 3.0,
        ];
        assert!((coords[[0, 0]] - c0[0]).abs() < 1e-12);
        assert!((coords[[0, 1]] - c0[1]).abs() < 1e-12);
    }

    #[test]
    fn test_distribute_particles_volumes_unit_square() {
        let (nodes, elems) = unit_square_mesh();
        let (_, vols) = distribute_particles(&nodes, &elems, 1.0);
        assert!((vols[0] - 0.5).abs() < 1e-12, "vol[0]={}", vols[0]);
        assert!((vols[1] - 0.5).abs() < 1e-12, "vol[1]={}", vols[1]);
    }

    #[test]
    fn test_distribute_particles_total_area_unit_square() {
        let (nodes, elems) = unit_square_mesh();
        let (_, vols) = distribute_particles(&nodes, &elems, 1.0);
        assert!((vols.sum() - 1.0).abs() < 1e-12, "sum={}", vols.sum());
    }

    #[test]
    fn test_distribute_particles_depth_scaling() {
        let (nodes, elems) = unit_square_mesh();
        let (_, vols_1) = distribute_particles(&nodes, &elems, 1.0);
        let (_, vols_3) = distribute_particles(&nodes, &elems, 3.0);
        for i in 0..2 {
            assert!((vols_3[i] - vols_1[i] * 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_distribute_particles_single_triangle() {
        let nodes = array![[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]];
        let elems = array![[0usize, 1, 2]];
        let (coords, vols) = distribute_particles(&nodes, &elems, 1.0);
        assert!((coords[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((coords[[0, 1]] - 1.0/3.0).abs() < 1e-12);
        assert!((vols[0] - 1.0).abs() < 1e-12, "area={}", vols[0]);
    }

    #[test]
    fn test_distribute_particles_uses_only_corner_nodes() {
        let (nodes, _) = unit_square_mesh();
        let elems_o1 = array![[0usize, 1, 2], [1, 3, 2]];
        let elems_o2 = array![[0usize, 1, 2, 0, 0, 0], [1, 3, 2, 0, 0, 0]];
        let (coords_o1, vols_o1) = distribute_particles(&nodes, &elems_o1, 1.0);
        let (coords_o2, vols_o2) = distribute_particles(&nodes, &elems_o2, 1.0);
        for i in 0..2 {
            assert!((coords_o1[[i, 0]] - coords_o2[[i, 0]]).abs() < 1e-12);
            assert!((vols_o1[i] - vols_o2[i]).abs() < 1e-12);
        }
    }

    // -----------------------------------------------------------------------
    // Field::new validation
    // -----------------------------------------------------------------------

    fn single_mesh_seq(disps: &Array2<f64>) -> Arc<SequenceSolution> {
        let (nodes, elems) = unit_square_mesh();
        make_seq(vec![make_mesh_sol(&nodes, &elems, disps)], vec![false])
    }

    fn two_mesh_seq(disps: &Array2<f64>, ref_updates: Vec<bool>) -> Arc<SequenceSolution> {
        let (nodes, elems) = unit_square_mesh();
        make_seq(
            vec![make_mesh_sol(&nodes, &elems, disps), make_mesh_sol(&nodes, &elems, disps)],
            ref_updates,
        )
    }

    #[test]
    fn test_field_new_from_sequence_valid() {
        let seq = single_mesh_seq(&Array2::<f64>::zeros((4, 2)));
        let f = Field::new(Arc::clone(&seq), FieldDistribution::FromSequence, true, 1.0);
        assert!(f.is_ok());
        let f = f.unwrap();
        assert_eq!(f.n_particles(), 2);
        assert!(!f.solved());
    }

    #[test]
    fn test_field_new_explicit_wrong_volumes_length() {
        let seq = single_mesh_seq(&Array2::<f64>::zeros((4, 2)));
        let (nodes, elems) = unit_square_mesh();
        let (coords, _) = distribute_particles(&nodes, &elems, 1.0);
        let vols = array![0.5f64];
        let dist = FieldDistribution::Explicit { coordinates: coords, volumes: vols };
        assert!(Field::new(seq, dist, true, 1.0).is_err());
    }

    #[test]
    fn test_field_new_explicit_zero_volume() {
        let seq = single_mesh_seq(&Array2::<f64>::zeros((4, 2)));
        let (nodes, elems) = unit_square_mesh();
        let (coords, _) = distribute_particles(&nodes, &elems, 1.0);
        let vols = array![0.0f64, 0.5];
        let dist = FieldDistribution::Explicit { coordinates: coords, volumes: vols };
        assert!(Field::new(seq, dist, true, 1.0).is_err());
    }

    #[test]
    fn test_field_new_bad_depth() {
        let seq = single_mesh_seq(&Array2::<f64>::zeros((4, 2)));
        assert!(Field::new(seq, FieldDistribution::FromSequence, true, 0.0).is_err());
    }

    // -----------------------------------------------------------------------
    // Field::solve integration tests — Tier B (rtol = 1e-8)
    // -----------------------------------------------------------------------

    fn make_field_from_seq(seq: Arc<SequenceSolution>, track: bool) -> Field {
        Field::new(seq, FieldDistribution::FromSequence, track, 1.0).unwrap()
    }

    #[test]
    fn test_field_solve_pure_translation_no_strain() {
        let disps = pure_translation_disps(0.3, 0.1);
        let mut field = make_field_from_seq(single_mesh_seq(&disps), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        assert_eq!(sol.particles.len(), 2);
        for p in &sol.particles {
            for j in 2..6 {
                assert!(p.accumulated_displacements().to_warps()[[1, j]].abs() < 1e-10, "warp[1,{j}]={}", p.accumulated_displacements().to_warps()[[1, j]]);
            }
        }
    }

    #[test]
    fn test_field_solve_lagrangian_coordinate_shift() {
        let (nodes, elems) = unit_square_mesh();
        let u = 0.25_f64;
        let disps = pure_translation_disps(u, 0.0);
        let (coords, vols) = distribute_particles(&nodes, &elems, 1.0);
        let initial_coords = coords.clone();
        let seq = single_mesh_seq(&disps);
        let dist = FieldDistribution::Explicit { coordinates: coords, volumes: vols };
        let mut field = Field::new(Arc::clone(&seq), dist, true, 1.0).unwrap();
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        for (pi, p) in sol.particles.iter().enumerate() {
            assert!(
                (p.coordinates()[[1, 0]] - (initial_coords[[pi, 0]] + u)).abs() < 1e-10,
                "particle {pi} x={}", p.coordinates()[[1, 0]]
            );
        }
    }

    #[test]
    fn test_field_solve_eulerian_coordinates_fixed() {
        let (nodes, elems) = unit_square_mesh();
        let disps = pure_translation_disps(0.3, -0.1);
        let (coords, vols) = distribute_particles(&nodes, &elems, 1.0);
        let initial_coords = coords.clone();
        let seq = single_mesh_seq(&disps);
        let dist = FieldDistribution::Explicit { coordinates: coords, volumes: vols };
        let mut field = Field::new(seq, dist, false, 1.0).unwrap();
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        for (pi, p) in sol.particles.iter().enumerate() {
            assert!(
                (p.coordinates()[[1, 0]] - initial_coords[[pi, 0]]).abs() < 1e-12,
                "particle {pi} should not move"
            );
        }
    }

    #[test]
    fn test_field_solve_vol_totals_shape() {
        let disps = Array2::<f64>::zeros((4, 2));
        let mut field = make_field_from_seq(two_mesh_seq(&disps, vec![false, false]), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        assert_eq!(field.solution().unwrap().vol_totals.len(), 3);
    }

    #[test]
    fn test_field_solve_vol_totals_pure_translation() {
        let (nodes, elems) = unit_square_mesh();
        let disps = pure_translation_disps(0.2, 0.0);
        let (_, vols) = distribute_particles(&nodes, &elems, 1.0);
        let total_initial = vols.sum();
        let mut field = make_field_from_seq(single_mesh_seq(&disps), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        assert!((sol.vol_totals[0] - total_initial).abs() < 1e-10, "vt[0]={}", sol.vol_totals[0]);
        assert!((sol.vol_totals[1] - total_initial).abs() < 1e-10, "vt[1]={}", sol.vol_totals[1]);
    }

    #[test]
    fn test_field_solve_sets_solved_flag() {
        let disps = Array2::<f64>::zeros((4, 2));
        let mut field = make_field_from_seq(single_mesh_seq(&disps), true);
        assert!(!field.solved());
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        assert!(field.solved());
    }

    #[test]
    fn test_field_solve_ref_update_register() {
        let disps = Array2::<f64>::zeros((4, 2));
        let mut field = make_field_from_seq(two_mesh_seq(&disps, vec![false, true]), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        assert_eq!(field.solution().unwrap().reference_update_register, vec![1]);
    }

    #[test]
    fn test_field_solve_particle_count() {
        let disps = Array2::<f64>::zeros((4, 2));
        let mut field = make_field_from_seq(single_mesh_seq(&disps), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        assert_eq!(field.solution().unwrap().particles.len(), 2);
    }

    #[test]
    fn test_field_solve_x_stretch_eps_xx() {
        let nodes = array![[0.0, 0.0_f64], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let elems = array![[0usize, 1, 2], [1, 3, 2]];
        let disps = array![[0.0, 0.0_f64], [0.1, 0.0], [0.0, 0.0], [0.1, 0.0]];
        let seq = make_seq(vec![make_mesh_sol(&nodes, &elems, &disps)], vec![false]);
        let mut field = make_field_from_seq(seq, true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        for p in &sol.particles {
            assert!((p.displacement_increments.to_warps()[[1, 2]] - 0.1).abs() < 1e-8, "incs[1,2]={}", p.displacement_increments.to_warps()[[1, 2]]);
        }
    }

    #[test]
    fn test_field_solve_two_increments() {
        let disps = pure_translation_disps(0.1, 0.0);
        let mut field = make_field_from_seq(two_mesh_seq(&disps, vec![false, false]), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        for p in &sol.particles {
            assert_eq!(p.inc_no(), 3);
        }
    }

    #[test]
    fn test_field_solution_initial_coordinates() {
        let disps = Array2::<f64>::zeros((4, 2));
        let mut field = make_field_from_seq(single_mesh_seq(&disps), true);
        let initial = field.coordinates.clone();
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        assert_eq!(field.solution().unwrap().initial_coordinates, initial);
    }

    // -----------------------------------------------------------------------
    // Saved-by-reference: Field::new and Field::solve load from disk
    // -----------------------------------------------------------------------

    fn make_saved_by_ref_field_seq(
        tag: &str,
        mesh_sols: Vec<crate::mesh::MeshSolution>,
        ref_updates: Vec<bool>,
    ) -> (Arc<SequenceSolution>, Vec<std::path::PathBuf>) {
        let paths: Vec<_> = mesh_sols.iter().enumerate().map(|(i, _)| {
            std::env::temp_dir().join(format!("geopyv_test_field_{tag}_{i}.pyv"))
        }).collect();
        for (i, ms) in mesh_sols.iter().enumerate() {
            crate::io::save(&paths[i], &crate::io::GeopyvObject::Mesh(ms.clone())).unwrap();
        }
        let sol = Arc::new(SequenceSolution {
            mesh_solutions: vec![],
            mesh_paths: paths.clone(),
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: ref_updates,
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
        });
        (sol, paths)
    }

    #[test]
    fn test_field_new_saved_by_reference() {
        let (nodes, elems) = unit_square_mesh();
        let disps = pure_translation_disps(0.0, 0.0);
        let ms = make_mesh_sol(&nodes, &elems, &disps);
        let (seq, paths) = make_saved_by_ref_field_seq("new_sbr", vec![ms], vec![false]);

        let f = Field::new(Arc::clone(&seq), FieldDistribution::FromSequence, true, 1.0);
        assert!(f.is_ok(), "Field::new should succeed for saved-by-reference sequence");
        assert_eq!(f.unwrap().n_particles(), 2);

        for p in paths { let _ = std::fs::remove_file(p); }
    }

    #[test]
    fn test_field_new_empty_saved_by_reference_returns_err() {
        let seq = Arc::new(SequenceSolution {
            mesh_solutions: vec![],
            mesh_paths: vec![],
            all_converged: false,
            unsolvable: true,
            override_log: vec![],
            reference_updates: vec![],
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
        });
        assert!(Field::new(seq, FieldDistribution::FromSequence, true, 1.0).is_err());
    }

    #[test]
    fn test_field_solve_saved_by_reference_pure_translation() {
        let (nodes, elems) = unit_square_mesh();
        let u = 0.25_f64;
        let disps = pure_translation_disps(u, 0.0);
        let ms = make_mesh_sol(&nodes, &elems, &disps);
        let (seq, paths) = make_saved_by_ref_field_seq("pt_sbr", vec![ms], vec![false]);

        let mut field = make_field_from_seq(Arc::clone(&seq), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();

        let sol = field.solution().unwrap();
        assert_eq!(sol.particles.len(), 2);
        for p in &sol.particles {
            for j in 2..6 {
                assert!(p.accumulated_displacements().to_warps()[[1, j]].abs() < 1e-9, "warp[1,{j}]={}", p.accumulated_displacements().to_warps()[[1, j]]);
            }
        }

        for path in paths { let _ = std::fs::remove_file(path); }
    }

    #[test]
    fn test_field_solve_saved_by_reference_two_increments() {
        let (nodes, elems) = unit_square_mesh();
        let disps = pure_translation_disps(0.1, 0.0);
        let ms0 = make_mesh_sol(&nodes, &elems, &disps);
        let ms1 = make_mesh_sol(&nodes, &elems, &disps);
        let (seq, paths) =
            make_saved_by_ref_field_seq("two_incr", vec![ms0, ms1], vec![false, false]);

        let mut field = make_field_from_seq(Arc::clone(&seq), true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();

        let sol = field.solution().unwrap();
        for p in &sol.particles {
            assert_eq!(p.inc_no(), 3);
        }

        for path in paths { let _ = std::fs::remove_file(path); }
    }

    #[test]
    fn test_field_solve_matches_in_memory_and_saved_by_reference() {
        // Both modes must produce identical strain increments.
        let (nodes, elems) = unit_square_mesh();
        let disps = array![[0.0, 0.0_f64], [0.1, 0.0], [0.0, 0.0], [0.1, 0.0]];
        let ms = make_mesh_sol(&nodes, &elems, &disps);

        // In-memory solve
        let seq_mem = make_seq(vec![ms.clone()], vec![false]);
        let mut field_mem = make_field_from_seq(seq_mem, true);
        field_mem.solve(0.0, true, None, StrainMethod::Mesh).unwrap();
        let sol_mem = field_mem.solution().unwrap();

        // Saved-by-reference solve
        let (seq_sbr, paths) =
            make_saved_by_ref_field_seq("match_sbr", vec![ms], vec![false]);
        let mut field_sbr = make_field_from_seq(Arc::clone(&seq_sbr), true);
        field_sbr.solve(0.0, true, None, StrainMethod::Mesh).unwrap();
        let sol_sbr = field_sbr.solution().unwrap();

        for (pm, ps) in sol_mem.particles.iter().zip(sol_sbr.particles.iter()) {
            for j in 0..6 {
                assert!((pm.displacement_increments.to_warps()[[1, j]] - ps.displacement_increments.to_warps()[[1, j]]).abs() < 1e-12,
                    "particle incs mismatch at j={j}: mem={} sbr={}",
                    pm.displacement_increments.to_warps()[[1, j]], ps.displacement_increments.to_warps()[[1, j]]);
            }
        }

        for path in paths { let _ = std::fs::remove_file(path); }
    }

    // -----------------------------------------------------------------------
    // Calibration integration
    // -----------------------------------------------------------------------

    /// A camera model whose net image<->object mapping is exactly the identity.
    /// See the identical helper in `particle.rs`'s tests for the derivation —
    /// `extmat` cannot literally be the identity matrix (divides by zero at
    /// z=0), so the depth (extmat[2,3]) and focal length must match instead.
    fn identity_calibration() -> CameraModel {
        let intmat = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut extmat = Array2::<f64>::eye(4);
        extmat[[2, 3]] = 1.0;
        crate::calibration::CameraModel::new(intmat, [0.0; 5], crate::calibration::Surface::Plane(crate::calibration::Plane::new(extmat).unwrap()), "mm".into()).unwrap()
    }

    /// Same as `identity_calibration` but with the focal length doubled, so
    /// i2o(imgpt) == 0.5 * imgpt for every point.
    fn half_scale_calibration() -> CameraModel {
        let intmat = array![[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let mut extmat = Array2::<f64>::eye(4);
        extmat[[2, 3]] = 1.0;
        crate::calibration::CameraModel::new(intmat, [0.0; 5], crate::calibration::Surface::Plane(crate::calibration::Plane::new(extmat).unwrap()), "mm".into()).unwrap()
    }

    #[test]
    fn test_field_calibrated_flag_true() {
        let disps = pure_translation_disps(0.5, 0.1);
        let mut field = make_field_from_seq(single_mesh_seq(&disps), true);
        let cal = identity_calibration();
        field.solve(0.0, true, Some(&cal), StrainMethod::Mesh).unwrap();
        assert!(field.solution().unwrap().calibrated);
    }

    /// A calibrated field keeps its region and drawing positions in image
    /// pixels, the same space as its initial coordinates, so its contour
    /// triangles survive and deformed positions land on the image.
    #[test]
    fn test_field_calibrated_draws_in_pixels() {
        let disps = pure_translation_disps(0.5, 0.1);
        let mut uncal = make_field_from_seq(single_mesh_seq(&disps), true);
        uncal.solve(0.0, true, None, StrainMethod::Mesh).unwrap();
        let mut cal = make_field_from_seq(single_mesh_seq(&disps), true);
        cal.solve(0.0, true, Some(&half_scale_calibration()), StrainMethod::Mesh).unwrap();
        let (u, c) = (uncal.solution().unwrap(), cal.solution().unwrap());
        assert_eq!(c.region.as_ref().unwrap().boundary, u.region.as_ref().unwrap().boundary);
        assert_eq!(c.contour_triangles(), u.contour_triangles());
        let red = ContourReduction::default();
        let (pu, pc) = (u.contour_coordinates(true, &red).unwrap(), c.contour_coordinates(true, &red).unwrap());
        assert!((&pu - &pc).iter().all(|d| d.abs() < 1e-9));
    }

    #[test]
    fn test_field_calibrated_flag_false() {
        let disps = pure_translation_disps(0.5, 0.1);
        let mut field = make_field_from_seq(single_mesh_seq(&disps), true);
        field.solve(0.0, true, None, StrainMethod::Mesh).unwrap();
        assert!(!field.solution().unwrap().calibrated);
    }

    #[test]
    fn test_field_calibrate_pure_scale() {
        // Same reasoning as Particle's pure_scale test: each particle's
        // displacement increment from its (also-scaled) reference should be
        // exactly 0.5x the uncalibrated pixel-space increment.
        let disps = pure_translation_disps(0.5, 0.1);

        let mut field_uncal = make_field_from_seq(single_mesh_seq(&disps), true);
        field_uncal.solve(0.0, true, None, StrainMethod::Mesh).unwrap();
        let sol_uncal = field_uncal.solution().unwrap();

        let cal = half_scale_calibration();
        let mut field_cal = make_field_from_seq(single_mesh_seq(&disps), true);
        field_cal.solve(0.0, true, Some(&cal), StrainMethod::Mesh).unwrap();
        let sol_cal = field_cal.solution().unwrap();

        for (p_uncal, p_cal) in sol_uncal.particles.iter().zip(sol_cal.particles.iter()) {
            let uncal_disp_x = p_uncal.coordinates()[[1, 0]] - p_uncal.coordinates()[[0, 0]];
            let cal_disp_x = p_cal.coordinates()[[1, 0]] - p_cal.coordinates()[[0, 0]];
            assert!(
                (cal_disp_x - 0.5 * uncal_disp_x).abs() < 1e-9,
                "{} vs {}", cal_disp_x, 0.5 * uncal_disp_x
            );
        }
    }

    // -----------------------------------------------------------------------
    // principal_strains / gamma_max_grad -- stored at solve time, not
    // recomputed at plot time.
    // -----------------------------------------------------------------------

    /// 4 triangles meeting at a centre node, corners of a 2x2 square -- same
    /// "cross" topology as tests/python/field/test_field.py's own
    /// NODES_GRID/ELEMS_GRID fixture. Gives 4 non-collinear particle
    /// centroids, the minimum needed for a well-conditioned 2D affine fit
    /// (unlike unit_square_mesh's 2 particles, which can only determine a
    /// 1D directional derivative).
    fn cross_mesh() -> (Array2<f64>, Array2<usize>) {
        let nodes = array![[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [1.0, 1.0]];
        let elems = array![[0usize, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]];
        (nodes, elems)
    }

    #[test]
    fn test_field_solve_principal_strains_matches_direct_call() {
        let (nodes, elems) = unit_square_mesh();
        let disps = array![[0.0, 0.0_f64], [0.1, 0.0], [0.0, 0.05], [0.1, 0.05]];
        let seq = make_seq(vec![make_mesh_sol(&nodes, &elems, &disps)], vec![false]);
        let mut field = make_field_from_seq(seq, true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        for p in &sol.particles {
            let expected = crate::particle::principal_strains(&crate::particle::accumulated_strains(&p.accumulated_displacements(), 1.0, true).0);
            let got = p.strain(StrainMeasure::True, StrainFrame::Principal);
            for i in 0..expected.nrows() {
                for j in 0..4 {
                    assert!(
                        (got[[i, j]] - expected[[i, j]]).abs() < 1e-12,
                        "row {i} col {j}: got {} expected {}", got[[i, j]], expected[[i, j]]
                    );
                }
            }
        }
    }

    #[test]
    fn test_field_solve_gamma_max_grad_none_when_mesh() {
        let (nodes, elems) = cross_mesh();
        let n = nodes.nrows();
        let disps = Array2::<f64>::zeros((n, 2));
        let seq = make_seq(vec![make_mesh_sol(&nodes, &elems, &disps)], vec![false]);
        let mut field = make_field_from_seq(seq, true);
        field.solve(1.0, true, None, StrainMethod::Mesh).unwrap();
        let sol = field.solution().unwrap();
        assert!(
            sol.contour_values(FieldQuantity::GammaMaxGrad, StrainMeasure::True, &ContourReduction::default()).is_err(),
            "gamma_max_gradient has no meshless radius under StrainMethod::Mesh"
        );
    }

    #[test]
    fn test_field_solve_gamma_max_grad_populated_and_nontrivial_when_meshless() {
        let (nodes, elems) = cross_mesh();
        let centroids = element_centroid_positions(&nodes, &elems);
        let n = nodes.nrows();
        // v = 0.01 * x^2 at each node: NOT affine, so a robust *local*
        // affine fit (StrainMethod::Meshless) picks up a position-dependent
        // dv/dx (steeper toward +x), hence a position-dependent gamma_max,
        // hence a genuinely non-zero spatial gradient to recover. A
        // globally-affine field would give every local fit the same slope
        // and the gradient would be exactly zero everywhere -- not a useful
        // wiring check.
        let mut p = Array2::<f64>::zeros((n, 6));
        for i in 0..n {
            let x = nodes[[i, 0]];
            p[[i, 1]] = 0.01 * x * x;
        }
        let mesh_sol = crate::mesh::MeshSolution {
            nodes: nodes.clone(),
            elements: elems.clone(),
            boundary: (0..n).collect(),
            exclusions: vec![],
            centroids,
            areas: Array1::from_vec(vec![0.5; elems.nrows()]),
            element_displacements: crate::displacement::Displacements::zeros(elems.nrows(), 2),
            displacements: Array2::zeros((n, 2)),
            c_zncc: Array1::ones(n),
            warps: p,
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
        };
        let seq = make_seq(vec![mesh_sol], vec![false]);
        let mut field = make_field_from_seq(seq, true);
        let params = MeshlessParams {
            radius: 10.0, quality_gate: None, min_neighbours: 3, max_iterations: 5, tukey_c: 4.685,
        };
        field.solve(0.0, true, None, StrainMethod::Meshless(params)).unwrap();
        let sol = field.solution().unwrap();
        assert_eq!(sol.particles.len(), 4);

        let at_1 = ContourReduction { window: Some((1, 2)), ..Default::default() };
        let g = sol.contour_values(FieldQuantity::GammaMaxGrad, StrainMeasure::True, &at_1).unwrap();
        assert_eq!(g.len(), 4);
        let any_nonzero = g.iter().any(|v| v.abs() > 1e-8);
        assert!(
            any_nonzero,
            "expected at least one particle to see a non-trivial gamma_max gradient from a \
             spatially-varying field"
        );
    }

    #[test]
    fn grid_particles_cell_centres_inside_boundary_outside_exclusions() {
        let boundary = ndarray::array![[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]];
        let hole = ndarray::array![[15.0, 15.0], [25.0, 15.0], [25.0, 25.0], [15.0, 25.0]];
        let (c, v) = grid_particles(boundary.view(), &[], 10.0, 2.0);
        assert_eq!(c.nrows(), 16);
        assert_eq!((c[[0, 0]], c[[0, 1]]), (5.0, 5.0));
        assert!(v.iter().all(|&x| x == 200.0));
        // The 10x10 hole contains no cell centre (centres at 5, 15, 25, 35)
        // except exactly on its edge — shrink it to remove one interior centre.
        let (c2, _) = grid_particles(boundary.view(), &[hole.view()], 20.0, 1.0);
        let (c3, _) = grid_particles(boundary.view(), &[], 20.0, 1.0);
        assert_eq!(c3.nrows(), 4);
        assert_eq!(c2.nrows(), 4, "20 px grid centres (10, 30) all lie outside the hole");
        let small_hole = ndarray::array![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let (c4, _) = grid_particles(boundary.view(), &[small_hole.view()], 10.0, 1.0);
        assert_eq!(c4.nrows(), 15, "the (5, 5) centre is excluded");
        let (c5, _) = grid_particles(boundary.view(), &[], 0.0, 1.0);
        assert_eq!(c5.nrows(), 0);
    }

    // -----------------------------------------------------------------------
    // Contour data
    // -----------------------------------------------------------------------

    /// A tracked particle at `xy` whose accumulated warps are `warps`, with
    /// its reference updated at `register`: the increments are rebuilt from
    /// the warps (normals undo the `ln(1 + .)` accumulation).
    fn particle_from_warps(warps: &Array2<f64>, register: Vec<usize>, xy: [f64; 2]) -> ParticleSolution {
        let mut sol = ParticleSolution {
            coordinate_0: xy,
            volume_0: 1.0,
            displacement_increments: crate::displacement::Displacements::zeros(warps.nrows(), if warps.ncols() >= 12 { 2 } else { 1 }),
            reference_update_register: register,
            track: true,
            image_0_path: None,
            calibrated: false,
            calibration: None,
            config: None,
            time: None,
        };
        let refs = sol.reference_rows();
        let mut incs = warps.clone();
        for k in 1..warps.nrows() {
            for j in 0..warps.ncols() {
                let d = warps[[k, j]] - warps[[refs[k], j]];
                incs[[k, j]] = if j == 2 || j == 5 { d.exp_m1() } else { d };
            }
        }
        sol.displacement_increments = crate::displacement::Displacements::from_warps(incs.view());
        sol
    }

    /// One particle whose `u`, `v` and true `ε_xx` (and so `ε_vol`) follow
    /// `series`, starting at `xy` (so it moves by `series` in x and y).
    fn series_particle_ref(series: &[f64], xy: [f64; 2], register: Vec<usize>) -> Arc<ParticleSolution> {
        let n = series.len();
        let col = Array1::from_vec(series.to_vec());
        let mut warps = Array2::<f64>::zeros((n, 6));
        warps.column_mut(0).assign(&col);
        warps.column_mut(1).assign(&col);
        warps.column_mut(2).assign(&col.mapv(|x| -x));
        Arc::new(particle_from_warps(&warps, register, xy))
    }

    fn series_particle(series: &[f64], xy: [f64; 2]) -> Arc<ParticleSolution> {
        series_particle_ref(series, xy, vec![])
    }

    fn field_sol(particles: Vec<Arc<ParticleSolution>>, region: Option<FieldRegion>) -> FieldSolution {
        let initial_coordinates = Array2::from_shape_fn((particles.len(), 2), |(i, j)| particles[i].coordinate_0[j]);
        let inc_no = particles[0].inc_no();
        FieldSolution {
            particles,
            initial_coordinates,
            vol_totals: Array1::ones(inc_no),
            reference_update_register: vec![],
            image_0_path: None,
            calibrated: false,
            calibration: None,
            depth: 1.0,
            track: true,
            region,
            time: None,
            boundary_positions: None,
            exclusion_positions: vec![],
        }
    }

    fn red(window: Option<(usize, usize)>, rate: bool, accumulated: bool) -> ContourReduction {
        ContourReduction { window, rate, accumulated }
    }

    fn timed(mut sol: FieldSolution, time: &[f64]) -> FieldSolution {
        sol.time = Some(time.to_vec());
        sol
    }

    #[test]
    fn contour_reduction_matches_python_reduce_series() {
        let sol = field_sol(vec![series_particle(&[0.0, 2.0, 1.0, 4.0], [0.0, 0.0])], None);
        let v = |r: ContourReduction| sol.contour_values(FieldQuantity::U, StrainMeasure::True, &r).unwrap()[0];
        assert_eq!(v(red(None, false, false)), 4.0, "last - first");
        assert_eq!(v(red(None, false, true)), 2.0 + 1.0 + 3.0, "sum |diff|");
        assert_eq!(v(red(Some((1, 3)), false, false)), -1.0, "window is half-open");
        assert_eq!(v(red(Some((1, 2)), false, false)), 2.0, "single value -> value");
        assert_eq!(v(red(Some((1, 2)), false, true)), 0.0, "single value, absolute -> 0");
        for bad in [(2, 2), (3, 1), (0, 5)] {
            assert!(sol.contour_values(FieldQuantity::U, StrainMeasure::True, &red(Some(bad), false, false)).is_err(), "{bad:?}");
        }
    }

    /// Rates divide by the elapsed time between the window's first and last
    /// rows — `n - 1` intervals for `n` rows (the old `dt` reduction divided
    /// by `n * dt`, under-reporting every rate) — and handle irregular times.
    #[test]
    fn contour_rate_uses_elapsed_time() {
        let sol = timed(
            field_sol(vec![series_particle(&[0.0, 2.0, 1.0, 4.0], [0.0, 0.0])], None),
            &[0.0, 0.5, 2.5, 3.0],
        );
        let v = |r: ContourReduction| sol.contour_values(FieldQuantity::U, StrainMeasure::True, &r).unwrap()[0];
        assert!((v(red(None, true, false)) - 4.0 / 3.0).abs() < 1e-15, "whole series");
        // One interval, rows 0 -> 1: (2 - 0) / 0.5, not / (2 * 0.5).
        assert!((v(red(Some((0, 2)), true, false)) - 4.0).abs() < 1e-15, "one interval");
        assert!((v(red(Some((1, 3)), true, false)) - (-0.5)).abs() < 1e-15, "irregular step");
        assert!((v(red(None, true, true)) - 6.0 / 3.0).abs() < 1e-15, "absolute rate");
        assert!((v(red(Some((3, 4)), true, false)) - 4.0 / 3.0).abs() < 1e-15, "single row: since row 0");
        assert!(v(red(Some((0, 1)), true, false)).is_nan(), "row 0 has no elapsed time");
        // No stored time -> error.
        let untimed = field_sol(vec![series_particle(&[0.0, 1.0], [0.0, 0.0])], None);
        assert!(untimed.contour_values(FieldQuantity::U, StrainMeasure::True, &red(None, true, false)).is_err());
        // Zero time step -> NaN, not inf.
        let flat = timed(field_sol(vec![series_particle(&[0.0, 1.0], [0.0, 0.0])], None), &[1.0, 1.0]);
        assert!(flat.contour_values(FieldQuantity::U, StrainMeasure::True, &red(None, true, false)).unwrap()[0].is_nan());
    }

    #[test]
    fn contour_one_step() {
        // The step into image k is the window (k - 1, k + 1).
        let sol = timed(
            field_sol(vec![series_particle_ref(&[0.0, 2.0, 3.0, 7.0, 8.0], [0.0, 0.0], vec![2])], None),
            &[0.0, 1.0, 2.0, 4.0, 8.0],
        );
        let step = |k: usize, rate| {
            let r = ContourReduction { window: Some((k - 1, k + 1)), rate, ..Default::default() };
            sol.contour_values(FieldQuantity::U, StrainMeasure::True, &r).unwrap()[0]
        };
        assert_eq!(step(2, false), 1.0);
        assert_eq!(step(4, false), 1.0);
        assert!((step(4, true) - 1.0 / 4.0).abs() < 1e-15);
        assert_eq!(sol.contour_range(&ContourReduction { window: Some((3, 5)), ..Default::default() }).unwrap(), (3, 5));
        for bad in [(2, 2), (0, 6)] {
            let r = ContourReduction { window: Some(bad), ..Default::default() };
            assert!(sol.contour_values(FieldQuantity::U, StrainMeasure::True, &r).is_err(), "{bad:?}");
        }
    }

    /// Under a rate, principal quantities come from the strain-rate tensor
    /// `Δε / Δt`, and R is the speed `|Δu| / Δt`.
    #[test]
    fn contour_rate_principal_from_rate_tensor() {
        // Row 1: pure eps_xx = 1. Row 2: adds eps_yy = 1, so Δε (1 -> 2) is
        // uniaxial in y while the principal-strain *change* would be zero.
        let mut w = Array2::<f64>::zeros((3, 6));
        w[[1, 2]] = -1.0;
        w[[2, 2]] = -1.0;
        w[[2, 5]] = -1.0;
        w[[2, 1]] = 3.0;
        let p = particle_from_warps(&w, vec![], [0.0, 0.0]);
        let sol = timed(field_sol(vec![Arc::new(p)], None), &[0.0, 1.0, 3.0]);
        let r = ContourReduction { window: Some((1, 3)), rate: true, ..Default::default() };
        let v = |q| sol.contour_values(q, StrainMeasure::True, &r).unwrap()[0];
        assert!((v(FieldQuantity::Ep1) - 0.5).abs() < 1e-15, "Δε_yy / Δt");
        assert!(v(FieldQuantity::Ep2).abs() < 1e-15);
        assert!((v(FieldQuantity::GammaMax) - 0.5).abs() < 1e-15);
        assert!((v(FieldQuantity::ThetaP).abs() - std::f64::consts::FRAC_PI_2).abs() < 1e-12, "angle, not divided");
        // Non-rate: change of the principal series (gamma_max 1 -> 0).
        let d = ContourReduction { window: Some((1, 3)), ..Default::default() };
        assert!((sol.contour_values(FieldQuantity::GammaMax, StrainMeasure::True, &d).unwrap()[0] + 1.0).abs() < 1e-15);
        // R: Δ(u, v) = (0, 3) over 2 s.
        assert!((v(FieldQuantity::R) - 1.5).abs() < 1e-15);
        let abs_theta = ContourReduction { accumulated: true, ..r };
        assert!(sol.contour_values(FieldQuantity::ThetaP, StrainMeasure::True, &abs_theta).is_err());
    }

    #[test]
    fn contour_values_quantities() {
        let sol = field_sol(vec![series_particle(&[0.0, 3.0], [0.0, 0.0])], None);
        let all = red(None, false, false);
        let v = |q| sol.contour_values(q, StrainMeasure::True, &all).unwrap()[0];
        assert_eq!(v(FieldQuantity::U), 3.0);
        assert_eq!(v(FieldQuantity::V), 3.0);
        assert!((v(FieldQuantity::R) - 18f64.sqrt()).abs() < 1e-12);
        assert_eq!(v(FieldQuantity::EpXx), 3.0);
        assert_eq!(v(FieldQuantity::EpYy), 0.0);
        assert_eq!(v(FieldQuantity::EpVol), 3.0);
        // Uniaxial ep_xx = 3: ep1 = 3, ep2 = 0, gamma_max = 3.
        assert!((v(FieldQuantity::Ep1) - 3.0).abs() < 1e-12);
        assert!(v(FieldQuantity::Ep2).abs() < 1e-12);
        assert!((v(FieldQuantity::GammaMax) - 3.0).abs() < 1e-12);
        for q in FieldQuantity::ALL {
            assert_eq!(q.name().parse::<FieldQuantity>().unwrap(), q);
        }
        assert!("bogus".parse::<FieldQuantity>().is_err());
    }

    #[test]
    fn contour_values_missing_gradient_errors() {
        // No stored solve settings: no meshless radius to take the gradient over.
        let sol = field_sol(vec![series_particle(&[0.0, 1.0], [0.0, 0.0])], None);
        assert!(sol.contour_values(FieldQuantity::GammaMaxGrad, StrainMeasure::True, &ContourReduction::default()).is_err());
        assert!(sol.contour_values(FieldQuantity::U, StrainMeasure::True, &ContourReduction::default()).is_ok());
    }

    #[test]
    fn contour_coordinates_reference_and_deformed() {
        let sol = field_sol(vec![series_particle(&[0.0, 1.0, 2.0], [5.0, 7.0])], None);
        let r = sol.contour_coordinates(false, &ContourReduction::default()).unwrap();
        assert_eq!((r[[0, 0]], r[[0, 1]]), (5.0, 7.0));
        let d = sol.contour_coordinates(true, &ContourReduction::default()).unwrap();
        assert_eq!((d[[0, 0]], d[[0, 1]]), (7.0, 9.0), "last increment");
        let d = sol.contour_coordinates(true, &red(Some((0, 2)), false, false)).unwrap();
        assert_eq!((d[[0, 0]], d[[0, 1]]), (6.0, 8.0), "window end is exclusive");
    }

    /// Grid of particles at `x, y in {0.5, 1.5, ..., n-0.5}`.
    fn grid_field(n: usize, region: Option<FieldRegion>) -> FieldSolution {
        let particles = (0..n * n)
            .map(|k| series_particle(&[0.0, 0.0], [(k / n) as f64 + 0.5, (k % n) as f64 + 0.5]))
            .collect();
        field_sol(particles, region)
    }

    fn square(lo: f64, hi: f64) -> Array2<f64> {
        ndarray::array![[lo, lo], [hi, lo], [hi, hi], [lo, hi]]
    }

    fn tri_centroids(sol: &FieldSolution, tris: &Array2<usize>) -> Vec<[f64; 2]> {
        let c = &sol.initial_coordinates;
        tris.rows().into_iter().map(|t| {
            [(0..3).map(|k| c[[t[k], 0]]).sum::<f64>() / 3.0, (0..3).map(|k| c[[t[k], 1]]).sum::<f64>() / 3.0]
        }).collect()
    }

    #[test]
    fn contour_triangles_without_region_cover_hull() {
        let sol = grid_field(4, None);
        assert_eq!(sol.contour_triangles().nrows(), 18, "3x3 cells, 2 triangles each");
    }

    #[test]
    fn contour_triangles_drop_exclusion() {
        let region = FieldRegion { boundary: square(0.0, 4.0), exclusions: vec![square(1.6, 2.4)] };
        let sol = grid_field(4, Some(region));
        let tris = sol.contour_triangles();
        assert_eq!(tris.nrows(), 16, "the centre cell's 2 triangles are removed");
        for c in tri_centroids(&sol, &tris) {
            assert!(!(1.5 < c[0] && c[0] < 2.5 && 1.5 < c[1] && c[1] < 2.5), "{c:?}");
        }
    }

    #[test]
    fn contour_triangles_drop_concave_notch() {
        // L-shape: [0,4]^2 minus the top-right [2,4]x[2,4] quadrant; only the
        // 12 grid points inside the L are particles, but their hull spans the notch.
        let boundary = ndarray::array![[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0]];
        let particles: Vec<_> = (0..16)
            .map(|k| [(k / 4) as f64 + 0.5, (k % 4) as f64 + 0.5])
            .filter(|p| !(p[0] > 2.0 && p[1] > 2.0))
            .map(|p| series_particle(&[0.0, 0.0], p))
            .collect();
        let unmasked = field_sol(particles.clone(), None).contour_triangles().nrows();
        let region = FieldRegion { boundary: boundary.clone(), exclusions: vec![] };
        let sol = field_sol(particles, Some(region.clone()));
        let tris = sol.contour_triangles();
        assert!(tris.nrows() < unmasked, "hull triangles across the notch are removed");
        assert_eq!(tris.nrows(), 10, "5 cells of the L, 2 triangles each");
        for c in tri_centroids(&sol, &tris) {
            assert!(region.contains(c), "{c:?}");
        }
    }

    #[test]
    fn delaunay_merges_duplicates_and_skips_nan() {
        let pts = ndarray::array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [f64::NAN, 0.0]];
        let t = delaunay(pts.view());
        assert_eq!(t.nrows(), 1);
        let mut idx: Vec<_> = t.row(0).to_vec();
        idx.sort();
        assert_eq!(idx, vec![0, 1, 2]);
    }

    #[test]
    fn solve_stores_region() {
        let seq = single_mesh_seq(&Array2::<f64>::zeros((4, 2)));
        let mut f = make_field_from_seq(Arc::clone(&seq), true);
        f.solve(0.0, true, None, StrainMethod::Mesh).unwrap();
        let r = f.solution().unwrap().region.as_ref().expect("taken from the first mesh");
        assert_eq!(r.boundary.nrows(), 4);

        let dist = FieldDistribution::Grid {
            boundary_nodes: square(0.0, 1.0),
            exclusion_nodes: vec![],
            spacing: 0.5,
        };
        let mut g = Field::new(seq, dist, true, 1.0).unwrap();
        g.solve(0.0, true, None, StrainMethod::Mesh).unwrap();
        assert_eq!(g.solution().unwrap().region.as_ref().unwrap().boundary, square(0.0, 1.0));
    }
}
