//! Particle tracking and strain-path computation.
//!
//! Translates `geopyv/src/geopyv/particle.py` (Particle class; all `geomat`
//! sections are excluded — no stress path, no friction work).
//!
//! # Architecture
//!
//! - Pure-math free functions (`barycentric_coordinates`,
//!   `displacement_increment`, `locate_element`, `accumulated_strains`) are exposed `pub` so
//!   they can be called by [`crate::field`] and tested in unit tests.
//! - [`Particle`] owns the accumulated state arrays; [`ParticleConfig`] holds
//!   solve parameters.
//! - [`Particle::solve_increment`] is the per-step method called by
//!   [`crate::field::Field`]; [`Particle::solve`] loops over a slice of mesh
//!   data.
//!
//! # Excluded from translation
//!
//! - `_stress_path`, stress-variant `_strain_path_full/inc` — require `geomat`
//! - `_stresses`, `_ps`, `_qs`, `_friction_works` data fields
//! - `model`, `state`, `parameters` arguments to `solve()`
//! - `_plotting_coordinates` — plotting only
//! - `_coord_map` — calibrated-space mapping (skip for uncalibrated)
//! - `ParticleBase.trace`, `history` — plotting
//! - `_check_update` filename comparison — replaced by explicit `ref_update`
//!   flag in `solve_increment`

use std::path::PathBuf;
use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::{
    calibration::CameraModel,
    displacement::{Displacements, PointDisplacement},
    masks::MaskShape,
    mesh::{shape_functions, MeshSolution},
    sequence::SequenceSolution,
    Error,
};

// ---------------------------------------------------------------------------
// ParticleSource — owned reference to mesh data
// ---------------------------------------------------------------------------

/// Source of mesh data for particle strain-path computation.
pub enum ParticleSource {
    Mesh(Arc<MeshSolution>),
    Sequence(Arc<SequenceSolution>),
    /// Reconstructed from a saved solution; mesh data is not available.
    Loaded { inc_no: usize, mesh_order: u8 },
}

impl ParticleSource {
    pub fn inc_no(&self) -> usize {
        match self {
            Self::Mesh(_) => 2,
            Self::Sequence(s) => s.n_meshes() + 1,
            Self::Loaded { inc_no, .. } => *inc_no,
        }
    }
    pub fn mesh_order(&self) -> u8 {
        match self {
            Self::Mesh(m) => m.mesh_order,
            Self::Sequence(s) => s.mesh_order,
            Self::Loaded { mesh_order, .. } => *mesh_order,
        }
    }
    pub fn image_0_path(&self) -> Option<&PathBuf> {
        match self {
            Self::Mesh(m) => Some(&m.f_img_path),
            Self::Sequence(s) => s.first_f_img_path.as_ref(),
            Self::Loaded { .. } => None,
        }
    }
    /// Load the mesh for increment `m`.
    ///
    /// For `Mesh` sources this clones the single in-memory solution.
    /// For `Sequence` sources this delegates to [`SequenceSolution::load_mesh_at`],
    /// which either clones from memory or deserialises from disk.
    pub fn load_mesh_at(&self, m: usize) -> Result<Arc<MeshSolution>, Error> {
        match self {
            Self::Mesh(ms) => Ok(Arc::clone(ms)),
            Self::Sequence(s) => s.load_mesh_at(m),
            Self::Loaded { .. } => Err(Error::InvalidInput(
                "cannot load mesh increments from a loaded Particle".to_string(),
            )),
        }
    }
    /// Number of mesh increments (1 for a single `Mesh` source; `n_pairs` for a sequence).
    pub fn n_meshes(&self) -> usize {
        match self {
            Self::Mesh(_) => 1,
            Self::Sequence(s) => s.n_meshes(),
            Self::Loaded { inc_no, .. } => inc_no.saturating_sub(1),
        }
    }
    /// Time of each row (image), seconds, if known — see [`crate::timing`].
    pub fn time(&self) -> Option<Vec<f64>> {
        match self {
            Self::Mesh(m) => m.time.map(|(f, g)| vec![f, g]),
            Self::Sequence(s) => s.row_times(s.n_meshes() + 1),
            Self::Loaded { .. } => None,
        }
    }
    pub fn ref_update_at(&self, m: usize) -> bool {
        match self {
            Self::Mesh(_) => false,
            Self::Sequence(s) => s.reference_updates.get(m).copied().unwrap_or(false),
            Self::Loaded { .. } => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Compute barycentric coordinates of `coordinate` inside a triangle.
///
/// Replicates `Particle._local_coordinates`.
///
/// # Arguments
/// * `coordinate`     — particle position [x, y]
/// * `element_nodes`  — node coordinates; at least 3 rows, 2 columns.
///                       Only the first 3 rows (corner nodes) are used.
///
/// # Returns
/// `(zeta, eta, theta, det_denom)`
/// where `zeta + eta + theta == 1` and `det_denom` is the denominator
/// determinant (= 2 × signed area of the triangle).  `zeta >= 0 && eta >= 0
/// && theta >= 0` iff `coordinate` is inside (or on the boundary of) the
/// triangle.
pub fn barycentric_coordinates(
    coordinate: [f64; 2],
    element_nodes: ArrayView2<f64>,
) -> (f64, f64, f64, f64) {
    // Python:
    //   A[1:, 0] = coordinate
    //   A[1:, 1:] = element_nodes[:3, :2].T
    // → A = [[1,    1,    1,    1   ],
    //        [px, n0.x, n1.x, n2.x ],
    //        [py, n0.y, n1.y, n2.y ]]
    let px = coordinate[0];
    let py = coordinate[1];
    let (n0x, n0y) = (element_nodes[[0, 0]], element_nodes[[0, 1]]);
    let (n1x, n1y) = (element_nodes[[1, 0]], element_nodes[[1, 1]]);
    let (n2x, n2y) = (element_nodes[[2, 0]], element_nodes[[2, 1]]);

    // det(A[:, [1,2,3]])
    let det_denom = det3(
        1.0, 1.0, 1.0,
        n0x, n1x, n2x,
        n0y, n1y, n2y,
    );
    // det(A[:, [0,2,3]])
    let det_zeta = det3(
        1.0, 1.0, 1.0,
        px, n1x, n2x,
        py, n1y, n2y,
    );
    // det(A[:, [0,3,1]])
    let det_eta = det3(
        1.0, 1.0, 1.0,
        px, n2x, n0x,
        py, n2y, n0y,
    );
    let zeta  = det_zeta / det_denom;
    let eta   = det_eta  / det_denom;
    let theta = 1.0 - zeta - eta;
    (zeta, eta, theta, det_denom)
}

#[inline]
fn det3(
    a00: f64, a01: f64, a02: f64,
    a10: f64, a11: f64, a12: f64,
    a20: f64, a21: f64, a22: f64,
) -> f64 {
    a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
}

/// The [`displacement_increment`] in the warp layout.
///
/// # Arguments
/// * `coordinate`     — current particle position [x, y]
/// * `element_nodes`  — `(3 or 6, 2)` node positions for the element
/// * `element_disps`  — `(3 or 6, 2)` node displacements for the element
/// * `mesh_order`     — 1 or 2
///
/// # Returns
/// Warp increment vector of length `6 * mesh_order`:
/// `[u, v, du/dx, dv/dx, du/dy, dv/dy, (6 higher-order terms for order-2)]`
fn shape_function_warp(
    coordinate: [f64; 2],
    element_nodes: ArrayView2<f64>,
    element_disps: ArrayView2<f64>,
    mesh_order: u8,
) -> Array1<f64> {
    let p_len = 6 * mesh_order as usize;
    let mut warp_inc = Array1::<f64>::zeros(p_len);

    let (zeta, eta, theta, det_denom) = barycentric_coordinates(coordinate, element_nodes);
    let (n, dn, d2n_opt) = shape_functions(mesh_order, zeta, eta, theta);

    // Interpolated displacement: warp_inc[0:2] = N @ u
    let disp = n.dot(&element_disps);   // (6or3,) dot (6or3, 2) → (2,)
    warp_inc[0] = disp[0];
    warp_inc[1] = disp[1];

    // 1st-order strain: (inv(J_x_T) @ J_u_T).flatten()
    // J_x_T = dN @ x  →  (2, 3or6) @ (3or6, 2) = (2, 2)
    // J_u_T = dN @ u  →  same shape
    let j_x_t = dn.dot(&element_nodes);    // (2, 2)
    let j_u_t = dn.dot(&element_disps);    // (2, 2)
    let inv_j = inv2x2(j_x_t.view());
    let grad_u = inv_j.dot(&j_u_t);        // (2, 2), grad_u[[i, j]] = d u_j / d x_i
    warp_inc[2] = grad_u[[0, 0]]; // du/dx
    warp_inc[3] = grad_u[[0, 1]]; // dv/dx
    warp_inc[4] = grad_u[[1, 0]]; // du/dy
    warp_inc[5] = grad_u[[1, 1]]; // dv/dy

    // 2nd-order strain (order-2 only)
    if mesh_order == 2 {
        let d2n = d2n_opt.unwrap();
        let k_u = d2n.dot(&element_disps); // (3, 2)

        let x = element_nodes;
        // dz = [[x[1,1]-x[2,1], x[2,1]-x[0,1]],
        //        [x[2,0]-x[1,0], x[0,0]-x[2,0]]] / det_denom
        let mut dz = Array2::<f64>::zeros((2, 2));
        dz[[0, 0]] = x[[1, 1]] - x[[2, 1]];
        dz[[0, 1]] = x[[2, 1]] - x[[0, 1]];
        dz[[1, 0]] = x[[2, 0]] - x[[1, 0]];
        dz[[1, 1]] = x[[0, 0]] - x[[2, 0]];
        let dz = dz / det_denom;

        // K_x_inv (3×3): second-order metric tensor
        let k_x_inv = build_k_x_inv(dz.view());

        let higher = k_x_inv.dot(&k_u); // (3, 2)
        // Flatten row-major into warp_inc[6..12]
        warp_inc[6]  = higher[[0, 0]];
        warp_inc[7]  = higher[[0, 1]];
        warp_inc[8]  = higher[[1, 0]];
        warp_inc[9]  = higher[[1, 1]];
        warp_inc[10] = higher[[2, 0]];
        warp_inc[11] = higher[[2, 1]];
    }

    warp_inc
}

/// The displacement increment at `coordinate` from the node displacements of
/// its element, through the element shape functions (the `mesh` strain
/// method). Replicates `Particle._warp_increment` (without the
/// plotting-coordinates side-effect).
///
/// * `element_nodes` — `(3 or 6, 2)` node positions for the element
/// * `element_disps` — `(3 or 6, 2)` node displacements for the element
/// * `mesh_order`    — 1 or 2 (2 adds the second gradient)
pub fn displacement_increment(
    coordinate: [f64; 2],
    element_nodes: ArrayView2<f64>,
    element_disps: ArrayView2<f64>,
    mesh_order: u8,
) -> PointDisplacement {
    PointDisplacement::from_warp(shape_function_warp(coordinate, element_nodes, element_disps, mesh_order).view())
}

/// The displacement increment at `coordinate` from the meshless (IRLS-robust
/// MLS) fit to the node displacements; see `meshless_warp`. Affine only: the
/// second gradient is zero for `order == 2`.
pub fn meshless_displacement_increment(
    coordinate: [f64; 2],
    nodes: ArrayView2<f64>,
    warps: ArrayView2<f64>,
    c_zncc: ArrayView1<f64>,
    params: &MeshlessParams,
    order: u8,
) -> PointDisplacement {
    let w = meshless_warp(coordinate, nodes, warps, c_zncc, params, 6 * order as usize);
    PointDisplacement::from_warp(w.view())
}

/// The displacement increment at `coordinate` from the subsets that hold and
/// keep it (the `overlapping_subsets` strain method); see `subsets_warp`.
pub fn subsets_displacement_increment(coordinate: [f64; 2], mesh: &MeshSolution, order: u8) -> PointDisplacement {
    PointDisplacement::from_warp(subsets_warp(coordinate, mesh, 6 * order as usize).view())
}

/// The displacement increment at `coordinate` from the subsets of its element
/// (the `element_subsets` strain method); see `element_subsets_warp`.
pub fn element_subsets_displacement_increment(coordinate: [f64; 2], mesh: &MeshSolution, order: u8) -> PointDisplacement {
    PointDisplacement::from_warp(element_subsets_warp(coordinate, mesh, 6 * order as usize).view())
}

/// Invert a 2×2 matrix analytically.
fn inv2x2(m: ArrayView2<f64>) -> Array2<f64> {
    let det = m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
    let inv_det = 1.0 / det;
    Array2::from_shape_vec(
        (2, 2),
        vec![
             m[[1, 1]] * inv_det, -m[[0, 1]] * inv_det,
            -m[[1, 0]] * inv_det,  m[[0, 0]] * inv_det,
        ],
    ).unwrap()
}

/// Build the 3×3 second-order metric tensor K_x_inv from the 2×2 dz matrix.
fn build_k_x_inv(dz: ArrayView2<f64>) -> Array2<f64> {
    let (d00, d01) = (dz[[0, 0]], dz[[0, 1]]);
    let (d10, d11) = (dz[[1, 0]], dz[[1, 1]]);
    Array2::from_shape_vec(
        (3, 3),
        vec![
            d00 * d00,  2.0 * d00 * d01,  d01 * d01,
            d00 * d10,  d00 * d11 + d01 * d10,  d01 * d11,
            d10 * d10,  2.0 * d10 * d11,  d11 * d11,
        ],
    ).unwrap()
}

// ---------------------------------------------------------------------------
// Meshless strain estimation
// ---------------------------------------------------------------------------

/// Fit-quality / neighbourhood-selection parameters for the meshless strain
/// estimator (see [`meshless_displacement_increment`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshlessParams {
    /// Neighbourhood search radius (pixels).
    pub radius: f64,
    /// Minimum node `c_zncc` to include as a neighbour; `None` disables the
    /// quality gate.
    pub quality_gate: Option<f64>,
    /// Minimum accepted neighbours before falling back to the single
    /// nearest node's own warp.
    pub min_neighbours: usize,
    /// Number of IRLS reweighting iterations.
    pub max_iterations: usize,
    /// Tukey biweight tuning constant.
    pub tukey_c: f64,
}

impl Default for MeshlessParams {
    fn default() -> Self {
        Self {
            radius: 50.0,
            quality_gate: None,
            min_neighbours: 6,
            max_iterations: 5,
            tukey_c: 4.685,
        }
    }
}

/// Strain-computation method for [`Particle::solve_increment`]. Defaults to
/// `Subsets` -- the same default the Python boundary (`strain_method=None`)
/// resolves to.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StrainMethod {
    /// Locate the containing mesh element and differentiate its shape
    /// functions ([`displacement_increment`]). Kept for comparison purposes.
    Mesh,
    /// Gather nearby mesh nodes (subsets) directly and fit a robust local
    /// affine displacement field ([`meshless_displacement_increment`]), ignoring
    /// mesh element connectivity entirely.
    Meshless(MeshlessParams),
    /// Average the warps of the subsets themselves ([`subsets_displacement_increment`]):
    /// every subset whose template holds the point and whose cut lines
    /// (adaptive masking) leave it on the subset's own side, each evaluated
    /// at the point. Nothing is blended across a cut, and each subset's own
    /// gradient is used. The most accurate of the methods on the sandbox band
    /// images, with or without adaptive masking
    /// (`geopyv_dev_pub/docs/refined_vs_plain_followup.pdf`). Appended last
    /// so stored solutions keep their variant indices.
    Subsets,
    /// Blend the warps of the containing element's own subsets, each evaluated
    /// at the point, with the element weights ([`element_warps_increment`]);
    /// a subset is left out when its cut lines put the point on the far side or
    /// its template does not reach the point. Exact wherever the subsets are,
    /// and the lowest displacement error of the methods in
    /// `geopyv_dev_pub/docs/particle_interp_report.pdf`. Appended last so
    /// stored solutions keep their variant indices.
    ElementWarps,
}

impl Default for StrainMethod {
    fn default() -> Self {
        StrainMethod::Subsets
    }
}

/// Compute the warp increment for a particle at `coordinate` from nearby
/// mesh-node subsets directly, without mesh element connectivity.
///
/// Gathers nodes within `params.radius` (optionally gated by
/// `params.quality_gate` on `c_zncc`) and fits a local affine displacement
/// field `u ≈ a0 + a1·dx + a2·dy`, `v ≈ b0 + b1·dx + b2·dy` by iteratively
/// reweighted least squares — a Gaussian spatial kernel combined with a
/// Tukey-biweight robustness weight on fit residuals — so neighbours
/// belonging to a different strain regime are progressively downweighted
/// rather than requiring an explicit discontinuity test or cluster count.
/// Degrades to a plain Gaussian-weighted fit when the neighbourhood is
/// homogeneous (residual scale ≈ 0).
///
/// Falls back to the single nearest (quality-gated) node's own `p` row
/// when fewer than `params.min_neighbours` remain, or when a fit is
/// singular (e.g. collinear neighbours).
///
/// # Returns
/// Warp increment vector of length `out_len` (`6 * mesh_order`), in the
/// same layout as [`displacement_increment`]: `[u, v, du/dx, dv/dx, du/dy, dv/dy,
/// 0, ..., 0]` — higher-order (order-2) terms are always zero, since the
/// local fit is affine-only.
fn meshless_warp(
    coordinate: [f64; 2],
    nodes: ArrayView2<f64>,
    p: ArrayView2<f64>,
    c_zncc: ArrayView1<f64>,
    params: &MeshlessParams,
    out_len: usize,
) -> Array1<f64> {
    let n_nodes = nodes.nrows();
    let r2 = params.radius * params.radius;

    let mut candidates: Vec<usize> = (0..n_nodes)
        .filter(|&i| {
            let dx = nodes[[i, 0]] - coordinate[0];
            let dy = nodes[[i, 1]] - coordinate[1];
            dx * dx + dy * dy <= r2
        })
        .collect();
    if let Some(gate) = params.quality_gate {
        candidates.retain(|&i| c_zncc[i] >= gate);
    }

    if candidates.len() < params.min_neighbours {
        return nearest_node_warp(coordinate, nodes, p, c_zncc, params.quality_gate, out_len);
    }

    let dx: Vec<f64> = candidates.iter().map(|&i| nodes[[i, 0]] - coordinate[0]).collect();
    let dy: Vec<f64> = candidates.iter().map(|&i| nodes[[i, 1]] - coordinate[1]).collect();
    let u: Vec<f64> = candidates.iter().map(|&i| p[[i, 0]]).collect();
    let v: Vec<f64> = candidates.iter().map(|&i| p[[i, 1]]).collect();
    let dist: Vec<f64> = dx.iter().zip(&dy).map(|(&x, &y)| (x * x + y * y).sqrt()).collect();

    // Gaussian spatial kernel; bandwidth tied to the search radius.
    let bandwidth = (params.radius / 2.0).max(f64::EPSILON);
    let spatial_weight = |d: f64| (-0.5 * (d / bandwidth).powi(2)).exp();
    let mut weights: Vec<f64> = dist.iter().map(|&d| spatial_weight(d)).collect();

    let mut fit = match weighted_affine_fit(&dx, &dy, &u, &v, &weights) {
        Some(f) => f,
        None => return nearest_node_warp(coordinate, nodes, p, c_zncc, params.quality_gate, out_len),
    };

    for _ in 0..params.max_iterations {
        let (cu, cv) = fit;
        let resid: Vec<f64> = (0..candidates.len())
            .map(|k| {
                let ru = u[k] - (cu[0] + cu[1] * dx[k] + cu[2] * dy[k]);
                let rv = v[k] - (cv[0] + cv[1] * dx[k] + cv[2] * dy[k]);
                (ru * ru + rv * rv).sqrt()
            })
            .collect();
        let scale = mad_scale(&resid);
        if scale <= f64::EPSILON {
            break; // residuals already ~0: neighbourhood is homogeneous
        }
        weights = dist.iter().zip(&resid).map(|(&d, &r)| {
            let t = r / (params.tukey_c * scale);
            let robust = if t.abs() < 1.0 { (1.0 - t * t).powi(2) } else { 0.0 };
            spatial_weight(d) * robust
        }).collect();
        match weighted_affine_fit(&dx, &dy, &u, &v, &weights) {
            Some(next) => fit = next,
            None => break, // keep the last well-conditioned fit
        }
    }

    let (cu, cv) = fit;
    let mut warp = Array1::<f64>::zeros(out_len);
    warp[0] = cu[0]; // u
    warp[1] = cv[0]; // v
    warp[2] = cu[1]; // du/dx
    warp[3] = cv[1]; // dv/dx
    warp[4] = cu[2]; // du/dy
    warp[5] = cv[2]; // dv/dy
    warp
}

/// Compute the warp increment for a particle at `coordinate` as the
/// weighted average of the subsets that hold and keep it.
///
/// A subset holds the point if the point lies within its template (circle,
/// square or semicircle of the mesh's `template_sizes`), and keeps it if
/// none of its cut lines (`seams` records, in the subset's own offsets)
/// puts the point on the far side. Each such subset's warp (order 1 or 2,
/// the row of `p`) is evaluated at the point, and the values and gradients
/// are averaged with weight `(1 - ρ²)²`, `ρ` the distance from the subset
/// centre as a fraction of its template radius (half-diagonal for a
/// square). With no such subset the nearest subset's warp at the point is
/// used. A mesh without template sizes (files from before they were
/// stored) falls back to [`meshless_displacement_increment`] with default
/// parameters.
///
/// # Returns
/// Warp increment of length `out_len`, laid out as [`displacement_increment`]'s:
/// `[u, v, du/dx, dv/dx, du/dy, dv/dy, 0, ..., 0]`.
fn subsets_warp(coordinate: [f64; 2], mesh: &MeshSolution, out_len: usize) -> Array1<f64> {
    let Some(rules) = SubsetRules::of(mesh) else {
        return meshless_warp(
            coordinate, mesh.nodes.view(), mesh.warps.view(), mesh.c_zncc.view(), &MeshlessParams::default(), out_len,
        );
    };
    let v = rules.average(coordinate, mesh).unwrap_or_else(|| {
        let nearest = (0..mesh.nodes.nrows())
            .min_by(|&a, &b| {
                let d = |i: usize| (coordinate[0] - mesh.nodes[[i, 0]]).hypot(coordinate[1] - mesh.nodes[[i, 1]]);
                d(a).partial_cmp(&d(b)).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        warp_at(mesh.warps.row(nearest), coordinate[0] - mesh.nodes[[nearest, 0]], coordinate[1] - mesh.nodes[[nearest, 1]])
    });
    padded(v, out_len)
}

/// Compute the warp increment for a particle at `coordinate` by blending the
/// warps of the containing element's subsets.
///
/// Each element node's subset warp is evaluated at the point and weighted by
/// the element's shape function there. A node is left out when its template
/// does not hold the point or a cut line puts the point on its far side (the
/// same rules as [`subsets_displacement_increment`]), and the weights are shared out
/// again among the rest. An order-2 element uses its quadratic weights when no
/// node is left out; otherwise the straight-line weights of the quarter of
/// the element holding the point (quadratic weights go negative and cannot be
/// shared out). With no qualifying element node: the average of all subsets
/// that hold and keep the point; failing that, the nearest subset that keeps
/// it. Gradients are the same weighted average of the subsets' own gradients.
/// A mesh without template sizes falls back to [`subsets_displacement_increment`].
///
/// # Returns
/// Warp increment of length `out_len`, laid out as [`displacement_increment`]'s:
/// `[u, v, du/dx, dv/dx, du/dy, dv/dy, 0, ..., 0]`.
fn element_subsets_warp(coordinate: [f64; 2], mesh: &MeshSolution, out_len: usize) -> Array1<f64> {
    let Some(rules) = SubsetRules::of(mesh) else {
        return subsets_warp(coordinate, mesh, out_len);
    };
    let (tri, _) = locate_element(coordinate, &mesh.nodes, &mesh.elements, &mesh.centroids);
    let elem: Vec<usize> = mesh.elements.row(tri).to_vec();
    let x = |i: usize| [mesh.nodes[[i, 0]], mesh.nodes[[i, 1]]];
    let ok: Vec<bool> = elem
        .iter()
        .map(|&i| {
            let (dx, dy) = (coordinate[0] - x(i)[0], coordinate[1] - x(i)[1]);
            rules.holds(i, dx, dy).is_some() && rules.keeps(i, dx, dy)
        })
        .collect();
    let corners = Array2::from_shape_fn((3, 2), |(k, j)| x(elem[k])[j]);
    let (z, e, t, _) = barycentric_coordinates(coordinate, corners.view());
    let mut w: Vec<f64> = if elem.len() == 3 {
        vec![z, e, t]
    } else if ok.iter().all(|&b| b) {
        shape_functions(2, z, e, t).0.to_vec()
    } else {
        // quarter of the order-2 element holding the point (corners 0, 1, 2;
        // mid-sides 3: 0-1, 4: 1-2, 5: 2-0), straight-line weights within it
        const SUB: [[usize; 3]; 4] = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]];
        let sub = if z >= 0.5 { 0 } else if e >= 0.5 { 1 } else if t >= 0.5 { 2 } else { 3 };
        let loc = SUB[sub];
        let c = Array2::from_shape_fn((3, 2), |(k, j)| x(elem[loc[k]])[j]);
        let (zz, ee, tt, _) = barycentric_coordinates(coordinate, c.view());
        let mut w = vec![0.0; 6];
        for (k, wk) in loc.iter().zip([zz, ee, tt]) {
            w[*k] = wk;
        }
        w
    };
    for (wk, &okk) in w.iter_mut().zip(&ok) {
        if !okk {
            *wk = 0.0;
        }
    }
    let w_sum: f64 = w.iter().sum();
    let v = if w_sum > f64::EPSILON {
        let mut acc = [0.0f64; 6];
        for (&i, &wk) in elem.iter().zip(&w) {
            if wk != 0.0 {
                let wi = warp_at(mesh.warps.row(i), coordinate[0] - x(i)[0], coordinate[1] - x(i)[1]);
                for k in 0..6 {
                    acc[k] += wk * wi[k];
                }
            }
        }
        acc.map(|a| a / w_sum)
    } else {
        rules.average(coordinate, mesh).unwrap_or_else(|| rules.nearest_kept(coordinate, mesh))
    };
    padded(v, out_len)
}

/// The template and cut-line rules a mesh's subsets carry: which subsets hold
/// a point (inside the template) and keep it (on the subset's own side of
/// every cut line, in the subset's own offsets).
struct SubsetRules<'a> {
    shape: &'a MaskShape,
    sizes: &'a Array1<u32>,
    records: Option<&'a Vec<Option<crate::seam::SeamRecord>>>,
}

impl<'a> SubsetRules<'a> {
    /// `None` for a mesh without template sizes (files from before they were stored).
    fn of(mesh: &'a MeshSolution) -> Option<Self> {
        Some(SubsetRules {
            shape: mesh.template_shape.as_ref()?,
            sizes: mesh.template_sizes.as_ref()?,
            records: mesh.seams.as_ref().map(|s| &s.records),
        })
    }

    fn keeps(&self, i: usize, dx: f64, dy: f64) -> bool {
        self.records.and_then(|r| r[i].as_ref()).map_or(true, |rec| {
            rec.lines.iter().all(|l| {
                let s = l.theta.cos() * dx + l.theta.sin() * dy;
                if l.c > 0.0 { s < l.c } else { s > l.c }
            })
        })
    }

    /// ρ² for a point at offset (dx, dy) from subset `i`, or `None` if its
    /// template does not hold the point.
    fn holds(&self, i: usize, dx: f64, dy: f64) -> Option<f64> {
        let r = self.sizes[i] as f64;
        match self.shape {
            MaskShape::Circle => (dx * dx + dy * dy <= r * r).then(|| (dx * dx + dy * dy) / (r * r)),
            MaskShape::Semicircle => (dx * dx + dy * dy <= r * r && dy >= 0.0).then(|| (dx * dx + dy * dy) / (r * r)),
            MaskShape::Square => (dx.abs() <= r && dy.abs() <= r).then(|| (dx * dx + dy * dy) / (2.0 * r * r)),
        }
    }

    /// Weighted average, `(1 - ρ²)²`, of the warps of every subset that holds
    /// and keeps the point, each evaluated there; `None` if there is none.
    fn average(&self, coordinate: [f64; 2], mesh: &MeshSolution) -> Option<[f64; 6]> {
        let (mut w_sum, mut acc) = (0.0, [0.0f64; 6]);
        for i in 0..mesh.nodes.nrows() {
            let dx = coordinate[0] - mesh.nodes[[i, 0]];
            let dy = coordinate[1] - mesh.nodes[[i, 1]];
            let Some(r2) = self.holds(i, dx, dy) else { continue };
            if !self.keeps(i, dx, dy) {
                continue;
            }
            let w = (1.0 - r2).powi(2);
            if w <= 0.0 {
                continue;
            }
            let v = warp_at(mesh.warps.row(i), dx, dy);
            for k in 0..6 {
                acc[k] += w * v[k];
            }
            w_sum += w;
        }
        (w_sum > 0.0).then(|| acc.map(|a| a / w_sum))
    }

    /// The nearest subset whose cuts keep the point, evaluated there (the
    /// nearest subset of all if none keeps it).
    fn nearest_kept(&self, coordinate: [f64; 2], mesh: &MeshSolution) -> [f64; 6] {
        let d = |i: usize| (coordinate[0] - mesh.nodes[[i, 0]]).hypot(coordinate[1] - mesh.nodes[[i, 1]]);
        let mut order: Vec<usize> = (0..mesh.nodes.nrows()).collect();
        order.sort_by(|&a, &b| d(a).partial_cmp(&d(b)).unwrap_or(std::cmp::Ordering::Equal));
        let off = |i: usize| (coordinate[0] - mesh.nodes[[i, 0]], coordinate[1] - mesh.nodes[[i, 1]]);
        let i = order
            .iter()
            .copied()
            .find(|&i| {
                let (dx, dy) = off(i);
                self.keeps(i, dx, dy)
            })
            .unwrap_or(order[0]);
        let (dx, dy) = off(i);
        warp_at(mesh.warps.row(i), dx, dy)
    }
}

/// `v` zero-padded (or cut) to `out_len`.
fn padded(v: [f64; 6], out_len: usize) -> Array1<f64> {
    let mut warp = Array1::<f64>::zeros(out_len);
    for k in 0..6.min(out_len) {
        warp[k] = v[k];
    }
    warp
}
/// `[u, v, du/dx, dv/dx, du/dy, dv/dy]` of a subset warp `p` (order 1, or
/// order 2 when it has 12 terms) at offset `(dx, dy)` from its centre.
pub(crate) fn warp_at(warp: ArrayView1<f64>, dx: f64, dy: f64) -> [f64; 6] {
    let q = |k: usize| if k < warp.len() { warp[k] } else { 0.0 };
    let (uxx, vxx, uxy, vxy, uyy, vyy) = (q(6), q(7), q(8), q(9), q(10), q(11));
    [
        q(0) + q(2) * dx + q(4) * dy + 0.5 * uxx * dx * dx + uxy * dx * dy + 0.5 * uyy * dy * dy,
        q(1) + q(3) * dx + q(5) * dy + 0.5 * vxx * dx * dx + vxy * dx * dy + 0.5 * vyy * dy * dy,
        q(2) + uxx * dx + uxy * dy,
        q(3) + vxx * dx + vxy * dy,
        q(4) + uxy * dx + uyy * dy,
        q(5) + vxy * dx + vyy * dy,
    ]
}

/// Robust local-affine estimate of a scalar field's value and spatial
/// gradient at `coordinate`, from scattered `(points, values)` pairs --
/// the single-channel analogue of [`meshless_displacement_increment`]'s two-channel
/// `(u, v)` fit, reusing the identical Gaussian-kernel-weighted, IRLS
/// Tukey-biweight-reweighted mechanism (same `params.radius` bandwidth
/// convention, same `params.max_iterations`/`params.tukey_c`). Used to
/// estimate the spatial gradient of a per-particle scalar (e.g. `gamma_max`)
/// directly from *other particles'* own positions and already-computed
/// values -- no new query grid, no pixel data.
///
/// Unlike [`meshless_displacement_increment`], there is no `quality_gate`
/// filtering here: a scalar field sample (e.g. a particle's own `gamma_max`)
/// doesn't carry a `c_zncc` of its own the way a mesh node's warp does, so
/// that concept doesn't apply to this fit.
///
/// Returns `[value_fit, d(value)/dx, d(value)/dy]`. Falls back to the
/// nearest point's own value (gradient `[0.0, 0.0]`) when fewer than
/// `params.min_neighbours` candidates fall within `params.radius`, or the
/// weighted design matrix is singular -- mirrors
/// [`meshless_displacement_increment`]'s own fallback policy exactly.
pub fn meshless_scalar_gradient(
    coordinate: [f64; 2],
    points: ArrayView2<f64>,
    values: ArrayView1<f64>,
    params: &MeshlessParams,
) -> [f64; 3] {
    let n_points = points.nrows();
    let r2 = params.radius * params.radius;

    let candidates: Vec<usize> = (0..n_points)
        .filter(|&i| {
            let dx = points[[i, 0]] - coordinate[0];
            let dy = points[[i, 1]] - coordinate[1];
            dx * dx + dy * dy <= r2
        })
        .collect();

    if candidates.len() < params.min_neighbours {
        return nearest_point_value(coordinate, points, values);
    }

    let dx: Vec<f64> = candidates.iter().map(|&i| points[[i, 0]] - coordinate[0]).collect();
    let dy: Vec<f64> = candidates.iter().map(|&i| points[[i, 1]] - coordinate[1]).collect();
    let val: Vec<f64> = candidates.iter().map(|&i| values[i]).collect();
    let dist: Vec<f64> = dx.iter().zip(&dy).map(|(&x, &y)| (x * x + y * y).sqrt()).collect();

    let bandwidth = (params.radius / 2.0).max(f64::EPSILON);
    let spatial_weight = |d: f64| (-0.5 * (d / bandwidth).powi(2)).exp();
    let mut weights: Vec<f64> = dist.iter().map(|&d| spatial_weight(d)).collect();

    let mut fit = match weighted_affine_fit_scalar(&dx, &dy, &val, &weights) {
        Some(f) => f,
        None => return nearest_point_value(coordinate, points, values),
    };

    for _ in 0..params.max_iterations {
        let resid: Vec<f64> = (0..candidates.len())
            .map(|k| (val[k] - (fit[0] + fit[1] * dx[k] + fit[2] * dy[k])).abs())
            .collect();
        let scale = mad_scale(&resid);
        if scale <= f64::EPSILON {
            break; // residuals already ~0: neighbourhood is homogeneous
        }
        weights = dist.iter().zip(&resid).map(|(&d, &r)| {
            let t = r / (params.tukey_c * scale);
            let robust = if t.abs() < 1.0 { (1.0 - t * t).powi(2) } else { 0.0 };
            spatial_weight(d) * robust
        }).collect();
        match weighted_affine_fit_scalar(&dx, &dy, &val, &weights) {
            Some(next) => fit = next,
            None => break, // keep the last well-conditioned fit
        }
    }

    fit
}

/// Estimate [`meshless_scalar_gradient`] at every row of `query_points`
/// (typically the same points as `points` itself -- every particle's own
/// position, each evaluating its neighbours' values). One Rust-side batch
/// call so the Python caller doesn't pay a per-point FFI round-trip.
pub fn meshless_scalar_gradient_batch(
    query_points: ArrayView2<f64>,
    points: ArrayView2<f64>,
    values: ArrayView1<f64>,
    params: &MeshlessParams,
) -> Array2<f64> {
    let n = query_points.nrows();
    let mut out = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        let coordinate = [query_points[[i, 0]], query_points[[i, 1]]];
        let [_value, dfdx, dfdy] = meshless_scalar_gradient(coordinate, points, values, params);
        out[[i, 0]] = dfdx;
        out[[i, 1]] = dfdy;
    }
    out
}

/// Single-channel analogue of [`weighted_affine_fit`]: weighted local
/// affine fit `value ≈ a0 + a1·dx + a2·dy` via the weighted normal
/// equations. A genuine one-channel fit (not the two-channel
/// `weighted_affine_fit` called with duplicated data) -- IRLS residual
/// scaling is channel-count-sensitive (`meshless_warp_increment` combines
/// `(ru, rv)` as `sqrt(ru²+rv²)`), so reusing the two-channel fit here would
/// silently distort the Tukey cutoff by a constant `sqrt(2)` factor rather
/// than being a correct generalisation.
///
/// Returns `None` if the weighted design matrix is singular (e.g. all
/// neighbours collinear, or all weights collapsed to zero).
fn weighted_affine_fit_scalar(dx: &[f64], dy: &[f64], val: &[f64], w: &[f64]) -> Option<[f64; 3]> {
    let n = dx.len();
    let sw: Vec<f64> = w.iter().map(|x| x.max(0.0).sqrt()).collect();
    let a = DMatrix::from_fn(n, 3, |r, c| {
        sw[r] * match c { 0 => 1.0, 1 => dx[r], _ => dy[r] }
    });
    let y = DVector::from_fn(n, |r, _| sw[r] * val[r]);
    let at = a.transpose();
    let ata = &at * &a;
    let inv = ata.try_inverse()?;
    let c = &inv * (&at * &y);
    Some([c[0], c[1], c[2]])
}

/// Fallback for [`meshless_scalar_gradient`]: the nearest point's own
/// value, with zero gradient (mirrors [`nearest_node_warp`]'s "no local
/// slope information available" convention).
fn nearest_point_value(
    coordinate: [f64; 2],
    points: ArrayView2<f64>,
    values: ArrayView1<f64>,
) -> [f64; 3] {
    let n = points.nrows();
    let dist2 = |i: usize| {
        let dx = points[[i, 0]] - coordinate[0];
        let dy = points[[i, 1]] - coordinate[1];
        dx * dx + dy * dy
    };
    let idx = (0..n)
        .map(|i| (dist2(i), i))
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(_, i)| i)
        .unwrap_or(0);
    [values.get(idx).copied().unwrap_or(0.0), 0.0, 0.0]
}

/// Weighted local affine fit `u ≈ a0 + a1·dx + a2·dy`,
/// `v ≈ b0 + b1·dx + b2·dy` via the weighted normal equations
/// (mirrors `mesh::ols_solve`, extended with per-row weights and a shared
/// design matrix for both components).
///
/// Returns `None` if the weighted design matrix is singular (e.g. all
/// neighbours collinear, or all weights collapsed to zero).
fn weighted_affine_fit(
    dx: &[f64],
    dy: &[f64],
    u: &[f64],
    v: &[f64],
    w: &[f64],
) -> Option<([f64; 3], [f64; 3])> {
    let n = dx.len();
    let sw: Vec<f64> = w.iter().map(|x| x.max(0.0).sqrt()).collect();
    let a = DMatrix::from_fn(n, 3, |r, c| {
        sw[r] * match c { 0 => 1.0, 1 => dx[r], _ => dy[r] }
    });
    let yu = DVector::from_fn(n, |r, _| sw[r] * u[r]);
    let yv = DVector::from_fn(n, |r, _| sw[r] * v[r]);
    let at = a.transpose();
    let ata = &at * &a;
    let inv = ata.try_inverse()?;
    let cu = &inv * (&at * &yu);
    let cv = &inv * (&at * &yv);
    Some(([cu[0], cu[1], cu[2]], [cv[0], cv[1], cv[2]]))
}

/// Median absolute deviation, scaled to be a consistent estimator of the
/// standard deviation under normality (`1.4826 * MAD`).
fn mad_scale(values: &[f64]) -> f64 {
    let med = median(values);
    let abs_dev: Vec<f64> = values.iter().map(|&v| (v - med).abs()).collect();
    1.4826 * median(&abs_dev)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// Fallback for [`meshless_displacement_increment`]: the nearest node's own `p` row,
/// copied directly (zero-padded to `out_len`). Prefers quality-gated nodes;
/// if the gate rejects every node, falls back to the plain nearest node.
fn nearest_node_warp(
    coordinate: [f64; 2],
    nodes: ArrayView2<f64>,
    p: ArrayView2<f64>,
    c_zncc: ArrayView1<f64>,
    quality_gate: Option<f64>,
    out_len: usize,
) -> Array1<f64> {
    let n_nodes = nodes.nrows();
    let dist2 = |i: usize| {
        let dx = nodes[[i, 0]] - coordinate[0];
        let dy = nodes[[i, 1]] - coordinate[1];
        dx * dx + dy * dy
    };
    let nearest = |pred: &dyn Fn(usize) -> bool| -> Option<usize> {
        (0..n_nodes)
            .filter(|&i| pred(i))
            .map(|i| (dist2(i), i))
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(_, i)| i)
    };
    let gated = |i: usize| quality_gate.map_or(true, |gate| c_zncc[i] >= gate);

    let idx = nearest(&gated).or_else(|| nearest(&|_| true)).unwrap_or(0);

    let mut warp = Array1::<f64>::zeros(out_len);
    let cols = p.ncols().min(out_len);
    for j in 0..cols {
        warp[j] = p[[idx, j]];
    }
    warp
}

/// Find the index of the element containing `coordinate`.
///
/// Replicates `Particle._element_locator`.
///
/// Searches nearest centroids first, testing each with the barycentric
/// sign test.  Falls back to the nearest centroid if no element contains
/// the point (adrift case).
/// Returns `(element_index, adrift)`.  `adrift` is `true` when the coordinate
/// falls outside all mesh elements and the nearest centroid was used as fallback.
pub fn locate_element(
    coordinate: [f64; 2],
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    centroids: &Array2<f64>,
) -> (usize, bool) {
    let n_elem = centroids.nrows();
    let mut dists: Vec<(f64, usize)> = (0..n_elem)
        .map(|i| {
            let dx = centroids[[i, 0]] - coordinate[0];
            let dy = centroids[[i, 1]] - coordinate[1];
            (dx * dx + dy * dy, i)
        })
        .collect();
    dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    for &(_, idx) in dists.iter() {
        if point_in_triangle(coordinate, nodes, elements, idx) {
            return (idx, false);
        }
    }
    (dists[0].1, true)
}

/// Returns true if `coordinate` is inside (or on the boundary of) triangle `idx`.
fn point_in_triangle(
    coordinate: [f64; 2],
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    idx: usize,
) -> bool {
    // Extract corner-node rows into a small owned view
    let i0 = elements[[idx, 0]];
    let i1 = elements[[idx, 1]];
    let i2 = elements[[idx, 2]];
    let corners = Array2::from_shape_vec(
        (3, 2),
        vec![
            nodes[[i0, 0]], nodes[[i0, 1]],
            nodes[[i1, 0]], nodes[[i1, 1]],
            nodes[[i2, 0]], nodes[[i2, 1]],
        ],
    ).unwrap();
    let (z, e, t, _) = barycentric_coordinates(coordinate, corners.view());
    z >= 0.0 && e >= 0.0 && t >= 0.0
}

/// Compute strains and strain increments from the accumulated displacement
/// gradients (normal terms accumulated logarithmically, see
/// [`ParticleSolution::accumulated_displacements`]).
///
/// Replicates `Particle._strain_def`.
///
/// # Arguments
/// * `accumulated` — the accumulated state, one point per image
/// * `factor`     — volumetric correction: `1.0` removes full isotropic part,
///                  `0.0` leaves increments unchanged
/// * `true_incs`  — if `false`, linearise the first two strain increments
///
/// # Returns
/// `(strains, strain_incs)` where
/// * `strains`     has shape `(inc_no, 6)`
/// * `strain_incs` has shape `(inc_no-1, 6)`
pub fn accumulated_strains(
    accumulated: &Displacements,
    factor: f64,
    true_incs: bool,
) -> (Array2<f64>, Array2<f64>) {
    let inc_no = accumulated.len();
    let g = &accumulated.gradients;
    let mut strains = Array2::<f64>::zeros((inc_no, 6));

    // Sign convention: compression positive (opposite to the DIC sign)
    for i in 0..inc_no {
        strains[[i, 5]] = -(g[[i, 1, 0]] + g[[i, 0, 1]]) / 2.0; // shear: -(dv/dx + du/dy)/2
        strains[[i, 0]] = -g[[i, 0, 0]];                         // eps_xx
        strains[[i, 1]] = -g[[i, 1, 1]];                         // eps_yy
    }

    // strain_incs = diff(strains, axis=0)
    let n_inc = inc_no - 1;
    let mut strain_incs = Array2::<f64>::zeros((n_inc, 6));
    for i in 0..n_inc {
        for j in 0..6 {
            strain_incs[[i, j]] = strains[[i + 1, j]] - strains[[i, j]];
        }
    }

    if !true_incs {
        // Linearise first two increment rows (Python: strain_incs[[0,1]])
        let lim = n_inc.min(2);
        for i in 0..lim {
            strain_incs[[i, 0]] = -((-strain_incs[[i, 0]]).exp() - 1.0);
            strain_incs[[i, 1]] = -((-strain_incs[[i, 1]]).exp() - 1.0);
        }
    }

    // Remove volumetric part from eps_xx and eps_yy increments
    if factor.abs() > f64::EPSILON {
        for i in 0..n_inc {
            let mean_vol = (strain_incs[[i, 0]] + strain_incs[[i, 1]]) / 2.0;
            strain_incs[[i, 0]] -= factor * mean_vol;
            strain_incs[[i, 1]] -= factor * mean_vol;
        }
    }

    // Recompute strains[1:, [0,1]] = cumsum of corrected increments
    let mut cumsum_xx = 0.0f64;
    let mut cumsum_yy = 0.0f64;
    for i in 0..n_inc {
        cumsum_xx += strain_incs[[i, 0]];
        cumsum_yy += strain_incs[[i, 1]];
        strains[[i + 1, 0]] = cumsum_xx;
        strains[[i + 1, 1]] = cumsum_yy;
    }

    (strains, strain_incs)
}

/// Compute volumetric strains from a volumes array.
///
/// Replicates `self._vol_strains = (self._volumes - self._volumes[0]) / self._volumes[0]`.
pub fn volumetric_strains(volumes: &Array1<f64>) -> Array1<f64> {
    let v0 = volumes[0];
    volumes.mapv(|v| (v - v0) / v0)
}

/// Eigenvalues and principal-direction angle of the symmetric 2x2 tensor
/// `[[exx, exy], [exy, eyy]]`, where `exy` is the *tensorial* (already
/// halved) shear component -- not engineering shear. Returns `(ep1, ep2,
/// theta_p)` with `ep1 >= ep2` and `theta_p` (radians, in `(-pi/2, pi/2]`)
/// the angle of the `ep1` eigenvector from the x-axis. Used by
/// [`principal_strains`].
pub(crate) fn principal_2x2(exx: f64, eyy: f64, exy: f64) -> (f64, f64, f64) {
    let mean = (exx + eyy) / 2.0;
    let radius = ((exx - eyy) / 2.0).hypot(exy);
    let theta_p = 0.5 * (2.0 * exy).atan2(exx - eyy);
    (mean + radius, mean - radius, theta_p)
}

/// Principal strains, max shear magnitude, and principal-plane orientation
/// derived from `strains`' populated tensor columns (`0` = eps_xx, `1` =
/// eps_yy, `5` = tensorial mean shear -- see [`accumulated_strains`]'s sign
/// convention comment, which this inherits unchanged since it operates on
/// the already-computed `strains` array, not on raw warps).
///
/// # Returns
/// `(inc_no, 4)`: columns `[ep1, ep2, gamma_max, theta_p]`, where `ep1 >=
/// ep2` are the eigenvalues (principal strains) and `gamma_max = ep1 - ep2`
/// is the *engineering* max shear strain (the Mohr's-circle diameter, i.e.
/// twice the Mohr's-circle radius -- consistent with `gamma_xy` elsewhere
/// in this codebase being engineering, not tensorial, shear).
pub fn principal_strains(strains: &Array2<f64>) -> Array2<f64> {
    let inc_no = strains.nrows();
    let mut out = Array2::<f64>::zeros((inc_no, 4));
    for i in 0..inc_no {
        let (ep1, ep2, theta_p) =
            principal_2x2(strains[[i, 0]], strains[[i, 1]], strains[[i, 5]]);
        out[[i, 0]] = ep1;
        out[[i, 1]] = ep2;
        out[[i, 2]] = ep1 - ep2;
        out[[i, 3]] = theta_p;
    }
    out
}

// ---------------------------------------------------------------------------
// Particle struct
// ---------------------------------------------------------------------------

/// Configuration for [`Particle::solve`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParticleConfig {
    /// Volumetric correction factor applied in `accumulated_strains`:
    /// `1.0` → full isotropic removal, `0.0` → no correction.
    pub factor: f64,
    /// Use true (logarithmic) strain increments.
    pub true_incs: bool,
    /// How `solve_increment` computes each increment's warp: the subset
    /// average (default), the meshless local fit, or mesh-element
    /// interpolation.
    #[serde(default)]
    pub strain_method: StrainMethod,
}

impl Default for ParticleConfig {
    fn default() -> Self {
        Self { factor: 0.0, true_incs: true, strain_method: StrainMethod::default() }
    }
}

/// Output of [`Particle::finalize`]: only what was measured. Positions,
/// warps, volumes, deformation gradients and every strain measure are
/// derived from it on request (see [`ParticleSolution::strain`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParticleSolution {
    /// Starting position `[x, y]` (object space when `calibrated`).
    pub coordinate_0: [f64; 2],
    /// Starting volume.
    pub volume_0: f64,
    /// Displacement increments, one point per image: point `k >= 1` is the
    /// pair that produced image `k`, measured against `k`'s reference image
    /// (gradients clipped to ±0.99); point 0 is the initial state.
    pub displacement_increments: Displacements,
    /// Increment indices at which the reference mesh was updated.
    pub reference_update_register: Vec<usize>,
    /// Whether the particle moved with the material (Lagrangian).
    pub track: bool,
    /// Path of the initial (reference) image.
    pub image_0_path: Option<PathBuf>,
    /// Whether calibration was applied during solve.
    pub calibrated: bool,
    /// The camera model the solve used, when calibrated: positions,
    /// displacements and volumes are then in its object units. `None` for
    /// calibrated files saved before it was stored (schema v21).
    pub calibration: Option<CameraModel>,
    /// Strain-computation settings used to produce this solution.
    pub config: Option<ParticleConfig>,
    /// Time of each row (image), seconds, `(inc_no,)` — see
    /// [`crate::timing`]. `None` when the source images had no times.
    pub time: Option<Vec<f64>>,
}

/// Which finite-strain measure [`ParticleSolution::strain`] returns. All use
/// the package sign convention: compression positive.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StrainMeasure {
    /// Logarithmic strain summed over the increments (normals add as
    /// `ln(1 + increment)`, shear adds linearly), with the solve's `factor`
    /// and `true_incs`; `ε_vol = −ln J`.
    #[default]
    True,
    /// Small-strain tensor `sym(F − I)`; `ε_vol = ε_xx + ε_yy`.
    Small,
    /// `½(FᵀF − I)`; `ε_vol` its trace.
    GreenLagrange,
    /// Lagrangian logarithmic strain `ln U = ½ ln(FᵀF)`; `ε_vol = −ln J`.
    Hencky,
}

impl StrainMeasure {
    pub const ALL: [Self; 4] = [Self::True, Self::Small, Self::GreenLagrange, Self::Hencky];

    pub fn name(self) -> &'static str {
        match self {
            Self::True => "true",
            Self::Small => "small",
            Self::GreenLagrange => "green_lagrange",
            Self::Hencky => "hencky",
        }
    }
}

impl std::str::FromStr for StrainMeasure {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::ALL.into_iter().find(|m| m.name() == s).ok_or_else(|| {
            let names: Vec<_> = Self::ALL.iter().map(|m| m.name()).collect();
            Error::InvalidInput(format!("measure must be one of {names:?}, got {s:?}"))
        })
    }
}

/// The components [`ParticleSolution::strain`] returns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StrainFrame {
    /// `[ε_xx, ε_yy, ε_xy, ε_vol]`, `ε_xy` the tensor (half engineering) shear.
    #[default]
    Cartesian,
    /// `[ε_1, ε_2, γ_max, θ_p, ε_vol]`: eigenvalues (`ε_1 ≥ ε_2`) of the
    /// Cartesian tensor, `γ_max = ε_1 − ε_2`, `θ_p` the angle of `ε_1` from x.
    Principal,
}

impl StrainFrame {
    pub const ALL: [Self; 2] = [Self::Cartesian, Self::Principal];

    pub fn name(self) -> &'static str {
        match self {
            Self::Cartesian => "cartesian",
            Self::Principal => "principal",
        }
    }

    /// Columns returned in this frame.
    pub fn width(self) -> usize {
        match self {
            Self::Cartesian => 4,
            Self::Principal => 5,
        }
    }
}

impl std::str::FromStr for StrainFrame {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::ALL.into_iter().find(|f| f.name() == s).ok_or_else(|| {
            let names: Vec<_> = Self::ALL.iter().map(|f| f.name()).collect();
            Error::InvalidInput(format!("frame must be one of {names:?}, got {s:?}"))
        })
    }
}

/// Symmetric 2×2 `[[a, b], [b, c]]` → `f` applied to its eigenvalues,
/// returned as `[a', c', b']`.
fn sym_apply(a: f64, b: f64, c: f64, f: impl Fn(f64) -> f64) -> [f64; 3] {
    let mean = 0.5 * (a + c);
    let r = (0.5 * (a - c)).hypot(b);
    let (l1, l2) = (mean + r, mean - r);
    if r < 1e-15 * mean.abs().max(1.0) {
        let v = f(mean);
        return [v, v, 0.0];
    }
    // Eigenvector of l1: (cos t, sin t).
    let t = 0.5 * (2.0 * b).atan2(a - c);
    let (ct, st) = (t.cos(), t.sin());
    let (f1, f2) = (f(l1), f(l2));
    [f1 * ct * ct + f2 * st * st, f1 * st * st + f2 * ct * ct, (f1 - f2) * ct * st]
}

impl ParticleSolution {
    /// Number of rows (images).
    pub fn inc_no(&self) -> usize { self.displacement_increments.len() }

    pub fn mesh_order(&self) -> u8 { self.displacement_increments.order() }

    /// The reference row each row was measured against (row 0: itself).
    pub fn reference_rows(&self) -> Vec<usize> {
        let n = self.inc_no();
        let mut out = vec![0; n];
        let mut ri = 0;
        for m in 0..n.saturating_sub(1) {
            if self.reference_update_register.contains(&m) {
                ri = m;
            }
            out[m + 1] = ri;
        }
        out
    }

    /// The accumulated state relative to image 0, one point per image: each
    /// increment added onto its reference's, the normal gradients
    /// (`du/dx`, `dv/dy`) as `ln(1 + increment)`, every other term linearly.
    /// Its displacements are the particle's displacements; its gradients
    /// are the accumulated displacement gradients the "true" strain uses.
    pub fn accumulated_displacements(&self) -> Displacements {
        let inc = &self.displacement_increments;
        let mut a = Displacements::zeros(inc.len(), inc.order());
        a.set(0, &inc.get(0));
        for (k, ri) in self.reference_rows().into_iter().enumerate().skip(1) {
            for i in 0..2 {
                a.displacements[[k, i]] = a.displacements[[ri, i]] + inc.displacements[[k, i]];
                for j in 0..2 {
                    let d = inc.gradients[[k, i, j]];
                    a.gradients[[k, i, j]] = a.gradients[[ri, i, j]] + if i == j { d.ln_1p() } else { d };
                }
            }
            if let (Some(h), Some(dh)) = (a.second_gradients.as_mut(), inc.second_gradients.as_ref()) {
                for i in 0..2 {
                    for j in 0..2 {
                        for l in 0..2 {
                            h[[k, i, j, l]] = h[[ri, i, j, l]] + dh[[k, i, j, l]];
                        }
                    }
                }
            }
        }
        a
    }

    /// Displacements `(inc_no, 2)` relative to image 0.
    pub fn displacements(&self) -> Array2<f64> {
        self.accumulated_displacements().displacements
    }

    /// Positions `(inc_no, 2)`: moved with the displacement when `track`,
    /// fixed at `coordinate_0` otherwise.
    pub fn coordinates(&self) -> Array2<f64> {
        let w = self.displacements();
        let s = if self.track { 1.0 } else { 0.0 };
        Array2::from_shape_fn((self.inc_no(), 2), |(k, j)| {
            self.coordinate_0[j] + s * (w[[k, j]] - w[[0, j]])
        })
    }

    /// [`Self::coordinates`] in image pixels, for drawing over the image:
    /// a calibrated particle's object positions projected back through its
    /// camera model.
    pub fn image_coordinates(&self) -> Array2<f64> {
        match (&self.calibration, self.calibrated) {
            (Some(c), true) => c.object_to_image(self.coordinates().view()),
            _ => self.coordinates(),
        }
    }

    /// Deformation gradients relative to image 0, `(inc_no, 4)` as
    /// `[F11, F12, F21, F22]` (`F = I + ∂u/∂X`): each pair's increment
    /// composed onto its reference's, `F_k = (I + H_k) F_ref(k)`.
    pub fn deformation_gradients(&self) -> Array2<f64> {
        let n = self.inc_no();
        let mut f = Array2::<f64>::zeros((n, 4));
        let g = &self.displacement_increments.gradients;
        let step = |k: usize| [1.0 + g[[k, 0, 0]], g[[k, 0, 1]], g[[k, 1, 0]], 1.0 + g[[k, 1, 1]]];
        f.row_mut(0).assign(&Array1::from(step(0).to_vec()));
        for (k, ri) in self.reference_rows().into_iter().enumerate().skip(1) {
            let a = step(k);
            let b = [f[[ri, 0]], f[[ri, 1]], f[[ri, 2]], f[[ri, 3]]];
            f[[k, 0]] = a[0] * b[0] + a[1] * b[2];
            f[[k, 1]] = a[0] * b[1] + a[1] * b[3];
            f[[k, 2]] = a[2] * b[0] + a[3] * b[2];
            f[[k, 3]] = a[2] * b[1] + a[3] * b[3];
        }
        f
    }

    /// Volumes `(inc_no,)`: `volume_0 · J / J_0` (`J_0 = 1` unless an
    /// initial warp was given).
    pub fn volumes(&self) -> Array1<f64> {
        let f = self.deformation_gradients();
        let j: Vec<f64> = f.rows().into_iter().map(|r| r[0] * r[3] - r[1] * r[2]).collect();
        j.iter().map(|&jk| self.volume_0 * jk / j[0]).collect()
    }

    /// Strain in `measure`, `(inc_no, k)`, in `frame`'s components
    /// (see [`StrainFrame`]). Every frame ends with `ε_vol`.
    pub fn strain(&self, measure: StrainMeasure, frame: StrainFrame) -> Array2<f64> {
        let n = self.inc_no();
        let f = self.deformation_gradients();
        // Cartesian [xx, yy, xy, vol], compression positive.
        let mut cart = Array2::<f64>::zeros((n, 4));
        match measure {
            StrainMeasure::True => {
                let cfg = self.config.clone().unwrap_or_default();
                let (s, _) = accumulated_strains(&self.accumulated_displacements(), cfg.factor, cfg.true_incs);
                for k in 0..n {
                    let j = f[[k, 0]] * f[[k, 3]] - f[[k, 1]] * f[[k, 2]];
                    cart[[k, 0]] = s[[k, 0]];
                    cart[[k, 1]] = s[[k, 1]];
                    cart[[k, 2]] = s[[k, 5]];
                    cart[[k, 3]] = -j.ln();
                }
            }
            StrainMeasure::Small => {
                for k in 0..n {
                    cart[[k, 0]] = 1.0 - f[[k, 0]];
                    cart[[k, 1]] = 1.0 - f[[k, 3]];
                    cart[[k, 2]] = -0.5 * (f[[k, 1]] + f[[k, 2]]);
                    cart[[k, 3]] = cart[[k, 0]] + cart[[k, 1]];
                }
            }
            StrainMeasure::GreenLagrange | StrainMeasure::Hencky => {
                for k in 0..n {
                    let (f11, f12, f21, f22) = (f[[k, 0]], f[[k, 1]], f[[k, 2]], f[[k, 3]]);
                    // C = FᵀF
                    let (c11, c12, c22) = (f11 * f11 + f21 * f21, f11 * f12 + f21 * f22, f12 * f12 + f22 * f22);
                    let e = if measure == StrainMeasure::GreenLagrange {
                        [0.5 * (c11 - 1.0), 0.5 * (c22 - 1.0), 0.5 * c12]
                    } else {
                        sym_apply(c11, c12, c22, |l| 0.5 * l.ln())
                    };
                    cart[[k, 0]] = -e[0];
                    cart[[k, 1]] = -e[1];
                    cart[[k, 2]] = -e[2];
                    cart[[k, 3]] = cart[[k, 0]] + cart[[k, 1]];
                }
            }
        }
        match frame {
            StrainFrame::Cartesian => cart,
            StrainFrame::Principal => {
                let mut out = Array2::<f64>::zeros((n, 5));
                for k in 0..n {
                    let (ep1, ep2, theta) = principal_2x2(cart[[k, 0]], cart[[k, 1]], cart[[k, 2]]);
                    out[[k, 0]] = ep1;
                    out[[k, 1]] = ep2;
                    out[[k, 2]] = ep1 - ep2;
                    out[[k, 3]] = theta;
                    out[[k, 4]] = cart[[k, 3]];
                }
                out
            }
        }
    }
}

/// Lagrangian / Eulerian particle tracking and strain-path computation.
///
/// Construct with [`Particle::new`]; then call [`Particle::solve`].
pub struct Particle {
    pub source: ParticleSource,
    pub track: bool,

    // --- Accumulated state arrays ---
    pub coordinates: Array2<f64>,
    /// See [`ParticleSolution::accumulated_displacements`].
    pub accumulated_displacements: Displacements,
    /// See [`ParticleSolution::displacement_increments`].
    pub displacement_increments: Displacements,
    pub volumes: Array1<f64>,

    // --- Reference tracking ---
    reference_index: usize,
    pub reference_update_register: Vec<usize>,
    pub _adrift: bool,

    pub(crate) solution: Option<Arc<ParticleSolution>>,
}

impl Particle {
    /// Construct a new particle.
    ///
    /// All metadata (`inc_no`, `mesh_order`, `image_0_path`) are derived from `source`.
    pub fn new(
        source: ParticleSource,
        coordinate: [f64; 2],
        initial_warp: &[f64],
        initial_volume: f64,
        track: bool,
    ) -> Result<Self, Error> {
        if initial_volume <= 0.0 {
            return Err(Error::InvalidInput(
                "initial_volume must be > 0".to_string(),
            ));
        }
        let inc_no = source.inc_no();
        let mesh_order = source.mesh_order();
        let p_len = 6 * mesh_order as usize;
        let mut accumulated_displacements = Displacements::zeros(inc_no, mesh_order);
        let initial: Vec<f64> = initial_warp.iter().copied().take(p_len).collect();
        accumulated_displacements.set(0, &PointDisplacement::from_warp(ndarray::ArrayView1::from(&initial)));
        let mut coordinates = Array2::<f64>::zeros((inc_no, 2));
        coordinates[[0, 0]] = coordinate[0];
        coordinates[[0, 1]] = coordinate[1];
        let mut volumes = Array1::<f64>::zeros(inc_no);
        volumes[0] = initial_volume;

        Ok(Particle {
            source,
            track,
            coordinates,
            accumulated_displacements,
            displacement_increments: Displacements::zeros(inc_no, mesh_order),
            volumes,
            reference_index: 0,
            reference_update_register: Vec::new(),
            _adrift: false,
            solution: None,
        })
    }

    pub fn inc_no(&self) -> usize { self.source.inc_no() }
    pub fn mesh_order(&self) -> u8 { self.source.mesh_order() }
    pub fn image_0_path(&self) -> Option<&PathBuf> {
        if let Some(sol) = &self.solution {
            if sol.image_0_path.is_some() { return sol.image_0_path.as_ref(); }
        }
        self.source.image_0_path()
    }
    pub fn solved(&self) -> bool { self.solution.is_some() }
    pub fn solution(&self) -> Option<&Arc<ParticleSolution>> { self.solution.as_ref() }

    /// Reconstruct a `Particle` shell from a saved [`ParticleSolution`].
    ///
    /// The resulting particle is marked as solved and all data arrays are
    /// populated from the solution.  Mesh data is not available (`source` is
    /// set to [`ParticleSource::Loaded`]).
    pub fn from_solution(sol: ParticleSolution) -> Self {
        let inc_no = sol.inc_no();
        let mesh_order = sol.mesh_order();
        Particle {
            source: ParticleSource::Loaded { inc_no, mesh_order },
            track: sol.track,
            coordinates: sol.coordinates(),
            accumulated_displacements: sol.accumulated_displacements(),
            displacement_increments: sol.displacement_increments.clone(),
            volumes: sol.volumes(),
            reference_index: 0,
            reference_update_register: sol.reference_update_register.clone(),
            _adrift: false,
            solution: Some(Arc::new(sol)),
        }
    }

    /// Solve a single increment.  Reads mesh data and ref_update from `self.source`.
    ///
    /// # Arguments
    /// * `m` — increment index (0-based; result stored at `m+1`)
    ///
    /// Returns `true` on success.
    /// Advance the particle by one increment using the supplied mesh data.
    ///
    /// The caller is responsible for loading (or borrowing) the correct mesh for
    /// increment `m` — this decouples loading from solving and enables the
    /// saved-by-reference path where only one mesh file is live at a time.
    pub fn solve_increment(&mut self, m: usize, mesh: &MeshSolution, cfg: &ParticleConfig, calibration: Option<&CameraModel>) -> bool {
        let ref_update = self.source.ref_update_at(m);
        self.update_reference_index(m, ref_update);

        // Every method measures in the image; positions stay in px so the
        // particle can be located on the next mesh.
        let coord = [
            self.coordinates[[self.reference_index, 0]],
            self.coordinates[[self.reference_index, 1]],
        ];
        let order = self.displacement_increments.order();
        let inc = match &cfg.strain_method {
            StrainMethod::Subsets => subsets_displacement_increment(coord, mesh, order),
            StrainMethod::ElementWarps => element_subsets_displacement_increment(coord, mesh, order),
            StrainMethod::Meshless(params) => meshless_displacement_increment(
                coord,
                mesh.nodes.view(),
                mesh.warps.view(),
                mesh.c_zncc.view(),
                params,
                order,
            ),
            StrainMethod::Mesh => {
                let (tri_idx, adrift) = locate_element(coord, &mesh.nodes, &mesh.elements, &mesh.centroids);
                self._adrift = adrift;

                let elem = mesh.elements.row(tri_idx);
                let ncols = mesh.elements.ncols();
                let mut e_nodes = Array2::<f64>::zeros((ncols, 2));
                let mut e_disps = Array2::<f64>::zeros((ncols, 2));
                for (k, &ni) in elem.iter().enumerate() {
                    e_nodes[[k, 0]] = mesh.nodes[[ni, 0]];
                    e_nodes[[k, 1]] = mesh.nodes[[ni, 1]];
                    e_disps[[k, 0]] = mesh.displacements[[ni, 0]];
                    e_disps[[k, 1]] = mesh.displacements[[ni, 1]];
                }

                displacement_increment(coord, e_nodes.view(), e_disps.view(), mesh.mesh_order)
            }
        };
        let img_disp = inc.displacement;
        // Calibrated: the increment is stored in object units (first order).
        let inc = match calibration {
            Some(params) => params.object_displacement(coord, &inc),
            None => inc,
        };

        self.apply_increment(m, inc, img_disp)
    }

    /// Updates `self.reference_index` (and records it) when the source
    /// reports the reference advanced at increment `m`. Must run *before*
    /// [`Particle::solve_increment`] reads
    /// `self.coordinates[[self.reference_index, ..]]` to know where to
    /// locate from.
    fn update_reference_index(&mut self, m: usize, ref_update: bool) {
        if ref_update {
            self.reference_index = m;
            self.reference_update_register.push(m);
        }
    }

    /// Everything downstream of having the increment: gradient clipping,
    /// storing the increment, updating the tracked coordinate, accumulating
    /// (normal gradients logarithmically), and the Jacobian-based volume
    /// update. `img_disp` is the increment's displacement in px, which moves
    /// the tracked image position (equal to `inc.displacement` when
    /// uncalibrated).
    fn apply_increment(&mut self, m: usize, mut inc: PointDisplacement, img_disp: [f64; 2]) -> bool {
        // Clip gradient (and second-gradient) terms to [-0.99, 0.99] (matches Python)
        for row in inc.gradient.iter_mut() {
            for g in row.iter_mut() {
                *g = g.clamp(-0.99, 0.99);
            }
        }
        if let Some(h) = inc.second_gradient.as_mut() {
            for g in h.iter_mut().flatten().flatten() {
                *g = g.clamp(-0.99, 0.99);
            }
        }

        // Store increment
        self.displacement_increments.set(m + 1, &inc);

        // --- Update coordinate ---
        let dx = img_disp[0] * if self.track { 1.0 } else { 0.0 };
        let dy = img_disp[1] * if self.track { 1.0 } else { 0.0 };
        self.coordinates[[m + 1, 0]] =
            self.coordinates[[self.reference_index, 0]] + dx;
        self.coordinates[[m + 1, 1]] =
            self.coordinates[[self.reference_index, 1]] + dy;

        // --- Accumulate: normal gradients (du/dx, dv/dy) logarithmically ---
        let ri = self.reference_index;
        let mut acc = self.accumulated_displacements.get(ri);
        for i in 0..2 {
            acc.displacement[i] += inc.displacement[i];
            for j in 0..2 {
                acc.gradient[i][j] += if i == j { (1.0 + inc.gradient[i][j]).ln() } else { inc.gradient[i][j] };
            }
        }
        if let (Some(h), Some(dh)) = (acc.second_gradient.as_mut(), inc.second_gradient.as_ref()) {
            for i in 0..2 {
                for j in 0..2 {
                    for l in 0..2 {
                        h[i][j][l] += dh[i][j][l];
                    }
                }
            }
        }
        self.accumulated_displacements.set(m + 1, &acc);

        // --- Update volume: J = (1+du/dx)(1+dv/dy) - (dv/dx)(du/dy) ---
        let g = inc.gradient;
        self.volumes[m + 1] = self.volumes[ri]
            * ((1.0 + g[0][0]) * (1.0 + g[1][1])
                - g[1][0] * g[0][1]);

        true
    }

    /// Solve for all increments using mesh data from `self.source`.
    ///
    /// Meshes are loaded one at a time; for saved-by-reference sequences each
    /// mesh file is read, used for its single increment, then dropped before
    /// the next file is opened.
    ///
    /// On completion stores the result internally.  Access via `self.solution()`.
    pub fn solve(&mut self, cfg: &ParticleConfig, calibration: Option<&CameraModel>) -> Result<(), Error> {
        let n = self.source.n_meshes();
        for m in 0..n {
            let mesh = self.source.load_mesh_at(m)?;
            self.solve_increment(m, &mesh, cfg, calibration);
        }
        let sol = self.finalize(cfg, calibration);
        self.solution = Some(Arc::new(sol));
        Ok(())
    }

    /// The measured history as a [`ParticleSolution`]; strains are derived
    /// from it on request.
    pub fn finalize(&self, cfg: &ParticleConfig, calibration: Option<&CameraModel>) -> ParticleSolution {
        let mut displacement_increments = self.displacement_increments.clone();
        displacement_increments.set(0, &self.accumulated_displacements.get(0));
        let x0 = [self.coordinates[[0, 0]], self.coordinates[[0, 1]]];
        // Calibrated: start position and volume in object units.
        let (coordinate_0, volume_0) = match calibration {
            Some(params) => {
                let o = params.image_to_object(ndarray::array![x0].view());
                let j = params.image_to_object_jacobian(x0);
                ([o[[0, 0]], o[[0, 1]]], self.volumes[0] * (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs())
            }
            None => (x0, self.volumes[0]),
        };
        ParticleSolution {
            coordinate_0,
            volume_0,
            displacement_increments,
            reference_update_register: self.reference_update_register.clone(),
            track: self.track,
            image_0_path: self.image_0_path().cloned(),
            calibrated: calibration.is_some(),
            calibration: calibration.cloned(),
            config: Some(cfg.clone()),
            time: match &self.solution {
                Some(sol) => sol.time.clone(),
                None => self.source.time(),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests (Phase 2)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// `ParticleConfig` pinned to mesh-element interpolation -- the tests
    /// below check shape-function strain, not the meshless default.
    fn mesh_cfg() -> ParticleConfig {
        ParticleConfig { strain_method: StrainMethod::Mesh, ..Default::default() }
    }

    #[test]
    fn strain_method_default_is_subsets() {
        // Must match the Python boundary's `strain_method=None`.
        assert!(matches!(ParticleConfig::default().strain_method, StrainMethod::Subsets));
    }

    /// A 3×3 grid of order-1 nodes, spacing 10, circular templates of
    /// radius 15, every subset carrying the warp `p`.
    fn subsets_mesh(p: [f64; 6]) -> MeshSolution {
        let nodes = Array2::from_shape_fn((9, 2), |(i, c)| if c == 0 { (i % 3) as f64 * 10.0 } else { (i / 3) as f64 * 10.0 });
        let mut pp = Array2::<f64>::zeros((9, 12));
        for i in 0..9 {
            for k in 0..6 {
                pp[[i, k]] = p[k];
            }
        }
        // each node's warp is the same affine field, re-expressed about its own centre
        for i in 0..9 {
            let (x, y) = (nodes[[i, 0]], nodes[[i, 1]]);
            pp[[i, 0]] = p[0] + p[2] * x + p[4] * y;
            pp[[i, 1]] = p[1] + p[3] * x + p[5] * y;
        }
        let elements = Array2::from_shape_fn((8, 3), |(e, k)| {
            let (r, c, up) = (e / 4, (e % 4) / 2, e % 2);
            let a = r * 3 + c;
            if up == 0 { [a, a + 1, a + 4][k] } else { [a, a + 4, a + 3][k] }
        });
        MeshSolution {
            nodes: nodes.clone(),
            elements,
            boundary: vec![],
            exclusions: vec![],
            centroids: Array2::zeros((8, 2)),
            areas: Array1::zeros(8),
            element_displacements: crate::displacement::Displacements::zeros(8, 2),
            displacements: pp.slice(ndarray::s![.., 0..2]).to_owned(),
            c_zncc: Array1::ones(9),
            warps: pp,
            seed_node: 0,
            mesh_order: 1,
            subset_order: 1,
            iterations: Array1::zeros(9),
            norms: Array1::zeros(9),
            f_img_path: PathBuf::new(),
            g_img_path: PathBuf::new(),
            solve_config: None,
            seed: None,
            template_shape: Some(crate::masks::MaskShape::Circle),
            template_sizes: Some(Array1::from_elem(9, 15)),
            time: None,
            seams: None,
            tracks: None,
            element_size: None,
            target_number_subsets: None,
            region: None,
        }
    }

    #[test]
    fn subsets_reproduce_an_affine_field_exactly() {
        let p = [0.3, -0.2, 0.01, 0.02, -0.03, 0.04];
        let mesh = subsets_mesh(p);
        for &(x, y) in &[(7.0, 4.0), (12.5, 17.0), (0.0, 0.0)] {
            let w = subsets_warp([x, y], &mesh, 6);
            assert!((w[0] - (p[0] + p[2] * x + p[4] * y)).abs() < 1e-12);
            assert!((w[1] - (p[1] + p[3] * x + p[5] * y)).abs() < 1e-12);
            for k in 2..6 {
                assert!((w[k] - p[k]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn subsets_do_not_reach_across_a_cut() {
        use crate::seam::{EdgeKind, SeamAction, SeamLevels, SeamLine, SeamRecord};
        // node 4 (10, 10) carries a different warp, and its cut line x = 13
        // (offset c = 3) masks everything to its right
        let mut mesh = subsets_mesh([0.0; 6]);
        mesh.warps[[4, 0]] = 5.0;
        let line = SeamLine { kind: EdgeKind::Hinge, theta: 0.0, c: 3.0, t: 0.0 };
        let rec = SeamRecord {
            plain_coord: [10.0, 10.0], plain_warp: vec![0.0; 6], moved: None, action: SeamAction::Cut,
            lines: vec![line], gap: 3.0, passes: vec![], h: 3.0, levels: SeamLevels::image_free(700, 3.0), flags: vec![],
        };
        let mut records = vec![None; 9];
        records[4] = Some(rec);
        mesh.seams = Some(crate::mesh::MeshSeams::for_test(records));
        let right = subsets_warp([16.0, 10.0], &mesh, 6);
        assert!(right[0].abs() < 1e-12, "node 4 reached across its cut: {}", right[0]);
        let left = subsets_warp([8.0, 10.0], &mesh, 6);
        assert!(left[0] > 0.1, "node 4 should contribute on its own side");
    }

    #[test]
    fn element_warps_reproduce_an_affine_field_exactly() {
        let p = [0.3, -0.2, 0.01, 0.02, -0.03, 0.04];
        let mut mesh = subsets_mesh(p);
        mesh.centroids = crate::mesh::element_centroid_positions(&mesh.nodes, &mesh.elements);
        for &(x, y) in &[(7.0, 4.0), (12.5, 17.0), (0.0, 0.0), (19.0, 1.0)] {
            let w = element_subsets_warp([x, y], &mesh, 6);
            assert!((w[0] - (p[0] + p[2] * x + p[4] * y)).abs() < 1e-12);
            assert!((w[1] - (p[1] + p[3] * x + p[5] * y)).abs() < 1e-12);
            for k in 2..6 {
                assert!((w[k] - p[k]).abs() < 1e-12, "slot {k}");
            }
        }
    }

    #[test]
    fn element_warps_do_not_reach_across_a_cut() {
        use crate::seam::{EdgeKind, SeamAction, SeamLevels, SeamLine, SeamRecord};
        // as subsets_do_not_reach_across_a_cut: node 4 (10, 10) carries u = 5
        // and its cut line x = 13 masks everything to its right
        let mut mesh = subsets_mesh([0.0; 6]);
        mesh.centroids = crate::mesh::element_centroid_positions(&mesh.nodes, &mesh.elements);
        mesh.warps[[4, 0]] = 5.0;
        let line = SeamLine { kind: EdgeKind::Hinge, theta: 0.0, c: 3.0, t: 0.0 };
        let rec = SeamRecord {
            plain_coord: [10.0, 10.0], plain_warp: vec![0.0; 6], moved: None, action: SeamAction::Cut,
            lines: vec![line], gap: 3.0, passes: vec![], h: 3.0, levels: SeamLevels::image_free(700, 3.0), flags: vec![],
        };
        let mut records = vec![None; 9];
        records[4] = Some(rec);
        mesh.seams = Some(crate::mesh::MeshSeams::for_test(records));
        let right = element_subsets_warp([16.0, 11.0], &mesh, 6);
        assert!(right[0].abs() < 1e-12, "node 4 reached across its cut: {}", right[0]);
        let left = element_subsets_warp([11.0, 10.5], &mesh, 6);
        assert!(left[0] > 0.1, "node 4 should contribute on its own side");
    }

    #[test]
    fn element_warps_skip_subsets_whose_template_misses_the_point() {
        // node 4 (10, 10) carries u = 5 but its template only reaches 2 px
        let mut mesh = subsets_mesh([0.0; 6]);
        mesh.centroids = crate::mesh::element_centroid_positions(&mesh.nodes, &mesh.elements);
        mesh.warps[[4, 0]] = 5.0;
        mesh.template_sizes.as_mut().unwrap()[4] = 2;
        let far = element_subsets_warp([13.0, 11.0], &mesh, 6);
        assert!(far[0].abs() < 1e-12, "node 4 used beyond its template: {}", far[0]);
        let near = element_subsets_warp([11.0, 10.5], &mesh, 6);
        assert!(near[0] > 0.1, "node 4 should contribute inside its template");
    }
    use ndarray::array;

    // Unit right triangle: (0,0), (1,0), (0,1)
    fn tri_nodes() -> Array2<f64> {
        array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    }

    // -----------------------------------------------------------------------
    // barycentric_coordinates — Tier A (atol = 1e-12)
    // -----------------------------------------------------------------------

    #[test]
    fn test_local_coordinates_centroid() {
        let coord = [1.0 / 3.0, 1.0 / 3.0];
        let nodes = tri_nodes();
        let (z, e, t, _) = barycentric_coordinates(coord, nodes.view());
        assert!((z - 1.0 / 3.0).abs() < 1e-12, "zeta={z}");
        assert!((e - 1.0 / 3.0).abs() < 1e-12, "eta={e}");
        assert!((t - 1.0 / 3.0).abs() < 1e-12, "theta={t}");
    }

    #[test]
    fn test_local_coordinates_vertex0() {
        let nodes = tri_nodes();
        let (z, e, t, _) = barycentric_coordinates([0.0, 0.0], nodes.view());
        assert!((z - 1.0).abs() < 1e-12);
        assert!(e.abs() < 1e-12);
        assert!(t.abs() < 1e-12);
    }

    #[test]
    fn test_local_coordinates_vertex1() {
        let nodes = tri_nodes();
        let (z, e, t, _) = barycentric_coordinates([1.0, 0.0], nodes.view());
        assert!(z.abs() < 1e-12);
        assert!((e - 1.0).abs() < 1e-12);
        assert!(t.abs() < 1e-12);
    }

    #[test]
    fn test_local_coordinates_partition_of_unity() {
        let nodes = tri_nodes();
        let (z, e, t, _) = barycentric_coordinates([0.3, 0.25], nodes.view());
        assert!((z + e + t - 1.0).abs() < 1e-12, "sum={}", z + e + t);
    }

    #[test]
    fn test_local_coordinates_interior_point() {
        // (0.25, 0.25) → zeta=0.5, eta=0.25, theta=0.25 (analytically)
        let nodes = tri_nodes();
        let (z, e, t, _) = barycentric_coordinates([0.25, 0.25], nodes.view());
        assert!((z - 0.5).abs() < 1e-12,  "zeta={z}");
        assert!((e - 0.25).abs() < 1e-12, "eta={e}");
        assert!((t - 0.25).abs() < 1e-12, "theta={t}");
    }

    // -----------------------------------------------------------------------
    // shape_functions — Tier A (atol = 1e-12)
    // -----------------------------------------------------------------------

    #[test]
    fn test_shape_function_order1_centroid() {
        let (n, dn, d2n) = shape_functions(1, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        assert!((n[0] - 1.0 / 3.0).abs() < 1e-12);
        assert!((n[1] - 1.0 / 3.0).abs() < 1e-12);
        assert!((n[2] - 1.0 / 3.0).abs() < 1e-12);
        assert!(d2n.is_none());
        // dN row-0: [1, 0, -1]
        assert!((dn[[0, 0]] - 1.0).abs() < 1e-12);
        assert!(dn[[0, 1]].abs() < 1e-12);
        assert!((dn[[0, 2]] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_shape_function_order1_vertex() {
        let (n, _, _) = shape_functions(1, 1.0, 0.0, 0.0);
        assert!((n[0] - 1.0).abs() < 1e-12);
        assert!(n[1].abs() < 1e-12);
        assert!(n[2].abs() < 1e-12);
    }

    #[test]
    fn test_shape_function_order2_centroid() {
        let (n, _, _) = shape_functions(2, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        let expected = [-1.0 / 9.0, -1.0 / 9.0, -1.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0, 4.0 / 9.0];
        for (i, &exp) in expected.iter().enumerate() {
            assert!((n[i] - exp).abs() < 1e-12, "N[{i}]={}, expected={exp}", n[i]);
        }
    }

    #[test]
    fn test_shape_function_order2_partition_of_unity() {
        let (n, _, _) = shape_functions(2, 0.4, 0.35, 0.25);
        assert!((n.sum() - 1.0).abs() < 1e-12, "sum={}", n.sum());
    }

    #[test]
    fn test_shape_function_order2_vertex() {
        // Corner node 0: zeta=1, eta=0, theta=0 → N=[1,0,0,0,0,0]
        let (n, _, _) = shape_functions(2, 1.0, 0.0, 0.0);
        assert!((n[0] - 1.0).abs() < 1e-12);
        for i in 1..6 {
            assert!(n[i].abs() < 1e-12, "N[{i}]={}", n[i]);
        }
    }

    #[test]
    fn test_shape_function_order2_midpoint() {
        // Midpoint of edge 0-1: zeta=0.5, eta=0.5, theta=0 → N=[0,0,0,1,0,0]
        let (n, _, _) = shape_functions(2, 0.5, 0.5, 0.0);
        let expected = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        for (i, &exp) in expected.iter().enumerate() {
            assert!((n[i] - exp).abs() < 1e-12, "N[{i}]={}, expected={exp}", n[i]);
        }
    }

    // -----------------------------------------------------------------------
    // warp_increment — Tier A (atol = 1e-12)
    // -----------------------------------------------------------------------

    #[test]
    fn test_warp_increment_pure_translation_order1() {
        // Uniform (u=3.5, v=-2.1): displacement=(u,v), all strain=0
        let nodes = tri_nodes();
        let disps = array![[3.5, -2.1], [3.5, -2.1], [3.5, -2.1]];
        let w = shape_function_warp([1.0/3.0, 1.0/3.0], nodes.view(), disps.view(), 1);
        assert!((w[0] - 3.5).abs() < 1e-12,  "w[0]={}", w[0]);
        assert!((w[1] + 2.1).abs() < 1e-12,  "w[1]={}", w[1]);
        for i in 2..6 { assert!(w[i].abs() < 1e-12, "w[{i}]={}", w[i]); }
    }

    #[test]
    fn test_warp_increment_x_stretch_order1() {
        // Node 1 displaced +1 in x → warp=[1/3, 0, 1, 0, 0, 0]
        let nodes = tri_nodes();
        let disps = array![[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]];
        let w = shape_function_warp([1.0/3.0, 1.0/3.0], nodes.view(), disps.view(), 1);
        assert!((w[0] - 1.0/3.0).abs() < 1e-12, "w[0]={}", w[0]);
        assert!(w[1].abs() < 1e-12);
        assert!((w[2] - 1.0).abs() < 1e-12,     "w[2]={}", w[2]);  // du/dx
        for i in 3..6 { assert!(w[i].abs() < 1e-12, "w[{i}]={}", w[i]); }
    }

    #[test]
    fn test_warp_increment_simple_shear_order1() {
        // u = 0.3 y, v = 0.1 x: du/dy and dv/dx must land in their own slots
        // (p order [u, v, du/dx, dv/dx, du/dy, dv/dy]).
        let nodes = tri_nodes();
        let disps = Array2::from_shape_fn((3, 2), |(k, c)| {
            if c == 0 { 0.3 * nodes[[k, 1]] } else { 0.1 * nodes[[k, 0]] }
        });
        let w = shape_function_warp([1.0/3.0, 1.0/3.0], nodes.view(), disps.view(), 1);
        assert!(w[2].abs() < 1e-12,         "du/dx={}", w[2]);
        assert!((w[3] - 0.1).abs() < 1e-12, "dv/dx={}", w[3]);
        assert!((w[4] - 0.3).abs() < 1e-12, "du/dy={}", w[4]);
        assert!(w[5].abs() < 1e-12,         "dv/dy={}", w[5]);
    }

    #[test]
    fn test_warp_increment_pure_translation_order2() {
        // Uniform translation on all 6 nodes of element 0
        let nodes = array![
            [0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
            [0.5, 0.0], [0.5, 0.5], [0.0, 0.5],
        ];
        // All nodes same displacement → strain = 0
        let disps = array![
            [1.5, 2.5], [1.5, 2.5], [1.5, 2.5],
            [1.5, 2.5], [1.5, 2.5], [1.5, 2.5],
        ];
        let w = shape_function_warp([1.0/3.0, 1.0/3.0], nodes.view(), disps.view(), 2);
        assert!((w[0] - 1.5).abs() < 1e-11, "w[0]={}", w[0]);
        assert!((w[1] - 2.5).abs() < 1e-11, "w[1]={}", w[1]);
        for i in 2..12 { assert!(w[i].abs() < 1e-11, "w[{i}]={}", w[i]); }
    }

    // -----------------------------------------------------------------------
    // meshless_warp_increment — Tier B (rtol = 1e-8) / robustness checks
    // -----------------------------------------------------------------------

    #[test]
    fn test_meshless_homogeneous_matches_affine_field() {
        // Exact affine field: u = 1.0 + 0.2*dx + 0.1*dy, v = -0.5 + 0.05*dx - 0.3*dy.
        // A homogeneous neighbourhood should be fit essentially exactly, with
        // the IRLS reweighting converging immediately (residual scale ~ 0).
        let coordinate = [0.0, 0.0];
        let offsets: Vec<(f64, f64)> = vec![
            (-10.0, -10.0), (0.0, -10.0), (10.0, -10.0),
            (-10.0, 0.0),                  (10.0, 0.0),
            (-10.0, 10.0),  (0.0, 10.0),   (10.0, 10.0),
        ];
        let n = offsets.len();
        let mut nodes = Array2::<f64>::zeros((n, 2));
        let mut p = Array2::<f64>::zeros((n, 6));
        let c_zncc = Array1::<f64>::from_elem(n, 1.0);
        for (i, &(dx, dy)) in offsets.iter().enumerate() {
            nodes[[i, 0]] = dx;
            nodes[[i, 1]] = dy;
            p[[i, 0]] = 1.0 + 0.2 * dx + 0.1 * dy;
            p[[i, 1]] = -0.5 + 0.05 * dx - 0.3 * dy;
        }
        let params = MeshlessParams { radius: 20.0, quality_gate: None, min_neighbours: 4, max_iterations: 5, tukey_c: 4.685 };
        let w = meshless_warp(coordinate, nodes.view(), p.view(), c_zncc.view(), &params, 6);
        assert!((w[0] - 1.0).abs() < 1e-8, "u={}", w[0]);
        assert!((w[1] - (-0.5)).abs() < 1e-8, "v={}", w[1]);
        assert!((w[2] - 0.2).abs() < 1e-8, "du/dx={}", w[2]);
        assert!((w[3] - 0.05).abs() < 1e-8, "dv/dx={}", w[3]);
        assert!((w[4] - 0.1).abs() < 1e-8, "du/dy={}", w[4]);
        assert!((w[5] - (-0.3)).abs() < 1e-8, "dv/dy={}", w[5]);
    }

    #[test]
    fn test_meshless_two_cluster_recovers_near_side() {
        // Near-side region: 5x5 grid (y in {-25,-20,-15,-10,-5}, x in
        // {-20,..,20}), u=3.5,v=2.1 (zero gradient) — 25 points, the clear
        // majority. Far-side intrusion: a single row of 5 points at y=10,
        // u=5.0,v=2.6 — a minority patch belonging to a different strain
        // regime, mimicking a particle whose neighbourhood is mostly
        // homogeneous but partially overlaps a shear-band-like boundary
        // (cf. Case B in mds/trial_sb.md). IRLS should treat the minority
        // patch as outliers and recover the majority (near-side) value;
        // a non-robust weighted average would be pulled noticeably toward
        // the far-side value.
        let coordinate = [0.0, -3.0];
        let near_y = [-25.0, -20.0, -15.0, -10.0, -5.0];
        let xs = [-20.0, -10.0, 0.0, 10.0, 20.0];
        let mut rows: Vec<([f64; 2], [f64; 2])> = Vec::new();
        for &y in &near_y { for &x in &xs { rows.push(([x, y], [3.5, 2.1])); } }
        for &x in &xs { rows.push(([x, 10.0], [5.0, 2.6])); }
        let n = rows.len();
        let mut nodes = Array2::<f64>::zeros((n, 2));
        let mut p = Array2::<f64>::zeros((n, 6));
        let c_zncc = Array1::<f64>::from_elem(n, 1.0);
        for (i, (xy, uv)) in rows.iter().enumerate() {
            nodes[[i, 0]] = xy[0];
            nodes[[i, 1]] = xy[1];
            p[[i, 0]] = uv[0];
            p[[i, 1]] = uv[1];
        }
        let params = MeshlessParams { radius: 35.0, quality_gate: None, min_neighbours: 6, max_iterations: 10, tukey_c: 4.685 };
        let w = meshless_warp(coordinate, nodes.view(), p.view(), c_zncc.view(), &params, 6);
        assert!((w[0] - 3.5).abs() < 0.3, "u0={} (expected close to the near-side 3.5)", w[0]);
        assert!((w[0] - 3.5).abs() < (w[0] - 5.0).abs(), "u0={} ended up closer to the far side than the near side", w[0]);
        assert!((w[1] - 2.1).abs() < 0.2, "v0={} (expected close to 2.1)", w[1]);
    }

    #[test]
    fn test_meshless_fallback_below_min_neighbours() {
        // Only 2 nodes within radius but min_neighbours=6 → fall back to the
        // nearest node's own p row, unchanged.
        let coordinate = [0.0, 0.0];
        let nodes = array![[1.0, 0.0], [-2.0, 0.0], [100.0, 100.0]];
        let p = array![
            [1.0, 2.0, 0.1, 0.2, 0.3, 0.4],
            [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
            [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        ];
        let c_zncc = array![1.0, 1.0, 1.0];
        let params = MeshlessParams { radius: 5.0, quality_gate: None, min_neighbours: 6, max_iterations: 5, tukey_c: 4.685 };
        let w = meshless_warp(coordinate, nodes.view(), p.view(), c_zncc.view(), &params, 6);
        // Nearest node (index 0, distance 1.0) wins over index 1 (distance 2.0).
        for j in 0..6 {
            assert!((w[j] - p[[0, j]]).abs() < 1e-12, "w[{j}]={}, expected {}", w[j], p[[0, j]]);
        }
    }

    #[test]
    fn test_meshless_quality_gate_excludes_low_zncc() {
        // 8 good-quality neighbours on a constant field plus 4 low-quality
        // neighbours (close to the target, wildly different value); the
        // quality gate should exclude the latter entirely, leaving the fit
        // equivalent to the homogeneous case.
        let coordinate = [0.0, 0.0];
        let good_dx = [-10.0, -5.0, 5.0, 10.0, -10.0, -5.0, 5.0, 10.0];
        let good_dy = [-10.0, -10.0, -10.0, -10.0, 10.0, 10.0, 10.0, 10.0];
        let n_good = good_dx.len();
        let n_bad = 4;
        let n = n_good + n_bad;
        let mut nodes = Array2::<f64>::zeros((n, 2));
        let mut p = Array2::<f64>::zeros((n, 6));
        let mut c_zncc = Array1::<f64>::zeros(n);
        for i in 0..n_good {
            nodes[[i, 0]] = good_dx[i];
            nodes[[i, 1]] = good_dy[i];
            p[[i, 0]] = 2.0;
            p[[i, 1]] = -1.0;
            c_zncc[i] = 0.95;
        }
        for k in 0..n_bad {
            let i = n_good + k;
            nodes[[i, 0]] = 1.0 + k as f64;
            nodes[[i, 1]] = 0.0;
            p[[i, 0]] = 50.0;
            p[[i, 1]] = 50.0;
            c_zncc[i] = 0.2;
        }
        let params = MeshlessParams { radius: 20.0, quality_gate: Some(0.5), min_neighbours: 4, max_iterations: 5, tukey_c: 4.685 };
        let w = meshless_warp(coordinate, nodes.view(), p.view(), c_zncc.view(), &params, 6);
        assert!((w[0] - 2.0).abs() < 1e-6, "u0={} (low-quality outliers should be excluded)", w[0]);
        assert!((w[1] - (-1.0)).abs() < 1e-6, "v0={}", w[1]);
    }

    // -----------------------------------------------------------------------
    // meshless_scalar_gradient — Tier C (geometric/statistical)
    // -----------------------------------------------------------------------

    #[test]
    fn test_scalar_gradient_recovers_exact_linear_field() {
        // value = 2.0 + 0.3*x - 0.7*y exactly at every scattered point ->
        // the fit should recover [b, c] = [0.3, -0.7] (and the intercept
        // value at `coordinate`) to tight tolerance, regardless of query
        // position.
        let a = 2.0;
        let b = 0.3;
        let c = -0.7;
        let coords: Vec<(f64, f64)> = vec![
            (-10.0, -10.0), (0.0, -10.0), (10.0, -10.0),
            (-10.0, 0.0), (5.0, 3.0), (10.0, 0.0),
            (-10.0, 10.0), (0.0, 10.0), (10.0, 10.0),
        ];
        let n = coords.len();
        let mut points = Array2::<f64>::zeros((n, 2));
        let mut values = Array1::<f64>::zeros(n);
        for (i, &(x, y)) in coords.iter().enumerate() {
            points[[i, 0]] = x;
            points[[i, 1]] = y;
            values[i] = a + b * x + c * y;
        }
        let params = MeshlessParams { radius: 20.0, quality_gate: None, min_neighbours: 4, max_iterations: 5, tukey_c: 4.685 };
        let query = [1.0, 2.0];
        let [value, dfdx, dfdy] = meshless_scalar_gradient(query, points.view(), values.view(), &params);
        assert!((dfdx - b).abs() < 1e-8, "d/dx={dfdx} (expected {b})");
        assert!((dfdy - c).abs() < 1e-8, "d/dy={dfdy} (expected {c})");
        let expected_value = a + b * query[0] + c * query[1];
        assert!((value - expected_value).abs() < 1e-8, "value={value} (expected {expected_value})");
    }

    #[test]
    fn test_scalar_gradient_uniform_field_gives_zero_gradient() {
        let coords: Vec<(f64, f64)> = vec![
            (-10.0, -10.0), (0.0, -10.0), (10.0, -10.0),
            (-10.0, 0.0), (10.0, 0.0),
            (-10.0, 10.0), (0.0, 10.0), (10.0, 10.0),
        ];
        let n = coords.len();
        let mut points = Array2::<f64>::zeros((n, 2));
        let values = Array1::<f64>::from_elem(n, 4.2);
        for (i, &(x, y)) in coords.iter().enumerate() {
            points[[i, 0]] = x;
            points[[i, 1]] = y;
        }
        let params = MeshlessParams { radius: 20.0, quality_gate: None, min_neighbours: 4, max_iterations: 5, tukey_c: 4.685 };
        let [value, dfdx, dfdy] = meshless_scalar_gradient([0.0, 0.0], points.view(), values.view(), &params);
        assert!((value - 4.2).abs() < 1e-8, "value={value}");
        assert!(dfdx.abs() < 1e-8, "d/dx={dfdx} (expected 0)");
        assert!(dfdy.abs() < 1e-8, "d/dy={dfdy} (expected 0)");
    }

    #[test]
    fn test_scalar_gradient_fallback_below_min_neighbours() {
        // Only 2 points within radius but min_neighbours=6 -> falls back to
        // the nearest point's own value, zero gradient.
        let points = array![[1.0, 0.0], [-2.0, 0.0], [100.0, 100.0]];
        let values = array![7.0, 9.0, -1.0];
        let params = MeshlessParams { radius: 5.0, quality_gate: None, min_neighbours: 6, max_iterations: 5, tukey_c: 4.685 };
        let [value, dfdx, dfdy] = meshless_scalar_gradient([0.0, 0.0], points.view(), values.view(), &params);
        assert!((value - 7.0).abs() < 1e-12, "value={value} (expected nearest point's own 7.0)");
        assert_eq!(dfdx, 0.0);
        assert_eq!(dfdy, 0.0);
    }

    #[test]
    fn test_scalar_gradient_batch_matches_single_point_calls() {
        let coords: Vec<(f64, f64)> = vec![
            (-10.0, -10.0), (0.0, -10.0), (10.0, -10.0),
            (-10.0, 0.0), (5.0, 3.0), (10.0, 0.0),
            (-10.0, 10.0), (0.0, 10.0), (10.0, 10.0),
        ];
        let n = coords.len();
        let mut points = Array2::<f64>::zeros((n, 2));
        let mut values = Array1::<f64>::zeros(n);
        for (i, &(x, y)) in coords.iter().enumerate() {
            points[[i, 0]] = x;
            points[[i, 1]] = y;
            values[i] = 1.0 + 0.4 * x - 0.2 * y;
        }
        let params = MeshlessParams { radius: 20.0, quality_gate: None, min_neighbours: 4, max_iterations: 5, tukey_c: 4.685 };
        let batch = meshless_scalar_gradient_batch(points.view(), points.view(), values.view(), &params);
        assert_eq!(batch.dim(), (n, 2));
        for i in 0..n {
            let coordinate = [points[[i, 0]], points[[i, 1]]];
            let [_v, dfdx, dfdy] = meshless_scalar_gradient(coordinate, points.view(), values.view(), &params);
            assert!((batch[[i, 0]] - dfdx).abs() < 1e-12);
            assert!((batch[[i, 1]] - dfdy).abs() < 1e-12);
        }
    }

    // -----------------------------------------------------------------------
    // locate_element
    // -----------------------------------------------------------------------

    fn make_mesh_o1() -> (Array2<f64>, Array2<usize>, Array2<f64>) {
        let nodes = array![[0.0,0.0],[1.0,0.0],[0.0,1.0],[1.0,1.0]];
        let elems = array![[0usize,1,2],[1,3,2]];
        let centroids = crate::mesh::element_centroid_positions(&nodes, &elems);
        (nodes, elems, centroids)
    }

    #[test]
    fn test_element_locator_centroid_elem0() {
        let (nodes, elems, centroids) = make_mesh_o1();
        let coord = [centroids[[0, 0]], centroids[[0, 1]]];
        assert_eq!(locate_element(coord, &nodes, &elems, &centroids), (0, false));
    }

    #[test]
    fn test_element_locator_centroid_elem1() {
        let (nodes, elems, centroids) = make_mesh_o1();
        let coord = [centroids[[1, 0]], centroids[[1, 1]]];
        assert_eq!(locate_element(coord, &nodes, &elems, &centroids), (1, false));
    }

    #[test]
    fn test_element_locator_interior_point() {
        let (nodes, elems, centroids) = make_mesh_o1();
        assert_eq!(locate_element([0.2, 0.2], &nodes, &elems, &centroids), (0, false));
        assert_eq!(locate_element([0.8, 0.8], &nodes, &elems, &centroids), (1, false));
    }

    #[test]
    fn test_element_locator_exterior_fallback() {
        // (2,2) outside mesh → nearest centroid is element 1, adrift=true
        let (nodes, elems, centroids) = make_mesh_o1();
        assert_eq!(locate_element([2.0, 2.0], &nodes, &elems, &centroids), (1, true));
    }

    #[test]
    fn test_element_locator_adrift_flag() {
        let (nodes, elems, centroids) = make_mesh_o1();
        let (_, adrift_inside) = locate_element([0.2, 0.2], &nodes, &elems, &centroids);
        let (_, adrift_outside) = locate_element([5.0, 5.0], &nodes, &elems, &centroids);
        assert!(!adrift_inside);
        assert!(adrift_outside);
    }

    // -----------------------------------------------------------------------
    // accumulated_strains — Tier A (atol=1e-12) for zero cases, Tier B otherwise
    // -----------------------------------------------------------------------

    #[test]
    fn test_strain_def_all_zeros() {
        let warps = Array2::<f64>::zeros((3, 6));
        let (strains, incs) = accumulated_strains(&Displacements::from_warps(warps.view()), 1.0, true);
        assert!(strains.iter().all(|&x| x == 0.0));
        assert!(incs.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_strain_def_eps_xx() {
        // warps[:,2] = [0, 0.1, 0.2] → strains[:,0] = [0, -0.1, -0.2] before correction
        let mut warps = Array2::<f64>::zeros((3, 6));
        warps[[1, 2]] = 0.1;
        warps[[2, 2]] = 0.2;
        let (strains, _) = accumulated_strains(&Displacements::from_warps(warps.view()), 0.0, true);
        assert!((strains[[1, 0]] + 0.1).abs() < 1e-12, "strains[1,0]={}", strains[[1,0]]);
        assert!((strains[[2, 0]] + 0.2).abs() < 1e-12, "strains[2,0]={}", strains[[2,0]]);
    }

    #[test]
    fn test_strain_def_factor_one_removes_mean() {
        // eps_xx_inc = -0.1, eps_yy_inc = -0.05 per step; mean = -0.075
        // After factor=1 correction: eps_xx_inc = -0.025, eps_yy_inc = +0.025
        let mut warps = Array2::<f64>::zeros((3, 6));
        warps[[1, 2]] = 0.1;  warps[[2, 2]] = 0.2;
        warps[[1, 5]] = 0.05; warps[[2, 5]] = 0.10;
        let (_, incs) = accumulated_strains(&Displacements::from_warps(warps.view()), 1.0, true);
        assert!((incs[[0, 0]] + 0.025).abs() < 1e-10, "incs[0,0]={}", incs[[0,0]]);
        assert!((incs[[0, 1]] - 0.025).abs() < 1e-10, "incs[0,1]={}", incs[[0,1]]);
    }

    #[test]
    fn test_strain_def_cumsum_consistency() {
        // strains[1:,0] must equal cumsum of strain_incs[:,0]
        let mut warps = Array2::<f64>::zeros((4, 6));
        warps[[1, 2]] = 0.05; warps[[2, 2]] = 0.12; warps[[3, 2]] = 0.20;
        let (strains, incs) = accumulated_strains(&Displacements::from_warps(warps.view()), 0.0, true);
        let cumsum: f64 = incs.column(0).iter().take(1).sum();
        assert!((strains[[1, 0]] - cumsum).abs() < 1e-10);
    }

    // -----------------------------------------------------------------------
    // principal_2x2 / principal_strains — Tier A (atol=1e-10)
    // -----------------------------------------------------------------------

    #[test]
    fn test_principal_2x2_pure_normal_strain() {
        // No shear: eigenvalues are just exx, eyy themselves; principal
        // direction aligned with the x-axis (theta_p = 0).
        let (ep1, ep2, theta_p) = principal_2x2(0.1, -0.05, 0.0);
        assert!((ep1 - 0.1).abs() < 1e-10, "ep1={ep1}");
        assert!((ep2 + 0.05).abs() < 1e-10, "ep2={ep2}");
        assert!(theta_p.abs() < 1e-10, "theta_p={theta_p}");
    }

    #[test]
    fn test_principal_2x2_pure_shear_45deg() {
        // Pure (tensorial) shear, no normal strain: principal strains are
        // +-exy at 45 degrees, the textbook Mohr's-circle result.
        let (ep1, ep2, theta_p) = principal_2x2(0.0, 0.0, 0.05);
        assert!((ep1 - 0.05).abs() < 1e-10, "ep1={ep1}");
        assert!((ep2 + 0.05).abs() < 1e-10, "ep2={ep2}");
        assert!((theta_p - std::f64::consts::FRAC_PI_4).abs() < 1e-10, "theta_p={theta_p}");
    }

    #[test]
    fn test_principal_2x2_pure_rotation_has_zero_strain() {
        // A pure rigid rotation's *symmetric* part is zero -- this is the
        // exact property the circular_shear_band_speckle.md investigation
        // relied on (WarpMode::CircularShear's core has nonzero du/dy,
        // dv/dx individually but is strain-free). Antisymmetric gradient
        // (dudy = a, dvdx = -a) must symmetrize to exy_tensor = 0.
        let a = 0.2;
        let exy_tensor = ((-a) + a) / 2.0; // (dvdx + dudy) / 2
        let (ep1, ep2, theta_p) = principal_2x2(0.0, 0.0, exy_tensor);
        assert!(ep1.abs() < 1e-12, "ep1={ep1}");
        assert!(ep2.abs() < 1e-12, "ep2={ep2}");
        assert!(theta_p.abs() < 1e-12, "theta_p={theta_p}");
    }

    #[test]
    fn test_principal_2x2_matches_trace_and_determinant_identities() {
        // Cross-check against the two eigenvalue invariants (trace, det)
        // independently of the closed-form formula under test -- catches
        // sign/factor-of-2 errors that a self-consistent re-derivation of
        // the same formula wouldn't.
        let (exx, eyy, exy) = (0.03, 0.01, 0.02);
        let (ep1, ep2, _) = principal_2x2(exx, eyy, exy);
        assert!(((ep1 + ep2) - (exx + eyy)).abs() < 1e-12, "trace mismatch: {} vs {}", ep1 + ep2, exx + eyy);
        assert!(((ep1 * ep2) - (exx * eyy - exy * exy)).abs() < 1e-12, "det mismatch: {} vs {}", ep1 * ep2, exx * eyy - exy * exy);
        assert!(ep1 >= ep2, "ep1={ep1} should be >= ep2={ep2}");
    }

    #[test]
    fn test_principal_strains_gamma_max_and_shape() {
        let mut strains = Array2::<f64>::zeros((2, 6));
        strains[[1, 0]] = 0.03; // eps_xx
        strains[[1, 1]] = 0.01; // eps_yy
        strains[[1, 5]] = 0.02; // tensorial shear
        let out = principal_strains(&strains);
        assert_eq!(out.shape(), &[2, 4]);
        assert!(out.row(0).iter().all(|&x| x == 0.0), "zero-strain row must stay zero");
        let (ep1, ep2, _) = principal_2x2(0.03, 0.01, 0.02);
        assert!((out[[1, 0]] - ep1).abs() < 1e-12);
        assert!((out[[1, 1]] - ep2).abs() < 1e-12);
        assert!((out[[1, 2]] - (ep1 - ep2)).abs() < 1e-12, "gamma_max must equal ep1-ep2 (engineering, not tensorial)");
    }

    // -----------------------------------------------------------------------
    // Particle struct — integration tests
    // -----------------------------------------------------------------------

    fn make_mesh_sol_o1(disps: Array2<f64>) -> crate::mesh::MeshSolution {
        use ndarray::{Array1, Array2};
        use std::path::PathBuf;
        let nodes = array![[0.0f64,0.0],[1.0,0.0],[0.0,1.0],[1.0,1.0]];
        let elements = array![[0usize,1,2],[1,3,2]];
        let centroids = crate::mesh::element_centroid_positions(&nodes, &elements);
        let n = 4;
        crate::mesh::MeshSolution {
            nodes,
            elements,
            boundary: vec![0, 1, 3, 2],
            exclusions: vec![],
            centroids,
            areas: Array1::from_vec(vec![0.5, 0.5]),
            element_displacements: crate::displacement::Displacements::zeros(2, 1),
            displacements: disps,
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

    fn make_seq_o1(disps_list: Vec<Array2<f64>>) -> Arc<crate::sequence::SequenceSolution> {
        let n_pairs = disps_list.len();
        let mesh_solutions: Vec<_> = disps_list.into_iter().map(|d| Arc::new(make_mesh_sol_o1(d))).collect();
        Arc::new(crate::sequence::SequenceSolution {
            mesh_solutions,
            mesh_paths: vec![],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false; n_pairs],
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

    #[test]
    fn test_particle_new() {
        let seq = make_seq_o1(vec![ndarray::Array2::<f64>::zeros((4, 2))]);
        let p = Particle::new(
            ParticleSource::Sequence(seq),
            [10.0, 20.0],
            &[0.0; 6],
            1e9,
            true,
        ).unwrap();
        assert_eq!(p.inc_no(), 2);
        assert_eq!(p.mesh_order(), 1);
        assert!(p.track);
        assert_eq!(p.coordinates.nrows(), 2);
        assert!((p.coordinates[[0, 0]] - 10.0).abs() < 1e-12);
    }

    #[test]
    fn test_particle_solve_increment_pure_translation() {
        // Mesh with uniform displacement (u=0.5, v=0.1) on all 4 nodes.
        // Particle at centroid of elem 0 should acquire warp_inc = [0.5, 0.1, 0,0,0,0].
        let disps = array![[0.5,0.1],[0.5,0.1],[0.5,0.1],[0.5,0.1]];
        let mesh_sol = make_mesh_sol_o1(disps);
        let source = ParticleSource::Mesh(Arc::new(mesh_sol.clone()));

        let mut p = Particle::new(
            source,
            [1.0/3.0, 1.0/3.0],
            &[0.0; 6],
            1e9,
            true,
        ).unwrap();
        assert!(p.solve_increment(0, &mesh_sol, &mesh_cfg(), None));

        // Coordinate should have moved by (0.5, 0.1) in Lagrangian mode
        assert!((p.coordinates[[1, 0]] - (1.0/3.0 + 0.5)).abs() < 1e-10,
            "x={}", p.coordinates[[1,0]]);
        assert!((p.coordinates[[1, 1]] - (1.0/3.0 + 0.1)).abs() < 1e-10,
            "y={}", p.coordinates[[1,1]]);
        // Strain components should be ~0 (pure translation)
        for i in 2..6 {
            assert!(p.displacement_increments.to_warps()[[1, i]].abs() < 1e-10, "incs[1,{i}]={}", p.displacement_increments.to_warps()[[1,i]]);
        }
    }

    #[test]
    fn test_particle_solve_sequence() {
        // With a fixed reference (no reference updates), each step queries the mesh
        // at reference position [0.3, 0.3], so coords[m+1] = ref + disp = 0.4 both times.
        // The second step with reference_updates[1]=true advances the reference to step 1,
        // so coords[2] = coords[1] + disp = 0.5.
        let disps = array![[0.1f64,0.0],[0.1,0.0],[0.1,0.0],[0.1,0.0]];
        let mesh_sol_0 = make_mesh_sol_o1(disps.clone());
        let mesh_sol_1 = make_mesh_sol_o1(disps);
        let seq = Arc::new(crate::sequence::SequenceSolution {
            mesh_solutions: vec![Arc::new(mesh_sol_0), Arc::new(mesh_sol_1)],
            mesh_paths: vec![],
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false, true],  // ref update at step 1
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
        let mut p = Particle::new(
            ParticleSource::Sequence(seq),
            [0.3, 0.3],
            &[0.0; 6],
            1e6,
            true,
        ).unwrap();
        p.solve(&mesh_cfg(), None).unwrap();
        let sol = p.solution().unwrap();
        // Step 0: ref=0, coord=[0.4,0.3]; step 1: ref advances to 1, coord=[0.5,0.3]
        assert!((sol.coordinates()[[1, 0]] - 0.4).abs() < 1e-9,
            "x1={}", sol.coordinates()[[1,0]]);
        assert!((sol.coordinates()[[2, 0]] - 0.5).abs() < 1e-9,
            "x2={}", sol.coordinates()[[2,0]]);
    }

    // -----------------------------------------------------------------------
    // Saved-by-reference: solve_increment and solve load from disk
    // -----------------------------------------------------------------------

    fn make_saved_by_ref_seq(tag: &str, disps_list: Vec<Array2<f64>>) -> (Arc<crate::sequence::SequenceSolution>, Vec<std::path::PathBuf>) {
        let paths: Vec<_> = disps_list.iter().enumerate().map(|(i, _)| {
            std::env::temp_dir().join(format!("geopyv_test_particle_{tag}_{i}.pyv"))
        }).collect();
        for (i, disps) in disps_list.iter().enumerate() {
            let ms = make_mesh_sol_o1(disps.clone());
            crate::io::save(&paths[i], &crate::io::GeopyvObject::Mesh(ms)).unwrap();
        }
        let sol = Arc::new(crate::sequence::SequenceSolution {
            mesh_solutions: vec![],
            mesh_paths: paths.clone(),
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false; disps_list.len()],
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
    fn test_particle_source_inc_no_saved_by_reference() {
        let (seq, paths) = make_saved_by_ref_seq("inc_no", vec![
            Array2::<f64>::zeros((4, 2)),
            Array2::<f64>::zeros((4, 2)),
        ]);
        let src = ParticleSource::Sequence(seq);
        assert_eq!(src.inc_no(), 3);
        for p in paths { let _ = std::fs::remove_file(p); }
    }

    #[test]
    fn test_particle_source_mesh_order_saved_by_reference() {
        let (seq, paths) = make_saved_by_ref_seq("mesh_order", vec![Array2::<f64>::zeros((4, 2))]);
        let src = ParticleSource::Sequence(seq);
        assert_eq!(src.mesh_order(), 1);
        for p in paths { let _ = std::fs::remove_file(p); }
    }

    #[test]
    fn test_particle_solve_increment_saved_by_reference() {
        let disps = array![[0.3f64, 0.0], [0.3, 0.0], [0.3, 0.0], [0.3, 0.0]];
        let (seq, paths) = make_saved_by_ref_seq("si_sbr", vec![disps]);

        let mut p = Particle::new(
            ParticleSource::Sequence(seq),
            [1.0/3.0, 1.0/3.0],
            &[0.0; 6],
            1e9,
            true,
        ).unwrap();
        assert_eq!(p.inc_no(), 2);

        let mesh = p.source.load_mesh_at(0).unwrap();
        assert!(p.solve_increment(0, &mesh, &mesh_cfg(), None));
        assert!((p.coordinates[[1, 0]] - (1.0/3.0 + 0.3)).abs() < 1e-9,
            "x={}", p.coordinates[[1, 0]]);

        for path in paths { let _ = std::fs::remove_file(path); }
    }

    #[test]
    fn test_particle_solve_saved_by_reference() {
        // Same geometry as test_particle_solve_sequence but meshes are on disk.
        // reference_updates[1]=true advances the reference after step 0, so
        // coords[2] = coords[1] + disp = 0.5 (not 0.4).
        let disps_0 = array![[0.1f64, 0.0], [0.1, 0.0], [0.1, 0.0], [0.1, 0.0]];
        let disps_1 = array![[0.1f64, 0.0], [0.1, 0.0], [0.1, 0.0], [0.1, 0.0]];
        let (seq_base, paths) = make_saved_by_ref_seq("solve_sbr", vec![disps_0, disps_1]);

        // Reconstruct with reference update at step 1.
        let seq = Arc::new(crate::sequence::SequenceSolution {
            mesh_solutions: vec![],
            mesh_paths: seq_base.mesh_paths.clone(),
            all_converged: true,
            unsolvable: false,
            override_log: vec![],
            reference_updates: vec![false, true],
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

        let mut p = Particle::new(
            ParticleSource::Sequence(seq),
            [0.3, 0.3],
            &[0.0; 6],
            1e6,
            true,
        ).unwrap();
        assert_eq!(p.inc_no(), 3);
        p.solve(&mesh_cfg(), None).unwrap();

        let sol = p.solution().unwrap();
        assert_eq!(sol.coordinates().nrows(), 3);
        assert!((sol.coordinates()[[1, 0]] - 0.4).abs() < 1e-9,
            "x1={}", sol.coordinates()[[1, 0]]);
        assert!((sol.coordinates()[[2, 0]] - 0.5).abs() < 1e-9,
            "x2={}", sol.coordinates()[[2, 0]]);

        for path in paths { let _ = std::fs::remove_file(path); }
    }

    // -----------------------------------------------------------------------
    // Calibration integration
    // -----------------------------------------------------------------------

    /// A camera model whose net image<->object mapping is exactly the identity
    /// (intmat's focal length equals extmat's depth, zero principal point,
    /// zero rotation/lateral-translation/distortion). `extmat` cannot literally
    /// be the identity matrix — that puts the camera exactly on the z=0 object
    /// plane (division by zero) — so the depth (extmat[2,3]) and focal length
    /// must match instead.
    fn identity_calibration() -> CameraModel {
        let intmat = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut extmat = ndarray::Array2::<f64>::eye(4);
        extmat[[2, 3]] = 1.0;
        crate::calibration::CameraModel::new(intmat, [0.0; 5], crate::calibration::Surface::Plane(crate::calibration::Plane::new(extmat).unwrap()), "mm".into()).unwrap()
    }

    /// Same as `identity_calibration` but with the focal length doubled, so
    /// i2o(imgpt) == 0.5 * imgpt for every point (a pure uniform scale, not an
    /// identity map).
    fn half_scale_calibration() -> CameraModel {
        let intmat = array![[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let mut extmat = ndarray::Array2::<f64>::eye(4);
        extmat[[2, 3]] = 1.0;
        crate::calibration::CameraModel::new(intmat, [0.0; 5], crate::calibration::Surface::Plane(crate::calibration::Plane::new(extmat).unwrap()), "mm".into()).unwrap()
    }

    #[test]
    fn test_particle_calibrated_flag_true() {
        let disps = array![[0.5f64, 0.1], [0.5, 0.1], [0.5, 0.1], [0.5, 0.1]];
        let seq = make_seq_o1(vec![disps]);
        let cal = identity_calibration();
        let mut p = Particle::new(ParticleSource::Sequence(seq), [1.0/3.0, 1.0/3.0], &[0.0; 6], 1e9, true).unwrap();
        p.solve(&mesh_cfg(), Some(&cal)).unwrap();
        assert!(p.solution().unwrap().calibrated);
    }

    #[test]
    fn test_particle_calibrated_flag_false() {
        let disps = array![[0.5f64, 0.1], [0.5, 0.1], [0.5, 0.1], [0.5, 0.1]];
        let seq = make_seq_o1(vec![disps]);
        let mut p = Particle::new(ParticleSource::Sequence(seq), [1.0/3.0, 1.0/3.0], &[0.0; 6], 1e9, true).unwrap();
        p.solve(&mesh_cfg(), None).unwrap();
        assert!(!p.solution().unwrap().calibrated);
    }

    #[test]
    fn test_particle_calibrate_identity() {
        // An identity-mapping camera should reproduce the uncalibrated solve
        // exactly — coordinates and warps in "object space" are numerically
        // identical to pixel space.
        let disps = array![[0.5f64, 0.1], [0.5, 0.1], [0.5, 0.1], [0.5, 0.1]];

        let seq_a = make_seq_o1(vec![disps.clone()]);
        let mut p_uncal = Particle::new(ParticleSource::Sequence(seq_a), [1.0/3.0, 1.0/3.0], &[0.0; 6], 1e9, true).unwrap();
        p_uncal.solve(&mesh_cfg(), None).unwrap();
        let sol_uncal = p_uncal.solution().unwrap();

        let seq_b = make_seq_o1(vec![disps]);
        let cal = identity_calibration();
        let mut p_cal = Particle::new(ParticleSource::Sequence(seq_b), [1.0/3.0, 1.0/3.0], &[0.0; 6], 1e9, true).unwrap();
        p_cal.solve(&mesh_cfg(), Some(&cal)).unwrap();
        let sol_cal = p_cal.solution().unwrap();

        for i in 0..sol_uncal.coordinates().nrows() {
            for j in 0..2 {
                assert!(
                    (sol_cal.coordinates()[[i, j]] - sol_uncal.coordinates()[[i, j]]).abs() < 1e-9,
                    "coord[{i},{j}]: {} vs {}", sol_cal.coordinates()[[i, j]], sol_uncal.coordinates()[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_particle_calibrate_pure_scale() {
        // A pure-uniform-scale camera should scale the particle's *displacement
        // increment* from the reference coordinate by the same factor — the
        // reference coordinate itself is also converted to object space at
        // solve start, so absolute coordinates scale too, but by the same 0.5
        // factor relative to the (also-scaled) reference.
        let disps = array![[0.5f64, 0.1], [0.5, 0.1], [0.5, 0.1], [0.5, 0.1]];
        let coord = [1.0 / 3.0, 1.0 / 3.0];

        let seq_a = make_seq_o1(vec![disps.clone()]);
        let mut p_uncal = Particle::new(ParticleSource::Sequence(seq_a), coord, &[0.0; 6], 1e9, true).unwrap();
        p_uncal.solve(&mesh_cfg(), None).unwrap();
        let sol_uncal = p_uncal.solution().unwrap();
        let uncal_disp = [
            sol_uncal.coordinates()[[1, 0]] - sol_uncal.coordinates()[[0, 0]],
            sol_uncal.coordinates()[[1, 1]] - sol_uncal.coordinates()[[0, 1]],
        ];

        let seq_b = make_seq_o1(vec![disps]);
        let cal = half_scale_calibration();
        let mut p_cal = Particle::new(ParticleSource::Sequence(seq_b), coord, &[0.0; 6], 1e9, true).unwrap();
        p_cal.solve(&mesh_cfg(), Some(&cal)).unwrap();
        let sol_cal = p_cal.solution().unwrap();
        let cal_disp = [
            sol_cal.coordinates()[[1, 0]] - sol_cal.coordinates()[[0, 0]],
            sol_cal.coordinates()[[1, 1]] - sol_cal.coordinates()[[0, 1]],
        ];

        assert!((cal_disp[0] - 0.5 * uncal_disp[0]).abs() < 1e-9, "{} vs {}", cal_disp[0], 0.5 * uncal_disp[0]);
        assert!((cal_disp[1] - 0.5 * uncal_disp[1]).abs() < 1e-9, "{} vs {}", cal_disp[1], 0.5 * uncal_disp[1]);
    }

    /// i2o(x, y) = (x / 2, y / 4): different scales in x and y, so strains
    /// change too (a uniform scale leaves them unchanged).
    fn anisotropic_calibration() -> CameraModel {
        let intmat = array![[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]];
        let mut extmat = ndarray::Array2::<f64>::eye(4);
        extmat[[2, 3]] = 1.0;
        crate::calibration::CameraModel::new(intmat, [0.0; 5], crate::calibration::Surface::Plane(crate::calibration::Plane::new(extmat).unwrap()), "mm".into()).unwrap()
    }

    /// One-pair sequence over `subsets_mesh(p)`, with element centroids.
    fn affine_seq(p: [f64; 6]) -> Arc<crate::sequence::SequenceSolution> {
        let mut mesh = subsets_mesh(p);
        mesh.centroids = crate::mesh::element_centroid_positions(&mesh.nodes, &mesh.elements);
        let mut seq = (*make_seq_o1(vec![Array2::zeros((4, 2))])).clone();
        seq.mesh_solutions = vec![Arc::new(mesh)];
        Arc::new(seq)
    }

    #[test]
    fn calibration_applies_to_every_strain_method() {
        // Affine image field; i2o scales x by 1/2 and y by 1/4, so the
        // object-space increment is exactly
        // [u/2, v/4, du/dx, (1/2) dv/dx, 2 du/dy, dv/dy].
        let p = [0.3, -0.2, 0.01, 0.02, -0.015, 0.005];
        let (x, y) = (12.0, 8.0);
        let w = [p[0] + p[2] * x + p[4] * y, p[1] + p[3] * x + p[5] * y, p[2], p[3], p[4], p[5]];
        let expected = [w[0] / 2.0, w[1] / 4.0, w[2], w[3] * 0.5, w[4] * 2.0, w[5]];
        let cal = anisotropic_calibration();
        for method in [StrainMethod::Mesh, StrainMethod::Subsets, StrainMethod::ElementWarps, StrainMethod::Meshless(MeshlessParams::default())] {
            let name = format!("{method:?}");
            let cfg = ParticleConfig { strain_method: method, ..Default::default() };
            let mut pt = Particle::new(ParticleSource::Sequence(affine_seq(p)), [x, y], &[0.0; 12], 1.0, true).unwrap();
            pt.solve(&cfg, Some(&cal)).unwrap();
            let sol = pt.solution().unwrap();
            assert!((sol.coordinate_0[0] - x / 2.0).abs() < 1e-9 && (sol.coordinate_0[1] - y / 4.0).abs() < 1e-9,
                "{name}: coordinate_0 {:?}", sol.coordinate_0);
            for k in 0..6 {
                assert!((sol.displacement_increments.to_warps()[[1, k]] - expected[k]).abs() < 1e-9,
                    "{name}: inc[{k}] = {} expected {}", sol.displacement_increments.to_warps()[[1, k]], expected[k]);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Derived history and strain measures
    // -----------------------------------------------------------------------

    /// Node displacements of the affine field `[a x + b y, c x + d y]`.
    fn affine_disps(a: f64, b: f64, c: f64, d: f64) -> Array2<f64> {
        let nodes = array![[0.0f64, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        Array2::from_shape_fn((4, 2), |(i, j)| {
            let (x, y) = (nodes[[i, 0]], nodes[[i, 1]]);
            if j == 0 { a * x + b * y } else { c * x + d * y }
        })
    }

    /// What the solution derives (positions, warps, volumes, true strain)
    /// matches what `Particle` accumulated while solving, across a
    /// reference update.
    #[test]
    fn derived_history_matches_the_solve_accumulation() {
        let mut seq = (*make_seq_o1(vec![
            affine_disps(0.01, 0.03, -0.004, -0.008),
            affine_disps(0.02, 0.05, -0.006, -0.015),
            affine_disps(0.012, 0.02, 0.003, -0.005),
        ]))
        .clone();
        seq.reference_updates = vec![false, false, true];
        for (factor, true_incs) in [(0.0, true), (1.0, false)] {
            let mut p = Particle::new(ParticleSource::Sequence(Arc::new(seq.clone())), [0.3, 0.4], &[0.0; 6], 2.0, true).unwrap();
            let cfg = ParticleConfig { factor, true_incs, strain_method: StrainMethod::Mesh };
            p.solve(&cfg, None).unwrap();
            let sol = p.solution().unwrap();
            let close = |a: &Array2<f64>, b: &Array2<f64>| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
            assert!(close(&sol.coordinates(), &p.coordinates));
            assert!(close(&sol.accumulated_displacements().to_warps(), &p.accumulated_displacements.to_warps()));
            assert!(sol.volumes().iter().zip(&p.volumes).all(|(x, y)| (x - y).abs() < 1e-12));
            let (old, _) = accumulated_strains(&p.accumulated_displacements, factor, true_incs);
            let t = sol.strain(StrainMeasure::True, StrainFrame::Cartesian);
            for k in 0..t.nrows() {
                for (c, oc) in [(0, 0), (1, 1), (2, 5)] {
                    assert!((t[[k, c]] - old[[k, oc]]).abs() < 1e-12, "row {k} col {c}");
                }
                assert!((t[[k, 3]] + (p.volumes[k] / p.volumes[0]).ln()).abs() < 1e-12);
            }
        }
    }

    fn sol_from_incs(incs: Array2<f64>, register: Vec<usize>) -> ParticleSolution {
        ParticleSolution {
            coordinate_0: [0.0, 0.0],
            volume_0: 1.0,
            displacement_increments: Displacements::from_warps(incs.view()),
            reference_update_register: register,
            track: true,
            image_0_path: None,
            calibrated: false,
            calibration: None,
            config: None,
            time: None,
        }
    }

    /// Coaxial pure shear in `steps` equal updates (each pair against the
    /// previous image): `F = diag(1 + γ/2, 1 − γ/2)` overall.
    fn pure_shear_steps(gamma: f64, steps: usize) -> ParticleSolution {
        let mut incs = Array2::<f64>::zeros((steps + 1, 6));
        let (mut a, mut b) = (1.0f64, 1.0f64);
        for k in 1..=steps {
            let g = gamma * k as f64 / steps as f64;
            let (na, nb) = (1.0 + g / 2.0, 1.0 - g / 2.0);
            incs[[k, 2]] = na / a - 1.0;
            incs[[k, 5]] = nb / b - 1.0;
            a = na;
            b = nb;
        }
        sol_from_incs(incs, (0..steps).collect())
    }

    #[test]
    fn strain_measures_under_pure_shear() {
        let gamma = 0.2;
        let sol = pure_shear_steps(gamma, 20);
        let last = sol.inc_no() - 1;
        let (l1, l2) = (1.0 + gamma / 2.0, 1.0 - gamma / 2.0);
        let f = sol.deformation_gradients();
        assert!((f[[last, 0]] - l1).abs() < 1e-12 && (f[[last, 3]] - l2).abs() < 1e-12);
        assert!(f[[last, 1]].abs() < 1e-15 && f[[last, 2]].abs() < 1e-15);
        let get = |m| sol.strain(m, StrainFrame::Cartesian).row(last).to_owned();
        let eng = get(StrainMeasure::Small);
        assert!((eng[0] + gamma / 2.0).abs() < 1e-12 && (eng[1] - gamma / 2.0).abs() < 1e-12);
        assert!(eng[3].abs() < 1e-12, "engineering ε_vol = trace = 0");
        let tru = get(StrainMeasure::True);
        assert!((tru[0] + l1.ln()).abs() < 1e-12 && (tru[1] + l2.ln()).abs() < 1e-12);
        // Volumetric: −ln J = −ln(1 − γ²/4) ≈ γ²/4 (compression positive).
        assert!((tru[3] + (l1 * l2).ln()).abs() < 1e-12);
        let hen = get(StrainMeasure::Hencky);
        assert!(hen.iter().zip(&tru).all(|(x, y)| (x - y).abs() < 1e-12), "coaxial: Hencky = true");
        let gl = get(StrainMeasure::GreenLagrange);
        assert!((gl[0] + 0.5 * (l1 * l1 - 1.0)).abs() < 1e-12 && (gl[1] + 0.5 * (l2 * l2 - 1.0)).abs() < 1e-12);
        assert!((gl[3] - (gl[0] + gl[1])).abs() < 1e-15);
    }

    #[test]
    fn rigid_rotation_has_no_strain_in_any_measure() {
        // Rotation by 0.3 rad in three steps about the reference.
        let mut incs = Array2::<f64>::zeros((4, 6));
        for k in 1..4 {
            let t = 0.1 * k as f64;
            incs[[k, 2]] = t.cos() - 1.0;
            incs[[k, 3]] = t.sin();
            incs[[k, 4]] = -t.sin();
            incs[[k, 5]] = t.cos() - 1.0;
        }
        let sol = sol_from_incs(incs, vec![]);
        for m in [StrainMeasure::GreenLagrange, StrainMeasure::Hencky] {
            let e = sol.strain(m, StrainFrame::Cartesian);
            assert!(e.iter().all(|x| x.abs() < 1e-12), "{m:?}: {e}");
        }
        // Engineering is not rotation-free: it keeps the second-order
        // 1 − cos θ normals.
        let e = sol.strain(StrainMeasure::Small, StrainFrame::Cartesian);
        assert!((e[[3, 0]] - (1.0 - 0.3f64.cos())).abs() < 1e-12);
    }

    #[test]
    fn rotation_quantity_is_the_rigid_rotation_in_degrees() {
        // Rotation by 0.1 rad per image about image 0, as in
        // `rigid_rotation_has_no_strain_in_any_measure`.
        let mut incs = Array2::<f64>::zeros((4, 6));
        for k in 1..4 {
            let t = 0.1 * k as f64;
            incs[[k, 2]] = t.cos() - 1.0;
            incs[[k, 3]] = t.sin();
            incs[[k, 4]] = -t.sin();
            incs[[k, 5]] = t.cos() - 1.0;
        }
        let sol = sol_from_incs(incs, vec![]);
        let spec = crate::field::QuantitySpec { base: crate::field::FieldQuantity::Rotation, accumulated: false, rate: false };
        let (_, r) = sol.history_values(spec, StrainMeasure::True, None).unwrap();
        for k in 0..4 {
            assert!((r[k] - (0.1 * k as f64).to_degrees()).abs() < 1e-9, "image {k}: {}", r[k]);
        }
    }

    #[test]
    fn engineering_matches_true_to_first_order_and_frames_share_vol() {
        // One small general increment against image 0.
        let incs = array![[0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0], [0.1, 0.2, 1e-4, 3e-4, -2e-4, -1.5e-4]];
        let sol = sol_from_incs(incs, vec![]);
        let tru = sol.strain(StrainMeasure::True, StrainFrame::Cartesian);
        let eng = sol.strain(StrainMeasure::Small, StrainFrame::Cartesian);
        for c in 0..4 {
            assert!((tru[[1, c]] - eng[[1, c]]).abs() < 1e-7, "col {c}: {} vs {}", tru[[1, c]], eng[[1, c]]);
        }
        for m in StrainMeasure::ALL {
            let cart = sol.strain(m, StrainFrame::Cartesian);
            let pr = sol.strain(m, StrainFrame::Principal);
            assert_eq!(pr.ncols(), 5);
            for k in 0..2 {
                assert_eq!(cart[[k, 3]], pr[[k, 4]], "{m:?}: ε_vol is the same in both frames");
                // Eigenvalue invariants of the Cartesian tensor.
                let (xx, yy, xy) = (cart[[k, 0]], cart[[k, 1]], cart[[k, 2]]);
                assert!((pr[[k, 0]] + pr[[k, 1]] - (xx + yy)).abs() < 1e-14);
                assert!((pr[[k, 0]] * pr[[k, 1]] - (xx * yy - xy * xy)).abs() < 1e-14);
                assert!((pr[[k, 2]] - (pr[[k, 0]] - pr[[k, 1]])).abs() < 1e-15);
            }
        }
        for m in StrainMeasure::ALL {
            assert_eq!(m.name().parse::<StrainMeasure>().unwrap(), m);
        }
        assert!("log".parse::<StrainMeasure>().is_err());
        assert_eq!("principal".parse::<StrainFrame>().unwrap(), StrainFrame::Principal);
    }

    #[test]
    fn untracked_particle_stays_put_but_still_strains() {
        let incs = array![[0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 0.01, 0.0, 0.0, 0.0]];
        let mut sol = sol_from_incs(incs, vec![]);
        sol.track = false;
        assert_eq!(sol.coordinates().row(1).to_vec(), vec![0.0, 0.0]);
        assert_eq!(sol.displacements().row(1).to_vec(), vec![1.0, 2.0]);
        assert!(sol.strain(StrainMeasure::Small, StrainFrame::Cartesian)[[1, 0]] < 0.0);
    }

}

/// The warp vector convention, `[u, v, u_x, v_x, u_y, v_y, u_xx, v_xx, u_xy,
/// v_xy, u_yy, v_yy]`, on a skewed 6-node element under an exact quadratic
/// field with a different value in every slot, so a swapped slot fails.
#[cfg(test)]
pub(crate) mod warp_convention_tests {
    use super::*;
    use ndarray::array;

    // [u, v, u_x, v_x, u_y, v_y, u_xx, v_xx, u_xy, v_xy, u_yy, v_yy] at the origin
    pub(crate) const Q: [f64; 12] = [0.1, -0.2, 0.02, 0.07, 0.03, -0.01, 0.004, 0.008, 0.005, 0.009, 0.006, -0.003];

    /// The field's warp at (x, y), in convention order.
    pub(crate) fn quad_warp(x: f64, y: f64) -> [f64; 12] {
        let q = Q;
        [
            q[0] + q[2] * x + q[4] * y + 0.5 * q[6] * x * x + q[8] * x * y + 0.5 * q[10] * y * y,
            q[1] + q[3] * x + q[5] * y + 0.5 * q[7] * x * x + q[9] * x * y + 0.5 * q[11] * y * y,
            q[2] + q[6] * x + q[8] * y,
            q[3] + q[7] * x + q[9] * y,
            q[4] + q[8] * x + q[10] * y,
            q[5] + q[9] * x + q[11] * y,
            q[6], q[7], q[8], q[9], q[10], q[11],
        ]
    }

    pub(crate) fn element() -> Array2<f64> {
        let c = [[1.0, 2.0], [9.0, 3.5], [3.0, 8.0]];
        let mid = |a: usize, b: usize| [(c[a][0] + c[b][0]) / 2.0, (c[a][1] + c[b][1]) / 2.0];
        let (m01, m12, m20) = (mid(0, 1), mid(1, 2), mid(2, 0));
        array![c[0], c[1], c[2], m01, m12, m20]
    }

    fn disps(nodes: &Array2<f64>, n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, 2), |(k, j)| quad_warp(nodes[[k, 0]], nodes[[k, 1]])[j])
    }

    #[test]
    fn order2_quadratic_field_every_slot() {
        let nodes = element();
        let w = shape_function_warp([4.0, 4.0], nodes.view(), disps(&nodes, 6).view(), 2);
        let want = quad_warp(4.0, 4.0);
        for k in 0..12 {
            assert!((w[k] - want[k]).abs() < 1e-12, "slot {k}: {} vs {}", w[k], want[k]);
        }
    }

    #[test]
    fn order1_linear_field_every_slot() {
        // The linear part of Q only (order-1 elements reproduce it exactly).
        let nodes = element().slice(ndarray::s![0..3, ..]).to_owned();
        let lin = |x: f64, y: f64| [Q[0] + Q[2] * x + Q[4] * y, Q[1] + Q[3] * x + Q[5] * y];
        let d = Array2::from_shape_fn((3, 2), |(k, j)| lin(nodes[[k, 0]], nodes[[k, 1]])[j]);
        let w = shape_function_warp([4.0, 4.0], nodes.view(), d.view(), 1);
        let want = [lin(4.0, 4.0)[0], lin(4.0, 4.0)[1], Q[2], Q[3], Q[4], Q[5]];
        for k in 0..6 {
            assert!((w[k] - want[k]).abs() < 1e-12, "slot {k}: {} vs {}", w[k], want[k]);
        }
    }

    #[test]
    fn warp_at_follows_the_convention() {
        // warp_at carries a subset's warp p (given at its centre) to an offset.
        let (cx, cy, dx, dy) = (2.0, -1.0, 3.0, 5.0);
        let p = quad_warp(cx, cy);
        let w = warp_at(ndarray::ArrayView1::from(&p[..]), dx, dy);
        let want = quad_warp(cx + dx, cy + dy);
        for k in 0..6 {
            assert!((w[k] - want[k]).abs() < 1e-12, "slot {k}: {} vs {}", w[k], want[k]);
        }
    }

}
