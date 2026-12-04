//! Subset module for geopyv-dev.
//!
//! Performs DIC/PIV algorithms on pixel patches.
//!
//! # Solvers
//!
//! - **ICGN** (Inverse Compositional Gauss-Newton): Hessian precomputed once
//!   from the reference image gradient. Warp updated via matrix composition.
//!   Fast per-iteration; standard choice for DIC.
//! - **FAGN** (Forward Additive Gauss-Newton): Hessian recomputed each
//!   iteration from the target image gradient. Slower but sometimes more
//!   robust for large deformations.
//!
//! # Warp orders
//!
//! | Order | Parameters | Description |
//! |-------|------------|-------------|
//! | 0     | 2          | `[u, v]` |
//! | 1     | 6          | `[u, v, u_x, v_x, u_y, v_y]` |
//! | 2     | 12         | `[u, v, u_x, v_x, u_y, v_y, u_xx, v_xx, u_xy, v_xy, u_yy, v_yy]` |
//!
//! # Coordinate convention
//!
//! `coord[0]` and `coord[1]` are the two components of the subset centre, in
//! the same order as `template.coords` columns. `f_coords[:,0]` and
//! `f_coords[:,1]` are the two coordinate components of each subset pixel.
//! `bspline_eval` uses `coords[:,0]` as the QCQT column index and
//! `coords[:,1]` as the QCQT row index (i.e. intensities).
//!
//! # Tolerance tiers (per plan)
//! - Tier B  rtol = 1e-8   intensity interpolation (same B-spline as image)
//! - Tier C  rtol = 1e-5   solver outputs (ZNCC, warp at convergence)

use std::sync::Arc;

use nalgebra::{DMatrix, DVector, SMatrix};
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::{image::Image, masks::{LocalMask, MaskShape}, mesh::{SolveMethod, Texture}, texture::TemplateModel, seam::SeamRecord, timing::{resolve_pair_time, TimeInput, TimeSource}, Error};

// ---------------------------------------------------------------------------
// Type aliases
// ---------------------------------------------------------------------------

/// 3×3 warp matrix for order-1 homogeneous representation.
type WarpMat3 = SMatrix<f64, 3, 3>;
/// 6×6 warp matrix for order-2 homogeneous representation.
type WarpMat6 = SMatrix<f64, 6, 6>;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Serialisable summary of the local mask used by a subset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaskSummary {
    pub shape: MaskShape,
    /// Radius (Circle) or half-side-length (Square) in pixels.
    pub size: usize,
    /// Number of active pixels in the mask.
    pub n_px: usize,
}

/// Reference subset quantities.
///
/// Created by [`Subset::new`] (full constructor) or
/// [`Subset::from_subset_solution`] (partial constructor, no images).
pub struct Subset {
    // Always populated — image-independent or recoverable from SubsetSolution.
    /// Centre coordinate `[coord0, coord1]`.
    pub coord: [f64; 2],
    /// Warp order: 0 (translation, 2 params), 1 (affine, 6 params), or 2
    /// (quadratic, 12 params).
    pub subset_order: usize,
    /// Local mask shape/size/n_px summary.
    pub mask: MaskSummary,
    /// Sum of squared intensity gradients (SSSIG quality metric).
    pub sssig: f64,
    /// `sqrt(Σ(f_i − f_m)²)` — normalisation factor for ZNSSD. Equal to `std_dev * sqrt(n_px)`.
    pub delta_f: f64,

    // Image handles — None when images unavailable (load-from-disk path).
    pub f_img: Option<Arc<Image>>,
    pub g_img: Option<Arc<Image>>,
    /// `(f_time, g_time)`, seconds; `None` until [`Subset::set_time`].
    pub time: Option<(f64, f64)>,
    pub time_source: TimeSource,

    // Image-dependent — None when images unavailable.
    /// Subset pixel coordinates, shape `(n_px, 2)`.
    pub f_coords: Option<Array2<f64>>,
    /// Reference subset intensities (B-spline interpolated), shape `(n_px,)`.
    pub f: Option<Array1<f64>>,
    /// Mean reference intensity.
    pub f_m: Option<f64>,
    /// Reference image gradients at `f_coords`, shape `(n_px, 2)`.
    pub grad_f: Option<Array2<f64>>,
    /// Standard deviation of reference intensities.
    pub sigma_intensity: Option<f64>,

    /// Known properties of the soil (as a lab characterisation gives them;
    /// the grain and brightness settings of [`crate::soil::SoilConfig`]).
    /// Used by the rigid-texture corrections: with them, the Gaussian
    /// correction takes its blob width from the grains instead of the image's
    /// correlation length. Not saved with the solution (yet).
    pub soil_properties: Option<crate::soil::SoilConfig>,

    /// Result of the most recent [`Subset::solve_icgn`]/[`Subset::solve_fagn`]
    /// call. `None` until solved.
    solution: Option<SubsetSolution>,
}

/// Serialisable result of a single-coordinate, single image-pair DIC solve.
///
/// Saved as [`crate::io::GeopyvObject::Subset`] to a `.pyv` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsetSolution {
    pub coord: [f64; 2],
    #[serde(alias = "template")]
    pub mask: MaskSummary,
    pub ref_image: PathBuf,
    pub target_image: PathBuf,
    pub result: SolveResult,
    /// Standard deviation of reference intensities: `delta_f / sqrt(n_px)`.
    #[serde(default)]
    pub std_dev: f64,
    /// Sum of squared intensity gradients (quality metric).
    #[serde(default)]
    pub sssig: f64,
    /// `sqrt(Σ(f_i − f_m)²)` — normalisation factor for ZNSSD.
    #[serde(default)]
    pub delta_f: f64,
    /// `(f_time, g_time)` of the image pair, seconds — see [`crate::timing`].
    #[serde(default)]
    pub time: Option<(f64, f64)>,
    /// Seam investigation and correction record — see
    /// [`Subset::solve_seams`]. `None` for a plain solve.
    #[serde(default)]
    pub seams: Option<SeamRecord>,
    /// The starting warp the solve was given (`None`: zeros).
    #[serde(default)]
    pub initial_warp: Option<Vec<f64>>,
}

impl SubsetSolution {
    /// The solved displacement, gradient and (order 2) second gradient at
    /// the subset centre, split from the warp.
    pub fn point_displacement(&self) -> crate::displacement::PointDisplacement {
        crate::displacement::PointDisplacement::from_warp(ndarray::ArrayView1::from(&self.result.warp))
    }
}

/// Output of a DIC solve ([`Subset::solve_icgn`] / [`Subset::solve_fagn`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveResult {
    /// Final warp parameter vector (2, 6, or 12 elements).
    pub warp: Vec<f64>,
    /// Final ZNCC score: 1 = perfect correlation.
    pub c_zncc: f64,
    /// Final ZNSSD score: 0 = perfect correlation.
    pub c_znssd: f64,
    /// Number of iterations completed.
    pub iterations: usize,
    /// Whether the norm criterion `||Δp|| < max_norm` was satisfied.
    pub converged: bool,
    /// Whether `converged && c_zncc >= tolerance` — both the norm criterion
    /// and the quality threshold passed. The single trust signal read by the
    /// RG mesh solver: a subset that exhausted `max_iterations` without
    /// converging is never treated as trustworthy here, even if its
    /// (possibly garbage) final `p` happens to still correlate well.
    #[serde(default, alias = "solved")]
    pub quality_ok: bool,
    /// Per-iteration history: `(iteration, norm, C_ZNCC, C_ZNSSD)`.
    pub history: Vec<(usize, f64, f64, f64)>,
    #[serde(default)]
    pub max_norm: f64,
    #[serde(default)]
    pub tolerance: f64,
    /// Warp order: 0 (translation, 2 params), 1 (affine, 6 params), or 2
    /// (quadratic, 12 params).
    #[serde(default)]
    pub subset_order: usize,
    /// Iteration limit passed to the solver.
    #[serde(default)]
    pub max_iterations: usize,
    /// Which solver produced this result.
    #[serde(default = "default_solve_method")]
    pub method: SolveMethod,
    /// Gradient-weighted omitted-mode warp-adequacy score `(eta_u, eta_v)`
    /// -- see [`omitted_mode_diagnostic`]. `Some` for `subset_order` 0, 1,
    /// or 2; `None` for any other order, and for results loaded from a
    /// pre-existing `.pyv` saved before this field existed.
    #[serde(default)]
    pub eta_omitted: Option<(f64, f64)>,
    /// Template the solve fitted: [`Texture::Rigid`] only when a rigid solve
    /// actually used the rigid-texture template (not for order 0 or a
    /// reference without measurable speckle, which fall back).
    #[serde(default)]
    pub texture: Texture,
}

fn default_solve_method() -> SolveMethod {
    SolveMethod::Icgn
}

// ---------------------------------------------------------------------------
// B-spline helpers
// ---------------------------------------------------------------------------

/// Evaluate the bi-quintic B-spline at sub-pixel coordinate `(x, y)`.
///
/// `x` is the column, `y` the row. Formula `intensity = dyᵀ · Q·C_b·Qᵀ · dx`
/// with `dx = [1, dx, …, dx⁵]`, evaluated from the coefficient block C_b
/// (see [`crate::image`]). `(x, y)` are clamped into the valid domain *before*
/// `xf`/`dx` are derived (not just `xf` on its own) — clamping only `xf`
/// while leaving `dx = x - xf` unbounded lets a far-out-of-range query
/// produce a `dx` of thousands or millions, and `dx⁵` in the quintic basis
/// then explodes instead of saturating. In-bounds queries are unaffected and
/// out-of-bounds ones saturate to the boundary pixel's edge value.
#[inline]
fn bspline_eval(x: f64, y: f64, img: &Image) -> f64 {
    img.eval(x, y)
}

/// Evaluate the B-spline gradient `[grad_x, grad_y]` at `(x, y)` (same clamp
/// as [`bspline_eval`]).
#[inline]
fn bspline_grad(x: f64, y: f64, img: &Image) -> [f64; 2] {
    img.eval_grad(x, y).1
}

/// Fused [`bspline_eval`] + [`bspline_grad`] — one clamp, one block gather.
/// Bit-identical to calling both separately.
#[inline]
fn bspline_eval_grad(x: f64, y: f64, img: &Image) -> (f64, [f64; 2]) {
    img.eval_grad(x, y)
}

// ---------------------------------------------------------------------------
// Warp application
// ---------------------------------------------------------------------------

/// Warp parameter vector length for a given `subset_order` -- 2 (order 0,
/// translation only), 6 (order 1, affine), or 12 (order 2, quadratic).
fn p_len(order: usize) -> usize {
    match order {
        0 => 2,
        1 => 6,
        _ => 12,
    }
}

/// Apply a zeroth-, first-, or second-order warp to a set of reference
/// coordinates.
///
/// `coord` = subset centre; `p` = warp vector (2, 6, or 12 elements);
/// `f_coords` shape = `(n, 2)`.
///
/// Matches `_g_coords` in `_subset.cpp` (for order 1/2; order 0 is a
/// geopyv-dev addition with no Python/C++ counterpart).
fn apply_warp(coord: [f64; 2], warp: &[f64], f_coords: &Array2<f64>) -> Array2<f64> {
    let mut gc = Array2::zeros((f_coords.nrows(), 2));
    apply_warp_into(&mut gc, coord, warp, f_coords);
    gc
}

/// [`apply_warp`] writing into a caller-owned `(n, 2)` buffer — lets the
/// ICGN loop reuse one allocation across iterations
/// (`geopyv_dev_fresh/layer_rg_plan.md` §11.4). Every element of `gc` is
/// overwritten, so its prior contents are irrelevant.
fn apply_warp_into(gc: &mut Array2<f64>, coord: [f64; 2], warp: &[f64], f_coords: &Array2<f64>) {
    let n = f_coords.nrows();
    let xc = coord[0];
    let yc = coord[1];

    if warp.len() == 2 {
        // Order 0: pure translation, no spatial gradient terms.
        let (u, v) = (warp[0], warp[1]);
        for i in 0..n {
            gc[[i, 0]] = f_coords[[i, 0]] + u;
            gc[[i, 1]] = f_coords[[i, 1]] + v;
        }
    } else if warp.len() <= 7 {
        // Order 1
        let (u, v) = (warp[0], warp[1]);
        let (ux, vx, uy, vy) = (warp[2], warp[3], warp[4], warp[5]);
        for i in 0..n {
            let x = f_coords[[i, 0]];
            let y = f_coords[[i, 1]];
            let (dx, dy) = (x - xc, y - yc);
            gc[[i, 0]] = x + u + ux * dx + uy * dy;
            gc[[i, 1]] = y + v + vx * dx + vy * dy;
        }
    } else {
        // Order 2
        let (u, v) = (warp[0], warp[1]);
        let (ux, vx, uy, vy) = (warp[2], warp[3], warp[4], warp[5]);
        let (uxx, vxx, uxy, vxy, uyy, vyy) = (warp[6], warp[7], warp[8], warp[9], warp[10], warp[11]);
        for i in 0..n {
            let x = f_coords[[i, 0]];
            let y = f_coords[[i, 1]];
            let (dx, dy) = (x - xc, y - yc);
            gc[[i, 0]] = x + u + ux * dx + uy * dy
                + 0.5 * uxx * dx * dx + uxy * dx * dy + 0.5 * uyy * dy * dy;
            gc[[i, 1]] = y + v + vx * dx + vy * dy
                + 0.5 * vxx * dx * dx + vxy * dx * dy + 0.5 * vyy * dy * dy;
        }
    }
}

// ---------------------------------------------------------------------------
// Steepest descent images + Hessian
// ---------------------------------------------------------------------------

/// Compute steepest descent images (SDI) for a set of coordinates.
///
/// Returns a `(n, 2)`, `(n, 6)`, or `(n, 12)` array depending on `order`.
/// Matches `_sdi` in `_subset.cpp` for order 1/2; order 0 (translation only,
/// `[gx, gy]` columns) is a geopyv-dev addition.
fn steepest_descent(
    coord: [f64; 2],
    coords: &Array2<f64>,
    grad: &Array2<f64>,
    order: usize,
) -> Array2<f64> {
    let n = coords.nrows();
    let m = p_len(order);
    let mut sdi = Array2::zeros((n, m));
    for i in 0..n {
        let dx = coords[[i, 0]] - coord[0];
        let dy = coords[[i, 1]] - coord[1];
        let (gx, gy) = (grad[[i, 0]], grad[[i, 1]]);
        sdi[[i, 0]] = gx;
        sdi[[i, 1]] = gy;
        if m < 6 {
            continue;
        }
        sdi[[i, 2]] = gx * dx;
        sdi[[i, 3]] = gy * dx;
        sdi[[i, 4]] = gx * dy;
        sdi[[i, 5]] = gy * dy;
        if m == 12 {
            sdi[[i, 6]] = gx * 0.5 * dx * dx;
            sdi[[i, 7]] = gy * 0.5 * dx * dx;
            sdi[[i, 8]] = gx * dx * dy;
            sdi[[i, 9]] = gy * dx * dy;
            sdi[[i, 10]] = gx * 0.5 * dy * dy;
            sdi[[i, 11]] = gy * 0.5 * dy * dy;
        }
    }
    sdi
}

/// Gauss-Newton Hessian approximation: `H = SDI^T · SDI` (symmetric).
///
/// Matches `_hessian` in `_subset.cpp`.
fn compute_hessian(sdi: &Array2<f64>) -> DMatrix<f64> {
    let m = sdi.ncols();
    let mut h = DMatrix::zeros(m, m);
    for i in 0..m {
        for j in i..m {
            let dot: f64 = sdi
                .column(i)
                .iter()
                .zip(sdi.column(j).iter())
                .map(|(a, b)| a * b)
                .sum();
            h[(i, j)] = dot;
            h[(j, i)] = dot;
        }
    }
    h
}


// ---------------------------------------------------------------------------
// Parameter update vectors
// ---------------------------------------------------------------------------

/// ICGN parameter increment: `Δp = −H⁻¹ · ∇(ZNSSD)`.
///
/// Matches `_Delta_p_ICGN` in `_subset.cpp`. Kept as the reference
/// implementation the fused [`delta_warp_and_znssd_icgn`] is checked against
/// (see `delta_warp_and_znssd_icgn_matches_split`); the ICGN loop itself uses
/// the fused version.
#[cfg(test)]
fn delta_warp_icgn(
    hessian: &DMatrix<f64>,
    f: &Array1<f64>,
    g: &Array1<f64>,
    f_m: f64,
    g_m: f64,
    delta_f: f64,
    delta_g: f64,
    sdi: &Array2<f64>,
) -> DVector<f64> {
    let m = sdi.ncols();
    let n = f.len();
    let mut grad_z = DVector::zeros(m);
    for j in 0..m {
        for i in 0..n {
            grad_z[j] +=
                sdi[[i, j]] * ((f[i] - f_m) - (delta_f / delta_g) * (g[i] - g_m));
        }
    }
    let inv_h = hessian.clone().try_inverse().expect("ICGN Hessian singular");
    -(inv_h * grad_z)
}

/// Fused ICGN update + ZNSSD for one iteration — see
/// `geopyv_dev_fresh/layer_rg_plan.md` §11.1/§11.2.
///
/// Bit-identical to `-(inv_h * grad_z)` from [`delta_warp_icgn`] paired with a
/// separate [`znssd`] call, but:
///
/// - takes a pre-inverted `inv_h` (ICGN's Hessian is loop-invariant, so the
///   caller inverts once instead of once per iteration — §11.1);
/// - runs a single `i`-outer sweep, reusing `f_i − f_m` / `g_i − g_m` for
///   both the `grad_z` bracket and the ZNSSD term instead of two sweeps
///   (§11.2). `i` is the outer loop so each `grad_z[j]` still accumulates
///   in `i`-ascending order (identical to `delta_warp_icgn`'s `for j { for i }`)
///   and `znssd_acc` accumulates in the same order as `znssd`'s `.sum()`.
///   The two per-pixel residual forms are kept *separate* (division for the
///   ZNSSD term, `delta_f/delta_g` factor for the bracket) so neither sum's
///   rounding changes; `delta_f / delta_g` is hoisted (was recomputed
///   `n·m` times).
fn delta_warp_and_znssd_icgn(
    inv_h: &DMatrix<f64>,
    f: &Array1<f64>,
    g: &Array1<f64>,
    f_m: f64,
    g_m: f64,
    delta_f: f64,
    delta_g: f64,
    sdi: &Array2<f64>,
) -> (DVector<f64>, f64) {
    let m = sdi.ncols();
    let n = f.len();
    let ratio = delta_f / delta_g;
    let mut grad_z = DVector::zeros(m);
    let mut znssd_acc = 0.0_f64;
    for i in 0..n {
        let a = f[i] - f_m;
        let b = g[i] - g_m;
        // ZNSSD per-pixel term — identical grouping to `znssd()`.
        let z = a / delta_f - b / delta_g;
        znssd_acc += z * z;
        // grad_z bracket — identical grouping to `delta_warp_icgn()`.
        let bracket = a - ratio * b;
        for j in 0..m {
            grad_z[j] += sdi[[i, j]] * bracket;
        }
    }
    (-(inv_h * grad_z), znssd_acc)
}


/// FAGN parameter increment: `Δp = H⁻¹ · ∇(ZNSSD)`.
///
/// Matches `_Delta_p_FAGN` in `_subset.cpp`.
fn delta_warp_fagn(
    hessian: &DMatrix<f64>,
    f: &Array1<f64>,
    g: &Array1<f64>,
    f_m: f64,
    g_m: f64,
    delta_f: f64,
    delta_g: f64,
    sdi: &Array2<f64>,
) -> DVector<f64> {
    let m = sdi.ncols();
    let n = f.len();
    let mut grad_z = DVector::zeros(m);
    for j in 0..m {
        for i in 0..n {
            grad_z[j] +=
                sdi[[i, j]] * ((f[i] - f_m) * (delta_g / delta_f) - (g[i] - g_m));
        }
    }
    let inv_h = hessian.clone().try_inverse().expect("FAGN Hessian singular");
    inv_h * grad_z
}

// ---------------------------------------------------------------------------
// ICGN warp composition
// ---------------------------------------------------------------------------

/// Compositional warp update for ICGN: `p_new = compose(p_old, Δp⁻¹)`.
///
/// Uses the homogeneous warp matrix representation for order 1 (3×3) and
/// order 2 (6×6); matches `_p_new_ICGN` in `_subset.cpp`. Order 0 (pure
/// translation, a geopyv-dev addition with no Python/C++ counterpart) is the
/// special case of that same 3×3 formula with every gradient term fixed at
/// zero: `W_old = [[1,0,u],[0,1,v],[0,0,1]]`, `W_delta^-1` negates the
/// translation, so `W_new` gives `u_new = u - du`, `v_new = v - dv` directly.
fn compose_icgn(warp: &[f64], delta_warp: &[f64]) -> Vec<f64> {
    if warp.len() == 2 {
        // Order 0: pure translation.
        vec![warp[0] - delta_warp[0], warp[1] - delta_warp[1]]
    } else if warp.len() == 6 {
        // Order 1: 3×3 homogeneous warp matrix
        let (u, v) = (warp[0], warp[1]);
        let (ux, vx, uy, vy) = (warp[2], warp[3], warp[4], warp[5]);
        let (du, dv) = (delta_warp[0], delta_warp[1]);
        let (dux, dvx, duy, dvy) = (delta_warp[2], delta_warp[3], delta_warp[4], delta_warp[5]);

        // W_old = [[1+ux, uy, u], [vx, 1+vy, v], [0, 0, 1]]
        let w_old = WarpMat3::from_fn(|r, c| match (r, c) {
            (0, 0) => 1.0 + ux,
            (0, 1) => uy,
            (0, 2) => u,
            (1, 0) => vx,
            (1, 1) => 1.0 + vy,
            (1, 2) => v,
            (2, 2) => 1.0,
            _ => 0.0,
        });
        // W_delta = [[1+dux, duy, du], [dvx, 1+dvy, dv], [0, 0, 1]]
        let w_del = WarpMat3::from_fn(|r, c| match (r, c) {
            (0, 0) => 1.0 + dux,
            (0, 1) => duy,
            (0, 2) => du,
            (1, 0) => dvx,
            (1, 1) => 1.0 + dvy,
            (1, 2) => dv,
            (2, 2) => 1.0,
            _ => 0.0,
        });
        let w_new = w_old * w_del.try_inverse().expect("W_delta singular (order-1)");
        vec![
            w_new[(0, 2)],
            w_new[(1, 2)],
            w_new[(0, 0)] - 1.0,
            w_new[(1, 0)],
            w_new[(0, 1)],
            w_new[(1, 1)] - 1.0,
        ]
    } else {
        // Order 2: 6×6 homogeneous warp matrix
        let (u, v) = (warp[0], warp[1]);
        let (ux, vx, uy, vy) = (warp[2], warp[3], warp[4], warp[5]);
        let (uxx, vxx, uxy, vxy, uyy, vyy) = (warp[6], warp[7], warp[8], warp[9], warp[10], warp[11]);
        let (du, dv) = (delta_warp[0], delta_warp[1]);
        let (dux, dvx, duy, dvy) = (delta_warp[2], delta_warp[3], delta_warp[4], delta_warp[5]);
        let (duxx, dvxx, duxy, dvxy, duyy, dvyy) = (
            delta_warp[6], delta_warp[7], delta_warp[8],
            delta_warp[9], delta_warp[10], delta_warp[11],
        );

        /// Compute the 18 auxiliary terms for the 6×6 homogeneous warp matrix:
        /// rows x'², x'y', y'² of the lifted warp acting on [x², xy, y², x, y, 1].
        /// S7 (the x² coefficient of x'y') is (1+u_x)v_x + ½(v u_xx + u v_xx);
        /// `_p_new_ICGN` in `_subset.cpp` drops the bracket and doubles the first
        /// and last of these, which `compose_order2_inverse_is_second_order`
        /// catches.
        fn s_terms(
            u: f64, v: f64, ux: f64, vx: f64, uy: f64, vy: f64,
            uxx: f64, vxx: f64, uxy: f64, vxy: f64, uyy: f64, vyy: f64,
        ) -> [f64; 18] {
            [
                2.0 * ux + ux * ux + u * uxx,                         // S1
                2.0 * u * uxy + 2.0 * (1.0 + ux) * uy,               // S2
                uy * uy + u * uyy,                                     // S3
                2.0 * u * (1.0 + ux),                                  // S4
                2.0 * u * uy,                                          // S5
                u * u,                                                 // S6
                0.5 * (v * uxx + 2.0 * (1.0 + ux) * vx + u * vxx),  // S7
                uy * vx + ux * vy + v * uxy + u * vxy + vy + ux,     // S8
                0.5 * (v * uyy + 2.0 * uy * (1.0 + vy) + u * vyy),  // S9
                v + v * ux + u * vx,                                   // S10
                u + v * uy + u * vy,                                   // S11
                u * v,                                                 // S12
                vx * vx + v * vxx,                                    // S13
                2.0 * v * vxy + 2.0 * vx * (1.0 + vy),              // S14
                2.0 * vy + vy * vy + v * vyy,                        // S15
                2.0 * v * vx,                                         // S16
                2.0 * v * (1.0 + vy),                                 // S17
                v * v,                                                 // S18
            ]
        }

        let s = s_terms(u, v, ux, vx, uy, vy, uxx, vxx, uxy, vxy, uyy, vyy);
        let ds = s_terms(du, dv, dux, dvx, duy, dvy, duxx, dvxx, duxy, dvxy, duyy, dvyy);

        #[rustfmt::skip]
        let w_old = WarpMat6::from_row_slice(&[
            1.0+s[0], s[1],     s[2],       s[3],    s[4],    s[5],
            s[6],     1.0+s[7], s[8],       s[9],    s[10],   s[11],
            s[12],    s[13],    1.0+s[14],  s[15],   s[16],   s[17],
            0.5*uxx,  uxy,      0.5*uyy,    1.0+ux,  uy,      u,
            0.5*vxx,  vxy,      0.5*vyy,    vx,      1.0+vy,  v,
            0.0,      0.0,      0.0,        0.0,     0.0,     1.0,
        ]);
        #[rustfmt::skip]
        let w_del = WarpMat6::from_row_slice(&[
            1.0+ds[0], ds[1],     ds[2],       ds[3],   ds[4],   ds[5],
            ds[6],     1.0+ds[7], ds[8],       ds[9],   ds[10],  ds[11],
            ds[12],    ds[13],    1.0+ds[14],  ds[15],  ds[16],  ds[17],
            0.5*duxx,  duxy,      0.5*duyy,    1.0+dux, duy,     du,
            0.5*dvxx,  dvxy,      0.5*dvyy,    dvx,     1.0+dvy, dv,
            0.0,       0.0,       0.0,         0.0,     0.0,     1.0,
        ]);
        let w_new =
            w_old * w_del.try_inverse().expect("W_delta singular (order-2)");
        vec![
            w_new[(3, 5)],
            w_new[(4, 5)],
            w_new[(3, 3)] - 1.0,
            w_new[(4, 3)],
            w_new[(3, 4)],
            w_new[(4, 4)] - 1.0,
            w_new[(3, 0)] * 2.0,
            w_new[(4, 0)] * 2.0,
            w_new[(3, 1)],
            w_new[(4, 1)],
            w_new[(3, 2)] * 2.0,
            w_new[(4, 2)] * 2.0,
        ]
    }
}

// ---------------------------------------------------------------------------
// Convergence metrics
// ---------------------------------------------------------------------------

/// Gao et al. (2015) convergence norm for the warp parameter increment.
///
/// Matches `_norm` in `_subset.cpp` for order 1/2; order 0 (translation
/// only, no size-scaled gradient terms) is a geopyv-dev addition.
/// `size` = `sqrt(n_px)` (representative subset dimension).
pub fn convergence_norm(delta_warp: &[f64], size: f64) -> f64 {
    let n = delta_warp.len();
    if n == 2 {
        (delta_warp[0].powi(2) + delta_warp[1].powi(2)).sqrt()
    } else if n <= 7 {
        (delta_warp[0].powi(2)
            + delta_warp[1].powi(2)
            + (delta_warp[2] * size).powi(2)
            + (delta_warp[3] * size).powi(2)
            + (delta_warp[4] * size).powi(2)
            + (delta_warp[5] * size).powi(2))
        .sqrt()
    } else {
        (delta_warp[0].powi(2)
            + delta_warp[1].powi(2)
            + (delta_warp[2] * size).powi(2)
            + (delta_warp[3] * size).powi(2)
            + (delta_warp[4] * size).powi(2)
            + (delta_warp[5] * size).powi(2)
            + (0.5 * delta_warp[6] * size * size).powi(2)
            + (0.5 * delta_warp[7] * size * size).powi(2)
            + (0.5 * delta_warp[8] * size * size).powi(2)
            + (0.5 * delta_warp[9] * size * size).powi(2)
            + (0.5 * delta_warp[10] * size * size).powi(2)
            + (0.5 * delta_warp[11] * size * size).powi(2))
        .sqrt()
    }
}

/// Zero-normalised sum of squared differences (ZNSSD).
///
/// Matches `_ZNSSD` in `_subset.cpp`. ZNCC = 1 − ZNSSD/2.
pub fn znssd(
    f: &Array1<f64>,
    g: &Array1<f64>,
    f_m: f64,
    g_m: f64,
    delta_f: f64,
    delta_g: f64,
) -> f64 {
    f.iter()
        .zip(g.iter())
        .map(|(&fi, &gi)| {
            let v = (fi - f_m) / delta_f - (gi - g_m) / delta_g;
            v * v
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Warp-adequacy diagnostic (order-1 and order-2)
// ---------------------------------------------------------------------------
//
// Gradient-weighted omitted-mode score: Sam Stanier, "Detecting
// Warp-Function Under-Fitting in Local Digital Image Correlation" (2026-09-22,
// `Warp_Function_Underfitting_Report.pdf`). For a converged subset, a high
// ZNCC does not by itself prove the warp is a kinematically adequate model
// of the true displacement field -- a localised or higher-order field can be
// averaged into a smooth, well-correlating fit while leaving a large
// displacement/shear error behind. This projects the converged residual onto
// the modes the fitted warp order cannot represent (quadratic for order-1,
// cubic for order-2 -- the report's own vertical-only benchmark only covers
// the order-1 case; the order-2/cubic extension follows the same
// first-order-Taylor argument one degree further out, per the report's own
// §8: "other deformation mechanisms would require corresponding omitted
// modes", but is not itself validated by the report), weighted by local
// image gradient, to score how much of that residual "wants" to be
// explained by a mode the model wasn't allowed to use.
// Manufactured-benchmark AUC ~0.77 for adequate/under-fit classification in
// the report (order-1 only) -- a real but moderate signal, not a calibrated
// test.

/// Zero-normalise a slice: subtract the mean, divide by the population
/// standard deviation. Falls back to an all-zero result (instead of
/// dividing by ~0) when the input has negligible variance (`1e-18`
/// variance floor).
fn zn_slice(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.max(1e-18).sqrt();
    x.iter().map(|&v| (v - mean) / std).collect()
}

/// One component (`u` or `v`) of [`omitted_mode_diagnostic`]: gradient-weight
/// the `K` omitted modes (3 quadratic modes `[ξ², ξζ, ζ²]` for order-1, 4
/// cubic modes `[ξ³, ξ²ζ, ξζ², ζ³]` for order-2), standardise each of the
/// `K` resulting columns over the subset (report eq. 8), project the
/// mean-centred residual onto them and divide by `N`, then take the L2 norm
/// (report eq. 9, `η = ‖ Sᵀ(e − ē) / N ‖₂`). Generic over `K` so order-1 and
/// order-2 share this one implementation rather than two near-duplicates.
fn eta_component<const K: usize>(modes: &[[f64; K]], grad_zn: &[f64], e_centered: &[f64]) -> f64 {
    let n = modes.len();
    let raw_cols: [Vec<f64>; K] =
        std::array::from_fn(|k| (0..n).map(|i| grad_zn[i] * modes[i][k]).collect());
    let s_cols: [Vec<f64>; K] = std::array::from_fn(|k| zn_slice(&raw_cols[k]));
    let proj: [f64; K] = std::array::from_fn(|k| {
        s_cols[k]
            .iter()
            .zip(e_centered.iter())
            .map(|(&s, &e)| s * e)
            .sum::<f64>()
            / n as f64
    });
    proj.iter().map(|&p| p * p).sum::<f64>().sqrt()
}

/// Gradient-weighted omitted-mode warp-adequacy score, generalised from the
/// report's vertical-only, order-1-only manufactured case to both
/// displacement components and all three warp orders geopyv-dev supports:
/// `eta_u` uses the reference horizontal gradient `I_x` (omitted `u`
/// modes), `eta_v` uses the reference vertical gradient `I_y` (omitted `v`
/// modes). The omitted-mode basis is the *next* polynomial degree up from
/// `subset_order` -- linear for order-0, quadratic for order-1, cubic for
/// order-2 (see the section doc comment above for the order-2 caveat).
/// Returns `None` for any other order (there is no order-3 solver to be
/// "one below").
///
/// Uses the reference-frame gradient `grad_f` (not a per-iteration target
/// gradient) because inverse-compositional ICGN holds the reference frame,
/// and thus its own linearisation, fixed -- and because `grad_f` is the one
/// gradient always available on `Subset` regardless of which solver
/// (ICGN or FAGN) produced the converged `p`.
///
/// Returns `Some((eta_u, eta_v))`, or `None` if `subset_order` isn't 0, 1,
/// or 2.
fn omitted_mode_diagnostic(
    coord: [f64; 2],
    subset_order: usize,
    f_coords: &Array2<f64>,
    grad_f: &Array2<f64>,
    f: &Array1<f64>,
    f_m: f64,
    delta_f: f64,
    g: &Array1<f64>,
    g_m: f64,
    delta_g: f64,
) -> Option<(f64, f64)> {
    let n = f_coords.nrows();

    // Per-pixel zero-normalised image residual, mean-centred.
    let e: Vec<f64> = (0..n)
        .map(|i| (f[i] - f_m) / delta_f - (g[i] - g_m) / delta_g)
        .collect();
    let e_bar = e.iter().sum::<f64>() / n as f64;
    let e_centered: Vec<f64> = e.iter().map(|&ei| ei - e_bar).collect();

    let zn_ix = zn_slice(&(0..n).map(|i| grad_f[[i, 0]]).collect::<Vec<f64>>());
    let zn_iy = zn_slice(&(0..n).map(|i| grad_f[[i, 1]]).collect::<Vec<f64>>());

    let local_coords = |i: usize| {
        let xi = f_coords[[i, 0]] - coord[0];
        let zeta = f_coords[[i, 1]] - coord[1];
        (xi, zeta)
    };

    match subset_order {
        0 => {
            // Omitted (order-1) modes: [ξ, ζ].
            let modes: Vec<[f64; 2]> = (0..n)
                .map(|i| {
                    let (xi, zeta) = local_coords(i);
                    [xi, zeta]
                })
                .collect();
            Some((
                eta_component(&modes, &zn_ix, &e_centered),
                eta_component(&modes, &zn_iy, &e_centered),
            ))
        }
        1 => {
            // Omitted (order-2) modes: [ξ², ξζ, ζ²].
            let modes: Vec<[f64; 3]> = (0..n)
                .map(|i| {
                    let (xi, zeta) = local_coords(i);
                    [xi * xi, xi * zeta, zeta * zeta]
                })
                .collect();
            Some((
                eta_component(&modes, &zn_ix, &e_centered),
                eta_component(&modes, &zn_iy, &e_centered),
            ))
        }
        2 => {
            // Omitted (order-3) modes: [ξ³, ξ²ζ, ξζ², ζ³].
            let modes: Vec<[f64; 4]> = (0..n)
                .map(|i| {
                    let (xi, zeta) = local_coords(i);
                    [xi * xi * xi, xi * xi * zeta, xi * zeta * zeta, zeta * zeta * zeta]
                })
                .collect();
            Some((
                eta_component(&modes, &zn_ix, &e_centered),
                eta_component(&modes, &zn_iy, &e_centered),
            ))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Subset
// ---------------------------------------------------------------------------

impl Subset {
    /// Full constructor — called when images are available.
    ///
    /// Masking logic: if `global_mask` is `Some`, clones `local_mask`, applies
    /// `mask_update`, and uses the masked coords. If `None`, uses `local_mask`
    /// coords directly (all pixels within the local mask shape are active).
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if the effective pixel set is empty or
    /// `delta_f == 0` (featureless subset).
    pub fn new(
        coord: [f64; 2],
        local_mask: &LocalMask,
        global_mask: Option<ArrayView2<u8>>,
        f_img: Arc<Image>,
        g_img: Arc<Image>,
        subset_order: usize,
    ) -> Result<Self, Error> {
        let coords = match global_mask {
            Some(mask) => {
                let mut lm = local_mask.clone();
                lm.mask_update(coord, mask);
                lm.coords
            }
            None => local_mask.coords.clone(),
        };

        let n = coords.nrows();
        if n == 0 {
            return Err(Error::InvalidInput("effective mask coords is empty".to_string()));
        }

        let mask = MaskSummary {
            shape: local_mask.shape.clone(),
            size: local_mask.size,
            n_px: n,
        };

        let qv: &Image = &f_img;

        // f_coords[i] = coords[i] + coord  (matches _f_coords in C++)
        let mut f_coords = Array2::zeros((n, 2));
        for i in 0..n {
            f_coords[[i, 0]] = coords[[i, 0]] + coord[0];
            f_coords[[i, 1]] = coords[[i, 1]] + coord[1];
        }

        // Reference intensities + gradients (Tier B) -- one fused B-spline
        // pass (layer_rg_plan.md §11.3). grad_f is now computed before the
        // delta_f == 0 check rather than after; that path is a rare fatal
        // error return, so the extra work there is immaterial.
        let mut f = Array1::<f64>::zeros(n);
        let mut grad_f = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            let (fi, [gx, gy]) = bspline_eval_grad(f_coords[[i, 0]], f_coords[[i, 1]], qv);
            f[i] = fi;
            grad_f[[i, 0]] = gx;
            grad_f[[i, 1]] = gy;
        }
        let f_m = f.sum() / n as f64;
        let delta_f = f.iter().map(|&fi| (fi - f_m).powi(2)).sum::<f64>().sqrt();

        if delta_f == 0.0 {
            return Err(Error::InvalidInput(
                "reference subset is featureless (delta_f = 0)".to_string(),
            ));
        }

        // Quality metrics
        let sssig: f64 = (0..n)
            .map(|i| 0.5 * (grad_f[[i, 0]].powi(2) + grad_f[[i, 1]].powi(2)))
            .sum();
        let sigma_intensity =
            (f.iter().map(|&fi| (fi - f_m).powi(2)).sum::<f64>() / n as f64).sqrt();

        Ok(Subset {
            coord,
            subset_order,
            mask,
            sssig,
            delta_f,
            f_img: Some(f_img),
            g_img: Some(g_img),
            time: None,
            time_source: TimeSource::None,
            f_coords: Some(f_coords),
            f: Some(f),
            f_m: Some(f_m),
            grad_f: Some(grad_f),
            sigma_intensity: Some(sigma_intensity),
            soil_properties: None,
            solution: None,
        })
    }

    /// Partial constructor — called on load when images cannot be found on disk.
    ///
    /// Populates only the always-populated tier from `sol`. All image handles
    /// and image-dependent fields are `None`. The resulting `Subset` is marked
    /// as solved (`sol` becomes its stored solution).
    pub fn from_subset_solution(sol: &SubsetSolution, _local_mask: &LocalMask) -> Self {
        let subset_order = if sol.result.warp.is_empty() { 1 } else { sol.result.warp.len() / 6 };
        Subset {
            coord: sol.coord,
            subset_order,
            mask: sol.mask.clone(),
            sssig: sol.sssig,
            delta_f: sol.delta_f,
            f_img: None,
            g_img: None,
            time: sol.time,
            time_source: if sol.time.is_some() { TimeSource::Given } else { TimeSource::None },
            f_coords: None,
            f: None,
            f_m: None,
            grad_f: None,
            sigma_intensity: None,
            soil_properties: None,
            solution: Some(sol.clone()),
        }
    }

    /// `true` if this subset has been solved (a `SubsetSolution` is available).
    pub fn solved(&self) -> bool {
        self.solution.is_some()
    }

    /// The stored solve result, if any.
    pub fn solution(&self) -> Option<&SubsetSolution> {
        self.solution.as_ref()
    }

    /// Directly mark this subset as solved with a pre-computed solution.
    ///
    /// Used when reconstructing a `Subset` that has live image data (via
    /// [`Subset::new`], e.g. for potential re-solving) but whose solved state
    /// comes from a previously saved [`SubsetSolution`] rather than a fresh
    /// call to [`Subset::solve_icgn`]/[`Subset::solve_fagn`].
    pub fn set_solution(&mut self, solution: SubsetSolution) {
        self.solution = Some(solution);
    }

    /// Number of active pixels (from template summary; always available).
    #[inline]
    pub fn n_px(&self) -> usize {
        self.mask.n_px
    }

    /// Inverse Compositional Gauss-Newton solver (ICGN).
    ///
    /// Mutating entry point: runs the solve and stores the resulting
    /// [`SubsetSolution`] on `self` (see [`Subset::solved`]/[`Subset::solution`]).
    /// For the underlying multi-call-safe computation (used internally by
    /// [`Mesh::solve`](crate::mesh::Mesh::solve), which solves the same
    /// `Subset` repeatedly with different initial warps without persisting
    /// any single attempt), see [`Subset::solve_icgn_result`].
    ///
    /// # Arguments
    /// * `p_0` — initial warp vector; `None` → zeros of length `p_len(subset_order)`
    ///   (2/6/12 for order 0/1/2); provided slice is silently resized to match.
    /// * `tolerance` — minimum ZNCC for `quality_ok = true`.
    /// * `max_norm` — convergence criterion on `||Δp||`.
    /// * `max_iterations` — iteration limit.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if any image-dependent field is `None`.
    pub fn solve_icgn(
        &mut self,
        p_0: Option<&[f64]>,
        tolerance: f64,
        max_norm: f64,
        max_iterations: usize,
        texture: Texture,
    ) -> Result<(), Error> {
        let result = self.solve_icgn_result(p_0, tolerance, max_norm, max_iterations, texture)?;
        let mut sol = self.build_solution(result);
        sol.initial_warp = p_0.map(<[f64]>::to_vec);
        self.solution = Some(sol);
        Ok(())
    }

    /// Forward Additive Gauss-Newton solver (FAGN).
    ///
    /// Mutating entry point; see [`Subset::solve_icgn`] for the split between
    /// this and [`Subset::solve_fagn_result`].
    ///
    /// # Arguments: same as [`Subset::solve_icgn`].
    pub fn solve_fagn(
        &mut self,
        p_0: Option<&[f64]>,
        tolerance: f64,
        max_norm: f64,
        max_iterations: usize,
        texture: Texture,
    ) -> Result<(), Error> {
        let result = self.solve_fagn_result(p_0, tolerance, max_norm, max_iterations, texture)?;
        let mut sol = self.build_solution(result);
        sol.initial_warp = p_0.map(<[f64]>::to_vec);
        self.solution = Some(sol);
        Ok(())
    }

    /// Build a [`SubsetSolution`] from a computed [`SolveResult`], pulling in
    /// this subset's static metadata (coordinates, mask, image paths).
    fn build_solution(&self, result: SolveResult) -> SubsetSolution {
        let ref_image = self.f_img.as_ref()
            .and_then(|img| img.filepath.clone())
            .unwrap_or_default();
        let target_image = self.g_img.as_ref()
            .and_then(|img| img.filepath.clone())
            .unwrap_or_default();
        let n_px = self.n_px();
        SubsetSolution {
            coord: self.coord,
            mask: self.mask.clone(),
            ref_image,
            target_image,
            result,
            std_dev: self.delta_f / (n_px as f64).sqrt(),
            sssig: self.sssig,
            delta_f: self.delta_f,
            time: self.time,
            seams: None,
            initial_warp: None,
        }
    }

    /// Set the pair's `(f_time, g_time)` from `time=` (`None`: parse the
    /// image file names) — see [`crate::timing`].
    pub fn set_time(&mut self, input: Option<&TimeInput>) -> Result<(), Error> {
        let path = |img: &Option<Arc<Image>>| img.as_ref().and_then(|i| i.filepath.clone());
        let (f, g) = (path(&self.f_img), path(&self.g_img));
        let (time, source) = resolve_pair_time(f.as_deref(), g.as_deref(), input)?;
        self.time = time;
        self.time_source = source;
        Ok(())
    }

    /// Rigid texture: `[fxx, fyy, fxy]` at the subset pixels and s², or
    /// `None` (deformable solve) for `Deformable`, order 0, or a reference
    /// with no measurable speckle.
    fn grain_setup(&self, texture: Texture, f_coords: &Array2<f64>) -> Option<TemplateModel> {
        if self.subset_order == 0 {
            return None;
        }
        let img = self.f_img.as_ref()?;
        match texture {
            Texture::Deformable => None,
            Texture::Rigid => {
                let m = img.grain()?;
                match self.soil_properties.as_ref().and_then(|p| p.grain_sigma2().ok().map(|g| (p, g))) {
                    // known grains: blob width^2 = the grains' spread plus the
                    // blur the image got on loading, and the correction acts
                    // on grain-scale detail only - the coarse part (smoothed
                    // by a Gaussian one median grain diameter wide, i.e. over
                    // about two diameters) is left to stretch with the warp
                    Some((p, g)) => {
                        let blur = if img.filepath.is_some() { crate::image::LOAD_BLUR_SIGMA.powi(2) } else { 0.0 };
                        let s2 = 2.0 * (g + blur);
                        let k = crate::texture::smoothing_corr(s2);
                        let (low, hl) = crate::texture::coarse_part(img, f_coords, p.d_p);
                        let h: Vec<[f64; 3]> = m
                            .sample_for(f_coords, s2)
                            .iter()
                            .zip(&hl)
                            .map(|(a, b)| [a[0] - k * b[0], a[1] - k * b[1], a[2] - k * b[2]])
                            .collect();
                        let f = self.f.as_ref()?;
                        let mean_band = f.iter().zip(&low).map(|(fi, li)| fi - li).sum::<f64>() / f.len() as f64;
                        let base: Vec<f64> = low.iter().map(|li| li + mean_band).collect();
                        Some(TemplateModel::Curvature { h, s2, base: Some(base) })
                    }
                    // otherwise the blob width from the correlation length
                    None => Some(TemplateModel::Curvature { h: m.sample(f_coords), s2: m.s2, base: None }),
                }
            }
        }
    }

    /// Inverse Compositional Gauss-Newton solve computation (no mutation).
    ///
    /// `texture`: [`Texture::Rigid`] fits `g` to the template `f + G(E(p))`,
    /// rebuilt from the current warp at every iteration (its own mean and
    /// norm in the ZNSSD); the steepest-descent images and Hessian stay those
    /// of `f`. Falls back to the deformable solve when the reference has no
    /// measurable speckle. [`Texture::Deformable`] is the classic solve.
    ///
    /// Safe to call repeatedly on the same `Subset` with different initial
    /// warps without disturbing any previously stored solution — this is what
    /// [`Mesh::solve`](crate::mesh::Mesh::solve) relies on internally when it
    /// retries a node with several candidate warps and keeps only the best
    /// [`SolveResult`]. External callers wanting a single-shot, solved-tracking
    /// API should use [`Subset::solve_icgn`] instead.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if any image-dependent field is `None`.
    pub(crate) fn solve_icgn_result(
        &self,
        p_0: Option<&[f64]>,
        tolerance: f64,
        max_norm: f64,
        max_iterations: usize,
        texture: Texture,
    ) -> Result<SolveResult, Error> {
        let unavail = || Error::InvalidInput("solve_icgn: images unavailable".to_string());
        let f_coords = self.f_coords.as_ref().ok_or_else(unavail)?;
        let f       = self.f.as_ref().ok_or_else(unavail)?;
        let f_m     = self.f_m.ok_or_else(unavail)?;
        let grad_f  = self.grad_f.as_ref().ok_or_else(unavail)?;
        let g_img   = self.g_img.as_ref().ok_or_else(unavail)?;

        let n = f_coords.nrows();
        let size = (n as f64).sqrt();
        let expected = p_len(self.subset_order);
        let mut p = p_0.map(|v| v.to_vec()).unwrap_or_else(|| vec![0.0; expected]);
        p.resize(expected, 0.0);
        let gv: &Image = &g_img;

        // Precompute SDI and Hessian (constant in ICGN); invert once --
        // ICGN's Hessian is loop-invariant (layer_rg_plan.md §11.1).
        let sdi_ref = steepest_descent(self.coord, f_coords, grad_f, self.subset_order);
        let hessian = compute_hessian(&sdi_ref);
        let inv_h = hessian.try_inverse().expect("ICGN Hessian singular");

        let grain = self.grain_setup(texture, f_coords);
        // Template fitted at the latest iteration: (ft, ft_m, delta_ft),
        // rebuilt from the current warp at every iteration.
        let mut tpl: Option<(Array1<f64>, f64, f64)> = None;

        let mut history = Vec::with_capacity(max_iterations);
        let mut converged = false;

        // Buffers reused across iterations (layer_rg_plan.md §11.4).
        let mut gc = Array2::<f64>::zeros((n, 2));
        let mut g = Array1::<f64>::zeros(n);

        for iteration in 1..=max_iterations {
            apply_warp_into(&mut gc, self.coord, &p, f_coords);
            for i in 0..n {
                g[i] = bspline_eval(gc[[i, 0]], gc[[i, 1]], gv);
            }
            let g_m = g.sum() / n as f64;
            let delta_g = g.iter().map(|&gi| (gi - g_m).powi(2)).sum::<f64>().sqrt();

            if let Some(gr) = &grain {
                tpl = Some(rigid_template(f, f_m, gr, &p, self.coord, f_coords));
            }
            let (tf, tf_m, delta_tf) = match &tpl {
                Some((ft, ft_m, d)) => (ft, *ft_m, *d),
                None => (f, f_m, self.delta_f),
            };

            // Fused update + ZNSSD, one i-outer sweep (layer_rg_plan.md §11.2).
            let (dp_vec, c_znssd) = delta_warp_and_znssd_icgn(
                &inv_h, tf, &g, tf_m, g_m, delta_tf, delta_g, &sdi_ref,
            );
            let dp: Vec<f64> = dp_vec.iter().copied().collect();
            p = compose_icgn(&p, &dp);

            let norm = convergence_norm(&dp, size);
            let c_zncc = 1.0 - c_znssd / 2.0;
            history.push((iteration, norm, c_zncc, c_znssd));

            if norm < max_norm {
                converged = true;
                break;
            }
        }

        let (c_zncc, c_znssd) = history
            .last()
            .map(|&(_, _, zncc, z)| (zncc, z))
            .unwrap_or((0.0, 4.0));

        let quality_ok = converged && c_zncc >= tolerance;

        // Warp-adequacy diagnostic -- `g` still holds the
        // final iteration's buffer after the loop exits (reused, not
        // reallocated per-iteration); g_m/delta_g are cheap to recompute
        // from it rather than threading them out of the hot loop above.
        let g_m_final = g.sum() / n as f64;
        let delta_g_final = g.iter().map(|&gi| (gi - g_m_final).powi(2)).sum::<f64>().sqrt();
        let (tf, tf_m, delta_tf) = match &tpl {
            Some((ft, ft_m, d)) => (ft, *ft_m, *d),
            None => (f, f_m, self.delta_f),
        };
        let eta_omitted = omitted_mode_diagnostic(
            self.coord, self.subset_order, f_coords, grad_f, tf, tf_m, delta_tf,
            &g, g_m_final, delta_g_final,
        );

        Ok(SolveResult {
            warp: p, c_zncc, c_znssd, iterations: history.len(), converged, quality_ok, history,
            max_norm, tolerance,
            subset_order: self.subset_order, max_iterations, method: SolveMethod::Icgn,
            eta_omitted,
            texture: grain.as_ref().map_or(Texture::Deformable, TemplateModel::texture),
        })
    }

    /// Forward Additive Gauss-Newton solve computation (no mutation).
    ///
    /// See [`Subset::solve_icgn_result`] for why this exists alongside the
    /// mutating [`Subset::solve_fagn`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if any image-dependent field is `None`.
    pub(crate) fn solve_fagn_result(
        &self,
        p_0: Option<&[f64]>,
        tolerance: f64,
        max_norm: f64,
        max_iterations: usize,
        texture: Texture,
    ) -> Result<SolveResult, Error> {
        let unavail = || Error::InvalidInput("solve_fagn: images unavailable".to_string());
        let f_coords = self.f_coords.as_ref().ok_or_else(unavail)?;
        let f       = self.f.as_ref().ok_or_else(unavail)?;
        let f_m     = self.f_m.ok_or_else(unavail)?;
        let grad_f  = self.grad_f.as_ref().ok_or_else(unavail)?;
        let g_img   = self.g_img.as_ref().ok_or_else(unavail)?;

        let n = f_coords.nrows();
        let size = (n as f64).sqrt();
        let expected = p_len(self.subset_order);
        let mut p = p_0.map(|v| v.to_vec()).unwrap_or_else(|| vec![0.0; expected]);
        p.resize(expected, 0.0);
        let gv: &Image = &g_img;

        let mut history = Vec::with_capacity(max_iterations);
        let mut converged = false;
        // Lifted out of the loop (rather than shadowed each iteration) so
        // the final iteration's target intensities survive past `for` --
        // the warp-adequacy diagnostic below needs them.
        let mut g = Array1::<f64>::zeros(n);
        // Rigid texture: as in `solve_icgn_result`.
        let grain = self.grain_setup(texture, f_coords);
        let mut tpl: Option<(Array1<f64>, f64, f64)> = None;

        for iteration in 1..=max_iterations {
            if let Some(gr) = &grain {
                tpl = Some(rigid_template(f, f_m, gr, &p, self.coord, f_coords));
            }
            let (tf, tf_m, delta_tf) = match &tpl {
                Some((ft, ft_m, d)) => (ft, *ft_m, *d),
                None => (f, f_m, self.delta_f),
            };
            let g_center = [self.coord[0] + p[0], self.coord[1] + p[1]];

            let gc = apply_warp(self.coord, &p, f_coords);
            g = (0..n)
                .map(|i| bspline_eval(gc[[i, 0]], gc[[i, 1]], gv))
                .collect();
            let g_m = g.sum() / n as f64;
            let delta_g = g.iter().map(|&gi| (gi - g_m).powi(2)).sum::<f64>().sqrt();

            // Gradient at target positions
            let mut grad_g = Array2::zeros((n, 2));
            for i in 0..n {
                let [gx, gy] = bspline_grad(gc[[i, 0]], gc[[i, 1]], gv);
                grad_g[[i, 0]] = gx;
                grad_g[[i, 1]] = gy;
            }

            let sdi_cur = steepest_descent(g_center, &gc, &grad_g, self.subset_order);
            let hessian = compute_hessian(&sdi_cur);
            let dp_vec = delta_warp_fagn(
                &hessian, tf, &g, tf_m, g_m, delta_tf, delta_g, &sdi_cur,
            );

            // Additive update
            for (pi, dpi) in p.iter_mut().zip(dp_vec.iter()) {
                *pi += dpi;
            }
            let dp: Vec<f64> = dp_vec.iter().copied().collect();

            let norm = convergence_norm(&dp, size);
            let c_znssd = znssd(tf, &g, tf_m, g_m, delta_tf, delta_g);
            let c_zncc = 1.0 - c_znssd / 2.0;
            history.push((iteration, norm, c_zncc, c_znssd));

            if norm < max_norm {
                converged = true;
                break;
            }
        }

        let (c_zncc, c_znssd) = history
            .last()
            .map(|&(_, _, zncc, z)| (zncc, z))
            .unwrap_or((0.0, 4.0));

        let quality_ok = converged && c_zncc >= tolerance;

        // Warp-adequacy diagnostic -- see solve_icgn_result.
        let g_m_final = g.sum() / n as f64;
        let delta_g_final = g.iter().map(|&gi| (gi - g_m_final).powi(2)).sum::<f64>().sqrt();
        let (tf, tf_m, delta_tf) = match &tpl {
            Some((ft, ft_m, d)) => (ft, *ft_m, *d),
            None => (f, f_m, self.delta_f),
        };
        let eta_omitted = omitted_mode_diagnostic(
            self.coord, self.subset_order, f_coords, grad_f, tf, tf_m, delta_tf,
            &g, g_m_final, delta_g_final,
        );

        Ok(SolveResult {
            warp: p, c_zncc, c_znssd, iterations: history.len(), converged, quality_ok, history,
            max_norm, tolerance,
            subset_order: self.subset_order, max_iterations, method: SolveMethod::Fagn,
            eta_omitted,
            texture: grain.as_ref().map_or(Texture::Deformable, TemplateModel::texture),
        })
    }

    /// Recompute the converged per-pixel zero-normalised image residual
    /// `e_i = zn(f_i) - zn(g_i)` for this subset's stored solution.
    ///
    /// Deliberately **not** persisted anywhere (`SolveResult` stores only the
    /// scalar [`SolveResult::eta_omitted`]) -- a full per-pixel map is
    /// recomputed on demand from data the subset already needs to hold for
    /// solving in the first place (`f`, `f_m`, `delta_f`, `f_coords`,
    /// `g_img`, and the converged `p`), so it costs nothing to store and one
    /// cheap B-spline pass to regenerate. Backs `Subset.inspect(residual=True)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidInput`] if any image-dependent field is `None`
    /// (e.g. a `Subset` reloaded from a `.pyv` whose original images are no
    /// longer found on disk) or if the subset has not been solved.
    pub fn residual_map(&self) -> Result<Array1<f64>, Error> {
        if self.f_coords.is_none() || self.f.is_none() || self.f_m.is_none() || self.g_img.is_none() {
            return Err(Error::InvalidInput("residual_map: images unavailable".to_string()));
        }
        let sol = self.solution.as_ref().ok_or_else(|| {
            Error::InvalidInput("residual_map: subset has not been solved".to_string())
        })?;
        self.residual_textured(&sol.result.warp, sol.result.texture)
    }

    /// The per-pixel zero-normalised residual `e_i = zn(f_i) - zn(g_i)` at
    /// the warp `p` (any order), without solving.
    pub(crate) fn residual_with(&self, warp: &[f64]) -> Result<Array1<f64>, Error> {
        self.residual_textured(warp, Texture::Deformable)
    }

    /// As [`Self::residual_with`], against the rigid-texture template
    /// `f + G(E(p))` for [`Texture::Rigid`].
    fn residual_textured(&self, warp: &[f64], texture: Texture) -> Result<Array1<f64>, Error> {
        let unavail = || Error::InvalidInput("residual_map: images unavailable".to_string());
        let f_coords = self.f_coords.as_ref().ok_or_else(unavail)?;
        let f0      = self.f.as_ref().ok_or_else(unavail)?;
        let f_m0    = self.f_m.ok_or_else(unavail)?;
        let g_img   = self.g_img.as_ref().ok_or_else(unavail)?;
        let tpl = self.grain_setup(texture, f_coords).map(|gr| rigid_template(f0, f_m0, &gr, warp, self.coord, f_coords));
        let (f, f_m, delta_f) = match &tpl {
            Some((ft, ft_m, d)) => (ft, *ft_m, *d),
            None => (f0, f_m0, self.delta_f),
        };

        let n = f_coords.nrows();
        let gv: &Image = &g_img;
        let gc = apply_warp(self.coord, warp, f_coords);
        let g: Array1<f64> = (0..n)
            .map(|i| bspline_eval(gc[[i, 0]], gc[[i, 1]], gv))
            .collect();
        let g_m = g.sum() / n as f64;
        let delta_g = g.iter().map(|&gi| (gi - g_m).powi(2)).sum::<f64>().sqrt();

        Ok((0..n)
            .map(|i| (f[i] - f_m) / delta_f - (g[i] - g_m) / delta_g)
            .collect())
    }

}

/// Rigid-texture template `(ft, ft_m, delta_ft)` for warp `p`: `f + G` with
/// its mean and `sqrt(Σ(ft − ft_m)²)`, ready for the ZNSSD in place of
/// `(f, f_m, delta_f)`.
fn rigid_template(
    f: &Array1<f64>,
    f_m: f64,
    grain: &TemplateModel,
    warp: &[f64],
    coord: [f64; 2],
    f_coords: &Array2<f64>,
) -> (Array1<f64>, f64, f64) {
    let ft = grain.template(f, f_m, warp, coord, f_coords);
    let ft_m = ft.sum() / ft.len() as f64;
    let delta_ft = ft.iter().map(|&v| (v - ft_m).powi(2)).sum::<f64>().sqrt();
    (ft, ft_m, delta_ft)
}


// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    // ---- Pure function tests (no I/O) ----

    /// Tier C: convergence_norm with pure translation = ||(u, v)||.
    #[test]
    fn test_norm_pure_translation() {
        let dp = vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        let norm = convergence_norm(&dp, 1.0);
        assert!((norm - 5.0).abs() < 1e-12, "norm = {norm}");
    }

    /// Tier C: convergence_norm = 0 for zero increment.
    #[test]
    fn test_norm_zero() {
        let dp = vec![0.0; 6];
        assert_eq!(convergence_norm(&dp, 44.3), 0.0);
    }

    /// convergence_norm uses size for gradient terms.
    #[test]
    fn test_norm_with_gradient_terms() {
        // Only ux term: norm = |ux * size|
        let dp = vec![0.0, 0.0, 2.0, 0.0, 0.0, 0.0];
        let size = 5.0;
        let expected = 10.0;
        assert!((convergence_norm(&dp, size) - expected).abs() < 1e-12);
    }

    /// Order-0 convergence_norm is plain `||(du, dv)||`, independent of
    /// `size` (there are no gradient terms to scale).
    #[test]
    fn test_norm_order0_pure_translation() {
        let dp = vec![0.3, 0.4];
        assert!((convergence_norm(&dp, 123.0) - 0.5).abs() < 1e-12);
    }

    // ---- Warp-adequacy diagnostic (Tier A: pure computation, atol = 1e-12) ----

    #[test]
    fn test_zn_slice_standardises() {
        let x = [1.0, 2.0, 3.0];
        let zn = zn_slice(&x);
        let std = (2.0_f64 / 3.0).sqrt();
        assert!((zn[0] - (-1.0 / std)).abs() < 1e-12, "zn[0] = {}", zn[0]);
        assert!(zn[1].abs() < 1e-12, "zn[1] = {}", zn[1]);
        assert!((zn[2] - (1.0 / std)).abs() < 1e-12, "zn[2] = {}", zn[2]);
        // Standardised: mean 0, population std 1.
        let mean: f64 = zn.iter().sum::<f64>() / 3.0;
        let var: f64 = zn.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / 3.0;
        assert!(mean.abs() < 1e-12, "mean = {mean}");
        assert!((var - 1.0).abs() < 1e-10, "var = {var}");
    }

    /// Zero-variance input (e.g. a purely horizontal texture gradient's `I_y`
    /// column) must not produce NaN/inf -- the `1e-18` variance floor should
    /// collapse it to all-zero instead.
    #[test]
    fn test_zn_slice_zero_variance_floor() {
        let x = [5.0, 5.0, 5.0, 5.0];
        let zn = zn_slice(&x);
        for &v in &zn {
            assert!(v.abs() < 1e-6, "expected ~0, got {v}");
            assert!(v.is_finite());
        }
    }

    /// `eta_component` against a hand-computed projection. Four pixels at
    /// local coordinates forming a symmetric cross `(±1, 0), (0, ±1)`, so the
    /// omitted-mode columns `[ξ², ξζ, ζ²]` reduce to a clean closed form:
    /// `ξ²` column = `[1,1,0,0]`, `ζ²` column = `[0,0,1,1]`, `ξζ` column all
    /// zero. With `grad_zn = [1,-1,1,-1]` the gradient-weighted `ξ²` column
    /// is `[1,-1,0,0]` (population std `sqrt(0.5)`, so standardised it's
    /// `[√2,-√2,0,0]`); projecting onto `e_centered = [1,0,0,0]` and dividing
    /// by `N=4` gives `proj[0] = √2/4`, `proj[1] = proj[2] = 0`, so
    /// `eta = √2/4` exactly.
    #[test]
    fn test_eta_component_hand_computed() {
        let modes = [
            [1.0, 0.0, 0.0], // (ξ,ζ) = (1, 0)
            [1.0, 0.0, 0.0], // (ξ,ζ) = (-1, 0)  -- ξ² still 1
            [0.0, 0.0, 1.0], // (ξ,ζ) = (0, 1)
            [0.0, 0.0, 1.0], // (ξ,ζ) = (0, -1)  -- ζ² still 1
        ];
        let grad_zn = [1.0, -1.0, 1.0, -1.0];
        let e_centered = [1.0, 0.0, 0.0, 0.0];
        let eta = eta_component(&modes, &grad_zn, &e_centered);
        let expected = std::f64::consts::SQRT_2 / 4.0;
        assert!((eta - expected).abs() < 1e-12, "eta = {eta}, expected {expected}");
    }

    /// `eta_component` at `K=2` (the order-0/linear-omitted-mode case)
    /// against a hand-computed projection -- same symmetric-cross pixel
    /// layout as [`test_eta_component_hand_computed`], but with linear
    /// modes `[ξ, ζ]`. Gradient-weighted, the `ξ` column is `[1,1,0,0]`
    /// (mean 0.5, population std 0.5, standardised `[1,1,-1,-1]`) and the
    /// `ζ` column is `[0,0,1,1]` (standardised `[-1,-1,1,1]`). Projecting
    /// onto `e_centered = [1,0,0,0]` and dividing by `N=4` gives
    /// `proj = [0.25, -0.25]`, so `eta = sqrt(0.25² + 0.25²) = √2/4` --
    /// the same magnitude as the K=3 and K=4 cases on this layout.
    #[test]
    fn test_eta_component_hand_computed_order0_linear() {
        let modes = [
            [1.0, 0.0],  // (ξ,ζ) = (1, 0)
            [-1.0, 0.0], // (ξ,ζ) = (-1, 0)
            [0.0, 1.0],  // (ξ,ζ) = (0, 1)
            [0.0, -1.0], // (ξ,ζ) = (0, -1)
        ];
        let grad_zn = [1.0, -1.0, 1.0, -1.0];
        let e_centered = [1.0, 0.0, 0.0, 0.0];
        let eta = eta_component(&modes, &grad_zn, &e_centered);
        let expected = std::f64::consts::SQRT_2 / 4.0;
        assert!((eta - expected).abs() < 1e-12, "eta = {eta}, expected {expected}");
    }

    /// `eta_component` is non-negative (it's an L2 norm) regardless of sign
    /// patterns in the inputs.
    #[test]
    fn test_eta_component_non_negative() {
        let modes = [[1.0, 0.5, 0.2], [-0.3, 0.1, -0.7], [0.4, -0.4, 0.9]];
        let grad_zn = [0.5, -1.2, 0.8];
        let e_centered = [-0.6, 1.1, 0.2];
        assert!(eta_component(&modes, &grad_zn, &e_centered) >= 0.0);
    }

    /// `eta_component` at `K=4` (the order-2/cubic-omitted-mode case) against
    /// a hand-computed projection -- same symmetric-cross pixel layout as
    /// [`test_eta_component_hand_computed`], but with cubic modes `[ξ³, ξ²ζ,
    /// ξζ², ζ³]`: only the `ξ³` and `ζ³` columns are non-degenerate on this
    /// layout (`[1,1,0,0]` and `[0,0,1,1]` after gradient weighting), giving
    /// standardised columns `±[1,1,-1,-1]`. Projecting onto
    /// `e_centered = [1,0,0,0]` and dividing by `N=4` gives
    /// `proj = [0.25, 0, 0, -0.25]`, so `eta = sqrt(0.25² + 0.25²) = √2/4`.
    #[test]
    fn test_eta_component_hand_computed_order2_cubic() {
        let modes = [
            [1.0, 0.0, 0.0, 0.0],  // (ξ,ζ) = (1, 0)
            [-1.0, 0.0, 0.0, 0.0], // (ξ,ζ) = (-1, 0)
            [0.0, 0.0, 0.0, 1.0],  // (ξ,ζ) = (0, 1)
            [0.0, 0.0, 0.0, -1.0], // (ξ,ζ) = (0, -1)
        ];
        let grad_zn = [1.0, -1.0, 1.0, -1.0];
        let e_centered = [1.0, 0.0, 0.0, 0.0];
        let eta = eta_component(&modes, &grad_zn, &e_centered);
        let expected = std::f64::consts::SQRT_2 / 4.0;
        assert!((eta - expected).abs() < 1e-12, "eta = {eta}, expected {expected}");
    }

    /// End-to-end sanity check on [`omitted_mode_diagnostic`]: when the
    /// target subset is pixel-for-pixel identical to the reference, the
    /// zero-normalised residual is exactly zero everywhere regardless of the
    /// omitted-mode/gradient weighting, so both components must be ~0 --
    /// checked at order-0 (linear omitted modes), order-1 (quadratic), and
    /// order-2 (cubic).
    #[test]
    fn test_omitted_mode_diagnostic_zero_for_identical_images() {
        let coord = [0.0, 0.0];
        let f_coords = Array2::from_shape_vec(
            (4, 2),
            vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
        )
        .unwrap();
        let grad_f = Array2::from_shape_vec(
            (4, 2),
            vec![1.0, 0.5, -1.0, 0.3, 0.2, 1.0, -0.2, -1.0],
        )
        .unwrap();
        let f = Array1::from(vec![10.0, 12.0, 9.0, 11.0]);
        let f_m = f.mean().unwrap();
        let delta_f = f.iter().map(|&fi: &f64| (fi - f_m).powi(2)).sum::<f64>().sqrt();

        for order in [0, 1, 2] {
            let (eta_u, eta_v) = omitted_mode_diagnostic(
                coord, order, &f_coords, &grad_f, &f, f_m, delta_f, &f, f_m, delta_f,
            )
            .unwrap_or_else(|| panic!("expected Some for order {order}"));
            assert!(eta_u.abs() < 1e-10, "order {order}: eta_u = {eta_u}");
            assert!(eta_v.abs() < 1e-10, "order {order}: eta_v = {eta_v}");
        }
    }

    /// `omitted_mode_diagnostic` returns `None` for any order other than 0,
    /// 1, or 2 (there is no order-3 solver to be "one below").
    #[test]
    fn test_omitted_mode_diagnostic_none_for_unsupported_order() {
        let coord = [0.0, 0.0];
        let f_coords = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, -1.0, 0.0]).unwrap();
        let grad_f = Array2::from_shape_vec((2, 2), vec![1.0, 0.5, -1.0, 0.3]).unwrap();
        let f = Array1::from(vec![10.0, 12.0]);
        let f_m = f.mean().unwrap();
        let delta_f = f.iter().map(|&fi: &f64| (fi - f_m).powi(2)).sum::<f64>().sqrt();
        assert!(omitted_mode_diagnostic(
            coord, 3, &f_coords, &grad_f, &f, f_m, delta_f, &f, f_m, delta_f,
        )
        .is_none());
    }

    /// ZNSSD = 0 for identical subsets.
    #[test]
    fn test_znssd_identical() {
        let f = Array1::from(vec![10.0, 50.0, 100.0, 200.0, 150.0]);
        let f_m = f.mean().unwrap();
        let df = f.iter().map(|&fi: &f64| (fi - f_m).powi(2)).sum::<f64>().sqrt();
        let z = znssd(&f, &f, f_m, f_m, df, df);
        assert!(z.abs() < 1e-12, "znssd = {z}");
    }

    /// ZNSSD is in [0, 4] for typical inputs.
    #[test]
    fn test_znssd_range() {
        let f = Array1::from(vec![10.0, 50.0, 100.0, 200.0]);
        let g = Array1::from(vec![12.0, 48.0, 105.0, 190.0]);
        let f_m = f.mean().unwrap();
        let g_m = g.mean().unwrap();
        let df = f.iter().map(|&fi: &f64| (fi - f_m).powi(2)).sum::<f64>().sqrt();
        let dg = g.iter().map(|&gi: &f64| (gi - g_m).powi(2)).sum::<f64>().sqrt();
        let z = znssd(&f, &g, f_m, g_m, df, dg);
        assert!(z >= 0.0 && z <= 4.0, "znssd out of [0, 4]: {z}");
    }

    /// §11.2: the fused update+ZNSSD is *byte*-identical to the split
    /// `delta_warp_icgn` + `znssd` (a pre-inverted Hessian, not the raw one).
    #[test]
    fn delta_warp_and_znssd_icgn_matches_split() {
        // Deterministic pseudo-random-ish inputs, order 1 (m = 6).
        let n = 37usize;
        let m = 6usize;
        let f: Array1<f64> = (0..n).map(|i| 40.0 + (i as f64 * 0.7).sin() * 30.0).collect();
        let g: Array1<f64> = (0..n).map(|i| 42.0 + (i as f64 * 0.61 + 0.3).sin() * 28.0).collect();
        let f_m = f.mean().unwrap();
        let g_m = g.mean().unwrap();
        let delta_f = f.iter().map(|&x: &f64| (x - f_m).powi(2)).sum::<f64>().sqrt();
        let delta_g = g.iter().map(|&x: &f64| (x - g_m).powi(2)).sum::<f64>().sqrt();
        let mut sdi = Array2::<f64>::zeros((n, m));
        for i in 0..n {
            for j in 0..m {
                sdi[[i, j]] = ((i * 7 + j * 3) as f64 * 0.13).cos() * (1.0 + j as f64 * 0.1);
            }
        }
        let hessian = compute_hessian(&sdi);
        let inv_h = hessian.clone().try_inverse().unwrap();

        let dp_ref = delta_warp_icgn(&hessian, &f, &g, f_m, g_m, delta_f, delta_g, &sdi);
        let z_ref = znssd(&f, &g, f_m, g_m, delta_f, delta_g);
        let (dp_fused, z_fused) =
            delta_warp_and_znssd_icgn(&inv_h, &f, &g, f_m, g_m, delta_f, delta_g, &sdi);

        assert_eq!(z_ref.to_bits(), z_fused.to_bits(), "ZNSSD not byte-identical");
        for k in 0..m {
            assert_eq!(
                dp_ref[k].to_bits(), dp_fused[k].to_bits(),
                "Δp[{k}] not byte-identical: {} vs {}", dp_ref[k], dp_fused[k]
            );
        }
    }

    /// §11.3: fused value+gradient is byte-identical to the two separate calls.
    #[test]
    fn bspline_eval_grad_matches_separate() {
        // A small non-degenerate QCQT: build one from a real Image.
        let img = crate::image::Image::from_array(
            Array2::from_shape_fn((24, 28), |(y, x)| {
                60.0 + ((x as f64) * 0.9).sin() * 20.0 + ((y as f64) * 0.7).cos() * 15.0
            }),
            6,
        );
        let qv = &img;
        for &(x, y) in &[
            (3.25, 4.75), (10.0, 12.0), (0.0, 0.0), (15.999, 9.001),
            (7.5, 0.5), (-3.0, 40.0), (1e6, -1e6),
        ] {
            let v_ref = bspline_eval(x, y, qv);
            let g_ref = bspline_grad(x, y, qv);
            let (v, g) = bspline_eval_grad(x, y, qv);
            assert_eq!(v_ref.to_bits(), v.to_bits(), "value at ({x},{y})");
            assert_eq!(g_ref[0].to_bits(), g[0].to_bits(), "grad_x at ({x},{y})");
            assert_eq!(g_ref[1].to_bits(), g[1].to_bits(), "grad_y at ({x},{y})");
        }
    }

    /// compose_icgn: zero delta → p unchanged (within floating-point precision).
    #[test]
    fn test_compose_icgn_zero_delta_identity() {
        let p = vec![1.0, 2.0, 0.1, 0.05, -0.1, 0.02];
        let dp = vec![0.0; 6];
        let p_new = compose_icgn(&p, &dp);
        for (a, b) in p.iter().zip(p_new.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "compose_icgn identity failed: {a} != {b}"
            );
        }
    }

    /// compose_icgn order-0: `p_new = p - delta_warp` (the order-1 formula's
    /// pure-translation special case, verified independently here).
    #[test]
    fn test_compose_icgn_order0() {
        let p = vec![1.0, 2.0];
        let dp = vec![0.5, 0.3];
        let p_new = compose_icgn(&p, &dp);
        assert_eq!(p_new.len(), 2);
        assert!((p_new[0] - 0.5).abs() < 1e-12, "u: {}", p_new[0]);
        assert!((p_new[1] - 1.7).abs() < 1e-12, "v: {}", p_new[1]);
    }

    /// compose_icgn order-0 with zero delta → p unchanged.
    #[test]
    fn test_compose_icgn_order0_zero_delta_identity() {
        let p = vec![1.5, -0.7];
        let p_new = compose_icgn(&p, &[0.0, 0.0]);
        assert!((p_new[0] - p[0]).abs() < 1e-12);
        assert!((p_new[1] - p[1]).abs() < 1e-12);
    }

    /// Order-0 `apply_warp`: every coordinate shifts by exactly `(u, v)`,
    /// with no gradient-dependent term.
    #[test]
    fn test_apply_warp_order0_pure_translation() {
        let coord = [10.0, 20.0];
        let f_coords = Array2::from_shape_vec((2, 2), vec![10.0, 20.0, 15.0, 25.0]).unwrap();
        let p = vec![1.5, -0.5];
        let gc = apply_warp(coord, &p, &f_coords);
        assert!((gc[[0, 0]] - 11.5).abs() < 1e-12);
        assert!((gc[[0, 1]] - 19.5).abs() < 1e-12);
        assert!((gc[[1, 0]] - 16.5).abs() < 1e-12);
        assert!((gc[[1, 1]] - 24.5).abs() < 1e-12);
    }

    /// Order-0 `steepest_descent` is `(n, 2)`, columns `[gx, gy]` only --
    /// no `dx`/`dy`-weighted gradient terms.
    #[test]
    fn test_steepest_descent_order0_shape() {
        let coord = [0.0, 0.0];
        let coords = Array2::from_shape_vec((2, 2), vec![3.0, 4.0, -1.0, 2.0]).unwrap();
        let grad = Array2::from_shape_vec((2, 2), vec![0.1, 0.2, 0.3, 0.4]).unwrap();
        let sdi = steepest_descent(coord, &coords, &grad, 0);
        assert_eq!(sdi.shape(), &[2, 2]);
        assert!((sdi[[0, 0]] - 0.1).abs() < 1e-12);
        assert!((sdi[[0, 1]] - 0.2).abs() < 1e-12);
        assert!((sdi[[1, 0]] - 0.3).abs() < 1e-12);
        assert!((sdi[[1, 1]] - 0.4).abs() < 1e-12);
    }

    /// compose_icgn order-1 with pure translation from zero warp.
    ///
    /// Starting from identity warp, applying Δp = [du, dv, 0, ...] gives
    /// p_new = [−du, −dv, 0, ...] (the compositional inverse).
    #[test]
    fn test_compose_icgn_pure_translation() {
        let p = vec![0.0; 6];
        let dp = vec![0.5, 0.3, 0.0, 0.0, 0.0, 0.0];
        let p_new = compose_icgn(&p, &dp);
        assert!((p_new[0] - (-0.5)).abs() < 1e-10, "u: {}", p_new[0]);
        assert!((p_new[1] - (-0.3)).abs() < 1e-10, "v: {}", p_new[1]);
        for &val in &p_new[2..] {
            assert!(val.abs() < 1e-12, "grad term non-zero: {val}");
        }
    }

    /// compose_icgn order-2 has the right output length.
    #[test]
    fn test_compose_icgn_order2_length() {
        let p = vec![0.0; 12];
        let dp = vec![0.5, 0.3, 0.01, 0.01, 0.01, 0.01, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001];
        let p_new = compose_icgn(&p, &dp);
        assert_eq!(p_new.len(), 12);
    }

    /// Tier C golden value: compose_icgn with specific p and Δp.
    ///
    /// Golden values from Phase 1 fixtures:
    ///   p = [1.0, 0.5, 0.01, 0.02, -0.01, 0.005]
    ///   Δp = [0.1, 0.05, 0.001, 0.002, -0.001, 0.0005]
    ///   p_new = [0.89954843, 0.44797691, 0.00900896, 0.017973, -0.0089865, 0.00451572]
    #[test]
    fn test_compose_icgn_golden() {
        let p = vec![1.0, 0.5, 0.01, 0.02, -0.01, 0.005];
        let dp = vec![0.1, 0.05, 0.001, 0.002, -0.001, 0.0005];
        let expected = [
            0.89954843_f64, 0.44797691, 0.00900896, 0.01797300, -0.00898650, 0.00451572,
        ];
        let p_new = compose_icgn(&p, &dp);
        for (i, (&got, &exp)) in p_new.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "p_new[{i}]: got {got}, expected {exp}"
            );
        }
    }

    /// B-spline evaluation on a constant image returns that constant.
    #[test]
    fn test_bspline_eval_constant_image() {
        let val = 42.0_f64;
        let img = Image::from_array(Array2::from_elem((4, 4), val), 5);
        for &(x, y) in &[(0.0, 0.0), (1.5, 2.25), (3.0, 3.0)] {
            let result = bspline_eval(x, y, &img);
            assert!((result - val).abs() < 1e-8 * val, "expected {val}, got {result}");
        }
    }

    /// A small non-constant image for the clamp tests: an unbounded `dx`
    /// would blow up through `dx⁵` (a constant image would not tell).
    fn wavy_image() -> Image {
        Image::from_array(
            Array2::from_shape_fn((8, 9), |(y, x)| {
                100.0 + ((x as f64) * 1.3).sin() * 20.0 + ((y as f64) * 0.8).cos() * 10.0
            }),
            5,
        )
    }

    /// A far out-of-range query must saturate to the boundary pixel's edge
    /// value, not explode.
    ///
    /// Before the clamp fix, only `xf` was clamped into range while
    /// `dx = x - xf` was left unbounded, so a query far outside the image
    /// (e.g. `x = 1_000_000`) produced a `dx` of the same enormous
    /// magnitude, and `dx⁵` in the quintic basis exploded instead of
    /// saturating (originally found via TV-DIC's `warp_image`, which could
    /// sample far outside the image once a displacement estimate diverged —
    /// see `mds/TV_DIC_abandoned.md`).
    #[test]
    fn test_bspline_eval_clamps_far_out_of_range_query() {
        let img = wavy_image();
        let far_out = bspline_eval(1_000_000.0, 0.0, &img);
        assert!(far_out.is_finite() && far_out.abs() < 200.0, "far out-of-range query exploded: {far_out}");
        let at_edge = bspline_eval(9.0 - 1e-9, 0.0, &img);
        assert!(
            (far_out - at_edge).abs() < 1e-3,
            "far out-of-range query should match the boundary edge value: \
             at_edge={at_edge}, far_out={far_out}"
        );
    }

    /// Same guarantee as `test_bspline_eval_clamps_far_out_of_range_query`,
    /// for `bspline_grad`.
    #[test]
    fn test_bspline_grad_clamps_far_out_of_range_query() {
        let img = wavy_image();
        let [gx, gy] = bspline_grad(1_000_000.0, -1_000_000.0, &img);
        assert!(gx.is_finite() && gy.is_finite(), "grad exploded: [{gx}, {gy}]");
        assert!(
            gx.abs() < 200.0 && gy.abs() < 200.0,
            "expected a bounded gradient near the boundary pixel, got [{gx}, {gy}]"
        );
    }

    // ---- Integration tests: require real images ----

    /// Helper: get path to the DIC test images shipped with geopyv.
    fn test_image_path(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../geopyv/tests")
            .join(name)
    }

    /// Tier C: ICGN order-0 converges on the real DIC test pair. No golden
    /// values exist for order-0 (new in geopyv-dev, no Python/C++
    /// counterpart to compare against) -- this checks the solve behaves
    /// sanely: converges, meets the quality tolerance, has a 2-element `p`,
    /// recovers a displacement close to order-1's `p[0:2]` (translation
    /// should dominate for this well-matched, near-rigid pair), and reports
    /// an `eta_omitted` (the K=2 linear-omitted-mode diagnostic).
    #[test]
    fn test_solve_icgn_order0_real_pair() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 0,
        ).unwrap();
        assert_eq!(subset.subset_order, 0);

        let result = subset.solve_icgn_result(None, 0.75, 1e-3, 50, Texture::Deformable).unwrap();

        assert!(result.converged, "ICGN order-0 did not converge");
        assert!(result.quality_ok, "subset should meet quality tolerance (c_zncc > 0.75)");
        assert_eq!(result.warp.len(), 2, "order-0 p should have 2 elements");
        assert!(
            (result.warp[0] - 0.034043).abs() < 1e-2,
            "p[0] = {} (expected close to order-1's ~0.034043)", result.warp[0]
        );
        assert!(
            (result.warp[1] - 0.035697).abs() < 1e-2,
            "p[1] = {} (expected close to order-1's ~0.035697)", result.warp[1]
        );
        assert!(result.eta_omitted.is_some(), "order-0 should report eta_omitted");
    }

    /// Tier C: ICGN order-1 converges on the real DIC test pair.
    ///
    /// Golden values (x-first coordinate convention) — computed from
    /// geopyv_dev, which differs from `geopyv` by the one-pixel B-spline
    /// prefilter fix in `image.rs::build_kernel` (see its doc comment) and by
    /// the spline gradient taken at the query point (`image.rs::qt_dpoly`,
    /// 2026-11-04; before: at the pixel corner below, sssig 430204.02,
    /// p ≈ [0.034043, 0.035697]):
    ///   iterations = 3
    ///   ZNCC ≈ 0.9999869  (Tier C: rtol = 1e-5)
    ///   p ≈ [0.033856, 0.035395, 1.1e-4, -3.2e-5, 1.3e-5, -4.8e-5]
    #[test]
    fn test_solve_icgn_order1_golden() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 1,
        ).unwrap();

        // Verify reference quantities match golden values (x-first coordinate convention)
        assert_eq!(subset.n_px(), 1961, "n_px mismatch");
        assert!(
            (subset.f_m.unwrap() - 72.4611033781).abs() < 1e-4,
            "f_m = {:?}", subset.f_m
        );
        assert!(
            (subset.delta_f - 3166.8112575921).abs() < 0.01,
            "delta_f = {}", subset.delta_f
        );
        assert!(
            (subset.sssig - 436905.2584947199).abs() < 1.0,
            "sssig = {}", subset.sssig
        );

        // Solve
        let result = subset.solve_icgn_result(None, 0.75, 1e-3, 50, Texture::Deformable).unwrap();

        // Tier C: ZNCC ≈ 0.9999869, rtol = 1e-5
        assert!(result.converged, "ICGN did not converge");
        assert!(result.quality_ok, "subset should meet quality tolerance (c_zncc > 0.75)");
        assert!(
            (result.c_zncc - 0.9999869).abs() < 1e-4,
            "ZNCC = {} (expected ~0.9999869)", result.c_zncc
        );
        // Displacement: p[0] ≈ 0.033856, p[1] ≈ 0.035395
        assert!(
            (result.warp[0] - 0.033856).abs() < 1e-4,
            "p[0] = {} (expected ~0.033856)", result.warp[0]
        );
        assert!(
            (result.warp[1] - 0.035395).abs() < 1e-4,
            "p[1] = {} (expected ~0.035395)", result.warp[1]
        );
    }

    /// Tier C: FAGN order-1 converges on the real DIC test pair.
    ///
    /// Golden values (x-first coordinate convention) — computed from
    /// geopyv_dev with the one-pixel B-spline prefilter fix (see
    /// `image.rs::build_kernel`) and the spline gradient at the query point
    /// (`image.rs::qt_dpoly`, 2026-11-04; before: p ≈ [0.033595, 0.035016]):
    ///   iterations = 3, ZNCC ≈ 0.9999869
    ///   p ≈ [0.033917, 0.035200, 1.1e-4, -3.6e-5, 1.4e-5, -4.6e-5]
    #[test]
    fn test_solve_fagn_order1_golden() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 1,
        ).unwrap();

        let result = subset.solve_fagn_result(None, 0.75, 1e-3, 50, Texture::Deformable).unwrap();

        assert!(result.converged, "FAGN did not converge");
        assert!(result.quality_ok, "subset should meet quality tolerance (c_zncc > 0.75)");
        assert!(
            (result.c_zncc - 0.9999869).abs() < 1e-4,
            "ZNCC = {} (expected ~0.9999869)", result.c_zncc
        );
        assert!(
            (result.warp[0] - 0.033917).abs() < 1e-4,
            "p[0] = {} (expected ~0.033917)", result.warp[0]
        );
        assert!(
            (result.warp[1] - 0.035200).abs() < 1e-4,
            "p[1] = {} (expected ~0.035200)", result.warp[1]
        );
    }

    /// Tier C: ICGN order-2 converges on the real DIC test pair.
    #[test]
    fn test_solve_icgn_order2_golden() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 2,
        ).unwrap();

        let result = subset.solve_icgn_result(None, 0.75, 1e-3, 50, Texture::Deformable).unwrap();

        assert!(result.converged, "ICGN order-2 did not converge");
        assert!(result.quality_ok, "subset should meet quality tolerance (c_zncc > 0.75)");
        assert!(
            result.c_zncc > 0.999,
            "ZNCC = {} (expected > 0.999)", result.c_zncc
        );
    }

    /// Tier C: FAGN order-2 converges on the real DIC test pair.
    #[test]
    fn test_solve_fagn_order2_golden() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 2,
        ).unwrap();

        let result = subset.solve_fagn_result(None, 0.75, 1e-3, 50, Texture::Deformable).unwrap();

        assert!(result.converged, "FAGN order-2 did not converge");
        assert!(result.quality_ok, "subset should meet quality tolerance (c_zncc > 0.75)");
        assert!(
            result.c_zncc > 0.999,
            "ZNCC = {} (expected > 0.999)", result.c_zncc
        );
    }

    /// solved=false when tolerance is set above the actual ZNCC score.
    #[test]
    fn test_solved_false_below_tolerance() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 1,
        ).unwrap();

        // Set tolerance above 1.0 so no solve can ever pass.
        let result = subset.solve_icgn_result(None, 2.0, 1e-3, 50, Texture::Deformable).unwrap();

        assert!(!result.quality_ok, "quality_ok should be false when tolerance > max possible ZNCC");
    }

    /// `quality_ok` requires convergence, not just correlation: a subset
    /// that exhausts its iteration budget without converging must not
    /// report `quality_ok == true` even when its c_zncc clears a lenient
    /// tolerance. Regression test for the bug documented in
    /// `mds/rg_quality_gate_missing_convergence_check.md`.
    #[test]
    fn test_quality_ok_requires_convergence() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 1,
        ).unwrap();

        // Lenient tolerance (any positive correlation passes) but a single
        // iteration — nowhere near enough for `||Δp|| < max_norm` to hold.
        let result = subset.solve_icgn_result(None, 0.0, 1e-8, 1, Texture::Deformable).unwrap();

        assert!(!result.converged, "single-iteration solve should not have converged");
        assert!(
            !result.quality_ok,
            "quality_ok must be false when not converged, regardless of c_zncc ({})",
            result.c_zncc
        );
    }

    /// Fresh subsets report unsolved; the mutating `solve_icgn` stores a
    /// `SubsetSolution` and flips `solved()` to true.
    #[test]
    fn test_mutating_solve_icgn_sets_solved_and_solution() {
        let ref_path = test_image_path("ref.jpg");
        let tar_path = test_image_path("tar.jpg");
        if !ref_path.exists() || !tar_path.exists() {
            eprintln!("Skipping: test images not found");
            return;
        }

        use crate::image::Image;
        use crate::masks::LocalMask;
        let ref_img = Arc::new(Image::from_file(&ref_path, 20).unwrap());
        let tar_img = Arc::new(Image::from_file(&tar_path, 20).unwrap());

        let coord = [200.43, 200.76];
        let local_mask = LocalMask::circle(25).unwrap();
        let mut subset = Subset::new(
            coord, &local_mask, None,
            Arc::clone(&ref_img), Arc::clone(&tar_img), 1,
        ).unwrap();

        assert!(!subset.solved(), "freshly constructed subset must be unsolved");
        assert!(subset.solution().is_none());

        subset.solve_icgn(None, 0.75, 1e-3, 50, Texture::Deformable).unwrap();

        assert!(subset.solved(), "solved() must be true after solve_icgn");
        let sol = subset.solution().expect("solution must be Some after solve_icgn");
        assert_eq!(sol.coord, coord);
        assert!(
            (sol.result.c_zncc - 0.9999869).abs() < 1e-4,
            "ZNCC = {} (expected ~0.9999869)", sol.result.c_zncc
        );
    }

}

/// The warp vector convention, `[u, v, u_x, v_x, u_y, v_y, u_xx, v_xx, u_xy,
/// v_xy, u_yy, v_yy]`, in the subset's own warp and its inverse-compositional
/// update, with a different value in every slot.
#[cfg(test)]
mod warp_convention_tests {
    use super::*;
    use crate::particle::warp_convention_tests::{quad_warp, Q};

    fn points() -> Array2<f64> {
        Array2::from_shape_vec((4, 2), vec![13.0, 7.0, 4.0, 15.0, 9.5, 9.5, 16.0, 2.0]).unwrap()
    }

    #[test]
    fn apply_warp_every_slot() {
        let c = [10.0, 10.0];
        let x = points();
        for order in [1usize, 2] {
            let p: Vec<f64> = if order == 1 { Q[..6].to_vec() } else { Q.to_vec() };
            let g = apply_warp(c, &p, &x);
            for i in 0..x.nrows() {
                let (dx, dy) = (x[[i, 0]] - c[0], x[[i, 1]] - c[1]);
                let mut want = quad_warp(dx, dy);
                if order == 1 {
                    want[0] = Q[0] + Q[2] * dx + Q[4] * dy;
                    want[1] = Q[1] + Q[3] * dx + Q[5] * dy;
                }
                assert!((g[[i, 0]] - x[[i, 0]] - want[0]).abs() < 1e-12, "order {order} u");
                assert!((g[[i, 1]] - x[[i, 1]] - want[1]).abs() < 1e-12, "order {order} v");
            }
        }
    }

    #[test]
    fn steepest_descent_columns_are_warp_derivatives() {
        // Column k of the steepest-descent image is grad(f) . d(warp)/d(p_k).
        let c = [10.0, 10.0];
        let x = points();
        let grad = Array2::from_shape_vec((4, 2), vec![0.3, -0.7, 1.1, 0.2, -0.4, 0.9, 0.6, 0.5]).unwrap();
        let sdi = steepest_descent(c, &x, &grad, 2);
        let h = 1e-6;
        let p0 = Q.to_vec();
        for k in 0..12 {
            let mut pp = p0.clone();
            pp[k] += h;
            let (gp, g0) = (apply_warp(c, &pp, &x), apply_warp(c, &p0, &x));
            for i in 0..x.nrows() {
                let d = [(gp[[i, 0]] - g0[[i, 0]]) / h, (gp[[i, 1]] - g0[[i, 1]]) / h];
                let want = grad[[i, 0]] * d[0] + grad[[i, 1]] * d[1];
                assert!((sdi[[i, k]] - want).abs() < 1e-6, "column {k}: {} vs {want}", sdi[[i, k]]);
            }
        }
    }

    #[test]
    fn compose_zero_update_is_identity() {
        for p in [Q[..6].to_vec(), Q.to_vec()] {
            let q = compose_icgn(&p, &vec![0.0; p.len()]);
            for k in 0..p.len() {
                assert!((q[k] - p[k]).abs() < 1e-14, "slot {k}");
            }
        }
    }

    #[test]
    fn compose_order1_undoes_the_update() {
        // W_new = W_old W_delta^-1, so applying delta then W_new is W_old.
        let c = [10.0, 10.0];
        let x = points();
        let p = Q[..6].to_vec();
        let dp = vec![0.05, -0.02, 0.004, -0.006, 0.003, 0.008];
        let p_new = compose_icgn(&p, &dp);
        let via = apply_warp(c, &p_new, &apply_warp(c, &dp, &x));
        let direct = apply_warp(c, &p, &x);
        for i in 0..x.nrows() {
            for j in 0..2 {
                assert!((via[[i, j]] - direct[[i, j]]).abs() < 1e-12, "point {i} coord {j}");
            }
        }
    }

    #[test]
    fn compose_order2_inverse_is_second_order() {
        // compose(0, dp) is the inverse of dp. Both warps are quadratic, so
        // applying dp and then its inverse leaves only third-order terms: the
        // round-trip error must fall about 8 times when the distance halves.
        let c = [0.0, 0.0];
        let dp = vec![0.2, -0.1, 0.02, 0.05, -0.03, 0.01, 0.002, -0.001, 0.0015, 0.001, -0.002, 0.0012];
        let inv = compose_icgn(&vec![0.0; 12], &dp);
        let err = |r: f64| {
            let x = Array2::from_shape_vec((1, 2), vec![0.6 * r, -0.8 * r]).unwrap();
            let back = apply_warp(c, &inv, &apply_warp(c, &dp, &x));
            (back[[0, 0]] - x[[0, 0]]).hypot(back[[0, 1]] - x[[0, 1]])
        };
        for r in [8.0, 4.0, 2.0] {
            let ratio = err(r) / err(r / 2.0);
            assert!(ratio > 6.5, "error ratio {ratio} for r = {r} -> {}: not third order", r / 2.0);
        }
    }

    #[test]
    fn compose_order2_affine_parts_undo_the_update() {
        // With no quadratic terms the order-2 composition is exactly affine.
        let c = [10.0, 10.0];
        let x = points();
        let mut p = Q.to_vec();
        p[6..].fill(0.0);
        let dp = vec![0.05, -0.02, 0.004, -0.006, 0.003, 0.008, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p_new = compose_icgn(&p, &dp);
        let via = apply_warp(c, &p_new, &apply_warp(c, &dp, &x));
        let direct = apply_warp(c, &p, &x);
        for i in 0..x.nrows() {
            for j in 0..2 {
                assert!((via[[i, j]] - direct[[i, j]]).abs() < 1e-12, "point {i} coord {j}");
            }
        }
    }
}
