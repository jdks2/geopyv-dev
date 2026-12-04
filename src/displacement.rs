//! The displacement of points together with its gradients, and the one
//! conversion to and from the solver's warp vector.
//!
//! The IC-GN solver works on a single vector, the *warp*
//! `[u, v, du/dx, dv/dx, du/dy, dv/dy, d2u/dx2, d2v/dx2, d2u/dxdy, d2v/dxdy,
//! d2u/dy2, d2v/dy2]` (2, 6 or 12 terms). Everything outside the solver stores
//! the same information split by meaning:
//!
//! - displacement `[u, v]`;
//! - displacement gradient `G[i][j] = du_i/dx_j` (so `G[0][1]` = du/dy);
//! - displacement second gradient `H[i][j][k] = d2u_i/dx_j dx_k`, symmetric in
//!   `j, k`, or `None` when only the first order was measured.
//!
//! The warp slot order (dv/dx before du/dy) is decoded only here.

use ndarray::{Array2, Array3, Array4, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

/// `(i, j)` of the gradient term in warp slots 2..6.
const GRADIENT_SLOTS: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
/// `(i, j, k)` of the second-gradient term in warp slots 6..12 (`j <= k`).
const SECOND_GRADIENT_SLOTS: [(usize, usize, usize); 6] =
    [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)];

/// Displacement, gradient and (order 2) second gradient at one point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointDisplacement {
    pub displacement: [f64; 2],
    pub gradient: [[f64; 2]; 2],
    pub second_gradient: Option<[[[f64; 2]; 2]; 2]>,
}

impl PointDisplacement {
    /// Zero displacement; with a (zero) second gradient when `order == 2`.
    pub fn zeros(order: u8) -> Self {
        PointDisplacement {
            displacement: [0.0; 2],
            gradient: [[0.0; 2]; 2],
            second_gradient: (order == 2).then_some([[[0.0; 2]; 2]; 2]),
        }
    }

    /// Split a warp vector (2, 6 or 12 terms; missing terms are zero). The
    /// second gradient is kept when the warp has 12 terms.
    pub fn from_warp(warp: ArrayView1<f64>) -> Self {
        let q = |k: usize| if k < warp.len() { warp[k] } else { 0.0 };
        let mut gradient = [[0.0; 2]; 2];
        for (s, &(i, j)) in GRADIENT_SLOTS.iter().enumerate() {
            gradient[i][j] = q(2 + s);
        }
        let second_gradient = (warp.len() >= 12).then(|| {
            let mut h = [[[0.0; 2]; 2]; 2];
            for (s, &(i, j, k)) in SECOND_GRADIENT_SLOTS.iter().enumerate() {
                h[i][j][k] = q(6 + s);
                h[i][k][j] = q(6 + s);
            }
            h
        });
        PointDisplacement { displacement: [q(0), q(1)], gradient, second_gradient }
    }

    /// The warp vector of `len` terms (6 or 12; a missing second gradient
    /// gives zeros).
    pub fn to_warp(&self, len: usize) -> Vec<f64> {
        let mut w = vec![0.0; len];
        w[0] = self.displacement[0];
        w[1] = self.displacement[1];
        for (s, &(i, j)) in GRADIENT_SLOTS.iter().enumerate() {
            if 2 + s < len {
                w[2 + s] = self.gradient[i][j];
            }
        }
        if let Some(h) = &self.second_gradient {
            for (s, &(i, j, k)) in SECOND_GRADIENT_SLOTS.iter().enumerate() {
                if 6 + s < len {
                    w[6 + s] = h[i][j][k];
                }
            }
        }
        w
    }
}

/// Displacement, gradient and (order 2) second gradient at `n` points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Displacements {
    /// `(n, 2)`: `[u, v]`.
    pub displacements: Array2<f64>,
    /// `(n, 2, 2)`: `[p, i, j] = du_i/dx_j`.
    pub gradients: Array3<f64>,
    /// `(n, 2, 2, 2)`: `[p, i, j, k] = d2u_i/dx_j dx_k`, or `None` (order 1).
    pub second_gradients: Option<Array4<f64>>,
}

impl Displacements {
    /// `n` points of zero displacement; with second gradients when `order == 2`.
    pub fn zeros(n: usize, order: u8) -> Self {
        Displacements {
            displacements: Array2::zeros((n, 2)),
            gradients: Array3::zeros((n, 2, 2)),
            second_gradients: (order == 2).then(|| Array4::zeros((n, 2, 2, 2))),
        }
    }

    pub fn len(&self) -> usize {
        self.displacements.nrows()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 1, or 2 when second gradients are held.
    pub fn order(&self) -> u8 {
        if self.second_gradients.is_some() { 2 } else { 1 }
    }

    /// Split a warp array `(n, 6 or 12)`; 12 columns keep the second gradient.
    pub fn from_warps(warps: ArrayView2<f64>) -> Self {
        let order = if warps.ncols() >= 12 { 2 } else { 1 };
        let mut out = Displacements::zeros(warps.nrows(), order);
        for (p, row) in warps.rows().into_iter().enumerate() {
            out.set(p, &PointDisplacement::from_warp(row));
        }
        out
    }

    /// The warp array `(n, 6 * order)`.
    pub fn to_warps(&self) -> Array2<f64> {
        let len = 6 * self.order() as usize;
        let mut w = Array2::zeros((self.len(), len));
        for p in 0..self.len() {
            for (k, v) in self.get(p).to_warp(len).into_iter().enumerate() {
                w[[p, k]] = v;
            }
        }
        w
    }

    /// Point `p`.
    pub fn get(&self, p: usize) -> PointDisplacement {
        let g = |i: usize, j: usize| self.gradients[[p, i, j]];
        PointDisplacement {
            displacement: [self.displacements[[p, 0]], self.displacements[[p, 1]]],
            gradient: [[g(0, 0), g(0, 1)], [g(1, 0), g(1, 1)]],
            second_gradient: self.second_gradients.as_ref().map(|h| {
                let mut out = [[[0.0; 2]; 2]; 2];
                for (i, a) in out.iter_mut().enumerate() {
                    for (j, b) in a.iter_mut().enumerate() {
                        for (k, c) in b.iter_mut().enumerate() {
                            *c = h[[p, i, j, k]];
                        }
                    }
                }
                out
            }),
        }
    }

    /// Store `d` at point `p`; its second gradient is dropped when this set
    /// holds none.
    pub fn set(&mut self, p: usize, d: &PointDisplacement) {
        for i in 0..2 {
            self.displacements[[p, i]] = d.displacement[i];
            for j in 0..2 {
                self.gradients[[p, i, j]] = d.gradient[i][j];
            }
        }
        if let Some(h) = self.second_gradients.as_mut() {
            let src = d.second_gradient.unwrap_or([[[0.0; 2]; 2]; 2]);
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        h[[p, i, j, k]] = src[i][j][k];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Each warp slot lands in the documented place, and back.
    #[test]
    fn warp_slots_follow_the_convention() {
        let w: Vec<f64> = (1..=12).map(|k| k as f64).collect();
        let d = PointDisplacement::from_warp(ArrayView1::from(&w));
        assert_eq!(d.displacement, [1.0, 2.0]);
        // slot 2 du/dx, 3 dv/dx, 4 du/dy, 5 dv/dy
        assert_eq!(d.gradient, [[3.0, 5.0], [4.0, 6.0]]);
        let h = d.second_gradient.unwrap();
        // 6 u_xx, 7 v_xx, 8 u_xy, 9 v_xy, 10 u_yy, 11 v_yy
        assert_eq!((h[0][0][0], h[1][0][0]), (7.0, 8.0));
        assert_eq!((h[0][0][1], h[0][1][0], h[1][0][1], h[1][1][0]), (9.0, 9.0, 10.0, 10.0));
        assert_eq!((h[0][1][1], h[1][1][1]), (11.0, 12.0));
        assert_eq!(d.to_warp(12), w);
    }

    #[test]
    fn order_one_has_no_second_gradient() {
        let w = array![0.5, -0.5, 0.01, 0.02, 0.03, 0.04];
        let d = PointDisplacement::from_warp(w.view());
        assert!(d.second_gradient.is_none());
        assert_eq!(d.to_warp(6), w.to_vec());
        assert_eq!(d.to_warp(12)[6..], [0.0; 6]);
    }

    #[test]
    fn arrays_round_trip() {
        let w = Array2::from_shape_fn((3, 12), |(p, k)| (p * 12 + k) as f64 * 0.1);
        let d = Displacements::from_warps(w.view());
        assert_eq!(d.order(), 2);
        assert_eq!(d.to_warps(), w);
        let w6 = w.slice(ndarray::s![.., 0..6]).to_owned();
        let d6 = Displacements::from_warps(w6.view());
        assert_eq!(d6.order(), 1);
        assert_eq!(d6.to_warps(), w6);
        assert_eq!(d6.gradients[[2, 0, 1]], w6[[2, 4]]);
    }
}
