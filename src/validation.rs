//! DIC validation: compare a solved field against the displacement a
//! [`Speckle`] applied.
//!
//! The comparison is made like for like: each measured particle gets a
//! "true" twin whose increments are the Speckle's exact displacement over the
//! same image pairs (same reference images), so both go through the same
//! strain code and any difference is DIC error alone.

use std::sync::Arc;

use ndarray::{Array1, Array2, Array3, Array4};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    displacement::Displacements,
    field::{FieldQuantity, FieldSolution, QuantitySpec},
    particle::{ParticleSolution, StrainMeasure},
    speckle::Speckle,
    Error,
};

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// What each image's values are measured from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Basis {
    /// From image 0.
    Total,
    /// From the previous image.
    Step,
}

impl Basis {
    pub const ALL: [Self; 2] = [Self::Total, Self::Step];

    pub fn name(self) -> &'static str {
        match self {
            Self::Total => "total",
            Self::Step => "step",
        }
    }
}

impl std::str::FromStr for Basis {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::ALL.into_iter().find(|b| b.name() == s).ok_or_else(|| {
            Error::InvalidInput(format!("basis must be 'total' or 'step', got {s:?}"))
        })
    }
}

/// How [`Validation::error`] summarises the particles' errors in one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Statistic {
    /// Standard deviation (population).
    Std,
    Mean,
    /// Root mean square.
    Rms,
}

impl Statistic {
    pub const ALL: [Self; 3] = [Self::Std, Self::Mean, Self::Rms];

    pub fn name(self) -> &'static str {
        match self {
            Self::Std => "std",
            Self::Mean => "mean",
            Self::Rms => "rms",
        }
    }

    fn of(self, x: &[f64]) -> f64 {
        if x.is_empty() {
            return f64::NAN;
        }
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        match self {
            Self::Mean => mean,
            Self::Std => (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt(),
            Self::Rms => (x.iter().map(|v| v * v).sum::<f64>() / n).sqrt(),
        }
    }
}

impl std::str::FromStr for Statistic {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::ALL.into_iter().find(|t| t.name() == s).ok_or_else(|| {
            Error::InvalidInput(format!("statistic must be 'std', 'mean' or 'rms', got {s:?}"))
        })
    }
}

/// A quantity Validation compares: a field quantity or the rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationQuantity {
    Field(FieldQuantity),
    /// Rigid rotation of the material, deg (anticlockwise in image axes).
    Rotation,
}

impl ValidationQuantity {
    pub const NAMES: [&'static str; 9] = [
        "u", "v", "displacement_magnitude", "eps_xx", "eps_yy", "eps_xy", "eps_vol", "gamma_max", "rotation",
    ];
}

impl std::str::FromStr for ValidationQuantity {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        if !Self::NAMES.contains(&s) {
            return Err(Error::InvalidInput(format!("quantity must be one of {:?}, got {s:?}", Self::NAMES)));
        }
        if s == "rotation" {
            return Ok(Self::Rotation);
        }
        Ok(Self::Field(s.parse()?))
    }
}

// ---------------------------------------------------------------------------
// Solution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSolution {
    pub basis: Basis,
    pub exclude_worst: usize,
    /// Each measured particle's true twin (see the module docs).
    pub truth: Vec<Arc<ParticleSolution>>,
    /// `(n_images, n_particles)`: whether the particle counts in that
    /// image's statistic (`exclude_worst` drops the rest).
    pub kept: Array2<bool>,
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

pub struct Validation {
    speckle: Arc<Speckle>,
    field: FieldSolution,
    label: Option<String>,
    solution: Option<ValidationSolution>,
}

/// `[F11, F12, F21, F22]` row → `F_a F_b⁻¹`.
fn relative(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let det = b[0] * b[3] - b[1] * b[2];
    let inv = [b[3] / det, -b[1] / det, -b[2] / det, b[0] / det];
    [
        a[0] * inv[0] + a[1] * inv[2],
        a[0] * inv[1] + a[1] * inv[3],
        a[2] * inv[0] + a[3] * inv[2],
        a[2] * inv[1] + a[3] * inv[3],
    ]
}

fn row4(f: &Array2<f64>, k: usize) -> [f64; 4] {
    [f[[k, 0]], f[[k, 1]], f[[k, 2]], f[[k, 3]]]
}

/// The image each row of a `basis` series is measured from.
fn base_row(basis: Basis, k: usize) -> usize {
    match basis {
        Basis::Total => 0,
        Basis::Step => k.saturating_sub(1),
    }
}

impl Validation {
    /// Errors if the field was calibrated (the Speckle's truth is in
    /// pixels) or does not have one image per Speckle image.
    pub fn new(speckle: Arc<Speckle>, field: FieldSolution, label: Option<String>) -> Result<Self, Error> {
        if field.calibrated {
            return Err(Error::InvalidInput(
                "the field is calibrated, but the Speckle's displacement is in pixels: solve the Field without calibration".into(),
            ));
        }
        if field.inc_no() != speckle.image_no {
            return Err(Error::InvalidInput(format!(
                "the field has {} images but the Speckle has {}", field.inc_no(), speckle.image_no
            )));
        }
        Ok(Self { speckle, field, label, solution: None })
    }

    pub fn label(&self) -> Option<&str> { self.label.as_deref() }
    pub fn speckle(&self) -> &Arc<Speckle> { &self.speckle }
    pub fn field(&self) -> &FieldSolution { &self.field }
    pub fn n_images(&self) -> usize { self.field.inc_no() }
    pub fn n_particles(&self) -> usize { self.field.particles.len() }
    pub fn solution(&self) -> Option<&ValidationSolution> { self.solution.as_ref() }

    fn solved(&self) -> Result<&ValidationSolution, Error> {
        self.solution.as_ref().ok_or_else(|| Error::NotSolved("Validation".into()))
    }

    /// Build the true twins and, in each image, drop the `exclude_worst`
    /// particles with the largest displacement error in `basis`.
    pub fn solve(&mut self, basis: Basis, exclude_worst: usize) -> Result<(), Error> {
        let n_p = self.n_particles();
        if exclude_worst > 0 && exclude_worst >= n_p {
            return Err(Error::InvalidInput(format!(
                "exclude_worst ({exclude_worst}) must be less than the number of particles ({n_p})"
            )));
        }
        let truth = self.truth()?;
        let n = self.n_images();
        let mut kept = Array2::from_elem((n, n_p), true);
        self.solution = Some(ValidationSolution { basis, exclude_worst, truth, kept: kept.clone() });
        if exclude_worst > 0 {
            let err = self.errors(ValidationQuantity::Field(FieldQuantity::R), StrainMeasure::True)?;
            for k in 1..n {
                let mut order: Vec<usize> = (0..n_p).collect();
                order.sort_by(|&a, &b| err[[b, k]].partial_cmp(&err[[a, k]]).unwrap_or(std::cmp::Ordering::Equal));
                for &j in &order[..exclude_worst] {
                    kept[[k, j]] = false;
                }
            }
            self.solution.as_mut().unwrap().kept = kept;
        }
        Ok(())
    }

    /// Each particle's twin: the Speckle's displacement over the particle's
    /// own image pairs, measured from its own reference images.
    fn truth(&self) -> Result<Vec<Arc<ParticleSolution>>, Error> {
        let n = self.n_images();
        let x0 = Array2::from_shape_fn((self.n_particles(), 2), |(j, c)| self.field.particles[j].coordinate_0[c]);
        let applied: Vec<Displacements> = (0..n)
            .map(|i| self.speckle.displacements(i, x0.view()))
            .collect::<Result<_, _>>()?;
        Ok(self.field.particles
            .par_iter()
            .enumerate()
            .map(|(j, p)| {
                let f = |i: usize| {
                    let g = &applied[i].gradients;
                    [1.0 + g[[j, 0, 0]], g[[j, 0, 1]], g[[j, 1, 0]], 1.0 + g[[j, 1, 1]]]
                };
                let mut inc = Displacements::zeros(n, 1);
                for (k, r) in p.reference_rows().into_iter().enumerate().skip(1) {
                    for c in 0..2 {
                        inc.displacements[[k, c]] = applied[k].displacements[[j, c]] - applied[r].displacements[[j, c]];
                    }
                    let h = relative(f(k), f(r));
                    inc.gradients[[k, 0, 0]] = h[0] - 1.0;
                    inc.gradients[[k, 0, 1]] = h[1];
                    inc.gradients[[k, 1, 0]] = h[2];
                    inc.gradients[[k, 1, 1]] = h[3] - 1.0;
                }
                Arc::new(ParticleSolution { displacement_increments: inc, ..(**p).clone() })
            })
            .collect())
    }

    fn particles(&self, truth: bool) -> Result<&[Arc<ParticleSolution>], Error> {
        let sol = self.solved()?;
        Ok(if truth { &sol.truth } else { &self.field.particles })
    }

    /// Displacements `(n_particles, n_images, 2)` in the solve's basis.
    pub fn displacements(&self, truth: bool) -> Result<Array3<f64>, Error> {
        let basis = self.solved()?.basis;
        let per: Vec<Array2<f64>> = self.particles(truth)?.par_iter().map(|p| p.displacements()).collect();
        Ok(Array3::from_shape_fn((per.len(), self.n_images(), 2), |(j, k, c)| {
            per[j][[k, c]] - per[j][[base_row(basis, k), c]]
        }))
    }

    /// Displacement gradients `(n_particles, n_images, 2, 2)` in the solve's
    /// basis: `F_k F_b⁻¹ − I`, `b` image 0 or the previous image.
    pub fn displacement_gradients(&self, truth: bool) -> Result<Array4<f64>, Error> {
        let basis = self.solved()?.basis;
        let per: Vec<Array2<f64>> = self.particles(truth)?.par_iter().map(|p| p.deformation_gradients()).collect();
        let n = self.n_images();
        let mut out = Array4::<f64>::zeros((per.len(), n, 2, 2));
        for (j, f) in per.iter().enumerate() {
            for k in 0..n {
                let h = relative(row4(f, k), row4(f, base_row(basis, k)));
                out[[j, k, 0, 0]] = h[0] - 1.0;
                out[[j, k, 0, 1]] = h[1];
                out[[j, k, 1, 0]] = h[2];
                out[[j, k, 1, 1]] = h[3] - 1.0;
            }
        }
        Ok(out)
    }

    /// Measured positions `(n_particles, n_images, 2)`.
    pub fn positions(&self) -> Array3<f64> {
        self.field.positions()
    }

    /// `q` in `measure` and the solve's basis, `(n_particles, n_images)`
    /// (0 in image 0).
    pub fn values(&self, q: ValidationQuantity, measure: StrainMeasure, truth: bool) -> Result<Array2<f64>, Error> {
        let basis = self.solved()?.basis;
        let n = self.n_images();
        let rows: Vec<Array1<f64>> = self.particles(truth)?
            .par_iter()
            .map(|p| -> Result<Array1<f64>, Error> {
                match q {
                    ValidationQuantity::Rotation => {
                        let f = p.deformation_gradients();
                        let theta = |k: usize| (f[[k, 2]] - f[[k, 1]]).atan2(f[[k, 0]] + f[[k, 3]]);
                        Ok((0..n).map(|k| (theta(k) - theta(base_row(basis, k))).to_degrees()).collect())
                    }
                    ValidationQuantity::Field(base) => {
                        let spec = QuantitySpec { base, accumulated: false, rate: false };
                        match basis {
                            Basis::Total => Ok(p.history_values(spec, measure, None)?.1),
                            Basis::Step => {
                                let s = p.step_values(spec, measure, None)?;
                                Ok(std::iter::once(0.0).chain(s.iter().copied()).collect())
                            }
                        }
                    }
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Array2::from_shape_fn((rows.len(), n), |(j, k)| rows[j][k]))
    }

    /// Measured minus true, `(n_particles, n_images)`. For
    /// `displacement_magnitude`, the size of the displacement error vector.
    pub fn errors(&self, q: ValidationQuantity, measure: StrainMeasure) -> Result<Array2<f64>, Error> {
        if q == ValidationQuantity::Field(FieldQuantity::R) {
            let (m, t) = (self.displacements(false)?, self.displacements(true)?);
            return Ok(Array2::from_shape_fn((m.shape()[0], m.shape()[1]), |(j, k)| {
                (m[[j, k, 0]] - t[[j, k, 0]]).hypot(m[[j, k, 1]] - t[[j, k, 1]])
            }));
        }
        Ok(self.values(q, measure, false)? - self.values(q, measure, true)?)
    }

    /// `statistic` of the error over the kept particles, per image `(n_images,)`.
    pub fn error(&self, q: ValidationQuantity, statistic: Statistic, measure: StrainMeasure) -> Result<Array1<f64>, Error> {
        let kept = &self.solved()?.kept;
        let err = self.errors(q, measure)?;
        Ok((0..self.n_images())
            .map(|k| {
                let x: Vec<f64> = (0..self.n_particles()).filter(|&j| kept[[k, j]]).map(|j| err[[j, k]]).collect();
                statistic.of(&x)
            })
            .collect())
    }

    /// Every particle's error in image `image_index`, `(n_particles,)`.
    pub fn error_map(&self, q: ValidationQuantity, measure: StrainMeasure, image_index: usize) -> Result<Array1<f64>, Error> {
        if image_index >= self.n_images() {
            return Err(Error::InvalidInput(format!(
                "image_index {image_index} out of range ({} images)", self.n_images()
            )));
        }
        Ok(self.errors(q, measure)?.column(image_index).to_owned())
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speckle::{Progression, ScaleType, WarpMode};

    fn speckle(comp: [f64; 12], mode: WarpMode, image_no: usize) -> Speckle {
        Speckle::new(
            "/tmp".into(), "vs".into(), ".png".into(), (200, 200), 1.0, 10,
            Progression::Deformation, comp, [100.0, 100.0], 0.0, 0.0, mode,
            image_no, ScaleType::Lin,
        ).unwrap()
    }

    fn particle(x: [f64; 2], warps: Array2<f64>, register: Vec<usize>) -> ParticleSolution {
        ParticleSolution {
            coordinate_0: x,
            volume_0: 1.0,
            displacement_increments: Displacements::from_warps(warps.view()),
            reference_update_register: register,
            track: true,
            image_0_path: None,
            calibrated: false,
            calibration: None,
            config: None,
            time: None,
        }
    }

    fn field(particles: Vec<ParticleSolution>) -> FieldSolution {
        let n = particles[0].inc_no();
        let init = Array2::from_shape_fn((particles.len(), 2), |(j, c)| particles[j].coordinate_0[c]);
        FieldSolution {
            particles: particles.into_iter().map(Arc::new).collect(),
            initial_coordinates: init,
            vol_totals: Array1::ones(n),
            reference_update_register: vec![],
            image_0_path: None,
            calibrated: false,
            calibration: None,
            depth: 1.0,
            track: true,
            region: None,
            time: None,
            boundary_positions: None,
            exclusion_positions: vec![],
        }
    }

    /// A field measured perfectly: the twins of itself, so every error is 0.
    fn perfect(s: &Speckle, xs: &[[f64; 2]], register: Vec<usize>) -> FieldSolution {
        let v = Validation { speckle: Arc::new(s.clone()), field: field(xs.iter().map(|&x| {
            particle(x, Array2::zeros((s.image_no, 6)), register.clone())
        }).collect()), label: None, solution: None };
        let truth = v.truth().unwrap();
        field(truth.iter().map(|p| (**p).clone()).collect())
    }

    const QUANTITIES: [&str; 9] = ValidationQuantity::NAMES;

    #[test]
    fn perfect_field_has_zero_error_everywhere() {
        // stretch + shear, measured sequentially and leapfrog with a
        // reference update: every quantity, measure, basis and statistic is 0
        let mut comp = [0.0; 12];
        comp[0] = 2.0;
        comp[2] = 0.1;
        comp[4] = 0.05;
        comp[5] = -0.04;
        let s = speckle(comp, WarpMode::None, 5);
        let xs = [[80.0, 90.0], [120.0, 100.0], [100.0, 130.0], [60.0, 140.0]];
        for register in [vec![], vec![0, 1, 2, 3], vec![2]] {
            let mut v = Validation::new(Arc::new(s.clone()), perfect(&s, &xs, register), None).unwrap();
            for basis in Basis::ALL {
                v.solve(basis, 0).unwrap();
                for q in QUANTITIES {
                    for m in StrainMeasure::ALL {
                        for st in Statistic::ALL {
                            let e = v.error(q.parse().unwrap(), st, m).unwrap();
                            assert!(e.iter().all(|x| x.abs() < 1e-12), "{q} {m:?} {basis:?} {st:?}: {e}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn truth_follows_the_reference_images() {
        // leapfrog (no updates) vs sequential: the twins' totals agree, and
        // the true measure's u_x accumulates ln(1 + increment) along the pairs
        let mut comp = [0.0; 12];
        comp[2] = 0.3;
        let s = speckle(comp, WarpMode::None, 4);
        let lf = perfect(&s, &[[100.0, 100.0]], vec![]);
        let sq = perfect(&s, &[[100.0, 100.0]], vec![0, 1, 2]);
        for f in [&lf, &sq] {
            let mut v = Validation::new(Arc::new(s.clone()), f.clone(), None).unwrap();
            v.solve(Basis::Total, 0).unwrap();
            let h = v.displacement_gradients(true).unwrap();
            for k in 0..4 {
                assert!((h[[0, k, 0, 0]] - 0.1 * k as f64).abs() < 1e-12);
            }
        }
        let d = &sq.particles[0].displacement_increments.gradients;
        assert!((d[[2, 0, 0]] - (1.2 / 1.1 - 1.0)).abs() < 1e-12, "sequential increment is relative to image 1");
        let d = &lf.particles[0].displacement_increments.gradients;
        assert!((d[[2, 0, 0]] - 0.2).abs() < 1e-12, "leapfrog increment is relative to image 0");
    }

    #[test]
    fn step_basis_is_from_the_previous_image() {
        let mut comp = [0.0; 12];
        comp[0] = 3.0;
        let s = speckle(comp, WarpMode::None, 4);
        let f = field(vec![particle([100.0, 100.0], Array2::zeros((4, 6)), vec![])]);
        let mut v = Validation::new(Arc::new(s), f, None).unwrap();
        v.solve(Basis::Step, 0).unwrap();
        let u = v.values("u".parse().unwrap(), StrainMeasure::True, true).unwrap();
        assert_eq!(u.row(0).to_vec(), vec![0.0, 1.0, 1.0, 1.0]);
        // measured nothing: the error is minus the truth
        let e = v.error("u".parse().unwrap(), Statistic::Mean, StrainMeasure::True).unwrap();
        assert!((e[2] + 1.0).abs() < 1e-12);
        v.solve(Basis::Total, 0).unwrap();
        let e = v.error("displacement_magnitude".parse().unwrap(), Statistic::Rms, StrainMeasure::True).unwrap();
        assert!((e[3] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn rotation_is_in_degrees() {
        let mut comp = [0.0; 12];
        comp[0] = 0.3_f64.to_radians() * 3.0;
        let s = speckle(comp, WarpMode::Rotation, 4);
        let f = perfect(&s, &[[120.0, 80.0]], vec![]);
        let mut v = Validation::new(Arc::new(s), f, None).unwrap();
        v.solve(Basis::Step, 0).unwrap();
        let r = v.values(ValidationQuantity::Rotation, StrainMeasure::True, true).unwrap();
        for k in 1..4 {
            assert!((r[[0, k]] - 0.3).abs() < 1e-9, "{}", r[[0, k]]);
        }
    }

    #[test]
    fn exclude_worst_drops_each_images_worst() {
        let mut comp = [0.0; 12];
        comp[0] = 3.0;
        let s = speckle(comp, WarpMode::None, 3);
        let mut ps: Vec<ParticleSolution> = (0..4).map(|j| {
            particle([100.0 + j as f64, 100.0], Array2::zeros((3, 6)), vec![])
        }).collect();
        // perfect except particle 1 in image 1 and particle 3 in image 2
        let truth = |k: usize| 1.5 * k as f64;
        for (j, p) in ps.iter_mut().enumerate() {
            for k in 1..3 {
                let bad = (j == 1 && k == 1) || (j == 3 && k == 2);
                p.displacement_increments.displacements[[k, 0]] = truth(k) + if bad { 5.0 } else { 0.0 };
            }
        }
        let mut v = Validation::new(Arc::new(s), field(ps), None).unwrap();
        v.solve(Basis::Total, 1).unwrap();
        let kept = &v.solution().unwrap().kept;
        assert!(!kept[[1, 1]] && !kept[[2, 3]]);
        assert_eq!(kept.iter().filter(|k| !**k).count(), 2);
        let e = v.error("u".parse().unwrap(), Statistic::Rms, StrainMeasure::True).unwrap();
        assert!(e.iter().all(|x| x.abs() < 1e-12), "{e}");
        assert!(v.solve(Basis::Total, 4).is_err());
    }

    #[test]
    fn rejects_mismatched_field() {
        let s = speckle([0.0; 12], WarpMode::None, 4);
        let f = field(vec![particle([100.0, 100.0], Array2::zeros((3, 6)), vec![])]);
        assert!(Validation::new(Arc::new(s.clone()), f, None).is_err());
        let mut f = field(vec![particle([100.0, 100.0], Array2::zeros((4, 6)), vec![])]);
        f.calibrated = true;
        assert!(Validation::new(Arc::new(s.clone()), f, None).is_err());
        let f = field(vec![particle([100.0, 100.0], Array2::zeros((4, 6)), vec![])]);
        let v = Validation::new(Arc::new(s), f, None).unwrap();
        assert!(v.displacements(true).is_err(), "not solved");
        assert!("jacobian".parse::<ValidationQuantity>().is_err());
        assert!("median".parse::<Statistic>().is_err());
    }

    #[test]
    fn nominal_values_per_deformation() {
        let mut comp = [0.0; 12];
        comp[4] = 0.2;
        let s = speckle(comp, WarpMode::ShearBand { option: crate::speckle::ShearBandOption::Sin, width: 20.0 }, 3);
        let (v, label) = s.nominal_values();
        assert_eq!(v, vec![0.0, 0.1, 0.2]);
        assert!(label.contains("shear strain"));
        let mut comp = [0.0; 12];
        comp[0] = 3.0;
        comp[1] = 4.0;
        let (v, label) = speckle(comp, WarpMode::None, 3).nominal_values();
        assert_eq!(v, vec![0.0, 2.5, 5.0]);
        assert!(label.contains("px"));
        comp[3] = -0.02;
        assert_eq!(speckle(comp, WarpMode::None, 3).nominal_values().0, vec![0.0, 0.01, 0.02]);
        let mut comp = [0.0; 12];
        comp[0] = 1.0_f64.to_radians();
        let (v, _) = speckle(comp, WarpMode::Rotation, 3).nominal_values();
        assert!((v[2] - 1.0).abs() < 1e-12);
        let mut s = speckle([0.0; 12], WarpMode::None, 3);
        s.progression = Progression::Noise;
        s.noise_pos = 0.5;
        let (v, label) = s.nominal_values();
        assert_eq!(v, vec![0.0, 0.25, 0.5]);
        assert!(label.starts_with("Position"));
        s.noise_int = 0.02;
        let (v, label) = s.nominal_values();
        assert_eq!(v, vec![0.0, 0.01, 0.02]);
        assert!(label.contains("position noise also applied"));
    }
}
