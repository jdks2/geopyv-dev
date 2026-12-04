//! Region descriptions: the boundary or an exclusion of a mesh, and how it
//! is tracked through a sequence.
//!
//! A [`Region`] is an immutable description in image px: its shape, how it is
//! tracked, whether its pixels are masked out of subsets, and (rigid regions)
//! the local mask of the subset that registers its motion. The positions it
//! takes in each image are worked out by [`crate::sequence`] (see
//! [`RegionTrack`]) and returned with the solution; the description itself is
//! never changed.
//!
//! Translates the geometry of `geopyv/geometry/region.py`; the tracking state
//! that class kept (history, counters, the frame index read from file names)
//! lives in the sequence instead.

use ndarray::{Array2, Array3, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

use crate::{masks::MaskShape, Error};

/// How a region's position is followed from image to image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tracking {
    /// Every vertex moves with the measured displacement: the region deforms.
    Flexible,
    /// The region translates and rotates as one body, registered by its own
    /// subset at its centre.
    Rigid,
    /// The region stays where it was given.
    Static,
    /// The position in every image is given.
    Defined,
}

impl Tracking {
    pub fn name(self) -> &'static str {
        match self {
            Tracking::Flexible => "flexible",
            Tracking::Rigid => "rigid",
            Tracking::Static => "static",
            Tracking::Defined => "defined",
        }
    }
}

impl std::str::FromStr for Tracking {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "flexible" => Ok(Tracking::Flexible),
            "rigid" => Ok(Tracking::Rigid),
            "static" => Ok(Tracking::Static),
            "defined" => Ok(Tracking::Defined),
            other => Err(Error::InvalidInput(format!(
                "tracking must be 'flexible', 'rigid', 'static' or 'defined', got {other:?}"
            ))),
        }
    }
}

/// The shape a region was described with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RegionShape {
    Circle { radius: f64, vertex_spacing: f64 },
    Path,
}

/// A region description (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Region {
    pub shape: RegionShape,
    pub tracking: Tracking,
    /// Mask the pixels outside the boundary (or inside the exclusion) out of
    /// every subset.
    pub region_mask_subsets: bool,
    /// Shape and size of the subset that registers a rigid region.
    pub tracking_mask: (MaskShape, usize),
    /// Centre `[x, y]` in the first image (rigid regions rotate about it).
    pub centre: [f64; 2],
    /// Vertices `(N, 2)` in the first image.
    pub positions: Array2<f64>,
    /// `Defined` regions: the vertices in every image, `(n_images, N, 2)`.
    pub defined_positions: Option<Array3<f64>>,
}

impl Region {
    /// A circle of vertices `vertex_spacing` px apart (at least 6). A rigid
    /// circle is registered by a circular subset of its own radius unless
    /// `tracking_mask` is given.
    pub fn circle(
        centre: [f64; 2],
        radius: f64,
        vertex_spacing: f64,
        tracking: Tracking,
        region_mask_subsets: bool,
        tracking_mask: Option<(MaskShape, usize)>,
    ) -> Result<Self, Error> {
        if radius <= 0.0 {
            return Err(Error::InvalidInput(format!("radius must be > 0, got {radius}")));
        }
        if vertex_spacing <= 0.0 {
            return Err(Error::InvalidInput(format!("vertex_spacing must be > 0, got {vertex_spacing}")));
        }
        if tracking == Tracking::Defined {
            return Err(Error::InvalidInput(
                "a circle cannot be 'defined': give a PathRegion with a polygon per image".into(),
            ));
        }
        let n = ((2.0 * std::f64::consts::PI * radius / vertex_spacing) as usize).max(6);
        let step = 2.0 * std::f64::consts::PI / n as f64;
        let positions = Array2::from_shape_fn((n, 2), |(i, j)| {
            let theta = step * i as f64;
            if j == 0 { radius * theta.cos() + centre[0] } else { radius * theta.sin() + centre[1] }
        });
        Ok(Region {
            shape: RegionShape::Circle { radius, vertex_spacing },
            tracking,
            region_mask_subsets,
            tracking_mask: tracking_mask.unwrap_or((MaskShape::Circle, radius.round().max(1.0) as usize)),
            centre,
            positions,
            defined_positions: None,
        })
    }

    /// A polygon of vertices `(N, 2)`; centre the vertices' mean unless given.
    /// A rigid path is registered by a circular subset of radius 25 unless
    /// `tracking_mask` is given.
    pub fn path(
        positions: Array2<f64>,
        centre: Option<[f64; 2]>,
        tracking: Tracking,
        region_mask_subsets: bool,
        tracking_mask: Option<(MaskShape, usize)>,
    ) -> Result<Self, Error> {
        if positions.nrows() < 3 || positions.ncols() != 2 {
            return Err(Error::InvalidInput(format!(
                "positions must be (N, 2) with N >= 3, got {:?}", positions.dim()
            )));
        }
        if tracking == Tracking::Defined {
            return Err(Error::InvalidInput(
                "a 'defined' region needs a polygon per image, positions (n_images, N, 2)".into(),
            ));
        }
        Ok(Region {
            shape: RegionShape::Path,
            tracking,
            region_mask_subsets,
            tracking_mask: tracking_mask.unwrap_or((MaskShape::Circle, 25)),
            centre: centre.unwrap_or_else(|| mean_point(positions.view())),
            positions,
            defined_positions: None,
        })
    }

    /// A polygon given in every image, `(n_images, N, 2)`.
    pub fn defined(positions: Array3<f64>, region_mask_subsets: bool) -> Result<Self, Error> {
        let (n_images, n, d) = positions.dim();
        if n_images < 1 || n < 3 || d != 2 {
            return Err(Error::InvalidInput(format!(
                "a 'defined' region needs positions (n_images, N, 2) with N >= 3, got {:?}",
                positions.dim()
            )));
        }
        let first = positions.index_axis(Axis(0), 0).to_owned();
        Ok(Region {
            shape: RegionShape::Path,
            tracking: Tracking::Defined,
            region_mask_subsets,
            tracking_mask: (MaskShape::Circle, 25),
            centre: mean_point(first.view()),
            positions: first,
            defined_positions: Some(positions),
        })
    }

    /// A static region over raw vertices that does not mask subsets (a plain
    /// array given where a region is expected).
    pub fn static_path(positions: Array2<f64>) -> Result<Self, Error> {
        Self::path(positions, None, Tracking::Static, false, None)
    }

    /// Number of vertices.
    pub fn n_vertices(&self) -> usize {
        self.positions.nrows()
    }
}

/// Mean of `(N, 2)` points.
pub(crate) fn mean_point(p: ArrayView2<f64>) -> [f64; 2] {
    [p.column(0).mean().unwrap_or(0.0), p.column(1).mean().unwrap_or(0.0)]
}

// ---------------------------------------------------------------------------
// Tracking state
// ---------------------------------------------------------------------------

/// A region's positions as a sequence finds them, image by image.
///
/// Image 0 holds the description's positions. A pair `f -> g` stores the
/// positions in image `g`, worked out from those in its reference image `f`;
/// an image no pair stored (a failed pair, or a rigid registration that did
/// not reach its correlation floor) carries the last stored positions
/// forward.
#[derive(Debug, Clone)]
pub struct RegionTrack {
    pub region: Region,
    positions: Vec<Option<Array2<f64>>>,
    centres: Vec<Option<[f64; 2]>>,
}

impl RegionTrack {
    pub fn new(region: Region, n_images: usize) -> Result<Self, Error> {
        if let Some(d) = &region.defined_positions {
            if d.len_of(Axis(0)) != n_images {
                return Err(Error::InvalidInput(format!(
                    "a 'defined' region gives {} polygons for {n_images} images",
                    d.len_of(Axis(0))
                )));
            }
        }
        let mut positions = vec![None; n_images.max(1)];
        let mut centres = vec![None; n_images.max(1)];
        positions[0] = Some(region.positions.clone());
        centres[0] = Some(region.centre);
        Ok(RegionTrack { region, positions, centres })
    }

    /// Vertices and centre in image `k`.
    pub fn at(&self, k: usize) -> (Array2<f64>, [f64; 2]) {
        if let Some(d) = &self.region.defined_positions {
            let p = d.index_axis(Axis(0), k).to_owned();
            let c = mean_point(p.view());
            return (p, c);
        }
        let j = (0..=k.min(self.positions.len() - 1)).rev().find(|&j| self.positions[j].is_some()).unwrap_or(0);
        (self.positions[j].clone().expect("found"), self.centres[j].expect("set with positions"))
    }

    /// Image `g`'s vertices from image `f`'s moved by per-vertex
    /// displacements `(N, 2)`; the centre moves by their mean.
    pub fn store_flexible(&mut self, f: usize, g: usize, disp: ArrayView2<f64>) -> Result<(), Error> {
        let (p, c) = self.at(f);
        if disp.dim() != p.dim() {
            return Err(Error::InvalidInput(format!(
                "flexible displacements must be {:?}, got {:?}", p.dim(), disp.dim()
            )));
        }
        let m = mean_point(disp);
        self.positions[g] = Some(&p + &disp);
        self.centres[g] = Some([c[0] + m[0], c[1] + m[1]]);
        Ok(())
    }

    /// Image `g`'s vertices from image `f`'s by the rigid motion of a
    /// registration warp at the centre: translation `[u, v]` and rotation
    /// `theta = (dv/dx - du/dy) / 2`.
    pub fn store_rigid(&mut self, f: usize, g: usize, displacement: [f64; 2], gradient: [[f64; 2]; 2]) {
        let (p, c) = self.at(f);
        let theta = (gradient[1][0] - gradient[0][1]) / 2.0;
        let (cs, sn) = (theta.cos(), theta.sin());
        let rot = [[cs, sn], [-sn, cs]];
        let moved = Array2::from_shape_fn(p.dim(), |(i, j)| {
            let (lx, ly) = (p[[i, 0]] - c[0], p[[i, 1]] - c[1]);
            c[j] + displacement[j] + rot[0][j] * lx + rot[1][j] * ly
        });
        self.positions[g] = Some(moved);
        self.centres[g] = Some([c[0] + displacement[0], c[1] + displacement[1]]);
    }

    /// The vertices in every image, `(n_images, N, 2)` (images no pair stored
    /// carry the last stored positions).
    pub fn all_positions(&self) -> Array3<f64> {
        let n_images = self.positions.len();
        let n = self.region.n_vertices();
        let mut out = Array3::zeros((n_images, n, 2));
        for k in 0..n_images {
            out.index_axis_mut(Axis(0), k).assign(&self.at(k).0);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn square() -> Array2<f64> {
        array![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
    }

    #[test]
    fn circle_has_at_least_six_vertices_at_the_spacing() {
        let r = Region::circle([10.0, 20.0], 5.0, 1.0, Tracking::Flexible, true, None).unwrap();
        assert_eq!(r.n_vertices(), (2.0 * std::f64::consts::PI * 5.0) as usize);
        assert_eq!(Region::circle([0.0, 0.0], 1.0, 10.0, Tracking::Static, true, None).unwrap().n_vertices(), 6);
        assert_eq!(r.tracking_mask, (MaskShape::Circle, 5));
        assert!(Region::circle([0.0, 0.0], 1.0, 1.0, Tracking::Defined, true, None).is_err());
    }

    #[test]
    fn path_centre_defaults_to_the_mean() {
        let r = Region::path(square(), None, Tracking::Static, false, None).unwrap();
        assert_eq!(r.centre, [2.0, 2.0]);
        assert!(Region::path(array![[0.0, 0.0], [1.0, 1.0]], None, Tracking::Static, false, None).is_err());
    }

    #[test]
    fn tracking_names_round_trip() {
        for t in [Tracking::Flexible, Tracking::Rigid, Tracking::Static, Tracking::Defined] {
            assert_eq!(t.name().parse::<Tracking>().unwrap(), t);
        }
        assert!("F".parse::<Tracking>().is_err());
    }

    #[test]
    fn flexible_track_moves_from_the_reference_image() {
        let r = Region::path(square(), None, Tracking::Flexible, true, None).unwrap();
        let mut t = RegionTrack::new(r, 4).unwrap();
        let d = Array2::from_elem((4, 2), 0.5);
        t.store_flexible(0, 1, d.view()).unwrap();
        t.store_flexible(0, 2, (&d * 2.0).view()).unwrap();
        // image 3 not stored: carries image 2 forward
        assert_eq!(t.at(3).0, &square() + 1.0);
        assert_eq!(t.at(1).1, [2.5, 2.5]);
        // a new reference (image 2) is the base of the next pair
        t.store_flexible(2, 3, d.view()).unwrap();
        assert_eq!(t.at(3).0, &square() + 1.5);
        assert_eq!(t.all_positions().dim(), (4, 4, 2));
    }

    #[test]
    fn rigid_track_rotates_about_the_centre() {
        let r = Region::path(square(), None, Tracking::Rigid, true, None).unwrap();
        let mut t = RegionTrack::new(r, 2).unwrap();
        let th = 0.1_f64;
        // dv/dx = th, du/dy = -th: rotation th, translation (1, 2)
        t.store_rigid(0, 1, [1.0, 2.0], [[0.0, -th], [th, 0.0]]);
        let (p, c) = t.at(1);
        assert_eq!(c, [3.0, 4.0]);
        let (lx, ly) = (-2.0, -2.0); // vertex 0 relative to the centre
        assert!((p[[0, 0]] - (3.0 + th.cos() * lx - th.sin() * ly)).abs() < 1e-12);
        assert!((p[[0, 1]] - (4.0 + th.sin() * lx + th.cos() * ly)).abs() < 1e-12);
    }

    #[test]
    fn defined_track_uses_the_given_polygons() {
        let mut all = Array3::zeros((3, 4, 2));
        for k in 0..3 {
            all.index_axis_mut(Axis(0), k).assign(&(&square() + k as f64));
        }
        let r = Region::defined(all.clone(), true).unwrap();
        assert!(RegionTrack::new(r.clone(), 2).is_err());
        let t = RegionTrack::new(r, 3).unwrap();
        assert_eq!(t.at(2).0, &square() + 2.0);
        assert_eq!(t.all_positions(), all);
    }
}
