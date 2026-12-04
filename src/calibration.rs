//! Camera calibration: the camera model that maps image pixels to object
//! space, and the settings and results of a ChArUco board calibration.
//!
//! The board detection and camera fit run in OpenCV from Python
//! (`geopyv_dev.calibration.Calibration`); everything else is here.

use std::path::PathBuf;

use ndarray::{Array1, Array2, ArrayView2};
use nalgebra::{Matrix3, Matrix4, Rotation3, Vector3};
use serde::{Deserialize, Serialize};

use crate::{displacement::PointDisplacement, Error};

// ---------------------------------------------------------------------------
// Plane and Surface
// ---------------------------------------------------------------------------

/// A flat object surface: object coordinates `[x, y, 0]` on it map to the
/// camera frame through the 4×4 `extrinsic_matrix` `[[R, t], [0, 1]]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "PlaneData", into = "PlaneData")]
pub struct Plane {
    pub extrinsic_matrix: Array2<f64>,
    inv_extrinsic: Array2<f64>,
}

/// What a stored [`Plane`] is saved as: the inverse is rebuilt on load.
#[derive(Serialize, Deserialize)]
struct PlaneData {
    extrinsic_matrix: Array2<f64>,
}

impl TryFrom<PlaneData> for Plane {
    type Error = Error;
    fn try_from(d: PlaneData) -> Result<Self, Error> {
        Plane::new(d.extrinsic_matrix)
    }
}

impl From<Plane> for PlaneData {
    fn from(p: Plane) -> Self {
        PlaneData { extrinsic_matrix: p.extrinsic_matrix }
    }
}

impl Plane {
    pub fn new(extrinsic_matrix: Array2<f64>) -> Result<Self, Error> {
        if extrinsic_matrix.shape() != [4, 4] {
            return Err(Error::InvalidInput("extrinsic_matrix must be 4x4".to_string()));
        }
        let inv_extrinsic = invert4(&extrinsic_matrix)
            .ok_or_else(|| Error::InvalidInput("extrinsic_matrix is singular".to_string()))?;
        Ok(Self { extrinsic_matrix, inv_extrinsic })
    }

    /// The same physical plane with new object axes: `origin` (a point of
    /// this plane, in its object coordinates) becomes the new `[0, 0]`, and
    /// the new axes are this plane's turned by `rotation` (axis-angle vector,
    /// rad, in this plane's axes; `[0, 0, a]` turns them in the plane by `a`)
    /// about that point. With `R, t` this plane's pose, the new pose is
    /// `R' = R R(rotation)`, `t' = t + R [origin, 0]`. A rotation about an
    /// in-plane axis tilts the plane itself.
    pub fn adjusted(&self, rotation: [f64; 3], origin: [f64; 2]) -> Result<Plane, Error> {
        let e = &self.extrinsic_matrix;
        let r = Matrix3::from_fn(|i, j| e[[i, j]]);
        let turn = Rotation3::from_scaled_axis(Vector3::new(rotation[0], rotation[1], rotation[2]));
        let r_new = r * turn.matrix();
        let t_new = Vector3::new(e[[0, 3]], e[[1, 3]], e[[2, 3]]) + r * Vector3::new(origin[0], origin[1], 0.0);
        let mut out = e.clone();
        for i in 0..3 {
            for j in 0..3 {
                out[[i, j]] = r_new[(i, j)];
            }
            out[[i, 3]] = t_new[i];
        }
        Plane::new(out)
    }
}

/// The object surface a [`CameraModel`] maps image points onto. Only flat
/// surfaces for now.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Surface {
    Plane(Plane),
}

// ---------------------------------------------------------------------------
// CameraModel
// ---------------------------------------------------------------------------

/// A calibrated camera: lens (intrinsic matrix and distortion coefficients
/// `[k1, k2, p1, p2, k3]`, OpenCV's model) and the object surface it looks
/// at. Object coordinates are in `units`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "CameraModelData", into = "CameraModelData")]
pub struct CameraModel {
    pub intrinsic_matrix: Array2<f64>,
    pub distortion_coefficients: [f64; 5],
    pub surface: Surface,
    pub units: String,
    inv_intrinsic: Array2<f64>,
}

/// What a stored [`CameraModel`] is saved as: the inverse is rebuilt on load.
#[derive(Serialize, Deserialize)]
struct CameraModelData {
    intrinsic_matrix: Array2<f64>,
    distortion_coefficients: [f64; 5],
    surface: Surface,
    units: String,
}

impl TryFrom<CameraModelData> for CameraModel {
    type Error = Error;
    fn try_from(d: CameraModelData) -> Result<Self, Error> {
        CameraModel::new(d.intrinsic_matrix, d.distortion_coefficients, d.surface, d.units)
    }
}

impl From<CameraModel> for CameraModelData {
    fn from(c: CameraModel) -> Self {
        CameraModelData {
            intrinsic_matrix: c.intrinsic_matrix,
            distortion_coefficients: c.distortion_coefficients,
            surface: c.surface,
            units: c.units,
        }
    }
}

impl CameraModel {
    pub fn new(
        intrinsic_matrix: Array2<f64>,
        distortion_coefficients: [f64; 5],
        surface: Surface,
        units: String,
    ) -> Result<Self, Error> {
        if intrinsic_matrix.shape() != [3, 3] {
            return Err(Error::InvalidInput("intrinsic_matrix must be 3x3".to_string()));
        }
        if !distortion_coefficients.iter().all(|c| c.is_finite()) {
            return Err(Error::InvalidInput("distortion_coefficients must be finite".to_string()));
        }
        if units.trim().is_empty() {
            return Err(Error::InvalidInput("units must not be empty".to_string()));
        }
        let inv_intrinsic = invert3(&intrinsic_matrix)
            .ok_or_else(|| Error::InvalidInput("intrinsic_matrix is singular".to_string()))?;
        Ok(Self { intrinsic_matrix, distortion_coefficients, surface, units, inv_intrinsic })
    }

    fn plane(&self) -> &Plane {
        match &self.surface {
            Surface::Plane(p) => p,
        }
    }

    /// Map object-space coordinates to image pixels.
    ///
    /// `objpnts` — `(N, 2)` columns `[x, y]` on the surface.
    /// Returns `(N, 2)` pixel coordinates `[u, v]`.
    pub fn object_to_image(&self, objpnts: ArrayView2<f64>) -> Array2<f64> {
        let n = objpnts.nrows();
        let mut out = Array2::<f64>::zeros((n, 2));
        let [k1, k2, p1, p2, k3] = self.distortion_coefficients;
        let e = &self.plane().extrinsic_matrix;
        let k = &self.intrinsic_matrix;

        for i in 0..n {
            let x = objpnts[[i, 0]];
            let y = objpnts[[i, 1]];

            // Camera frame: extrinsic @ [x, y, 0, 1]^T (z=0 so z-column dropped)
            let raw0 = e[[0, 0]] * x + e[[0, 1]] * y + e[[0, 3]];
            let raw1 = e[[1, 0]] * x + e[[1, 1]] * y + e[[1, 3]];
            let raw2 = e[[2, 0]] * x + e[[2, 1]] * y + e[[2, 3]];

            // Normalise by z
            let xc = raw0 / raw2;
            let yc = raw1 / raw2;

            // Radial + tangential distortion
            let r2 = xc * xc + yc * yc;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let f = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
            let xpp = xc * f + 2.0 * p1 * xc * yc + p2 * (r2 + 2.0 * xc * xc);
            let ypp = yc * f + p1 * (r2 + 2.0 * yc * yc) + 2.0 * p2 * xc * yc;

            // Project: intrinsic @ [xpp, ypp, 1]^T
            out[[i, 0]] = k[[0, 0]] * xpp + k[[0, 1]] * ypp + k[[0, 2]];
            out[[i, 1]] = k[[1, 0]] * xpp + k[[1, 1]] * ypp + k[[1, 2]];
        }
        out
    }

    /// Displacements of image points `nodes` by `disp` (both `(N, 2)`, px) in
    /// object space: `image_to_object(nodes + disp) - image_to_object(nodes)`.
    /// Positions themselves stay in the image (lens distortion means
    /// "calibrated positions" would not overlay it).
    pub fn object_displacements(&self, nodes: ArrayView2<f64>, disp: ArrayView2<f64>) -> Array2<f64> {
        let moved = &nodes + &disp;
        self.image_to_object(moved.view()) - self.image_to_object(nodes)
    }

    /// Local stretch of [`Self::image_to_object`] at image point `img` (px):
    /// the 2×2 matrix `d(object)/d(image)`, rows `[x, y]`, columns `[u, v]`.
    /// The inverse of the closed-form derivative of [`Self::object_to_image`]
    /// at `image_to_object(img)`, so lens distortion is included without
    /// differencing the iterative undistortion.
    pub fn image_to_object_jacobian(&self, img: [f64; 2]) -> [[f64; 2]; 2] {
        let obj = self.image_to_object(ndarray::array![[img[0], img[1]]].view());
        let (x, y) = (obj[[0, 0]], obj[[0, 1]]);
        let e = &self.plane().extrinsic_matrix;
        let raw = [
            e[[0, 0]] * x + e[[0, 1]] * y + e[[0, 3]],
            e[[1, 0]] * x + e[[1, 1]] * y + e[[1, 3]],
            e[[2, 0]] * x + e[[2, 1]] * y + e[[2, 3]],
        ];
        let (xc, yc) = (raw[0] / raw[2], raw[1] / raw[2]);
        // d(xc, yc)/d(x, y): perspective divide of the z = 0 plane
        let n = [
            [(e[[0, 0]] - xc * e[[2, 0]]) / raw[2], (e[[0, 1]] - xc * e[[2, 1]]) / raw[2]],
            [(e[[1, 0]] - yc * e[[2, 0]]) / raw[2], (e[[1, 1]] - yc * e[[2, 1]]) / raw[2]],
        ];
        // d(distorted)/d(xc, yc), as in `undistort_point`
        let [k1, k2, p1, p2, k3] = self.distortion_coefficients;
        let r2 = xc * xc + yc * yc;
        let f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        let fp = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2;
        let d = [
            [f + 2.0 * xc * xc * fp + 2.0 * p1 * yc + 6.0 * p2 * xc, 2.0 * xc * yc * fp + 2.0 * p1 * xc + 2.0 * p2 * yc],
            [2.0 * xc * yc * fp + 2.0 * p2 * yc + 2.0 * p1 * xc, f + 2.0 * yc * yc * fp + 2.0 * p2 * xc + 6.0 * p1 * yc],
        ];
        let k = [[self.intrinsic_matrix[[0, 0]], self.intrinsic_matrix[[0, 1]]], [self.intrinsic_matrix[[1, 0]], self.intrinsic_matrix[[1, 1]]]];
        let j = mat2_mul(k, mat2_mul(d, n));
        mat2_inv(j)
    }

    /// A displacement increment measured in the image (px) at image point
    /// `img`, re-expressed in object space: the displacement is
    /// `image_to_object(img + d) - image_to_object(img)` and the deformation
    /// gradient is `J(img + d) · (I + ∇u) · J(img)⁻¹`, with `J` from
    /// [`Self::image_to_object_jacobian`]. First order only: a second
    /// gradient comes back as zero.
    pub fn object_displacement(&self, img: [f64; 2], d: &PointDisplacement) -> PointDisplacement {
        let (u, g) = (d.displacement, d.gradient);
        let moved = [img[0] + u[0], img[1] + u[1]];
        let pts = self.image_to_object(ndarray::array![img, moved].view());
        let j0_inv = mat2_inv(self.image_to_object_jacobian(img));
        let j1 = self.image_to_object_jacobian(moved);
        let f_img = [[1.0 + g[0][0], g[0][1]], [g[1][0], 1.0 + g[1][1]]];
        let f_obj = mat2_mul(j1, mat2_mul(f_img, j0_inv));
        PointDisplacement {
            displacement: [pts[[1, 0]] - pts[[0, 0]], pts[[1, 1]] - pts[[0, 1]]],
            gradient: [[f_obj[0][0] - 1.0, f_obj[0][1]], [f_obj[1][0], f_obj[1][1] - 1.0]],
            second_gradient: d.second_gradient.map(|_| [[[0.0; 2]; 2]; 2]),
        }
    }

    /// Map image pixels to object-space coordinates on the surface.
    ///
    /// `imgpnts` — `(N, 2)` pixel coordinates `[u, v]`.
    /// Returns `(N, 2)` object-space coordinates `[x, y]`.
    pub fn image_to_object(&self, imgpnts: ArrayView2<f64>) -> Array2<f64> {
        let n = imgpnts.nrows();
        let mut out = Array2::<f64>::zeros((n, 2));
        let ki = &self.inv_intrinsic;
        let ei = &self.plane().inv_extrinsic;

        for i in 0..n {
            let u = imgpnts[[i, 0]];
            let v = imgpnts[[i, 1]];

            // Unproject to normalised image plane: inv_intrinsic @ [u, v, 1]^T
            let xpp = ki[[0, 0]] * u + ki[[0, 1]] * v + ki[[0, 2]];
            let ypp = ki[[1, 0]] * u + ki[[1, 1]] * v + ki[[1, 2]];

            // Undistort via Newton iteration
            let [xc, yc] = undistort_point([xpp, ypp], &self.distortion_coefficients);

            // Scale to z=0 plane in object space
            let s = depth_recovery([xc, yc], ei);
            let xcs = xc * s;
            let ycs = yc * s;
            // z component of camera ray = s * 1.0 = s

            // Back-project: inv_extrinsic @ [xcs, ycs, s, 1]^T
            out[[i, 0]] = ei[[0, 0]] * xcs + ei[[0, 1]] * ycs + ei[[0, 2]] * s + ei[[0, 3]];
            out[[i, 1]] = ei[[1, 0]] * xcs + ei[[1, 1]] * ycs + ei[[1, 2]] * s + ei[[1, 3]];
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Calibration — board settings and the solve's results
// ---------------------------------------------------------------------------

/// ArUco dictionaries a board may use (OpenCV's `DICT_<name>`).
pub const ARUCO_DICTIONARIES: &[&str] = &[
    "4X4_50", "4X4_100", "4X4_250", "4X4_1000",
    "5X5_50", "5X5_100", "5X5_250", "5X5_1000",
    "6X6_50", "6X6_100", "6X6_250", "6X6_1000",
    "7X7_50", "7X7_100", "7X7_250", "7X7_1000",
    "ARUCO_ORIGINAL", "APRILTAG_16h5", "APRILTAG_25h9", "APRILTAG_36h10", "APRILTAG_36h11",
];

/// A ChArUco board calibration: where the photos are, the board, and (once
/// solved) the camera model and the detections behind it. The detection and
/// fit run in OpenCV from Python, which hands the results to
/// [`Calibration::set_solution`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    pub image_dir: String,
    pub prefix: String,
    /// With the dot, e.g. `".png"`.
    pub extension: String,
    pub board_columns: usize,
    pub board_rows: usize,
    pub square_length: f64,
    pub marker_length: f64,
    /// Unit of `square_length`, `marker_length` and every calibrated result.
    pub units: String,
    pub aruco_dictionary: String,
    /// Images found at construction, sorted by name.
    pub image_paths: Vec<PathBuf>,
    pub solution: Option<CalibrationSolution>,
}

impl Calibration {
    /// Check the settings and find the images `image_dir/prefix*extension`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        image_dir: String,
        prefix: String,
        extension: String,
        board_columns: usize,
        board_rows: usize,
        square_length: f64,
        marker_length: f64,
        units: String,
        aruco_dictionary: String,
    ) -> Result<Self, Error> {
        if board_columns < 2 || board_rows < 2 {
            return Err(Error::InvalidInput("board_columns and board_rows must be at least 2".into()));
        }
        if !(square_length.is_finite() && square_length > 0.0) {
            return Err(Error::InvalidInput("square_length must be > 0".into()));
        }
        if !(marker_length > 0.0 && marker_length < square_length) {
            return Err(Error::InvalidInput("marker_length must be > 0 and smaller than square_length".into()));
        }
        if units.trim().is_empty() {
            return Err(Error::InvalidInput("units must not be empty".into()));
        }
        if !ARUCO_DICTIONARIES.contains(&aruco_dictionary.as_str()) {
            return Err(Error::InvalidInput(format!(
                "aruco_dictionary must be one of {}, got {aruco_dictionary:?}",
                ARUCO_DICTIONARIES.join(", ")
            )));
        }
        let extension = if extension.starts_with('.') { extension } else { format!(".{extension}") };
        let mut image_paths: Vec<PathBuf> = std::fs::read_dir(&image_dir)
            .map_err(|e| Error::InvalidInput(format!("image_dir {image_dir:?}: {e}")))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&prefix) && n.ends_with(&extension))
            })
            .collect();
        image_paths.sort();
        if image_paths.is_empty() {
            return Err(Error::InvalidInput(format!("no images {prefix}*{extension} in {image_dir:?}")));
        }
        Ok(Self {
            image_dir,
            prefix,
            extension,
            board_columns,
            board_rows,
            square_length,
            marker_length,
            units,
            aruco_dictionary,
            image_paths,
            solution: None,
        })
    }

    /// Store a solve's results, checking they hang together.
    pub fn set_solution(&mut self, solution: CalibrationSolution) -> Result<(), Error> {
        let n = solution.accepted_images.len();
        if n == 0 {
            return Err(Error::InvalidInput("calibration failed: no image had enough corners detected".into()));
        }
        if solution.corners.len() != n || solution.ids.len() != n || solution.reprojected_corners.len() != n {
            return Err(Error::InvalidInput("corners, ids and reprojected corners must have one entry per accepted image".into()));
        }
        for (c, (i, r)) in solution.corners.iter().zip(solution.ids.iter().zip(&solution.reprojected_corners)) {
            if c.ncols() != 2 || r.dim() != c.dim() || i.len() != c.nrows() {
                return Err(Error::InvalidInput("each image's corners, ids and reprojected corners must match row for row".into()));
            }
        }
        if solution.object_plane_image_index >= n {
            return Err(Error::InvalidInput(format!(
                "object_plane_image_index {} out of range ({n} accepted images)",
                solution.object_plane_image_index
            )));
        }
        self.solution = Some(solution);
        Ok(())
    }
}

/// A solved [`Calibration`]: the camera model, the solve settings, and the
/// detections behind the diagnostic plots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationSolution {
    pub camera_model: CameraModel,
    /// Accepted image whose board sets the object plane.
    pub object_plane_image_index: usize,
    pub binarisation_threshold: Option<f64>,
    pub min_corners: usize,
    /// Per accepted image: detected ChArUco corner pixel coordinates, `(N, 2)`.
    pub corners: Vec<Array2<f64>>,
    /// Per accepted image: ChArUco ids matching `corners` row-for-row.
    pub ids: Vec<Array1<i32>>,
    /// Paths of the accepted calibration images, same order as `corners`/`ids`.
    pub accepted_images: Vec<PathBuf>,
    /// `(height, width)` of the calibration images.
    pub image_size: (usize, usize),
    /// Per accepted image: each detected corner's model reprojection, `(N, 2)`
    /// — same order/shape as the matching entry in `corners`.
    pub reprojected_corners: Vec<Array2<f64>>,
}

impl CalibrationSolution {
    /// Every accepted image's detected corners stacked, `(N, 2)` px.
    pub fn all_corners(&self) -> Array2<f64> {
        stack_rows(&self.corners)
    }

    /// How far the lens model moves each detected corner (`all_corners`
    /// order), `(N, 2)` px: the corner minus where it would be with no
    /// distortion (OpenCV `undistortImagePoints`), independent of the pose.
    pub fn undistortion(&self) -> Array2<f64> {
        let pts = self.all_corners();
        let k = &self.camera_model.intrinsic_matrix;
        let (fx, fy, cx, cy, skew) = (k[[0, 0]], k[[1, 1]], k[[0, 2]], k[[1, 2]], k[[0, 1]]);
        let mut out = Array2::<f64>::zeros(pts.raw_dim());
        for i in 0..pts.nrows() {
            let yn = (pts[[i, 1]] - cy) / fy;
            let xn = (pts[[i, 0]] - cx - skew * yn) / fx;
            let [xu, yu] = undistort_point([xn, yn], &self.camera_model.distortion_coefficients);
            out[[i, 0]] = pts[[i, 0]] - (fx * xu + skew * yu + cx);
            out[[i, 1]] = pts[[i, 1]] - (fy * yu + cy);
        }
        out
    }

    /// Reprojection error of each detected corner (`all_corners` order),
    /// `(N, 2)` px: the solved model's reprojection minus the detection.
    pub fn reprojection_error(&self) -> Array2<f64> {
        stack_rows(&self.reprojected_corners) - self.all_corners()
    }
}

/// `(N_i, 2)` arrays stacked into one `(sum N_i, 2)` array.
fn stack_rows(parts: &[Array2<f64>]) -> Array2<f64> {
    let n = parts.iter().map(|a| a.nrows()).sum();
    let mut out = Array2::<f64>::zeros((n, 2));
    let mut r = 0;
    for a in parts {
        for row in a.rows() {
            out[[r, 0]] = row[0];
            out[[r, 1]] = row[1];
            r += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Internal math
// ---------------------------------------------------------------------------

/// Newton iteration to remove lens distortion from a normalised image point.
///
/// Solves: `distort(X_c) = x_pp` for `X_c`.
/// Initial guess `X_c = x_pp`; at most 20 iterations; tolerance 1e-9 on residual norm.
fn mat2_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

fn mat2_inv(a: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]]
}

fn undistort_point(x_pp: [f64; 2], dist: &[f64; 5]) -> [f64; 2] {
    let [k1, k2, p1, p2, k3] = *dist;
    let mut x = x_pp[0];
    let mut y = x_pp[1];

    for _ in 0..20 {
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let f = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
        // Radial derivative: d(radial)/d(r2)
        let fp = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;

        // Forward-distortion residual
        let fx = x * f + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - x_pp[0];
        let fy = y * f + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - x_pp[1];

        if (fx * fx + fy * fy).sqrt() < 1e-9 {
            break;
        }

        // Analytical 2×2 Jacobian
        let jxx = f + 2.0 * x * x * fp + 2.0 * p1 * y + 6.0 * p2 * x;
        let jxy = 2.0 * x * y * fp + 2.0 * p1 * x + 2.0 * p2 * y;
        let jyx = 2.0 * x * y * fp + 2.0 * p2 * y + 2.0 * p1 * x;
        let jyy = f + 2.0 * y * y * fp + 2.0 * p2 * x + 6.0 * p1 * y;

        let det = jxx * jyy - jxy * jyx;
        if det.abs() < 1e-15 {
            break;
        }
        x -= (jyy * fx - jxy * fy) / det;
        y -= (jxx * fy - jyx * fx) / det;
    }

    [x, y]
}

/// Compute the depth scale that places the camera ray `[xc, yc, 1]` on the z = 0 object plane.
///
/// Port of Python `_depth_recovery`.
fn depth_recovery(x_c: [f64; 2], inv_extmat: &Array2<f64>) -> f64 {
    let denom = inv_extmat[[2, 0]] * x_c[0]
        + inv_extmat[[2, 1]] * x_c[1]
        + inv_extmat[[2, 2]];
    -inv_extmat[[2, 3]] / denom
}

// ---------------------------------------------------------------------------
// Small-matrix inverse helpers (no ndarray-linalg needed)
// ---------------------------------------------------------------------------

fn invert3(a: &Array2<f64>) -> Option<Array2<f64>> {
    let m = Matrix3::from_fn(|i, j| a[[i, j]]);
    let inv = m.try_inverse()?;
    let mut out = Array2::<f64>::zeros((3, 3));
    for i in 0..3 {
        for j in 0..3 {
            out[[i, j]] = inv[(i, j)];
        }
    }
    Some(out)
}

fn invert4(a: &Array2<f64>) -> Option<Array2<f64>> {
    let m = Matrix4::from_fn(|i, j| a[[i, j]]);
    let inv = m.try_inverse()?;
    let mut out = Array2::<f64>::zeros((4, 4));
    for i in 0..4 {
        for j in 0..4 {
            out[[i, j]] = inv[(i, j)];
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Build a realistic pinhole camera with mild k1 distortion.
    fn test_params() -> CameraModel {
        // Typical lab-camera intrinsics (focal ≈ 2000 px, 1280×960 sensor)
        let intmat = array![
            [2000.0, 0.0, 640.0],
            [0.0, 2000.0, 480.0],
            [0.0, 0.0, 1.0]
        ];
        // Extrinsic: small rotation + 500 mm translation in z
        use std::f64::consts::PI;
        let theta = 2.0 * PI / 180.0; // 2° tilt
        let ct = theta.cos();
        let st = theta.sin();
        let extmat = array![
            [ct, -st, 0.0, 0.0],
            [st,  ct, 0.0, 0.0],
            [0.0, 0.0, 1.0, 500.0],
            [0.0, 0.0, 0.0, 1.0]
        ];
        let dist = [-0.1, 0.02, 0.0, 0.0, 0.0];
        CameraModel::new(intmat, dist, Surface::Plane(Plane::new(extmat).unwrap()), "mm".into()).unwrap()
    }

    #[test]
    fn object_displacements_of_zero_move_are_zero_and_match_i2o() {
        let p = test_params();
        let nodes = array![[300.0, 200.0], [900.0, 700.0]];
        let disp = array![[0.0, 0.0], [5.0, -3.0]];
        let d = p.object_displacements(nodes.view(), disp.view());
        assert!(d.row(0).iter().all(|v| v.abs() < 1e-12));
        let want = p.image_to_object(array![[905.0, 697.0]].view()) - p.image_to_object(array![[900.0, 700.0]].view());
        assert!((d[[1, 0]] - want[[0, 0]]).abs() < 1e-12 && (d[[1, 1]] - want[[0, 1]]).abs() < 1e-12);
    }

    /// Undistortion inverts the forward lens model: a point distorted from a
    /// known undistorted position moves back by exactly that offset; the
    /// reprojection error is reprojected_corners - corners.
    #[test]
    fn undistortion_and_reprojection_error() {
        let p = test_params();
        let (fx, fy, cx, cy) = (2000.0, 2000.0, 640.0, 480.0);
        let [k1, k2, _, _, k3] = p.distortion_coefficients;
        let (xu, yu) = (0.2, -0.15);
        let r2 = xu * xu + yu * yu;
        let f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        let distorted = [fx * xu * f + cx, fy * yu * f + cy];
        let sol = CalibrationSolution {
            camera_model: p.clone(),
            object_plane_image_index: 0,
            binarisation_threshold: None,
            min_corners: 50,
            corners: vec![array![[distorted[0], distorted[1]]], array![[640.0, 480.0]]],
            ids: vec![array![0], array![1]],
            accepted_images: vec![PathBuf::from("a.png"), PathBuf::from("b.png")],
            image_size: (960, 1280),
            reprojected_corners: vec![array![[distorted[0] + 0.5, distorted[1]]], array![[640.0, 479.0]]],
        };
        let u = sol.undistortion();
        assert!((u[[0, 0]] - (distorted[0] - (fx * xu + cx))).abs() < 1e-6);
        assert!((u[[0, 1]] - (distorted[1] - (fy * yu + cy))).abs() < 1e-6);
        assert!(u.row(1).iter().all(|v| v.abs() < 1e-9));           // the principal point does not move
        let e = sol.reprojection_error();
        assert_eq!(e, array![[0.5, 0.0], [0.0, -1.0]]);
    }

    #[test]
    fn test_o2i_roundtrip() {
        let p = test_params();
        // Grid of image points in a central region
        let imgpnts = array![
            [300.0, 200.0],
            [640.0, 480.0],
            [900.0, 700.0],
            [400.0, 600.0],
        ];
        let objpnts = p.image_to_object(imgpnts.view());
        let recovered = p.object_to_image(objpnts.view());
        for i in 0..imgpnts.nrows() {
            let eu = (recovered[[i, 0]] - imgpnts[[i, 0]]).abs();
            let ev = (recovered[[i, 1]] - imgpnts[[i, 1]]).abs();
            assert!(eu < 1e-4, "row {i}: u error {eu}");
            assert!(ev < 1e-4, "row {i}: v error {ev}");
        }
    }

    #[test]
    fn test_undistort_zero_distortion() {
        let x_pp = [0.3_f64, -0.2_f64];
        let dist = [0.0; 5];
        let result = undistort_point(x_pp, &dist);
        assert!((result[0] - x_pp[0]).abs() < 1e-12, "x: {:?}", result);
        assert!((result[1] - x_pp[1]).abs() < 1e-12, "y: {:?}", result);
    }

    #[test]
    fn test_undistort_small_k1() {
        // Forward-distort a known point then verify Newton recovers the original.
        let dist = [0.1, 0.0, 0.0, 0.0, 0.0_f64];
        let [k1, k2, p1, p2, k3] = dist;
        let xc = [0.2_f64, 0.15_f64];
        let r2 = xc[0] * xc[0] + xc[1] * xc[1];
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let f = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
        // Forward distortion (no tangential)
        let x_pp = [
            xc[0] * f + 2.0 * p1 * xc[0] * xc[1] + p2 * (r2 + 2.0 * xc[0] * xc[0]),
            xc[1] * f + p1 * (r2 + 2.0 * xc[1] * xc[1]) + 2.0 * p2 * xc[0] * xc[1],
        ];
        let recovered = undistort_point(x_pp, &dist);
        assert!((recovered[0] - xc[0]).abs() < 1e-9, "x: {} vs {}", recovered[0], xc[0]);
        assert!((recovered[1] - xc[1]).abs() < 1e-9, "y: {} vs {}", recovered[1], xc[1]);
    }

    #[test]
    fn test_new_rejects_bad_input() {
        let bad = array![[1.0, 0.0], [0.0, 1.0]]; // 2×2
        let plane = || Surface::Plane(Plane::new(ndarray::Array2::<f64>::eye(4)).unwrap());
        assert!(CameraModel::new(bad.clone(), [0.0; 5], plane(), "mm".into()).is_err());
        assert!(Plane::new(bad).is_err());
        let eye3 = || ndarray::Array2::<f64>::eye(3);
        assert!(CameraModel::new(eye3(), [0.0; 5], plane(), " ".into()).is_err());
        assert!(CameraModel::new(eye3(), [f64::NAN, 0.0, 0.0, 0.0, 0.0], plane(), "mm".into()).is_err());
        assert!(CameraModel::new(eye3(), [0.0; 5], plane(), "mm".into()).is_ok());
    }

    fn with_plane(p: &CameraModel, plane: Plane) -> CameraModel {
        CameraModel::new(p.intrinsic_matrix.clone(), p.distortion_coefficients, Surface::Plane(plane), p.units.clone()).unwrap()
    }

    /// A tilted camera with k1 distortion, so `image_to_object` is properly non-linear.
    fn tilted_params() -> CameraModel {
        let p = test_params();
        let plane = p.plane().adjusted([0.15, -0.1, 0.05], [0.0, 0.0]).unwrap();
        with_plane(&p, plane)
    }

    /// `adjusted` keeps the physical plane: the point at old coordinates
    /// `origin + R(a) q` (a turn by `a` in the plane) is the point at new
    /// coordinates `q`, for a tilted pose (the origin shift goes through the
    /// pose's rotation, not straight onto the translation).
    #[test]
    fn adjusted_plane_is_the_same_plane_with_new_axes() {
        let p = tilted_params();
        let (origin, a) = ([12.0, -7.5], 0.3_f64);
        let q = array![[0.0, 0.0], [10.0, 0.0], [-4.0, 9.0]];
        let old = q.map_axis(ndarray::Axis(1), |r| r.to_owned());
        let old_pts = Array2::from_shape_fn((3, 2), |(i, j)| {
            let (x, y) = (old[i][0], old[i][1]);
            let rot = [x * a.cos() - y * a.sin(), x * a.sin() + y * a.cos()];
            origin[j] + rot[j]
        });
        let moved = with_plane(&p, p.plane().adjusted([0.0, 0.0, a], origin).unwrap());
        let (want, got) = (p.object_to_image(old_pts.view()), moved.object_to_image(q.view()));
        for (w, g) in want.iter().zip(got.iter()) {
            assert!((w - g).abs() < 1e-9, "{w} vs {g}");
        }
        // zero adjustment changes nothing
        let same = p.plane().adjusted([0.0; 3], [0.0; 2]).unwrap();
        for (w, g) in same.extrinsic_matrix.iter().zip(p.plane().extrinsic_matrix.iter()) {
            assert!((w - g).abs() < 1e-12);
        }
    }

    /// A rotation about an in-plane axis tilts the plane: the new pose's
    /// rotation is the old one times the turn.
    #[test]
    fn adjusted_plane_rotation_composes() {
        let p = test_params();
        let r = [0.1, -0.05, 0.02];
        let e = &p.plane().adjusted(r, [0.0, 0.0]).unwrap().extrinsic_matrix;
        let r0 = Matrix3::from_fn(|i, j| p.plane().extrinsic_matrix[[i, j]]);
        let want = r0 * Rotation3::from_scaled_axis(Vector3::new(r[0], r[1], r[2])).matrix();
        for i in 0..3 {
            for j in 0..3 {
                assert!((e[[i, j]] - want[(i, j)]).abs() < 1e-12);
            }
            assert!((e[[i, 3]] - p.plane().extrinsic_matrix[[i, 3]]).abs() < 1e-12);
        }
    }

    #[test]
    fn adjusted_result_still_roundtrips() {
        let p = with_plane(&test_params(), test_params().plane().adjusted([0.02, -0.01, 0.03], [5.0, 4.0]).unwrap());
        let imgpnts = array![[300.0, 200.0], [700.0, 600.0]];
        let objpnts = p.image_to_object(imgpnts.view());
        let recovered = p.object_to_image(objpnts.view());
        for i in 0..imgpnts.nrows() {
            assert!((recovered[[i, 0]] - imgpnts[[i, 0]]).abs() < 1e-4);
            assert!((recovered[[i, 1]] - imgpnts[[i, 1]]).abs() < 1e-4);
        }
    }

    /// Settings are checked and the images found at construction.
    #[test]
    fn calibration_settings() {
        let dir = std::env::temp_dir().join("geopyv_calibration_settings");
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["board_2.png", "board_1.png", "other.png", "board_3.jpg"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let d = dir.to_string_lossy().into_owned();
        let mk = |prefix: &str, ext: &str, cols: usize, sq: f64, mk: f64, dict: &str| {
            Calibration::new(d.clone(), prefix.into(), ext.into(), cols, 5, sq, mk, "mm".into(), dict.into())
        };
        let c = mk("board", "png", 7, 10.0, 8.0, "5X5_1000").unwrap();
        assert_eq!(c.extension, ".png");
        let names: Vec<_> = c.image_paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["board_1.png", "board_2.png"]);
        assert!(c.solution.is_none());
        assert!(mk("board", ".tif", 7, 10.0, 8.0, "5X5_1000").is_err());
        assert!(mk("board", ".png", 1, 10.0, 8.0, "5X5_1000").is_err());
        assert!(mk("board", ".png", 7, 10.0, 12.0, "5X5_1000").is_err());
        assert!(mk("board", ".png", 7, 10.0, 8.0, "5X5_999").is_err());
        let mut c = c;
        let sol = |index: usize| CalibrationSolution {
            camera_model: test_params(),
            object_plane_image_index: index,
            binarisation_threshold: None,
            min_corners: 50,
            corners: vec![array![[1.0, 2.0]]],
            ids: vec![array![0]],
            accepted_images: vec![PathBuf::from("board_1.png")],
            image_size: (960, 1280),
            reprojected_corners: vec![array![[1.5, 2.0]]],
        };
        assert!(c.set_solution(sol(1)).is_err());
        c.set_solution(sol(0)).unwrap();
        assert!(c.solution.is_some());
    }

    #[test]
    fn image_to_object_jacobian_matches_finite_differences() {
        let p = tilted_params();
        for img in [[640.0, 480.0], [100.0, 900.0], [1200.0, 50.0]] {
            let j = p.image_to_object_jacobian(img);
            let h = 0.01;
            for c in 0..2 {
                let mut a = img;
                let mut b = img;
                a[c] -= h;
                b[c] += h;
                let o = p.image_to_object(array![a, b].view());
                for r in 0..2 {
                    let fd = (o[[1, r]] - o[[0, r]]) / (2.0 * h);
                    assert!((j[r][c] - fd).abs() < 1e-6 * fd.abs().max(1e-3), "J[{r}][{c}] {} vs {}", j[r][c], fd);
                }
            }
        }
    }

    #[test]
    fn object_displacement_matches_mapped_points() {
        // An image-space affine warp about `img`; map a small cross of points
        // through it and through i2o, and difference them in object space.
        let p = tilted_params();
        let img = [300.0, 700.0];
        let w = array![3.0, -2.0, 0.02, -0.01, 0.015, -0.03];
        let ow = p.object_displacement(img, &PointDisplacement::from_warp(w.view())).to_warp(6);
        let warp = |q: [f64; 2]| {
            let (dx, dy) = (q[0] - img[0], q[1] - img[1]);
            [q[0] + w[0] + w[2] * dx + w[4] * dy, q[1] + w[1] + w[3] * dx + w[5] * dy]
        };
        let e = 1e-3;
        let j0 = p.image_to_object_jacobian(img);
        // image steps that move the object point by e along x and along y
        let inv = super::mat2_inv(j0);
        let steps = [[inv[0][0] * e, inv[1][0] * e], [inv[0][1] * e, inv[1][1] * e]];
        let x0 = p.image_to_object(array![img].view());
        let y0 = p.image_to_object(array![warp(img)].view());
        assert!((ow[0] - (y0[[0, 0]] - x0[[0, 0]])).abs() < 1e-12);
        assert!((ow[1] - (y0[[0, 1]] - x0[[0, 1]])).abs() < 1e-12);
        for (c, s) in steps.iter().enumerate() {
            let (a, b) = ([img[0] - s[0], img[1] - s[1]], [img[0] + s[0], img[1] + s[1]]);
            let xa = p.image_to_object(array![a, b].view());
            let ya = p.image_to_object(array![warp(a), warp(b)].view());
            for r in 0..2 {
                // d(object displacement)/d(object position), central difference
                let fd = ((ya[[1, r]] - xa[[1, r]]) - (ya[[0, r]] - xa[[0, r]])) / (xa[[1, c]] - xa[[0, c]]).hypot(xa[[1, 1 - c]] - xa[[0, 1 - c]]);
                let idx = [[2, 4], [3, 5]][r][c];
                assert!((ow[idx] - fd).abs() < 1e-5, "G[{r}][{c}] {} vs {}", ow[idx], fd);
            }
        }
    }
}
