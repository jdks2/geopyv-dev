//! Serialisation / deserialisation for geopyv-dev result objects.
//!
//! Translates `geopyv/src/geopyv/io.py` (save/load functions).
//!
//! # Format
//!
//! Every `.pyv` file written by this module has the following layout:
//!
//! ```text
//! [0..4]   magic    b"GPYV"
//! [4]      version  0x1B
//! [5..]    bincode v2 (standard config) encoded GeopyvObject, zstd-compressed
//!          (level 3)
//! ```
//!
//! The type tag is embedded in the bincode stream via serde's enum encoding.
//!
//! # Versions
//!
//! bincode is positional and not self-describing: a file only decodes into
//! exactly the struct shapes that wrote it. geopyv-dev 0.3 reads only its own
//! version byte, [`CURRENT_VERSION`]; files from earlier releases (version
//! bytes 0x01-0x1A) are refused with [`Error::UnsupportedVersion`] and must be
//! re-solved. Until 0.3 is released the shapes behind 0x1B may still change;
//! after release, any change to a type reachable from [`GeopyvObject`] needs
//! a new version byte.
//!
//! # Breaking change from geopyv Python
//!
//! The Python `io.py` uses `pickle` with a `dict`-based data model. The Rust
//! format is intentionally incompatible: old `.pyv` files cannot be read here,
//! and files written here cannot be read by the Python package. Users who need
//! files from an older version should use the corresponding Python release.

use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    calibration::{Calibration, CameraModel},
    field::FieldSolution,
    mesh::MeshSolution,
    particle::ParticleSolution,
    sequence::SequenceSolution,
    speckle::Speckle,
    subset::SubsetSolution,
    Error,
};

// ---------------------------------------------------------------------------
// Magic header
// ---------------------------------------------------------------------------

const MAGIC: &[u8; 4] = b"GPYV";

/// The only version byte this build reads and writes (zstd + bincode).
const CURRENT_VERSION: u8 = 0x1B;

// ---------------------------------------------------------------------------
// Tagged union for all serialisable object types
// ---------------------------------------------------------------------------

/// Discriminated union of all geopyv-dev result types that can be saved to a
/// `.pyv` file.  The variant tag is embedded in the bincode stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GeopyvObject {
    Subset(SubsetSolution),
    Mesh(MeshSolution),
    Field(FieldSolution),
    Sequence(SequenceSolution),
    Particle(ParticleSolution),
    Speckle(Speckle),
    Calibration(Calibration),
    CameraModel(CameraModel),
}

// ---------------------------------------------------------------------------
// save / load
// ---------------------------------------------------------------------------

/// Serialise a [`GeopyvObject`] to a `.pyv` file at `path`.
///
/// The file is created (or truncated if it already exists).
/// Format: 4-byte magic `b"GPYV"` + 1-byte version [`CURRENT_VERSION`] +
/// zstd-compressed bincode payload (current schema).
pub fn save<P: AsRef<Path>>(path: P, object: &GeopyvObject) -> Result<(), Error> {
    let encoded =
        bincode::serde::encode_to_vec(object, bincode::config::standard())
            .map_err(|e| Error::Io(e.to_string()))?;
    let compressed = zstd::encode_all(encoded.as_slice(), 3)
        .map_err(|e| Error::Io(e.to_string()))?;
    let mut file = std::fs::File::create(path)?;
    file.write_all(MAGIC)?;
    file.write_all(&[CURRENT_VERSION])?;
    file.write_all(&compressed)?;
    Ok(())
}

/// Load a [`GeopyvObject`] from a `.pyv` file at `path`.
///
/// Returns [`Error::InvalidMagic`] if the file does not start with `b"GPYV"`
/// and [`Error::UnsupportedVersion`] for any version byte other than
/// [`CURRENT_VERSION`] (files from geopyv-dev before 0.3 must be re-solved).
pub fn load<P: AsRef<Path>>(path: P) -> Result<GeopyvObject, Error> {
    let mut file = std::fs::File::open(path.as_ref()).map_err(|e| {
        Error::FileNotFound(format!("{}: {}", path.as_ref().display(), e))
    })?;

    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(Error::InvalidMagic);
    }

    let mut ver_buf = [0u8; 1];
    file.read_exact(&mut ver_buf)?;
    if ver_buf[0] != CURRENT_VERSION {
        return Err(Error::UnsupportedVersion(ver_buf[0]));
    }

    let mut raw = Vec::new();
    file.read_to_end(&mut raw)?;
    let data = zstd::decode_all(raw.as_slice()).map_err(|e| Error::Io(e.to_string()))?;
    let (object, _) = bincode::serde::decode_from_slice::<GeopyvObject, _>(&data, bincode::config::standard())
        .map_err(|e| Error::Io(e.to_string()))?;
    Ok(object)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {

    use super::*;
    use std::path::PathBuf;
    use crate::{mesh::Texture, speckle::WarpMode, subset::{MaskSummary, SolveResult}};
    use ndarray::{array, Array2};

    use std::sync::Arc;
    use crate::{
        mesh::MeshSolution,
        sequence::SequenceSolution,
    };

    /// Build a minimal MeshSolution with known values for round-trip tests.
    fn make_mesh_solution() -> MeshSolution {
        let nodes = array![[0.0_f64, 0.0], [1.0, 0.0], [0.5, 1.0]];
        let elements = array![[0usize, 1, 2]];
        let centroids = crate::mesh::element_centroid_positions(&nodes, &elements);
        MeshSolution {
            nodes,
            elements,
            boundary: vec![0, 1, 2],
            exclusions: vec![],
            centroids,
            areas: array![0.5_f64],
            element_displacements: crate::displacement::Displacements::from_warps(array![[0.1_f64, 0.2, 0.0, 0.0, 0.0, 0.0,
                           0.0, 0.0, 0.0, 0.0, 0.0, 0.0]].view()),
            displacements: array![[0.1_f64, 0.2], [0.3, 0.4], [0.5, 0.6]],
            c_zncc: array![0.999_f64, 0.998, 0.997],
            warps: array![[0.1_f64, 0.2, 0.0, 0.0, 0.0, 0.0],
                      [0.3, 0.4, 0.0, 0.0, 0.0, 0.0],
                      [0.5, 0.6, 0.0, 0.0, 0.0, 0.0]],
            seed_node: 0,
            mesh_order: 1,
            subset_order: 1,
            iterations: ndarray::array![0u32, 0, 0],
            norms: ndarray::array![0.0_f64, 0.0, 0.0],
            f_img_path: PathBuf::new(),
            g_img_path: PathBuf::new(),
            solve_config: Some(crate::mesh::SolveConfig {
                max_norm: 1e-5,
                max_iterations: 50,
                subset_order: 1,
                tolerance: 0.75,
                method: crate::mesh::SolveMethod::Icgn,
                override_active: false,
                ..Default::default()
            }),
            seed: Some(crate::mesh::SeedConfig {
                coord: [0.5, 0.5],
                warp: vec![0.0; 6],
                tolerance: 0.9,
            }),
            template_shape: Some(crate::masks::MaskShape::Circle),
            template_sizes: Some(ndarray::array![8u32, 8, 8]),
            time: None,
            seams: None,
            tracks: None,
            element_size: None,
            target_number_subsets: None,
            region: None,
        }
    }

    /// Round-trip MeshSolution through save/load.
    #[test]
    fn test_mesh_round_trip() {
        let original = make_mesh_solution();
        let tmp = std::env::temp_dir().join("geopyv_test_mesh.pyv");
        save(&tmp, &GeopyvObject::Mesh(original.clone())).unwrap();

        let loaded = load(&tmp).unwrap();
        match loaded {
            GeopyvObject::Mesh(m) => {
                assert_eq!(m.nodes, original.nodes);
                assert_eq!(m.elements, original.elements);
                assert_eq!(m.boundary, original.boundary);
                assert!((m.areas[0] - original.areas[0]).abs() < 1e-15);
                assert_eq!(m.seed_node, original.seed_node);
                assert_eq!(m.mesh_order, original.mesh_order);
                let cfg = m.solve_config.as_ref().expect("solve_config should round-trip");
                let orig_cfg = original.solve_config.as_ref().unwrap();
                assert_eq!(cfg.max_iterations, orig_cfg.max_iterations);
                assert_eq!(cfg.method, orig_cfg.method);
                let seed = m.seed.as_ref().expect("seed should round-trip");
                assert_eq!(seed.coord, original.seed.as_ref().unwrap().coord);
                assert_eq!(m.template_shape, original.template_shape);
                assert_eq!(m.template_sizes, original.template_sizes);
            }
            _ => panic!("expected Mesh variant"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    /// Round-trip SequenceSolution through save/load.
    #[test]
    fn test_sequence_round_trip() {
        let sol = SequenceSolution {
            mesh_solutions: vec![Arc::new(make_mesh_solution()), Arc::new(make_mesh_solution())],
            mesh_paths: vec![],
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
            options: Some(crate::sequence::SequenceOptions {
                guide: true,
                sequential: false,
                sync: true,
                override_: false,
            }),
            border: 20,
            time: None,
            time_source: Default::default(),
            settings: None,
        };
        let tmp = std::env::temp_dir().join("geopyv_test_seq.pyv");
        save(&tmp, &GeopyvObject::Sequence(sol.clone())).unwrap();

        let loaded = load(&tmp).unwrap();
        match loaded {
            GeopyvObject::Sequence(s) => {
                assert_eq!(s.mesh_solutions.len(), 2);
                assert!(s.all_converged);
                assert!(!s.unsolvable);
                let opts = s.options.as_ref().expect("options should round-trip");
                assert!(opts.guide);
                assert!(opts.sync);
                assert_eq!(s.border, 20);
            }
            _ => panic!("expected Sequence variant"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    /// f64 values round-trip with bit-exact precision (Tier A).
    #[test]
    fn test_f64_precision() {
        let val = std::f64::consts::PI;
        let mut sol = make_mesh_solution();
        sol.displacements[[0, 0]] = val;
        let tmp = std::env::temp_dir().join("geopyv_test_f64.pyv");
        save(&tmp, &GeopyvObject::Mesh(sol)).unwrap();
        let loaded = load(&tmp).unwrap();
        match loaded {
            GeopyvObject::Mesh(m) => {
                assert_eq!(m.displacements[[0, 0]], val);
            }
            _ => panic!("expected Mesh"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    /// Invalid magic bytes return `Error::InvalidMagic`.
    #[test]
    fn test_invalid_magic() {
        let tmp = std::env::temp_dir().join("geopyv_test_bad_magic.pyv");
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(b"XXXX\x01\x00\x00\x00").unwrap();
        }
        let result = load(&tmp);
        assert!(matches!(result, Err(Error::InvalidMagic)));
        let _ = std::fs::remove_file(tmp);
    }

    /// Wrong version byte returns `Error::UnsupportedVersion`.
    #[test]
    fn test_unsupported_version() {
        let tmp = std::env::temp_dir().join("geopyv_test_bad_ver.pyv");
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(b"GPYV\x7f\x00\x00\x00").unwrap();
        }
        let result = load(&tmp);
        assert!(matches!(result, Err(Error::UnsupportedVersion(0x7f))));
        let _ = std::fs::remove_file(tmp);
    }

    fn make_particle_solution() -> ParticleSolution {
        ParticleSolution {
            coordinate_0: [1.0, 2.0],
            volume_0: 1.0,
            displacement_increments: crate::displacement::Displacements::from_warps(array![[0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]].view()),
            reference_update_register: vec![],
            track: true,
            image_0_path: None,
            calibrated: false,
            calibration: None,
            config: None,
            time: None,
        }
    }

    /// FieldSolution (with its region) round-trips through the current schema.
    #[test]
    fn test_field_region_round_trip() {
        let region = crate::field::FieldRegion {
            boundary: array![[0.0_f64, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
            exclusions: vec![array![[1.0_f64, 1.0], [2.0, 1.0], [2.0, 2.0]]],
        };
        let sol = FieldSolution {
            particles: vec![Arc::new(make_particle_solution())],
            initial_coordinates: array![[1.0_f64, 2.0]],
            vol_totals: array![1.0_f64, 1.0],
            reference_update_register: vec![],
            image_0_path: None,
            calibrated: false,
            calibration: None,
            depth: 1.0,
            track: true,
            region: Some(region.clone()),
            time: None,
            boundary_positions: None,
            exclusion_positions: vec![],
        };
        let tmp = std::env::temp_dir().join("geopyv_test_field_region.pyv");
        save(&tmp, &GeopyvObject::Field(sol)).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Field(f) => {
                let r = f.region.expect("region survives round trip");
                assert_eq!(r.boundary, region.boundary);
                assert_eq!(r.exclusions, region.exclusions);
            }
            _ => panic!("expected Field"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    fn calibrated_particle() -> ParticleSolution {
        let intmat = ndarray::array![[2000.0, 0.0, 640.0], [0.0, 2000.0, 480.0], [0.0, 0.0, 1.0]];
        let mut extmat = Array2::<f64>::eye(4);
        extmat[[2, 3]] = 500.0;
        let cal = crate::calibration::CameraModel::new(intmat, [-0.1, 0.01, 0.0, 0.0, 0.0], crate::calibration::Surface::Plane(crate::calibration::Plane::new(extmat).unwrap()), "mm".into()).unwrap();
        ParticleSolution {
            coordinate_0: [1.0, 2.0],
            volume_0: 0.5,
            displacement_increments: crate::displacement::Displacements::zeros(2, 1),
            reference_update_register: vec![],
            track: true,
            image_0_path: None,
            calibrated: true,
            calibration: Some(cal),
            config: None,
            time: None,
        }
    }

    /// A calibrated particle keeps its camera model through save/load.
    #[test]
    fn calibration_round_trips() {
        let p = calibrated_particle();
        let tmp = std::env::temp_dir().join("geopyv_test_calibration_round_trip.pyv");
        save(&tmp, &GeopyvObject::Particle(p.clone())).unwrap();
        let GeopyvObject::Particle(l) = load(&tmp).unwrap() else { panic!("expected Particle") };
        let _ = std::fs::remove_file(tmp);
        let (a, b) = (p.calibration.unwrap(), l.calibration.expect("calibration lost"));
        assert_eq!(a.intrinsic_matrix, b.intrinsic_matrix);
        assert_eq!(a.units, b.units);
        assert_eq!(a.distortion_coefficients, b.distortion_coefficients);
        let pt = ndarray::array![[100.0, 700.0]];
        assert_eq!(a.image_to_object(pt.view()), b.image_to_object(pt.view()));
    }

    /// `time` survives a current-format round trip on every solution type.
    #[test]
    fn test_time_round_trip() {
        let mut m = make_mesh_solution();
        m.time = Some((0.5, 0.75));
        let tmp = std::env::temp_dir().join("geopyv_test_time_mesh.pyv");
        save(&tmp, &GeopyvObject::Mesh(m.clone())).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Mesh(l) => assert_eq!(l.time, Some((0.5, 0.75))),
            _ => panic!("expected Mesh"),
        }
        let mut seq = SequenceSolution::from_mesh_solution(Arc::new(m));
        seq.time_source = crate::timing::TimeSource::Filename("date-time".into());
        save(&tmp, &GeopyvObject::Sequence(seq)).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Sequence(s) => {
                assert_eq!(s.time, Some(vec![0.5, 0.75]));
                assert_eq!(s.time_source, crate::timing::TimeSource::Filename("date-time".into()));
                assert_eq!(s.mesh_solutions[0].time, Some((0.5, 0.75)));
            }
            _ => panic!("expected Sequence"),
        }
        let mut p = make_particle_solution();
        p.time = Some(vec![0.0, 0.1]);
        save(&tmp, &GeopyvObject::Particle(p)).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Particle(l) => assert_eq!(l.time, Some(vec![0.0, 0.1])),
            _ => panic!("expected Particle"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    /// Loading a nonexistent file returns `Error::FileNotFound`.
    #[test]
    fn test_file_not_found() {
        let result = load("/nonexistent/path/file.pyv");
        assert!(matches!(result, Err(Error::FileNotFound(_))));
    }

    /// Round-trip through the current (`CURRENT_VERSION`) format: a `Subset`
    /// with `eta_omitted = Some(...)` survives `save`/`load` unchanged.
    #[test]
    fn test_subset_eta_omitted_round_trips() {
        let sol = SubsetSolution {
            coord: [5.0, 5.0],
            mask: MaskSummary { shape: crate::masks::MaskShape::Circle, size: 25, n_px: 1961 },
            ref_image: PathBuf::from("ref.jpg"),
            target_image: PathBuf::from("tar.jpg"),
            result: SolveResult {
                warp: vec![0.0; 6],
                c_zncc: 0.99,
                c_znssd: 0.02,
                iterations: 3,
                converged: true,
                quality_ok: true,
                history: vec![],
                max_norm: 1e-5,
                tolerance: 0.75,
                subset_order: 1,
                max_iterations: 50,
                method: crate::mesh::SolveMethod::Icgn,
                eta_omitted: Some((0.0123, 0.0456)),
                texture: Texture::Deformable,
            },
            std_dev: 71.5,
            sssig: 430193.5,
            delta_f: 3166.75,
            time: None,
            seams: None,
            initial_warp: None,
        };
        let tmp = std::env::temp_dir().join("geopyv_test_eta_omitted_round_trip.pyv");
        save(&tmp, &GeopyvObject::Subset(sol.clone())).unwrap();
        let loaded = load(&tmp).unwrap();
        match loaded {
            GeopyvObject::Subset(s) => {
                assert_eq!(s.result.eta_omitted, Some((0.0123, 0.0456)));
            }
            _ => panic!("expected Subset variant"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    fn seam_subset_solution() -> SubsetSolution {
        use crate::seam::*;
        let line = SeamLine { kind: EdgeKind::Hinge, theta: 0.3, c: 7.5, t: 120.0 };
        let pass = SeamPass { stage: SeamStage::Pass1, t_bend: 12.0, hinge: Some(line), jump: None,
                              decision: SeamDecision::Cut(EdgeKind::Hinge) };
        SubsetSolution {
            coord: [101.5, 99.0],
            mask: MaskSummary { shape: crate::masks::MaskShape::Circle, size: 40, n_px: 3000 },
            ref_image: PathBuf::from("ref.png"),
            target_image: PathBuf::from("tar.png"),
            result: SolveResult {
                warp: vec![0.5, 0.1, 0.01, 0.0, 0.0, 0.02], c_zncc: 0.99, c_znssd: 0.02, iterations: 4,
                converged: true, quality_ok: true, history: vec![], max_norm: 1e-5, tolerance: 0.0,
                subset_order: 1, max_iterations: 80, method: crate::mesh::SolveMethod::Icgn,
                eta_omitted: None,
                texture: Texture::Deformable,
            },
            std_dev: 50.0,
            sssig: 1.0e5,
            delta_f: 3000.0,
            time: Some((0.0, 1.0)),
            seams: Some(SeamRecord {
                plain_coord: [100.0, 99.0],
                plain_warp: vec![0.49, 0.1, 0.012, 0.0, 0.0, 0.02],
                moved: Some([1.5, 0.0]),
                action: SeamAction::Cut,
                lines: vec![line],
                gap: 3.0,
                passes: vec![pass],
                h: 6.0,
                levels: SeamLevels::image_free(5025, 6.0),
                flags: vec![SeamFlag::SecondLineNearCentre],
            }),
            initial_warp: None,
        }
    }

    /// A subset carrying a seam record survives `save`/`load` unchanged.
    #[test]
    fn test_subset_seams_round_trip() {
        let sol = seam_subset_solution();
        let tmp = std::env::temp_dir().join("geopyv_test_seams_round_trip.pyv");
        save(&tmp, &GeopyvObject::Subset(sol.clone())).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Subset(s) => assert_eq!(s.seams, sol.seams),
            _ => panic!("expected Subset variant"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    /// A mesh carrying an adaptive-masking record survives `save`/`load`.
    #[test]
    fn test_mesh_seams_round_trip() {
        let mut m = make_mesh_solution();
        let n = m.nodes.nrows();
        m.seams = Some(crate::mesh::MeshSeams {
            plain_nodes: m.nodes.clone(),
            plain_warps: ndarray::Array2::zeros((n, 6)),
            flagged: vec![true, false, false],
            sent: vec![true, true, false],
            rounds: 2,
            noise_source: crate::screen::NoiseSource::Default { sigma: 2.0 },
            noise_scale: ndarray::array![0.007, 0.006, 0.008],
            still_mismatch: None,
            h: 6.1,
            records: vec![seam_subset_solution().seams, None, None],
        });
        let tmp = std::env::temp_dir().join("geopyv_test_mesh_seams_round_trip.pyv");
        save(&tmp, &GeopyvObject::Mesh(m.clone())).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Mesh(l) => assert_eq!(l.seams, m.seams),
            _ => panic!("expected Mesh"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    /// A tracked mesh's per-subset history survives a save/load round trip.
    #[test]
    fn test_mesh_tracks_round_trip() {
        let mut m = make_mesh_solution();
        let n = m.nodes.nrows();
        let w = ndarray::Array2::from_shape_fn((n, 6), |(i, k)| 0.01 * (i * 6 + k) as f64);
        m.tracks = Some(crate::mesh::NodeTracks {
            id: (0..n as u64).map(|i| 10 + i).collect(),
            origin: m.nodes.clone(),
            position: m.nodes.clone() + 0.5,
            reference_warp: w.clone(),
            increment: w.clone() * 2.0,
            warp: w * 3.0,
        });
        let tmp = std::env::temp_dir().join("geopyv_test_tracks.pyv");
        save(&tmp, &GeopyvObject::Mesh(m.clone())).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Mesh(l) => assert_eq!(l.tracks, m.tracks),
            _ => panic!("expected Mesh"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    /// The rigid texture survives a current-format round trip on a subset
    /// result and a mesh config.
    #[test]
    fn test_texture_round_trip() {
        let mut sol = seam_subset_solution();
        sol.result.texture = Texture::Rigid;
        let tmp = std::env::temp_dir().join("geopyv_test_texture_subset.pyv");
        save(&tmp, &GeopyvObject::Subset(sol)).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Subset(s) => assert_eq!(s.result.texture, Texture::Rigid),
            _ => panic!("expected Subset variant"),
        }
        let _ = std::fs::remove_file(tmp);
        let mut m = make_mesh_solution();
        m.solve_config.as_mut().unwrap().texture = Texture::Rigid;
        let tmp = std::env::temp_dir().join("geopyv_test_texture_mesh.pyv");
        save(&tmp, &GeopyvObject::Mesh(m)).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Mesh(l) => assert_eq!(l.solve_config.map(|c| c.texture), Some(Texture::Rigid)),
            _ => panic!("expected Mesh"),
        }
        let _ = std::fs::remove_file(tmp);
    }

    fn a_speckle() -> Speckle {
        Speckle::new(
            "/tmp".into(), "s".into(), ".png".into(), (64, 48), 10.0, 30,
            crate::speckle::Progression::Deformation, [0.0; 12], [32.0, 24.0], 0.0, 0.0,
            WarpMode::None, 2, crate::speckle::ScaleType::Lin,
        ).unwrap()
    }

    /// Grain settings survive a current-format round trip.
    #[test]
    fn test_speckle_grains_round_trip() {
        use crate::speckle::{GrainRotation, GrainShape};
        let sp = a_speckle().with_grains(GrainShape::Ellipse { aspect: 4.0 }, GrainRotation::None).unwrap()
            .with_overlap(crate::speckle::GrainOverlap::Opaque).with_no_overlap(0.4).unwrap();
        let tmp = std::env::temp_dir().join("geopyv_test_speckle_grains.pyv");
        save(&tmp, &GeopyvObject::Speckle(sp)).unwrap();
        match load(&tmp).unwrap() {
            GeopyvObject::Speckle(s) => {
                assert_eq!(s.grain_shape, GrainShape::Ellipse { aspect: 4.0 });
                assert_eq!(s.grain_rotation, GrainRotation::None);
                assert_eq!(s.grain_overlap, crate::speckle::GrainOverlap::Opaque);
                assert_eq!(s.no_overlap, Some(0.4));
            }
            _ => panic!("expected Speckle"),
        }
        let _ = std::fs::remove_file(tmp);
    }

}
