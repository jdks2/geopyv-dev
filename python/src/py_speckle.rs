//! PyO3 wrapper for `geopyv_dev::speckle`: the generic `Speckle` image
//! generator, its materials (`gp.speckle.material`) and deformations
//! (`gp.speckle.deformation`).

use std::sync::Arc;

use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;
use numpy::PyArrayMethods;
use pyo3::types::PyDict;

use geopyv_dev::displacement::PointDisplacement;
use geopyv_dev::mesh::Texture;
use geopyv_dev::soil::{SoilConfig, SoilKind};
use geopyv_dev::speckle::{GrainOverlap, GrainRotation, GrainShape, Progression, ScaleType, ShearBandOption, Speckle, WarpMode};

use crate::Error;

fn value_error(m: impl Into<String>) -> PyErr {
    PyValueError::new_err(m.into())
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

/// The soil settings shared by `Sand` and `Clay`, checked.
#[allow(clippy::too_many_arguments)]
fn soil_config(
    py: Python<'_>,
    kind: SoilKind,
    matrix_brightness: f64,
    artificial_seeding_brightness: f64,
    artificial_seeding_ratio: f64,
    matrix_spread: Option<f64>,
    artificial_seeding_spread: f64,
    grain_sizes: &str,
    particle_size_distribution: Option<Vec<Vec<f64>>>,
    d_p: f64,
    aspect_ratio: Option<f64>,
    aspect_ratio_std: Option<f64>,
    outline_report: Option<&str>,
    lens_blur: f64,
    grain_tilt: f64,
    grain_dome: f64,
    grain_rim: f64,
    grain_texture: f64,
    grain_texture_size: f64,
) -> PyResult<SoilConfig> {
    let (m, sb, asr) = (matrix_brightness, artificial_seeding_brightness, artificial_seeding_ratio);
    let mut c = match kind {
        SoilKind::Clay => SoilConfig::clay(m, sb, asr),
        SoilKind::Sand => SoilConfig::sand(m, sb, asr),
    };
    if let Some(v) = matrix_spread { c.matrix_spread = v; }
    c.seed_spread = artificial_seeding_spread;
    let distribution = match grain_sizes {
        "uniform" => {
            if particle_size_distribution.is_some() || aspect_ratio_std.is_some() {
                return Err(value_error("particle_size_distribution and aspect_ratio_std need grain_sizes=\"distribution\""));
            }
            false
        }
        "distribution" => {
            if particle_size_distribution.is_none() {
                return Err(value_error("grain_sizes=\"distribution\" needs particle_size_distribution"));
            }
            true
        }
        other => return Err(value_error(format!("grain_sizes must be 'uniform' or 'distribution', got {other:?}"))),
    };
    if let Some(rows) = particle_size_distribution {
        c.psd = rows
            .into_iter()
            .map(|r| <[f64; 2]>::try_from(r.as_slice())
                .map_err(|_| value_error("particle_size_distribution must be an (n, 2) array of size, % passing")))
            .collect::<PyResult<_>>()?;
    }
    c.d_p = d_p;
    // a QicPic particle report: the sand's own outline statistics, and its
    // aspect ratio where not given
    if let Some(path) = outline_report {
        let st = py.import_bound("geopyv_dev._qicpic")?.call_method1("calibrate", (path,))?;
        let st = st.downcast::<PyDict>()?;
        let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
            st.get_item(k)?.ok_or_else(|| value_error(format!("outline statistics lack {k:?}")))
        };
        c.outlines = Some(geopyv_dev::soil::OutlineStats {
            irregularity: get("irregularity")?.extract()?,
            irregularity_sd: get("irregularity_sd")?.extract()?,
            profile: get("profile")?.extract()?,
            profile_sd: get("profile_sd")?.extract()?,
            dent: get("dent")?.extract()?,
        });
        c.aspect_ratio = get("aspect_ratio")?.extract()?;
        if distribution {
            c.aspect_ratio_sd = get("aspect_ratio_sd")?.extract()?;
        }
    }
    if let Some(v) = aspect_ratio { c.aspect_ratio = v; }
    if let Some(v) = aspect_ratio_std { c.aspect_ratio_sd = v; }
    c.blur = lens_blur;
    c.grain_tilt = grain_tilt;
    c.grain_dome = grain_dome;
    c.grain_rim = grain_rim;
    c.grain_texture = grain_texture;
    c.texture_size = grain_texture_size;
    c.validate().map_err(|e| value_error(e.to_string()))?;
    Ok(c)
}

fn grain_sizes_name(c: &SoilConfig) -> &'static str {
    if c.psd.is_empty() && c.aspect_ratio_sd == 0.0 { "uniform" } else { "distribution" }
}

fn psd_rows(c: &SoilConfig) -> Option<Vec<[f64; 2]>> {
    (!c.psd.is_empty()).then(|| c.psd.clone())
}

/// Sand: packed grains in layers, a share of them dyed (artificial seeding);
/// the nearest grain is seen.
///
/// Parameters
/// ----------
/// matrix_brightness : float
///     Average brightness of the natural sand grains, grey levels 0-255.
/// artificial_seeding_brightness : float
///     Average brightness of the dyed grains.
/// artificial_seeding_ratio : float
///     Chance that a grain is dyed, 0 to 1.
/// matrix_spread : float, optional
///     Grain-to-grain spread of the natural grains, a fraction of
///     ``matrix_brightness``. Default 0.15.
/// artificial_seeding_spread : float, optional
///     Grain-to-grain spread of the dyed grains, a fraction of
///     ``artificial_seeding_brightness``. Default 0.09.
/// grain_sizes : {"uniform", "distribution"}, optional
///     ``"uniform"`` (default): every grain ``d_p`` and ``aspect_ratio``;
///     ``"distribution"``: sizes from ``particle_size_distribution`` and
///     aspect ratios spread by ``aspect_ratio_std``.
/// particle_size_distribution : array (n, 2), optional
///     Cumulative size curve: particle size (any length unit; EQPC) and %
///     by mass passing, sizes increasing. A full curve or a few points such
///     as x10, x50 and x90 (extended log-normally past its ends).
/// d_p : float, optional
///     Median particle diameter (x50) / pixel size. Default 6.
/// aspect_ratio : float, optional
///     Narrowest / widest width, <= 1 (the mean with ``"distribution"``).
///     Default 1, or the ``outline_report``'s.
/// aspect_ratio_std : float, optional
///     Its standard deviation over the grains (``"distribution"`` only).
/// outline_report : str, optional
///     Path to a QicPic particle report (.docx): the sand's own outline
///     statistics (and aspect ratio unless given). Without it, those of
///     Leighton Buzzard sand.
/// depth_layers : int, optional
///     Number of grain layers; deeper grains show through gaps. Default 6.
/// lens_blur : float, optional
///     Lens blur width (px) over the whole image; 0 (default) for none.
/// grain_tilt, grain_dome, grain_rim, grain_texture : float, optional
///     Brightness inside each grain, fractions of its brightness (defaults
///     0.14, 0.17, 0, 0.085; 0 turns each off): brighter towards one side,
///     spread of the change from edge to centre, darker at the edge, and a
///     patchy texture.
/// grain_texture_size : float, optional
///     Feature size of that texture, grain diameters. Default 0.10.
/// rigid_grains : bool, optional
///     ``True`` (default): each grain keeps its shape and turns with the
///     material; ``False``: each grain is stretched with the material at its
///     centre.
#[gen_stub_pyclass]
#[pyclass(name = "Sand", module = "geopyv_dev.speckle.material")]
#[derive(Clone)]
pub struct PySand {
    pub(crate) config: SoilConfig,
    pub(crate) rigid_grains: bool,
    pub(crate) outline_report: Option<String>,
}

#[gen_stub_pymethods]

#[pymethods]
impl PySand {
    #[new]
    #[pyo3(signature = (matrix_brightness, artificial_seeding_brightness, artificial_seeding_ratio, *,
                        matrix_spread=0.15, artificial_seeding_spread=0.09, grain_sizes="uniform",
                        particle_size_distribution=None, d_p=6.0, aspect_ratio=None, aspect_ratio_std=None,
                        outline_report=None, depth_layers=6, lens_blur=0.0, grain_tilt=0.14, grain_dome=0.17,
                        grain_rim=0.0, grain_texture=0.085, grain_texture_size=0.10, rigid_grains=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        matrix_brightness: f64,
        artificial_seeding_brightness: f64,
        artificial_seeding_ratio: f64,
        matrix_spread: f64,
        artificial_seeding_spread: f64,
        grain_sizes: &str,
        particle_size_distribution: Option<Vec<Vec<f64>>>,
        d_p: f64,
        aspect_ratio: Option<f64>,
        aspect_ratio_std: Option<f64>,
        outline_report: Option<String>,
        depth_layers: usize,
        lens_blur: f64,
        grain_tilt: f64,
        grain_dome: f64,
        grain_rim: f64,
        grain_texture: f64,
        grain_texture_size: f64,
        rigid_grains: bool,
    ) -> PyResult<Self> {
        let mut config = soil_config(
            py, SoilKind::Sand, matrix_brightness, artificial_seeding_brightness, artificial_seeding_ratio,
            Some(matrix_spread), artificial_seeding_spread, grain_sizes, particle_size_distribution, d_p,
            aspect_ratio, aspect_ratio_std, outline_report.as_deref(), lens_blur, grain_tilt, grain_dome,
            grain_rim, grain_texture, grain_texture_size,
        )?;
        config.depth_layers = depth_layers;
        config.validate().map_err(|e| value_error(e.to_string()))?;
        Ok(PySand { config, rigid_grains, outline_report })
    }

    /// Average brightness of the natural sand grains, grey levels 0-255.
    #[getter] fn matrix_brightness(&self) -> f64 { self.config.matrix_brightness }
    /// Average brightness of the dyed grains.
    #[getter] fn artificial_seeding_brightness(&self) -> f64 { self.config.seed_brightness }
    /// Chance that a grain is dyed, 0 to 1.
    #[getter] fn artificial_seeding_ratio(&self) -> f64 { self.config.asr }
    /// Grain-to-grain spread of the natural grains, a fraction of
    /// ``matrix_brightness``. Default 0.15.
    #[getter] fn matrix_spread(&self) -> f64 { self.config.matrix_spread }
    /// Grain-to-grain spread of the dyed grains, a fraction of
    /// ``artificial_seeding_brightness``. Default 0.09.
    #[getter] fn artificial_seeding_spread(&self) -> f64 { self.config.seed_spread }
    /// ``"uniform"`` (default): every grain ``d_p`` and ``aspect_ratio``;
    /// ``"distribution"``: sizes from ``particle_size_distribution`` and
    /// aspect ratios spread by ``aspect_ratio_std``.
    #[getter] fn grain_sizes(&self) -> &'static str { grain_sizes_name(&self.config) }
    /// Cumulative size curve: particle size (any length unit; EQPC) and %
    /// by mass passing, sizes increasing. A full curve or a few points such
    /// as x10, x50 and x90 (extended log-normally past its ends).
    #[getter] fn particle_size_distribution(&self) -> Option<Vec<[f64; 2]>> { psd_rows(&self.config) }
    /// Median particle diameter (x50) / pixel size. Default 6.
    #[getter] fn d_p(&self) -> f64 { self.config.d_p }
    /// Narrowest / widest width, <= 1 (the mean with ``"distribution"``).
    /// Default 1, or the ``outline_report``'s.
    #[getter] fn aspect_ratio(&self) -> f64 { self.config.aspect_ratio }
    /// Its standard deviation over the grains (``"distribution"`` only).
    #[getter] fn aspect_ratio_std(&self) -> f64 { self.config.aspect_ratio_sd }
    /// Path to a QicPic particle report (.docx): the sand's own outline
    /// statistics (and aspect ratio unless given). Without it, those of
    /// Leighton Buzzard sand.
    #[getter] fn outline_report(&self) -> Option<String> { self.outline_report.clone() }
    /// Number of grain layers; deeper grains show through gaps. Default 6.
    #[getter] fn depth_layers(&self) -> usize { self.config.depth_layers }
    /// Lens blur width (px) over the whole image; 0 (default) for none.
    /// grain_tilt, grain_dome, grain_rim, grain_texture : float, optional
    /// Brightness inside each grain, fractions of its brightness (defaults
    /// 0.14, 0.17, 0, 0.085; 0 turns each off): brighter towards one side,
    /// spread of the change from edge to centre, darker at the edge, and a
    /// patchy texture.
    #[getter] fn lens_blur(&self) -> f64 { self.config.blur }
    /// Brightness rise towards one side of each grain, a fraction of its brightness (0: off).
    #[getter] fn grain_tilt(&self) -> f64 { self.config.grain_tilt }
    /// Spread of each grain's brightness from edge to centre, a fraction of its brightness (0: off).
    #[getter] fn grain_dome(&self) -> f64 { self.config.grain_dome }
    /// Darkening at each grain's edge, a fraction of its brightness (0: off).
    #[getter] fn grain_rim(&self) -> f64 { self.config.grain_rim }
    /// Strength of each grain's patchy texture, a fraction of its brightness (0: off).
    #[getter] fn grain_texture(&self) -> f64 { self.config.grain_texture }
    /// Feature size of that texture, grain diameters. Default 0.10.
    #[getter] fn grain_texture_size(&self) -> f64 { self.config.texture_size }
    /// ``True`` (default): each grain keeps its shape and turns with the
    /// material; ``False``: each grain is stretched with the material at its
    /// centre.
    #[getter] fn rigid_grains(&self) -> bool { self.rigid_grains }

    fn __repr__(&self) -> String {
        format!("Sand(matrix_brightness={}, artificial_seeding_brightness={}, artificial_seeding_ratio={}, d_p={})",
                self.config.matrix_brightness, self.config.seed_brightness, self.config.asr, self.config.d_p)
    }
}

/// Clay: dyed sand grains (artificial seeding) on a clay matrix whose own
/// fine pattern deforms with the clay. By default the grains keep their
/// shape, as real sand grains do.
///
/// Parameters as for ``Sand``, except: ``artificial_seeding_ratio`` is the
/// share of the image covered by dyed grains (below 0.55);
/// ``matrix_spread`` (default 0.05) is the strength of the clay's own
/// pattern; ``matrix_pattern_size`` (default 10 px) its feature size; there
/// is no ``depth_layers``. ``rigid_grains=False`` stretches each grain with
/// the clay at its centre.
#[gen_stub_pyclass]
#[pyclass(name = "Clay", module = "geopyv_dev.speckle.material")]
#[derive(Clone)]
pub struct PyClay {
    pub(crate) config: SoilConfig,
    pub(crate) rigid_grains: bool,
    pub(crate) outline_report: Option<String>,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyClay {
    #[new]
    #[pyo3(signature = (matrix_brightness, artificial_seeding_brightness, artificial_seeding_ratio, *,
                        matrix_spread=0.05, artificial_seeding_spread=0.09, grain_sizes="uniform",
                        particle_size_distribution=None, d_p=6.0, aspect_ratio=None, aspect_ratio_std=None,
                        outline_report=None, matrix_pattern_size=10.0, lens_blur=0.0, grain_tilt=0.14,
                        grain_dome=0.17, grain_rim=0.0, grain_texture=0.085, grain_texture_size=0.10,
                        rigid_grains=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        matrix_brightness: f64,
        artificial_seeding_brightness: f64,
        artificial_seeding_ratio: f64,
        matrix_spread: f64,
        artificial_seeding_spread: f64,
        grain_sizes: &str,
        particle_size_distribution: Option<Vec<Vec<f64>>>,
        d_p: f64,
        aspect_ratio: Option<f64>,
        aspect_ratio_std: Option<f64>,
        outline_report: Option<String>,
        matrix_pattern_size: f64,
        lens_blur: f64,
        grain_tilt: f64,
        grain_dome: f64,
        grain_rim: f64,
        grain_texture: f64,
        grain_texture_size: f64,
        rigid_grains: bool,
    ) -> PyResult<Self> {
        let mut config = soil_config(
            py, SoilKind::Clay, matrix_brightness, artificial_seeding_brightness, artificial_seeding_ratio,
            Some(matrix_spread), artificial_seeding_spread, grain_sizes, particle_size_distribution, d_p,
            aspect_ratio, aspect_ratio_std, outline_report.as_deref(), lens_blur, grain_tilt, grain_dome,
            grain_rim, grain_texture, grain_texture_size,
        )?;
        config.pattern_size = matrix_pattern_size;
        config.validate().map_err(|e| value_error(e.to_string()))?;
        Ok(PyClay { config, rigid_grains, outline_report })
    }

    /// Average brightness of the natural sand grains, grey levels 0-255.
    #[getter] fn matrix_brightness(&self) -> f64 { self.config.matrix_brightness }
    /// Average brightness of the dyed grains.
    #[getter] fn artificial_seeding_brightness(&self) -> f64 { self.config.seed_brightness }
    /// Share of the image covered by dyed grains (below 0.55).
    #[getter] fn artificial_seeding_ratio(&self) -> f64 { self.config.asr }
    /// Strength of the clay's own fine pattern. Default 0.05.
    #[getter] fn matrix_spread(&self) -> f64 { self.config.matrix_spread }
    /// Grain-to-grain spread of the dyed grains, a fraction of
    /// ``artificial_seeding_brightness``. Default 0.09.
    #[getter] fn artificial_seeding_spread(&self) -> f64 { self.config.seed_spread }
    /// ``"uniform"`` (default): every grain ``d_p`` and ``aspect_ratio``;
    /// ``"distribution"``: sizes from ``particle_size_distribution`` and
    /// aspect ratios spread by ``aspect_ratio_std``.
    #[getter] fn grain_sizes(&self) -> &'static str { grain_sizes_name(&self.config) }
    /// Cumulative size curve: particle size (any length unit; EQPC) and %
    /// by mass passing, sizes increasing. A full curve or a few points such
    /// as x10, x50 and x90 (extended log-normally past its ends).
    #[getter] fn particle_size_distribution(&self) -> Option<Vec<[f64; 2]>> { psd_rows(&self.config) }
    /// Median particle diameter (x50) / pixel size. Default 6.
    #[getter] fn d_p(&self) -> f64 { self.config.d_p }
    /// Narrowest / widest width, <= 1 (the mean with ``"distribution"``).
    /// Default 1, or the ``outline_report``'s.
    #[getter] fn aspect_ratio(&self) -> f64 { self.config.aspect_ratio }
    /// Its standard deviation over the grains (``"distribution"`` only).
    #[getter] fn aspect_ratio_std(&self) -> f64 { self.config.aspect_ratio_sd }
    /// Path to a QicPic particle report (.docx): the sand's own outline
    /// statistics (and aspect ratio unless given). Without it, those of
    /// Leighton Buzzard sand.
    #[getter] fn outline_report(&self) -> Option<String> { self.outline_report.clone() }
    /// Feature size of the clay's own pattern, px. Default 10.
    #[getter] fn matrix_pattern_size(&self) -> f64 { self.config.pattern_size }
    /// Lens blur width (px) over the whole image; 0 (default) for none.
    /// grain_tilt, grain_dome, grain_rim, grain_texture : float, optional
    /// Brightness inside each grain, fractions of its brightness (defaults
    /// 0.14, 0.17, 0, 0.085; 0 turns each off): brighter towards one side,
    /// spread of the change from edge to centre, darker at the edge, and a
    /// patchy texture.
    #[getter] fn lens_blur(&self) -> f64 { self.config.blur }
    /// Brightness rise towards one side of each grain, a fraction of its brightness (0: off).
    #[getter] fn grain_tilt(&self) -> f64 { self.config.grain_tilt }
    /// Spread of each grain's brightness from edge to centre, a fraction of its brightness (0: off).
    #[getter] fn grain_dome(&self) -> f64 { self.config.grain_dome }
    /// Darkening at each grain's edge, a fraction of its brightness (0: off).
    #[getter] fn grain_rim(&self) -> f64 { self.config.grain_rim }
    /// Strength of each grain's patchy texture, a fraction of its brightness (0: off).
    #[getter] fn grain_texture(&self) -> f64 { self.config.grain_texture }
    /// Feature size of that texture, grain diameters. Default 0.10.
    #[getter] fn grain_texture_size(&self) -> f64 { self.config.texture_size }

    /// ``True`` (default): each grain keeps its shape and turns with the
    /// clay; ``False``: each grain is stretched with the clay at its centre.
    #[getter] fn rigid_grains(&self) -> bool { self.rigid_grains }

    fn __repr__(&self) -> String {
        format!("Clay(matrix_brightness={}, artificial_seeding_brightness={}, artificial_seeding_ratio={}, d_p={})",
                self.config.matrix_brightness, self.config.seed_brightness, self.config.asr, self.config.d_p)
    }
}

/// Synthetic speckle: Gaussian grains on a black background. Kept for
/// comparison; prefer ``Sand`` or ``Clay``.
///
/// Parameters
/// ----------
/// grain_radius : float
///     Grain size, px: each grain is ``exp(-r^2 / s^2)`` with
///     ``s = grain_radius / 2``.
/// n_grains : int, optional
///     Number of grains, placed at random (they may overlap). Give this or
///     ``coverage``.
/// coverage : float, optional
///     Place grains so that none overlap, adding them at random until this
///     share of the image is covered.
/// rigid_grains : bool, optional
///     ``True`` (default): each grain keeps its shape and only its centre
///     moves (it turns with the material when not round). ``False``: each
///     grain is drawn through the deformation at its centre, so a uniform
///     deformation gives exactly the warped reference image (round,
///     overlapping grains only).
/// grain_shape : {"round", "ellipse"}, optional
///     Default ``"round"``.
/// aspect_ratio : float, optional
///     Narrowest / widest width (< 1) of ``"ellipse"`` grains (required
///     there); random orientation, the round grain's area.
/// grain_rotation : {"material", "none"}, optional
///     Whether a non-round grain turns with the material at its centre.
///     Default ``"material"``.
/// grain_overlap : {"add", "opaque"}, optional
///     ``"add"`` (default): overlapping grains add, clipped at 255;
///     ``"opaque"``: each grain has a random depth and a pixel shows the
///     topmost grain covering it.
#[gen_stub_pyclass]
#[pyclass(name = "Synthetic", module = "geopyv_dev.speckle.material")]
#[derive(Clone)]
pub struct PySynthetic {
    grain_radius: f64,
    n_grains: Option<usize>,
    coverage: Option<f64>,
    rigid_grains: bool,
    grain_shape: GrainShape,
    grain_rotation: GrainRotation,
    grain_overlap: GrainOverlap,
}

#[gen_stub_pymethods]

#[pymethods]
impl PySynthetic {
    #[new]
    #[pyo3(signature = (grain_radius, n_grains=None, *, coverage=None, rigid_grains=true, grain_shape="round",
                        aspect_ratio=None, grain_rotation="material", grain_overlap="add"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        grain_radius: f64,
        n_grains: Option<usize>,
        coverage: Option<f64>,
        rigid_grains: bool,
        grain_shape: &str,
        aspect_ratio: Option<f64>,
        grain_rotation: &str,
        grain_overlap: &str,
    ) -> PyResult<Self> {
        if !(grain_radius > 0.0) {
            return Err(value_error("grain_radius must be > 0"));
        }
        match (n_grains, coverage) {
            (Some(0), _) => return Err(value_error("n_grains must be >= 1")),
            (Some(_), None) | (None, Some(_)) => {}
            _ => return Err(value_error("give n_grains or coverage, not both")),
        }
        if let Some(c) = coverage {
            if !(c > 0.0 && c < 1.0) {
                return Err(value_error("coverage must be between 0 and 1"));
            }
        }
        let grain_shape = match (grain_shape, aspect_ratio) {
            ("round", None) => GrainShape::Round,
            ("round", Some(_)) => return Err(value_error("aspect_ratio applies to grain_shape=\"ellipse\" only")),
            ("ellipse", Some(a)) if a > 0.0 && a <= 1.0 => GrainShape::Ellipse { aspect: 1.0 / a },
            ("ellipse", Some(_)) => return Err(value_error("aspect_ratio must be in (0, 1]")),
            ("ellipse", None) => return Err(value_error("grain_shape=\"ellipse\" needs aspect_ratio")),
            (other, _) => return Err(value_error(format!("grain_shape must be 'round' or 'ellipse', got {other:?}"))),
        };
        let grain_rotation = match grain_rotation {
            "material" => GrainRotation::Material,
            "none" => GrainRotation::None,
            other => return Err(value_error(format!("grain_rotation must be 'material' or 'none', got {other:?}"))),
        };
        let grain_overlap = match grain_overlap {
            "add" => GrainOverlap::Add,
            "opaque" => GrainOverlap::Opaque,
            other => return Err(value_error(format!("grain_overlap must be 'add' or 'opaque', got {other:?}"))),
        };
        if !rigid_grains && (grain_shape != GrainShape::Round || grain_overlap != GrainOverlap::Add || coverage.is_some()) {
            return Err(value_error(
                "rigid_grains=False needs round, overlapping grains (grain_shape=\"round\", grain_overlap=\"add\", no coverage)",
            ));
        }
        Ok(PySynthetic { grain_radius, n_grains, coverage, rigid_grains, grain_shape, grain_rotation, grain_overlap })
    }

    /// Grain size, px: each grain is ``exp(-r^2 / s^2)`` with
    /// ``s = grain_radius / 2``.
    #[getter] fn grain_radius(&self) -> f64 { self.grain_radius }
    /// Number of grains, placed at random (they may overlap). Give this or
    /// ``coverage``.
    #[getter] fn n_grains(&self) -> Option<usize> { self.n_grains }
    /// Place grains so that none overlap, adding them at random until this
    /// share of the image is covered.
    #[getter] fn coverage(&self) -> Option<f64> { self.coverage }
    /// ``True`` (default): each grain keeps its shape and only its centre
    /// moves (it turns with the material when not round). ``False``: each
    /// grain is drawn through the deformation at its centre, so a uniform
    /// deformation gives exactly the warped reference image (round,
    /// overlapping grains only).
    #[getter] fn rigid_grains(&self) -> bool { self.rigid_grains }
    /// Default ``"round"``.
    #[getter]
    fn grain_shape(&self) -> &'static str {
        match self.grain_shape { GrainShape::Round => "round", GrainShape::Ellipse { .. } => "ellipse" }
    }
    /// Narrowest / widest width (< 1) of ``"ellipse"`` grains (required
    /// there); random orientation, the round grain's area.
    #[getter]
    fn aspect_ratio(&self) -> Option<f64> {
        match self.grain_shape { GrainShape::Round => None, GrainShape::Ellipse { aspect } => Some(1.0 / aspect) }
    }
    /// Whether a non-round grain turns with the material at its centre.
    /// Default ``"material"``.
    #[getter]
    fn grain_rotation(&self) -> &'static str {
        match self.grain_rotation { GrainRotation::Material => "material", GrainRotation::None => "none" }
    }
    /// ``"add"`` (default): overlapping grains add, clipped at 255;
    /// ``"opaque"``: each grain has a random depth and a pixel shows the
    /// topmost grain covering it.
    #[getter]
    fn grain_overlap(&self) -> &'static str {
        match self.grain_overlap { GrainOverlap::Add => "add", GrainOverlap::Opaque => "opaque" }
    }

    fn __repr__(&self) -> String {
        match (self.n_grains, self.coverage) {
            (Some(n), _) => format!("Synthetic(grain_radius={}, n_grains={n})", self.grain_radius),
            (_, c) => format!("Synthetic(grain_radius={}, coverage={})", self.grain_radius, c.unwrap_or(0.0)),
        }
    }
}

/// A `soil_properties=` argument (Subset, Mesh, Sequence): a ``Sand`` or
/// ``Clay`` material; `None` stays `None`.
pub(crate) fn soil_properties_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<SoilConfig>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else { return Ok(None) };
    if let Ok(s) = obj.downcast::<PySand>() {
        return Ok(Some(s.borrow().config.clone()));
    }
    if let Ok(c) = obj.downcast::<PyClay>() {
        return Ok(Some(c.borrow().config.clone()));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "soil_properties must be a gp.speckle.material.Sand or Clay",
    ))
}

/// The `soil_properties` getter: the stored settings as a ``Sand`` or ``Clay``.
pub(crate) fn soil_properties_object(py: Python<'_>, c: &SoilConfig) -> PyResult<PyObject> {
    soil_material(py, c, true)
}

fn soil_material(py: Python<'_>, c: &SoilConfig, rigid_grains: bool) -> PyResult<PyObject> {
    Ok(match c.kind {
        SoilKind::Sand => Py::new(py, PySand { config: c.clone(), rigid_grains, outline_report: None })?.into_py(py),
        SoilKind::Clay => Py::new(py, PyClay { config: c.clone(), rigid_grains, outline_report: None })?.into_py(py),
    })
}

// ---------------------------------------------------------------------------
// Deformations
// ---------------------------------------------------------------------------

/// A deformation as the core takes it: the 12 final warp terms, the mode and
/// the origin (`None`: the image centre).
struct DeformationSpec {
    comp: [f64; 12],
    mode: WarpMode,
    origin: Option<[f64; 2]>,
}

/// The same displacement everywhere: a displacement, its gradient and,
/// optionally, its second gradient about ``origin`` (with a second gradient
/// the field is not uniform), all at the last image.
///
/// Parameters
/// ----------
/// displacement : (float, float), optional
///     ``(u, v)`` at ``origin``, px. Default ``(0, 0)``.
/// displacement_gradient : 2x2 array, optional
///     ``[[du/dx, du/dy], [dv/dx, dv/dy]]``. Default zero.
/// displacement_second_gradient : 2x2x2 array, optional
///     ``[i][j][k] = d2u_i / dx_j dx_k`` (symmetric in ``j``, ``k``).
/// origin : (float, float), optional
///     Default: the image centre.
#[gen_stub_pyclass]
#[pyclass(name = "Uniform", module = "geopyv_dev.speckle.deformation")]
#[derive(Clone)]
pub struct PyUniform {
    displacement: [f64; 2],
    displacement_gradient: [[f64; 2]; 2],
    displacement_second_gradient: Option<[[[f64; 2]; 2]; 2]>,
    origin: Option<[f64; 2]>,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyUniform {
    #[new]
    #[pyo3(signature = (displacement=(0.0, 0.0), displacement_gradient=None, displacement_second_gradient=None, *, origin=None))]
    fn new(
        displacement: (f64, f64),
        displacement_gradient: Option<[[f64; 2]; 2]>,
        displacement_second_gradient: Option<[[[f64; 2]; 2]; 2]>,
        origin: Option<[f64; 2]>,
    ) -> PyResult<Self> {
        if let Some(h) = displacement_second_gradient {
            if (0..2).any(|i| h[i][0][1] != h[i][1][0]) {
                return Err(value_error("displacement_second_gradient must be symmetric: [i][0][1] == [i][1][0]"));
            }
        }
        Ok(PyUniform {
            displacement: [displacement.0, displacement.1],
            displacement_gradient: displacement_gradient.unwrap_or([[0.0; 2]; 2]),
            displacement_second_gradient,
            origin,
        })
    }

    /// ``(u, v)`` at ``origin``, px. Default ``(0, 0)``.
    #[getter] fn displacement(&self) -> [f64; 2] { self.displacement }
    /// ``[[du/dx, du/dy], [dv/dx, dv/dy]]``. Default zero.
    #[getter] fn displacement_gradient(&self) -> [[f64; 2]; 2] { self.displacement_gradient }
    /// ``[i][j][k] = d2u_i / dx_j dx_k`` (symmetric in ``j``, ``k``).
    #[getter] fn displacement_second_gradient(&self) -> Option<[[[f64; 2]; 2]; 2]> { self.displacement_second_gradient }
    /// Default: the image centre.
    #[getter] fn origin(&self) -> Option<[f64; 2]> { self.origin }

    fn __repr__(&self) -> String {
        format!("Uniform(displacement={:?}, displacement_gradient={:?})", self.displacement, self.displacement_gradient)
    }
}

impl PyUniform {
    fn spec(&self) -> DeformationSpec {
        let p = PointDisplacement {
            displacement: self.displacement,
            gradient: self.displacement_gradient,
            second_gradient: self.displacement_second_gradient,
        };
        let comp: [f64; 12] = p.to_warp(12).try_into().expect("12 terms");
        DeformationSpec { comp, mode: WarpMode::None, origin: self.origin }
    }
}

/// Rigid rotation by ``angle`` (rad, at the last image) about ``origin``
/// (default: the image centre).
#[gen_stub_pyclass]
#[pyclass(name = "Rotation", module = "geopyv_dev.speckle.deformation")]
#[derive(Clone)]
pub struct PyRotation {
    angle: f64,
    origin: Option<[f64; 2]>,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyRotation {
    #[new]
    #[pyo3(signature = (angle, *, origin=None))]
    fn new(angle: f64, origin: Option<[f64; 2]>) -> Self {
        PyRotation { angle, origin }
    }

    /// Rotation at the last image, rad.
    #[getter] fn angle(&self) -> f64 { self.angle }
    /// Centre of rotation, or ``None`` for the image centre.
    #[getter] fn origin(&self) -> Option<[f64; 2]> { self.origin }

    fn __repr__(&self) -> String {
        format!("Rotation(angle={})", self.angle)
    }
}

impl PyRotation {
    fn spec(&self) -> DeformationSpec {
        let mut comp = [0.0; 12];
        comp[0] = self.angle;
        DeformationSpec { comp, mode: WarpMode::Rotation, origin: self.origin }
    }
}

/// A straight shear band along x through ``origin``: horizontal displacement
/// changing across the band's ``width`` (px), none outside it apart from the
/// offset.
///
/// Parameters
/// ----------
/// nominal_shear_strain : float
///     Offset across the band / ``width`` (``du/dy``), at the last image.
/// width : float
///     Band width, px.
/// profile : {"sin", "linear", "smooth"}, optional
///     How ``u`` changes across the band: half a sine wave (default), a
///     straight line (constant shear strain), or a straight line whose
///     corners are rounded over ``corner_length`` px (required). Every
///     profile gives the same offset.
/// corner_length : float, optional
///     ``"smooth"`` only: ``0 < corner_length <= width / 2``.
/// origin : (float, float), optional
///     Band centre. Default: the image centre.
#[gen_stub_pyclass]
#[pyclass(name = "ShearBand", module = "geopyv_dev.speckle.deformation")]
#[derive(Clone)]
pub struct PyShearBand {
    nominal_shear_strain: f64,
    width: f64,
    profile: ShearBandOption,
    origin: Option<[f64; 2]>,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyShearBand {
    #[new]
    #[pyo3(signature = (nominal_shear_strain, width, *, profile="sin", corner_length=None, origin=None))]
    fn new(nominal_shear_strain: f64, width: f64, profile: &str, corner_length: Option<f64>, origin: Option<[f64; 2]>) -> PyResult<Self> {
        if !(width > 0.0) {
            return Err(value_error("width must be > 0"));
        }
        let profile = match (profile, corner_length) {
            ("sin", None) => ShearBandOption::Sin,
            ("linear", None) => ShearBandOption::Lin,
            ("smooth", Some(tau)) => {
                if !(tau > 0.0 && tau <= width / 2.0) {
                    return Err(value_error("corner_length must be > 0 and <= width / 2"));
                }
                ShearBandOption::Smooth { tau }
            }
            ("smooth", None) => return Err(value_error("profile=\"smooth\" needs corner_length")),
            ("sin" | "linear", Some(_)) => return Err(value_error("corner_length applies to profile=\"smooth\" only")),
            (other, _) => return Err(value_error(format!("profile must be 'sin', 'linear' or 'smooth', got {other:?}"))),
        };
        Ok(PyShearBand { nominal_shear_strain, width, profile, origin })
    }

    /// Offset across the band / ``width`` (``du/dy``), at the last image.
    #[getter] fn nominal_shear_strain(&self) -> f64 { self.nominal_shear_strain }
    /// Band width, px.
    #[getter] fn width(&self) -> f64 { self.width }
    /// How ``u`` changes across the band: half a sine wave (default), a
    /// straight line (constant shear strain), or a straight line whose
    /// corners are rounded over ``corner_length`` px (required). Every
    /// profile gives the same offset.
    #[getter]
    fn profile(&self) -> &'static str {
        match self.profile { ShearBandOption::Sin => "sin", ShearBandOption::Lin => "linear", ShearBandOption::Smooth { .. } => "smooth" }
    }
    /// ``"smooth"`` only: ``0 < corner_length <= width / 2``.
    #[getter]
    fn corner_length(&self) -> Option<f64> {
        match self.profile { ShearBandOption::Smooth { tau } => Some(tau), _ => None }
    }
    /// Band centre. Default: the image centre.
    #[getter] fn origin(&self) -> Option<[f64; 2]> { self.origin }

    fn __repr__(&self) -> String {
        format!("ShearBand(nominal_shear_strain={}, width={}, profile='{}')", self.nominal_shear_strain, self.width, self.profile())
    }
}

impl PyShearBand {
    fn spec(&self) -> DeformationSpec {
        let mut comp = [0.0; 12];
        comp[4] = self.nominal_shear_strain;
        DeformationSpec { comp, mode: WarpMode::ShearBand { option: self.profile.clone(), width: self.width }, origin: self.origin }
    }
}

/// A circular shear band about ``origin``: a disc of ``inner_radius`` turns
/// rigidly by ``angle`` (rad, at the last image), the rotation falls to zero
/// across the annulus out to ``outer_radius``, and beyond it nothing moves.
///
/// Parameters
/// ----------
/// angle : float
/// inner_radius, outer_radius : float
///     px, ``0 < inner_radius < outer_radius``.
/// corner_length : float, optional
///     Round the annulus's two corners over this length (px,
///     ``<= (outer_radius - inner_radius) / 2``); the core rotation and the
///     still far field stay exact. Default: hard corners.
/// origin : (float, float), optional
///     Centre. Default: the image centre.
#[gen_stub_pyclass]
#[pyclass(name = "CircularShear", module = "geopyv_dev.speckle.deformation")]
#[derive(Clone)]
pub struct PyCircularShear {
    angle: f64,
    inner_radius: f64,
    outer_radius: f64,
    corner_length: Option<f64>,
    origin: Option<[f64; 2]>,
}

#[gen_stub_pymethods]

#[pymethods]
impl PyCircularShear {
    #[new]
    #[pyo3(signature = (angle, inner_radius, outer_radius, *, corner_length=None, origin=None))]
    fn new(angle: f64, inner_radius: f64, outer_radius: f64, corner_length: Option<f64>, origin: Option<[f64; 2]>) -> PyResult<Self> {
        if !(inner_radius > 0.0 && outer_radius > inner_radius) {
            return Err(value_error("CircularShear needs 0 < inner_radius < outer_radius"));
        }
        if let Some(t) = corner_length {
            if !(t > 0.0 && t <= (outer_radius - inner_radius) / 2.0) {
                return Err(value_error("corner_length must be > 0 and <= (outer_radius - inner_radius) / 2"));
            }
        }
        Ok(PyCircularShear { angle, inner_radius, outer_radius, corner_length, origin })
    }

    /// Rotation of the inner disc at the last image, rad.
    #[getter] fn angle(&self) -> f64 { self.angle }
    /// px, ``0 < inner_radius < outer_radius``.
    #[getter] fn inner_radius(&self) -> f64 { self.inner_radius }
    /// px, ``0 < inner_radius < outer_radius``.
    #[getter] fn outer_radius(&self) -> f64 { self.outer_radius }
    /// Round the annulus's two corners over this length (px,
    /// ``<= (outer_radius - inner_radius) / 2``); the core rotation and the
    /// still far field stay exact. Default: hard corners.
    #[getter] fn corner_length(&self) -> Option<f64> { self.corner_length }
    /// Centre. Default: the image centre.
    #[getter] fn origin(&self) -> Option<[f64; 2]> { self.origin }

    fn __repr__(&self) -> String {
        format!("CircularShear(angle={}, inner_radius={}, outer_radius={})", self.angle, self.inner_radius, self.outer_radius)
    }
}

impl PyCircularShear {
    fn spec(&self) -> DeformationSpec {
        let mut comp = [0.0; 12];
        comp[0] = self.angle;
        DeformationSpec {
            comp,
            mode: WarpMode::CircularShear { r1: self.inner_radius, r2: self.outer_radius, tau: self.corner_length },
            origin: self.origin,
        }
    }
}

fn deformation_spec(obj: &Bound<'_, PyAny>) -> PyResult<DeformationSpec> {
    if let Ok(d) = obj.downcast::<PyUniform>() {
        Ok(d.borrow().spec())
    } else if let Ok(d) = obj.downcast::<PyRotation>() {
        Ok(d.borrow().spec())
    } else if let Ok(d) = obj.downcast::<PyShearBand>() {
        Ok(d.borrow().spec())
    } else if let Ok(d) = obj.downcast::<PyCircularShear>() {
        Ok(d.borrow().spec())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "deformation must be a gp.speckle.deformation.Uniform, Rotation, ShearBand or CircularShear",
        ))
    }
}

/// The deformation a core `Speckle` applies, as its Python specifier (origin
/// always given).
fn deformation_object(py: Python<'_>, s: &Speckle) -> PyResult<PyObject> {
    let origin = Some(s.origin);
    let c = s.comp;
    Ok(match &s.mode {
        WarpMode::None => {
            let p = PointDisplacement::from_warp(ndarray::ArrayView1::from(&c[..]));
            let second = p.second_gradient.filter(|h| h.iter().flatten().flatten().any(|v| *v != 0.0));
            Py::new(py, PyUniform { displacement: p.displacement, displacement_gradient: p.gradient, displacement_second_gradient: second, origin })?.into_py(py)
        }
        WarpMode::Rotation => Py::new(py, PyRotation { angle: c[0], origin })?.into_py(py),
        WarpMode::ShearBand { option, width } => Py::new(py, PyShearBand {
            nominal_shear_strain: c[4], width: *width, profile: option.clone(), origin,
        })?.into_py(py),
        WarpMode::CircularShear { r1, r2, tau } => Py::new(py, PyCircularShear {
            angle: c[0], inner_radius: *r1, outer_radius: *r2, corner_length: *tau, origin,
        })?.into_py(py),
    })
}

// ---------------------------------------------------------------------------
// Speckle
// ---------------------------------------------------------------------------

/// Warn that a JPEG image file is lossy: its block compression differs
/// between images of moving texture and shows up as measurement error.
pub(crate) fn warn_if_jpeg(py: Python<'_>, path: &str) -> PyResult<()> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        PyErr::warn_bound(
            py,
            &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
            &format!("{path}: JPEG is lossy (its block compression differs between images of moving \
                      texture and adds measurement error); PNG, TIFF or BMP are better for DIC"),
            1,
        )?;
    }
    Ok(())
}

/// Synthetic images of a material under a known deformation, for checking
/// DIC results against the truth.
///
/// Parameters
/// ----------
/// image_dir : str
///     Folder the images are written to (created if needed).
/// prefix : str
///     File name start: images are ``<prefix>_<i><extension>``.
/// n_images : int
///     Number of images; image 0 is the reference.
/// material : Sand, Clay or Synthetic
///     From ``gp.speckle.material``.
/// deformation : Uniform, Rotation, ShearBand or CircularShear
///     From ``gp.speckle.deformation``, as reached at the last image.
/// progression : {"deformation", "noise"}, optional
///     What grows across the images: the deformation (default; noise is
///     at its full level in every image), or the noise (the full
///     deformation in every image after the reference).
/// progression_spacing : {"linear", "log"}, optional
///     How it grows from 0 to 1: evenly (default), or log-spaced from
///     ``log_spacing_min`` (default 1e-5).
/// extension : str, optional
///     ``".png"`` (default), ``".tif"``, ``".tiff"``, ``".bmp"``, ``".jpg"``
///     or ``".jpeg"`` (lossy; warns).
/// image_size : (int, int), optional
///     ``(width, height)``, px. Default ``(1001, 1001)``.
/// position_noise : float, optional
///     Standard deviation of random grain-position noise, px. Default 0.
/// intensity_noise : float, optional
///     Standard deviation of intensity noise, a fraction of 200 grey levels
///     (0.01 = 2 grey levels). Default 0.
#[gen_stub_pyclass]
#[pyclass(name = "Speckle")]
pub struct PySpeckle {
    pub(crate) inner: Arc<Speckle>,
}

#[gen_stub_pymethods]

#[pymethods]
impl PySpeckle {
    #[new]
    #[pyo3(signature = (image_dir, prefix, n_images, *, material, deformation, progression="deformation",
                        progression_spacing="linear", log_spacing_min=1e-5, extension=".png",
                        image_size=(1001, 1001), position_noise=0.0, intensity_noise=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        image_dir: String,
        prefix: String,
        n_images: usize,
        material: &Bound<'_, PyAny>,
        deformation: &Bound<'_, PyAny>,
        progression: &str,
        progression_spacing: &str,
        log_spacing_min: f64,
        extension: &str,
        image_size: (usize, usize),
        position_noise: f64,
        intensity_noise: f64,
    ) -> PyResult<Self> {
        let extension = if extension.starts_with('.') { extension.to_ascii_lowercase() } else { format!(".{}", extension.to_ascii_lowercase()) };
        if ![".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"].contains(&extension.as_str()) {
            return Err(value_error(format!("extension must be .png, .tif, .tiff, .bmp, .jpg or .jpeg, got {extension:?}")));
        }
        warn_if_jpeg(py, &extension)?;
        let progression = match progression {
            "deformation" => Progression::Deformation,
            "noise" => Progression::Noise,
            other => return Err(value_error(format!("progression must be 'deformation' or 'noise', got {other:?}"))),
        };
        let scale = match progression_spacing {
            "linear" => ScaleType::Lin,
            "log" => {
                if !(log_spacing_min > 0.0 && log_spacing_min < 1.0) {
                    return Err(value_error("log_spacing_min must be between 0 and 1"));
                }
                ScaleType::Log { min: log_spacing_min }
            }
            other => return Err(value_error(format!("progression_spacing must be 'linear' or 'log', got {other:?}"))),
        };
        let d = deformation_spec(deformation)?;
        let origin = d.origin.unwrap_or([image_size.0 as f64 / 2.0, image_size.1 as f64 / 2.0]);
        let base = |size: f64, number: usize| Speckle::new(
            image_dir.clone(), prefix.clone(), extension.clone(), image_size, size, number, progression.clone(),
            d.comp, origin, position_noise, intensity_noise, d.mode.clone(), n_images, scale.clone(),
        );
        let inner = if let Ok(m) = material.downcast::<PySand>() {
            let m = m.borrow();
            base(10.0, 1)
                .and_then(|sp| sp.with_soil(m.config.clone()))
                .and_then(|sp| sp.with_texture(if m.rigid_grains { Texture::Rigid } else { Texture::Deformable }))
        } else if let Ok(m) = material.downcast::<PyClay>() {
            let m = m.borrow();
            base(10.0, 1)
                .and_then(|sp| sp.with_soil(m.config.clone()))
                .and_then(|sp| sp.with_texture(if m.rigid_grains { Texture::Rigid } else { Texture::Deformable }))
        } else if let Ok(m) = material.downcast::<PySynthetic>() {
            let m = m.borrow();
            base(m.grain_radius, m.n_grains.unwrap_or(1))
                .and_then(|sp| sp.with_grains(m.grain_shape, m.grain_rotation))
                .map(|sp| sp.with_overlap(m.grain_overlap))
                .and_then(|sp| match m.coverage { Some(c) => sp.with_no_overlap(c), None => Ok(sp) })
                .and_then(|sp| sp.with_texture(if m.rigid_grains { Texture::Rigid } else { Texture::Deformable }))
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "material must be a gp.speckle.material.Sand, Clay or Synthetic",
            ));
        }
        .map_err(Error::from)?;
        Ok(PySpeckle { inner: Arc::new(inner) })
    }

    /// Generate every image and write it to ``image_dir``. Mutates the
    /// object; returns ``None``.
    ///
    /// Parameters
    /// ----------
    /// seed : int, optional
    ///     Random seed (grain placement, noise). Default 42.
    #[pyo3(signature = (seed=42))]
    fn solve(&mut self, py: Python<'_>, seed: u64) -> PyResult<()> {
        let inner = Arc::get_mut(&mut self.inner).ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err(
            "cannot call solve(): this Speckle is shared with a Validation",
        ))?;
        py.allow_threads(|| inner.solve(seed)).map_err(Error::from)?;
        Ok(())
    }

    /// Save to a ``.pyv`` file.
    fn save(&self, path: &str) -> PyResult<()> {
        geopyv_dev::io::save(path, &geopyv_dev::io::GeopyvObject::Speckle((*self.inner).clone())).map_err(Error::from)?;
        Ok(())
    }

    /// The applied displacement ``(N, 2)`` ``[u, v]`` at ``coordinates``
    /// ``(N, 2)`` (reference-image positions ``[x, y]``) in image ``i``,
    /// relative to image 0. Does not need :meth:`solve`.
    fn displacement<'py>(&self, py: Python<'py>, i: usize, coordinates: Bound<'py, numpy::PyArray2<f64>>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = self.applied(i, coordinates.try_readonly()?)?;
        Ok(d.displacements.into_pyarray_bound(py))
    }

    /// The applied displacement gradient ``(N, 2, 2)``,
    /// ``[p, i, j] = du_i/dx_j``, at ``coordinates`` in image ``i``.
    fn displacement_gradient<'py>(&self, py: Python<'py>, i: usize, coordinates: Bound<'py, numpy::PyArray2<f64>>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let d = self.applied(i, coordinates.try_readonly()?)?;
        Ok(d.gradients.into_pyarray_bound(py))
    }

    /// The grains of image ``i`` (after :meth:`solve`), rebuilt from the
    /// solve's seed.
    ///
    /// Returns
    /// -------
    /// (dict, numpy.ndarray)
    ///     A table with one entry per grain, as arrays: ``x``, ``y`` (centre in
    ///     this image, px), ``size`` (EQPC: diameter of a circle of the same
    ///     area, px), ``aspect_ratio`` (narrowest / widest width),
    ///     ``orientation`` (long axis from +x towards +y, rad, in [0, pi)),
    ///     ``brightness``, ``dyed`` (bool), ``layer`` (0 nearest; always 0
    ///     in clay). And a ``(height, width)`` int map of which grain each
    ///     pixel shows: the grain's row in the table + 1 where that grain
    ///     covers more than half of the pixel, 0 where the matrix does, -1
    ///     where nothing does (a pixel shared along an edge).
    ///
    ///     ``Synthetic``: a grain's outline is where it reaches 10 % of its
    ///     peak, and ``size``, ``aspect_ratio`` and ``orientation`` are those
    ///     of that outline; ``brightness`` is the peak (grey levels), ``dyed``
    ///     is always true and ``layer`` is 0 (``grain_overlap="opaque"``: the
    ///     drawing order, 0 on top). Each pixel shows the grain that is
    ///     brightest there among those at least 10 % of their peak
    ///     (``"opaque"``: the nearest of them), else 0.
    #[pyo3(signature = (i=0))]
    fn grains_at<'py>(&self, py: Python<'py>, i: usize) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyArray2<i64>>)> {
        let (info, owner) = self.inner.grains(i).map_err(Error::from)?;
        let d = PyDict::new_bound(py);
        let col = |f: fn(&geopyv_dev::soil::GrainInfo) -> f64| info.iter().map(f).collect::<Vec<f64>>().into_pyarray_bound(py);
        d.set_item("x", col(|g| g.x))?;
        d.set_item("y", col(|g| g.y))?;
        d.set_item("size", col(|g| g.size))?;
        d.set_item("aspect_ratio", col(|g| g.aspect_ratio))?;
        d.set_item("orientation", col(|g| g.orientation))?;
        d.set_item("brightness", col(|g| g.brightness))?;
        d.set_item("dyed", info.iter().map(|g| g.dyed).collect::<Vec<bool>>().into_pyarray_bound(py))?;
        d.set_item("layer", info.iter().map(|g| g.layer as i64).collect::<Vec<i64>>().into_pyarray_bound(py))?;
        Ok((d, owner.into_pyarray_bound(py)))
    }

    /// Folder the images are written to (created if needed).
    #[getter] fn image_dir(&self) -> String { self.inner.image_dir.clone() }
    /// File name start: images are ``<prefix>_<i><extension>``.
    #[getter] fn prefix(&self) -> String { self.inner.name.clone() }
    /// ``".png"`` (default), ``".tif"``, ``".tiff"``, ``".bmp"``, ``".jpg"``
    /// or ``".jpeg"`` (lossy; warns).
    #[getter] fn extension(&self) -> String { self.inner.file_format.clone() }
    /// ``(width, height)``, px. Default ``(1001, 1001)``.
    #[getter] fn image_size(&self) -> (usize, usize) { self.inner.image_size }
    /// Number of images; image 0 is the reference.
    #[getter] fn n_images(&self) -> usize { self.inner.image_no }
    /// Standard deviation of random grain-position noise, px. Default 0.
    #[getter] fn position_noise(&self) -> f64 { self.inner.noise_pos }
    /// Standard deviation of intensity noise, a fraction of 200 grey levels
    /// (0.01 = 2 grey levels). Default 0.
    #[getter] fn intensity_noise(&self) -> f64 { self.inner.noise_int }
    /// Whether :meth:`solve` has run (or a solved object was loaded).
    #[getter] fn solved(&self) -> bool { self.inner.solved }

    /// What grows across the images: the deformation (default; noise is
    /// at its full level in every image), or the noise (the full
    /// deformation in every image after the reference).
    #[getter]
    fn progression(&self) -> &'static str {
        match self.inner.progression { Progression::Deformation => "deformation", Progression::Noise => "noise" }
    }

    /// How it grows from 0 to 1: evenly (default), or log-spaced from
    /// ``log_spacing_min`` (default 1e-5).
    #[getter]
    fn progression_spacing(&self) -> &'static str {
        match self.inner.scale { ScaleType::Lin => "linear", ScaleType::Log { .. } => "log" }
    }

    /// The log spacing's smallest step, or ``None`` with linear spacing.
    #[getter]
    fn log_spacing_min(&self) -> Option<f64> {
        match self.inner.scale { ScaleType::Lin => None, ScaleType::Log { min } => Some(min) }
    }

    /// Whether the grains keep their shape (``rigid_grains`` of the material).
    #[getter]
    fn rigid_grains(&self) -> bool { self.inner.texture == Texture::Rigid }

    /// The material, as a ``Sand``, ``Clay`` or ``Synthetic``.
    #[getter]
    fn material(&self, py: Python<'_>) -> PyResult<PyObject> {
        let s = &self.inner;
        if let Some(c) = &s.soil {
            return soil_material(py, c, s.texture == Texture::Rigid);
        }
        let (n_grains, coverage) = match s.no_overlap { Some(c) => (None, Some(c)), None => (Some(s.speckle_number), None) };
        Ok(Py::new(py, PySynthetic {
            grain_radius: s.speckle_size,
            n_grains,
            coverage,
            rigid_grains: s.texture == Texture::Rigid,
            grain_shape: s.grain_shape,
            grain_rotation: s.grain_rotation,
            grain_overlap: s.grain_overlap,
        })?.into_py(py))
    }

    /// The deformation, as a ``Uniform``, ``Rotation``, ``ShearBand`` or
    /// ``CircularShear`` (with its origin).
    #[getter]
    fn deformation(&self, py: Python<'_>) -> PyResult<PyObject> {
        deformation_object(py, &self.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "Speckle(prefix='{}', n_images={}, solved={})",
            self.inner.name,
            self.inner.image_no,
            if self.inner.solved { "True" } else { "False" },
        )
    }
}

impl PySpeckle {
    fn applied(&self, i: usize, coordinates: PyReadonlyArray2<'_, f64>) -> PyResult<geopyv_dev::displacement::Displacements> {
        if i >= self.inner.image_no {
            return Err(value_error(format!("image index {i} out of range (n_images = {})", self.inner.image_no)));
        }
        Ok(self.inner.displacements(i, coordinates.as_array()).map_err(Error::from)?)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySpeckle>()?;
    let py = m.py();
    let material = PyModule::new_bound(py, "_speckle_material")?;
    material.add_class::<PySand>()?;
    material.add_class::<PyClay>()?;
    material.add_class::<PySynthetic>()?;
    m.add_submodule(&material)?;
    let deformation = PyModule::new_bound(py, "_speckle_deformation")?;
    deformation.add_class::<PyUniform>()?;
    deformation.add_class::<PyRotation>()?;
    deformation.add_class::<PyShearBand>()?;
    deformation.add_class::<PyCircularShear>()?;
    m.add_submodule(&deformation)?;
    Ok(())
}
