use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use eframe::egui;
use ndarray::Array2;

use geopyv_dev::image::Image;
use geopyv_dev::io::GeopyvObject;
use geopyv_dev::mesh::{Masking, Mesh, MeshSolution, SeedConfig, SolveConfig, Texture};
use geopyv_dev::screen::{NoiseSource, StillPair};
use geopyv_dev::mesh::SolveMethod as LibSolveMethod;
use geopyv_dev::masks::{LocalMask, MaskShape};

use crate::colormap::{self, ColormapType};
use crate::draw::{ActiveDrawMode, DrawShapeMode, ImageCoord};
use crate::image_viewer::{HoverInfo, ImageViewer, TextureCache};
use crate::calibration_tab::calibration_combo;
use crate::overlay::{frame_row, nice_range, ViewFrame};
use crate::subset_tab::{SolveMethod, SolverConfig, SubsetOrder};

// ---------------------------------------------------------------------------
// Mesh generation config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshOrder {
    First,
    Second,
}

pub struct MeshGenConfig {
    pub mesh_order: MeshOrder,
    pub size_lower_text: String,
    pub size_lower: f64,
    pub size_upper_text: String,
    pub size_upper: f64,
    pub target_nodes_text: String,
    pub target_nodes: usize,
    pub parse_error: Option<String>,
}

impl Default for MeshGenConfig {
    fn default() -> Self {
        Self {
            mesh_order: MeshOrder::First,
            size_lower_text: "20".to_string(),
            size_lower: 20.0,
            size_upper_text: "500".to_string(),
            size_upper: 500.0,
            target_nodes_text: "200".to_string(),
            target_nodes: 200,
            parse_error: None,
        }
    }
}

impl MeshGenConfig {
    pub fn is_valid(&self) -> bool {
        self.parse_error.is_none()
            && self.size_lower > 0.0
            && self.size_upper > self.size_lower
            && self.target_nodes > 0
    }
}

// ---------------------------------------------------------------------------
// Plot type
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshPlotType {
    // Displacement
    #[default]
    Ux,
    Uy,
    UMag,
    // Quality
    CZncc,
    Iterations,
    Norms,
    // Adaptive masking
    Noise,
    StillMismatch,
    Correction,
}

impl MeshPlotType {
    /// Colour-bar label (`plots.py`'s labels, without the TeX).
    pub fn label(self) -> &'static str {
        match self {
            MeshPlotType::Ux => "u",
            MeshPlotType::Uy => "v",
            MeshPlotType::UMag => "|u|",
            MeshPlotType::CZncc => "C_ZNCC (-)",
            MeshPlotType::Iterations => "Iterations (-)",
            MeshPlotType::Norms => "Update norm, ‖Δp‖ (-)",
            MeshPlotType::Noise => "Mismatch noise (px)",
            MeshPlotType::StillMismatch => "Still pair mismatch (px)",
            MeshPlotType::Correction => "Change from plain solve (px)",
        }
    }
}

// ---------------------------------------------------------------------------
// Range mode
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RangeMode {
    #[default]
    Auto,
    Manual,
}

// ---------------------------------------------------------------------------
// Mesh view pane
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshViewPane {
    #[default]
    Displacements,
    Quality,
}

// ---------------------------------------------------------------------------
// New mesh form state
// ---------------------------------------------------------------------------

pub struct NewMeshForm {
    pub name: String,
    pub ref_idx: Option<usize>,
    pub target_idx: Option<usize>,
    pub template_shape: MaskShape,
    pub template_size_text: String,
    pub template_size: u32,
    pub template_size_error: Option<String>,
    pub gen_cfg: MeshGenConfig,
    pub solver: SolverConfig,
    /// Adaptive masking: image index of the still frame paired with the
    /// reference; `None`: estimate the noise from a patch around the seed.
    pub still_idx: Option<usize>,
    pub draw: crate::draw::DrawState,
    pub time: crate::time_input::TimeInputForm,
    pub form_error: Option<String>,
}

impl Default for NewMeshForm {
    fn default() -> Self {
        Self {
            name: String::new(),
            ref_idx: None,
            target_idx: None,
            template_shape: MaskShape::Circle,
            template_size_text: "20".to_string(),
            template_size: 20,
            template_size_error: None,
            gen_cfg: MeshGenConfig::default(),
            solver: SolverConfig::default(),
            still_idx: None,
            draw: crate::draw::DrawState::new(),
            time: Default::default(),
            form_error: None,
        }
    }
}

impl NewMeshForm {
    fn can_run(&self, images: &[PathBuf]) -> bool {
        let name_ok = !self.name.trim().is_empty()
            && !self.name.contains('/')
            && !self.name.contains('\\');
        let ref_ok = self.ref_idx.map(|i| i < images.len()).unwrap_or(false);
        let tar_ok = self.target_idx.map(|i| i < images.len()).unwrap_or(false);
        let template_ok = !self.template_size_text.trim().is_empty()
            && self.template_size > 0
            && self.template_size_error.is_none();
        name_ok
            && ref_ok
            && tar_ok
            && template_ok
            && self.draw.boundary_ok()
            && !self.draw.has_self_intersection()
            && self.draw.seed_ok()
            && self.gen_cfg.is_valid()
            && self.solver.is_valid()
            && self.time.is_valid()
    }
}

// ---------------------------------------------------------------------------
// View state
// ---------------------------------------------------------------------------

pub struct MeshViewState {
    pub loaded_path: Option<PathBuf>,
    pub solution: Option<MeshSolution>,
    pub active_pane: MeshViewPane,
    pub plot_type: MeshPlotType,
    pub colormap: ColormapType,
    pub range_mode: RangeMode,
    pub range_min_text: String,
    pub range_min: f64,
    pub range_max_text: String,
    pub range_max: f64,
    pub show_wireframe: bool,
    pub show_node_indices: bool,
    /// Adaptive masking: draw actions and cut lines over the contour.
    pub show_seams: bool,
    /// Plot displacements as velocities (÷ the pair's Δt).
    pub rate: bool,
    /// Draw over the reference image (mesh as built) or the target image
    /// (mesh moved by the displacements).
    pub frame: ViewFrame,
    /// Contour opacity, 0-1.
    pub opacity: f32,
    /// Displacements in a calibration's board units instead of px.
    pub calibration: Option<(PathBuf, geopyv_dev::calibration::CameraModel)>,
    // Cached per-node scalar values (invalidated when plot_type or rate changes).
    pub nodal_cache: Option<(MeshPlotType, Vec<f64>)>,
}

impl MeshViewState {
    fn new() -> Self {
        Self {
            loaded_path: None,
            solution: None,
            active_pane: MeshViewPane::default(),
            plot_type: MeshPlotType::default(),
            colormap: ColormapType::default(),
            range_mode: RangeMode::Auto,
            range_min_text: "0".to_string(),
            range_min: 0.0,
            range_max_text: "1".to_string(),
            range_max: 1.0,
            show_wireframe: false,
            show_node_indices: false,
            show_seams: false,
            rate: false,
            frame: ViewFrame::default(),
            opacity: 0.8,
            calibration: None,
            nodal_cache: None,
        }
    }

}

// ---------------------------------------------------------------------------
// Background solve state
// ---------------------------------------------------------------------------

pub struct MeshSolveState {
    pub running: bool,
    pub progress: f32,
    pub message: String,
    pub cancel: Arc<AtomicBool>,
    pub result: Option<Result<MeshSolution, String>>,
}

impl MeshSolveState {
    fn new() -> Self {
        Self {
            running: false,
            progress: 0.0,
            message: String::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            result: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Spawn parameters
// ---------------------------------------------------------------------------

pub struct MeshSpawnParams {
    pub name: String,
    /// The project's image loading settings (Images tab).
    pub image: geopyv_dev::image::ImageConfig,
    pub ref_path: PathBuf,
    pub target_path: PathBuf,
    pub template_shape: MaskShape,
    pub template_size: u32,
    pub boundary: Vec<[f64; 2]>,
    pub exclusions: Vec<Vec<[f64; 2]>>,
    pub seed: [f64; 2],
    pub mesh_order: u8,
    pub size_lower: f64,
    pub size_upper: f64,
    pub target_nodes: usize,
    pub method: SolveMethod,
    pub subset_order: SubsetOrder,
    pub max_norm: f64,
    pub max_iterations: usize,
    pub zncc_tol: f64,
    pub time: Option<geopyv_dev::timing::TimeInput>,
    pub masking: Masking,
    pub texture: Texture,
    /// Adaptive masking: frame 1 of a still pair with the reference image
    /// (no mechanical movement); `None` estimates the noise near the seed.
    pub still_path: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Tab state
// ---------------------------------------------------------------------------

pub struct MeshTabState {
    pub view: MeshViewState,
    pub new_form: NewMeshForm,
    pub image_viewer: ImageViewer,
    pub solve_state: Arc<Mutex<MeshSolveState>>,
    pub pending_save_name: Option<String>,
}

impl MeshTabState {
    pub fn new() -> Self {
        Self {
            view: MeshViewState::new(),
            new_form: NewMeshForm::default(),
            image_viewer: ImageViewer::new(),
            solve_state: Arc::new(Mutex::new(MeshSolveState::new())),
            pending_save_name: None,
        }
    }

    pub fn is_solving(&self) -> bool {
        self.solve_state.lock().map(|s| s.running).unwrap_or(false)
    }

    pub fn check_solve_complete(
        &mut self,
    ) -> Option<Result<(MeshSolution, String), String>> {
        let mut state = self.solve_state.lock().unwrap();
        if state.running || state.result.is_none() {
            return None;
        }
        let result = state.result.take()?;
        let name = self.pending_save_name.take().unwrap_or_default();
        Some(result.map(|sol| (sol, name)))
    }

    pub fn spawn_solve(&mut self, params: MeshSpawnParams) {
        self.pending_save_name = Some(params.name.clone());
        let mut state = self.solve_state.lock().unwrap();
        state.running = true;
        state.progress = 0.0;
        state.message = "Starting...".to_string();
        state.cancel = Arc::new(AtomicBool::new(false));
        state.result = None;
        let cancel = state.cancel.clone();
        drop(state);
        let shared = self.solve_state.clone();
        std::thread::spawn(move || {
            run_solve(params, shared, cancel);
        });
    }

    pub fn cancel_solve(&self) {
        if let Ok(state) = self.solve_state.lock() {
            state.cancel.store(true, Ordering::Relaxed);
        }
    }

    // -----------------------------------------------------------------------
    // Central panel
    // -----------------------------------------------------------------------

    pub fn show_central(
        &mut self,
        ui: &mut egui::Ui,
        viewer_rect: egui::Rect,
        mode: crate::main_window::PaneMode,
        selected_path: Option<&Path>,
        images: &[PathBuf],
        cache: &mut TextureCache,
    ) -> Option<HoverInfo> {
        let solve_running = self.is_solving();

        if mode == crate::main_window::PaneMode::View {
            let cached = self.view.loaded_path.as_deref();
            if cached != selected_path {
                self.view.loaded_path = selected_path.map(|p| p.to_path_buf());
                self.view.nodal_cache = None;
                self.view.solution = selected_path.and_then(|p| {
                    geopyv_dev::io::load(p).ok().and_then(|obj| {
                        if let GeopyvObject::Mesh(m) = obj { Some(m) } else { None }
                    })
                });
            }
        }

        // New mode: show reference image with draw overlay.
        let image_path_new: Option<PathBuf> = if mode == crate::main_window::PaneMode::New {
            self.new_form
                .ref_idx
                .and_then(|i| images.get(i))
                .cloned()
        } else {
            None
        };

        let hover = if let Some(path) = image_path_new {
            let draw = if !solve_running {
                Some(&mut self.new_form.draw)
            } else {
                None
            };
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                self.image_viewer.show(ui, &path, cache, draw)
            })
            .inner
        } else if mode == crate::main_window::PaneMode::View {
            self.show_view_overlay(ui, viewer_rect, cache)
        } else {
            // New mode, no ref image selected.
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                ui.painter()
                    .rect_filled(viewer_rect, 0.0, egui::Color32::from_rgb(15, 15, 15));
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("Select a reference image to begin")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    );
                });
            });
            None
        };

        if solve_running {
            self.show_progress_overlay(ui, viewer_rect);
        }

        hover
    }

    fn show_view_overlay(
        &mut self,
        ui: &mut egui::Ui,
        viewer_rect: egui::Rect,
        cache: &mut TextureCache,
    ) -> Option<HoverInfo> {
        let has_solution = self.view.solution.is_some();

        if !has_solution {
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                ui.painter()
                    .rect_filled(viewer_rect, 0.0, egui::Color32::from_rgb(15, 15, 15));
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("Select a mesh from the list")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    );
                });
            });
            return None;
        }

        // The reference or target image (by frame) with the image viewer for pan/zoom.
        let frame_image = self.view.solution.as_ref()
            .map(|sol| match self.view.frame {
                ViewFrame::Reference => sol.f_img_path.clone(),
                ViewFrame::Target => sol.g_img_path.clone(),
            })
            .filter(|p| !p.as_os_str().is_empty());
        let hover = if let Some(image_path) = frame_image {
            if image_path.exists() {
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    self.image_viewer.show(ui, &image_path, cache, None)
                })
                .inner
            } else {
                self.show_dark_background(ui, viewer_rect);
                None
            }
        } else {
            self.show_dark_background(ui, viewer_rect);
            None
        };

        // Now render the mesh overlay on top.
        let coord = self.image_viewer.last_coord().or_else(|| {
            // No image was shown; compute a coordinate transform from the mesh bounds.
            self.view.solution.as_ref().map(|sol| mesh_coord_from_bounds(sol, viewer_rect))
        });

        if let (Some(sol), Some(coord)) = (self.view.solution.as_ref(), coord) {
            // Compute nodal values and range (needs mutable borrow after immutable above).
            let plot_type = self.view.plot_type;
            let range_mode = self.view.range_mode;
            let manual_min = self.view.range_min;
            let manual_max = self.view.range_max;
            let colormap = self.view.colormap;
            let show_wireframe = self.view.show_wireframe;
            let show_node_indices = self.view.show_node_indices;

            // Ensure cache is up to date.
            if self.view.nodal_cache.as_ref().map(|(t, _)| *t) != Some(plot_type) {
                let cal = self.view.calibration.as_ref().map(|c| &c.1);
                let vals = extract_nodal_values(sol, plot_type, self.view.rate, cal);
                self.view.nodal_cache = Some((plot_type, vals));
            }

            if let Some((_, ref vals)) = self.view.nodal_cache {
                let (vmin, vmax) = match range_mode {
                    RangeMode::Manual => (manual_min, manual_max),
                    RangeMode::Auto => {
                        let mn = vals.iter().cloned().filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
                        let mx = vals.iter().cloned().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
                        nice_range(mn, mx)
                    }
                };

                let mut painter = ui.ctx().layer_painter(egui::LayerId::new(
                    egui::Order::Foreground,
                    egui::Id::new("mesh_overlay"),
                ));
                painter.set_clip_rect(viewer_rect);

                // Draw the solution ref: need to re-borrow sol here
                let sol = self.view.solution.as_ref().unwrap();
                render_mesh_overlay(
                    &painter,
                    sol,
                    vals,
                    vmin,
                    vmax,
                    colormap,
                    show_wireframe,
                    show_node_indices,
                    &coord,
                    self.view.frame == ViewFrame::Target,
                    (self.view.opacity.clamp(0.0, 1.0) * 255.0).round() as u8,
                );

                // cuts and actions are located on the reference mesh
                if self.view.show_seams && self.view.frame == ViewFrame::Reference {
                    render_seam_overlay(&painter, sol, &coord);
                }
                render_colorbar(&painter, viewer_rect, vmin, vmax, colormap, &plot_label(plot_type, self.view.rate, self.view.calibration.as_ref().map(|c| &c.1)));
            }
        }

        hover
    }

    fn show_dark_background(&self, ui: &mut egui::Ui, viewer_rect: egui::Rect) {
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
            ui.painter()
                .rect_filled(viewer_rect, 0.0, egui::Color32::from_rgb(15, 15, 15));
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new("Image not found — it may have been moved since the solve")
                        .size(15.0)
                        .color(ui.visuals().weak_text_color()),
                );
            });
        });
    }

    fn show_progress_overlay(&self, ui: &mut egui::Ui, rect: egui::Rect) {
        let (progress, message) = {
            let s = self.solve_state.lock().unwrap();
            (s.progress, s.message.clone())
        };

        let bar_h = 24.0;
        let pad = 20.0;
        let bar_w = rect.width() - pad * 2.0;
        let bar_y = rect.center().y - bar_h * 0.5;
        let bar_rect = egui::Rect::from_min_size(
            egui::pos2(rect.min.x + pad, bar_y),
            egui::vec2(bar_w, bar_h),
        );

        ui.painter().rect_filled(
            rect,
            0.0,
            egui::Color32::from_rgba_premultiplied(0, 0, 0, 160),
        );
        ui.painter().rect_filled(
            bar_rect,
            egui::CornerRadius::same(4),
            egui::Color32::from_rgb(40, 40, 48),
        );
        if progress > 0.0 {
            let fill = egui::Rect::from_min_size(
                bar_rect.min,
                egui::vec2(bar_rect.width() * progress, bar_rect.height()),
            );
            ui.painter().rect_filled(
                fill,
                egui::CornerRadius::same(4),
                egui::Color32::from_rgb(70, 130, 220),
            );
        }
        if !message.is_empty() {
            ui.painter().text(
                egui::pos2(bar_rect.min.x, bar_rect.max.y + 6.0),
                egui::Align2::LEFT_TOP,
                &message,
                egui::FontId::new(15.0, egui::FontFamily::Proportional),
                egui::Color32::from_rgb(200, 200, 200),
            );
        }
    }

    // -----------------------------------------------------------------------
    // Right pane — view mode (§10.2)
    // -----------------------------------------------------------------------

    pub fn show_right_view(&mut self, ui: &mut egui::Ui, selected_path: Option<&Path>, calibrations: &[PathBuf]) {
        if self.view.loaded_path.as_deref() != selected_path {
            self.view.loaded_path = selected_path.map(|p| p.to_path_buf());
            self.view.nodal_cache = None;
            self.view.solution = selected_path.and_then(|p| {
                geopyv_dev::io::load(p).ok().and_then(|obj| {
                    if let GeopyvObject::Mesh(m) = obj { Some(m) } else { None }
                })
            });
        }

        let Some(sol) = self.view.solution.as_ref() else {
            ui.label(
                egui::RichText::new("No mesh selected")
                    .size(15.0)
                    .color(ui.visuals().weak_text_color()),
            );
            return;
        };

        // ── Input ──────────────────────────────────────────────────────────
        section_header(ui, "Input");
        meta_row(ui, "Subsets", &sol.nodes.nrows().to_string());
        meta_row(ui, "Elements", &sol.elements.nrows().to_string());
        meta_row(ui, "Mesh order", &sol.mesh_order.to_string());
        meta_row(ui, "Subset order", &sol.subset_order.to_string());
        let ref_name = sol.f_img_path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "\u{2014}".to_string());
        let tar_name = sol.g_img_path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "\u{2014}".to_string());
        meta_row(ui, "Reference", &ref_name);
        meta_row(ui, "Target", &tar_name);

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // ── Results ────────────────────────────────────────────────────────
        section_header(ui, "Results");
        let n_zncc = sol.c_zncc.len();
        if n_zncc > 0 {
            let mean: f64 = sol.c_zncc.iter().sum::<f64>() / n_zncc as f64;
            let min_zncc: f64 = sol.c_zncc.iter().cloned().fold(f64::INFINITY, f64::min);
            meta_row(ui, "Mean C_ZNCC", &format!("{mean:.4}"));
            meta_row(ui, "Min C_ZNCC", &format!("{min_zncc:.4}"));
            let min_c_zncc = sol.solve_config.as_ref().map_or(0.75, |c| c.tolerance);
            let n_below = sol.c_zncc.iter().filter(|&&v| v < min_c_zncc).count();
            meta_row(ui, &format!("Below min C_ZNCC ({min_c_zncc})"), &n_below.to_string());
        }
        meta_row(ui, "Seed subset index", &sol.seed_node.to_string());
        seam_summary(ui, sol);

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // ── Plot ───────────────────────────────────────────────────────────
        section_header(ui, "Plot");
        ui.add_space(3.0);

        // Sub-tab buttons.
        let old_plot = self.view.plot_type;
        ui.horizontal(|ui| {
            if ui.add(egui::Button::new("Displacements")
                .selected(self.view.active_pane == MeshViewPane::Displacements)).clicked()
            {
                self.view.active_pane = MeshViewPane::Displacements;
                if !matches!(self.view.plot_type, MeshPlotType::Ux | MeshPlotType::Uy | MeshPlotType::UMag) {
                    self.view.plot_type = MeshPlotType::Ux;
                    self.view.nodal_cache = None;
                }
            }
            if ui.add(egui::Button::new("Quality")
                .selected(self.view.active_pane == MeshViewPane::Quality)).clicked()
            {
                self.view.active_pane = MeshViewPane::Quality;
                if !matches!(self.view.plot_type, MeshPlotType::CZncc | MeshPlotType::Iterations | MeshPlotType::Norms
                    | MeshPlotType::Noise | MeshPlotType::StillMismatch | MeshPlotType::Correction) {
                    self.view.plot_type = MeshPlotType::CZncc;
                    self.view.nodal_cache = None;
                }
            }
        });

        ui.add_space(4.0);

        match self.view.active_pane {
            MeshViewPane::Displacements => {
                ui.horizontal_wrapped(|ui| {
                    ui.radio_value(&mut self.view.plot_type, MeshPlotType::Ux, "u");
                    ui.radio_value(&mut self.view.plot_type, MeshPlotType::Uy, "v");
                    ui.radio_value(&mut self.view.plot_type, MeshPlotType::UMag, "displacement_magnitude");
                });
                let dt = sol.dt();
                let r = ui
                    .add_enabled(dt.is_some(), egui::Checkbox::new(&mut self.view.rate, "Rate (per second)"))
                    .on_disabled_hover_text("No image times: set Δt or use timestamped file names, then re-solve");
                if r.changed() {
                    self.view.nodal_cache = None;
                }
                if let Some(dt) = dt {
                    ui.label(egui::RichText::new(format!("Δt = {} s", format_sci(dt))).size(14.0).color(ui.visuals().weak_text_color()));
                }
                if calibration_combo(ui, "mesh_units", "Units:", "px", calibrations, &mut self.view.calibration) {
                    self.view.nodal_cache = None;
                }
            }
            MeshViewPane::Quality => {
                ui.horizontal_wrapped(|ui| {
                    ui.radio_value(&mut self.view.plot_type, MeshPlotType::CZncc, "c_zncc");
                    ui.radio_value(&mut self.view.plot_type, MeshPlotType::Iterations, "iterations");
                    ui.radio_value(&mut self.view.plot_type, MeshPlotType::Norms, "update_norms");
                });
                if let Some(sol) = self.view.solution.as_ref() {
                    if sol.seams.is_some() {
                        ui.label(egui::RichText::new("Subset adaptivity:").size(14.0).color(ui.visuals().weak_text_color())).on_hover_text(crate::help::tip("Subset adaptivity:"));
                        let mut plot = self.view.plot_type;
                        seam_plot_radios(ui, &mut plot, sol);
                        self.view.plot_type = plot;
                    }
                }
            }
        }

        if self.view.plot_type != old_plot {
            self.view.nodal_cache = None;
        }

        ui.add_space(4.0);
        ui.separator();
        ui.add_space(4.0);

        // Colormap.
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Colormap:").size(16.0).color(ui.visuals().weak_text_color()),
            ).on_hover_text(crate::help::tip("Colormap:"));
            let current_label = self.view.colormap.label();
            egui::ComboBox::from_id_salt("mesh_colormap")
                .selected_text(current_label)
                .width(110.0)
                .show_ui(ui, |ui| {
                    for &cmap in ColormapType::ALL {
                        ui.selectable_value(&mut self.view.colormap, cmap, cmap.label());
                    }
                });
        });

        ui.add_space(4.0);

        // Range.
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Range:").size(16.0).color(ui.visuals().weak_text_color()),
            ).on_hover_text(crate::help::tip("Range:"));
            ui.radio_value(&mut self.view.range_mode, RangeMode::Auto, "Auto");
            ui.radio_value(&mut self.view.range_mode, RangeMode::Manual, "Manual");
        });

        if self.view.range_mode == RangeMode::Manual {
            ui.add_space(3.0);
            egui::Grid::new("mesh_range_grid")
                .num_columns(2)
                .spacing([6.0, 4.0])
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Min:").size(16.0).color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Min:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut self.view.range_min_text).desired_width(80.0),
                    );
                    if r.changed() {
                        if let Ok(v) = self.view.range_min_text.trim().parse::<f64>() {
                            self.view.range_min = v;
                        }
                    }
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Max:").size(16.0).color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Max:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut self.view.range_max_text).desired_width(80.0),
                    );
                    if r.changed() {
                        if let Ok(v) = self.view.range_max_text.trim().parse::<f64>() {
                            self.view.range_max = v;
                        }
                    }
                    ui.end_row();
                });
        } else {
            let (mn, mx) = {
                if self.view.nodal_cache.as_ref().map(|(t, _)| *t) != Some(self.view.plot_type) {
                    let cal = self.view.calibration.as_ref().map(|c| &c.1);
                    let vals = extract_nodal_values(sol, self.view.plot_type, self.view.rate, cal);
                    self.view.nodal_cache = Some((self.view.plot_type, vals));
                }
                self.view
                    .nodal_cache
                    .as_ref()
                    .map(|(_, v)| {
                        let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
                        let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        (mn, mx)
                    })
                    .unwrap_or((0.0, 1.0))
            };
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(format!("{} \u{2013} {}", format_sci(mn), format_sci(mx)))
                        .size(15.0)
                        .color(ui.visuals().weak_text_color()),
                );
            });
        }

        ui.add_space(4.0);
        frame_row(ui, &mut self.view.frame);
        ui.add(egui::Slider::new(&mut self.view.opacity, 0.0..=1.0).text("opacity"));
        ui.checkbox(&mut self.view.show_wireframe, "Show wireframe");
        ui.checkbox(&mut self.view.show_node_indices, "Show node indices");
        if self.view.solution.as_ref().is_some_and(|s| s.seams.is_some()) {
            ui.checkbox(&mut self.view.show_seams, "Show adaptive actions and cuts");
        }
    }

    // -----------------------------------------------------------------------
    // Right pane — new mode
    // -----------------------------------------------------------------------

    pub fn show_right_new(
        &mut self,
        ui: &mut egui::Ui,
        images: &[PathBuf],
    ) -> Option<MeshSpawnParams> {
        if self.is_solving() {
            return self.show_solve_progress_panel(ui);
        }

        let form = &mut self.new_form;
        let mut spawn: Option<MeshSpawnParams> = None;

        // Basic fields grid.
        egui::Grid::new("mesh_new_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .min_col_width(72.0)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new("Name:")
                        .size(16.0)
                        .color(ui.visuals().weak_text_color()),
                ).on_hover_text(crate::help::tip("Name:"));
                ui.add(egui::TextEdit::singleline(&mut form.name).desired_width(150.0));
                ui.end_row();

                ui.label(
                    egui::RichText::new("Reference image:")
                        .size(16.0)
                        .color(ui.visuals().weak_text_color()),
                ).on_hover_text(crate::help::tip("Reference image:"));
                let ref_label = form
                    .ref_idx
                    .and_then(|i| images.get(i))
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "\u{2014}".to_string());
                egui::ComboBox::from_id_salt("mesh_ref")
                    .selected_text(&ref_label)
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for (i, p) in images.iter().enumerate() {
                            let name = p
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            ui.selectable_value(&mut form.ref_idx, Some(i), name);
                        }
                    });
                ui.end_row();

                ui.label(
                    egui::RichText::new("Target image:")
                        .size(16.0)
                        .color(ui.visuals().weak_text_color()),
                ).on_hover_text(crate::help::tip("Target image:"));
                let tar_label = form
                    .target_idx
                    .and_then(|i| images.get(i))
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "\u{2014}".to_string());
                egui::ComboBox::from_id_salt("mesh_tar")
                    .selected_text(&tar_label)
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for (i, p) in images.iter().enumerate() {
                            let name = p
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            ui.selectable_value(&mut form.target_idx, Some(i), name);
                        }
                    });
                ui.end_row();
            });

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // Template section.
        section_header(ui, "Local mask");
        ui.add_space(4.0);

        egui::Grid::new("mesh_template_grid")
            .num_columns(2)
            .spacing([8.0, 4.0])
            .min_col_width(72.0)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new("Shape:")
                        .size(16.0)
                        .color(ui.visuals().weak_text_color()),
                ).on_hover_text(crate::help::tip("Shape:"));
                ui.horizontal(|ui| {
                    ui.radio_value(&mut form.template_shape, MaskShape::Circle, "Circle");
                    ui.radio_value(&mut form.template_shape, MaskShape::Square, "Square");
                    ui.radio_value(&mut form.template_shape, MaskShape::Semicircle, "Semicircle");
                });
                ui.end_row();

                ui.label(
                    egui::RichText::new("Size (radius or half side, px):")
                        .size(16.0)
                        .color(ui.visuals().weak_text_color()),
                ).on_hover_text(crate::help::tip("Size (radius or half side, px):"));
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut form.template_size_text).desired_width(80.0),
                );
                if resp.changed() {
                    let s = form.template_size_text.trim().to_string();
                    if s.is_empty() {
                        form.template_size_error = None;
                    } else {
                        match s.parse::<u32>() {
                            Ok(0) => {
                                form.template_size_error =
                                    Some("Size must be \u{2265} 1".to_string())
                            }
                            Ok(v) => {
                                form.template_size = v;
                                form.template_size_error = None;
                            }
                            Err(_) => {
                                form.template_size_error =
                                    Some("Enter a positive integer".to_string())
                            }
                        }
                    }
                }
                ui.end_row();
            });

        if let Some(err) = &form.template_size_error.clone() {
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new(err)
                    .size(15.0)
                    .color(ui.visuals().error_fg_color),
            );
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // Timing section.
        section_header(ui, "Timing");
        ui.add_space(4.0);
        {
            let pair: Vec<PathBuf> = [form.ref_idx, form.target_idx]
                .iter()
                .filter_map(|i| i.and_then(|i| images.get(i)).cloned())
                .collect();
            form.time.show(ui, "mesh_time_grid", &pair);
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // Mesh generation section.
        section_header(ui, "Mesh Generation");
        ui.add_space(4.0);

        {
            let g = &mut form.gen_cfg;
            egui::Grid::new("mesh_gen_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .min_col_width(72.0)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Mesh order:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Mesh order:"));
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut g.mesh_order, MeshOrder::First, "1");
                        ui.radio_value(&mut g.mesh_order, MeshOrder::Second, "2");
                    });
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Element size, min:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Element size, min:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut g.size_lower_text).desired_width(80.0),
                    );
                    if r.changed() {
                        match g.size_lower_text.trim().parse::<f64>() {
                            Ok(v) if v > 0.0 => {
                                g.size_lower = v;
                                g.parse_error = None;
                            }
                            _ => g.parse_error = Some("Size lower must be > 0".into()),
                        }
                    }
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Element size, max:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Element size, max:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut g.size_upper_text).desired_width(80.0),
                    );
                    if r.changed() {
                        match g.size_upper_text.trim().parse::<f64>() {
                            Ok(v) if v > 0.0 => {
                                g.size_upper = v;
                                g.parse_error = None;
                            }
                            _ => g.parse_error = Some("Size upper must be > 0".into()),
                        }
                    }
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Target subsets:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Target subsets:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut g.target_nodes_text).desired_width(80.0),
                    );
                    if r.changed() {
                        match g.target_nodes_text.trim().parse::<usize>() {
                            Ok(v) if v > 0 => {
                                g.target_nodes = v;
                                g.parse_error = None;
                            }
                            _ => g.parse_error = Some("Target nodes must be a positive integer".into()),
                        }
                    }
                    ui.end_row();
                });

            if let Some(err) = &g.parse_error.clone() {
                ui.add_space(2.0);
                ui.label(
                    egui::RichText::new(err)
                        .size(15.0)
                        .color(ui.visuals().error_fg_color),
                );
            }
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // Solver section.
        section_header(ui, "Solver");
        ui.add_space(4.0);

        {
            let s = &mut form.solver;
            egui::Grid::new("mesh_solver_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .min_col_width(72.0)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Solver:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Solver:"));
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut s.method, SolveMethod::Icgn, "ICGN");
                        ui.radio_value(&mut s.method, SolveMethod::Fagn, "FAGN");
                    });
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Subset order:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Subset order:"));
                    ui.add_enabled_ui(s.masking == Masking::Uniform, |ui| {
                        ui.horizontal(|ui| {
                            ui.radio_value(&mut s.order, SubsetOrder::First, "1");
                            ui.radio_value(&mut s.order, SubsetOrder::Second, "2");
                        });
                    })
                    .response
                    .on_disabled_hover_text("Subset adaptivity solves at order 1 and applies order 2 node by node");
                    ui.end_row();

                    crate::subset_tab::subset_adaptivity_row(ui, s);
                    crate::subset_tab::rigid_grains_row(ui, s);

                    ui.label(
                        egui::RichText::new("Max update norm:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Max update norm:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut s.max_norm_text).desired_width(80.0),
                    );
                    if r.changed() {
                        match s.max_norm_text.trim().parse::<f64>() {
                            Ok(v) if v > 0.0 => {
                                s.max_norm = v;
                                s.parse_error = None;
                            }
                            _ => s.parse_error = Some("Max update norm must be a positive number".into()),
                        }
                    }
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Max iterations:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Max iterations:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut s.max_iterations_text).desired_width(80.0),
                    );
                    if r.changed() {
                        match s.max_iterations_text.trim().parse::<usize>() {
                            Ok(v) if v > 0 => {
                                s.max_iterations = v;
                                s.parse_error = None;
                            }
                            _ => s.parse_error = Some("Max iterations must be a positive integer".into()),
                        }
                    }
                    ui.end_row();

                    ui.label(
                        egui::RichText::new("Min C_ZNCC:")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    ).on_hover_text(crate::help::tip("Min C_ZNCC:"));
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut s.zncc_tol_text).desired_width(80.0),
                    );
                    if r.changed() {
                        if let Ok(v) = s.zncc_tol_text.trim().parse::<f64>() {
                            s.zncc_tol = v;
                        }
                    }
                    ui.end_row();
                });

            if let Some(err) = &s.parse_error.clone() {
                ui.add_space(2.0);
                ui.label(
                    egui::RichText::new(err)
                        .size(15.0)
                        .color(ui.visuals().error_fg_color),
                );
            }
        }

        if form.solver.masking == Masking::Adaptive {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Still pair:").size(16.0).color(ui.visuals().weak_text_color())).on_hover_text(crate::help::tip("Still pair:"));
                let label = form
                    .still_idx
                    .and_then(|i| images.get(i))
                    .and_then(|p| p.file_name())
                    .map(|n| format!("still frame: {}", n.to_string_lossy()))
                    .unwrap_or_else(|| "estimate near the seed".to_string());
                egui::ComboBox::from_id_salt("mesh_still")
                    .selected_text(label)
                    .width(190.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut form.still_idx, None, "estimate near the seed");
                        for (i, p) in images.iter().enumerate() {
                            if Some(i) == form.ref_idx || Some(i) == form.target_idx {
                                continue;
                            }
                            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            ui.selectable_value(&mut form.still_idx, Some(i), format!("still frame: {name}"));
                        }
                    })
                    .response
                    .on_hover_text(
                        "A frame taken with the reference before anything moved (rigid motion is fine). \
                         Its residuals measure the camera noise. Without one, the noise is estimated \
                         from a small patch around the seed point, assumed to move only rigidly.",
                    );
            });
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // Define region section.
        section_header(ui, "Define Region");
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            for (label, mode) in [
                ("Rectangular", DrawShapeMode::Rectangular),
                ("Circular",    DrawShapeMode::Circular),
                ("Free",        DrawShapeMode::Free),
            ] {
                let resp = ui.selectable_value(&mut form.draw.shape_mode, mode, label);
                if resp.changed() {
                    form.draw.reset_in_progress();
                }
            }
            if form.draw.shape_mode == DrawShapeMode::Circular {
                ui.add_space(8.0);
                ui.label("Points:");
                ui.add(egui::DragValue::new(&mut form.draw.circle_n_points).range(6..=200).speed(1.0));
            }
        });
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            let b_active = form.draw.mode == Some(ActiveDrawMode::Boundary);
            let btn_b = egui::Button::new(
                egui::RichText::new(if b_active { "Drawing\u{2026}" } else { "Boundary \u{25b6}" }).size(16.0),
            )
            .selected(b_active);
            if ui.add(btn_b).clicked() {
                if b_active { form.draw.cancel(); } else { form.draw.start(ActiveDrawMode::Boundary); }
            }

            let e_active = form.draw.mode == Some(ActiveDrawMode::Exclusion);
            let btn_e = egui::Button::new(
                egui::RichText::new(if e_active { "Drawing\u{2026}" } else { "Exclusion \u{25b6}" }).size(16.0),
            )
            .selected(e_active);
            if ui.add(btn_e).clicked() {
                if e_active { form.draw.cancel(); } else { form.draw.start(ActiveDrawMode::Exclusion); }
            }

            let s_active = form.draw.mode == Some(ActiveDrawMode::Seed);
            let btn_s = egui::Button::new(
                egui::RichText::new(if s_active { "Placing\u{2026}" } else { "Seed \u{25b6}" }).size(16.0),
            )
            .selected(s_active);
            if ui.add(btn_s).clicked() {
                if s_active { form.draw.cancel(); } else { form.draw.start(ActiveDrawMode::Seed); }
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            let (b_text, b_color) = if form.draw.boundary_ok() {
                ("boundary \u{2713}", egui::Color32::from_rgb(100, 200, 100))
            } else {
                ("boundary \u{2014}", ui.visuals().weak_text_color())
            };
            ui.label(egui::RichText::new(b_text).size(15.0).color(b_color));
            ui.add_space(8.0);

            let exc_n = form.draw.exclusions.len();
            let e_color = if exc_n > 0 { egui::Color32::from_rgb(100, 200, 100) } else { ui.visuals().weak_text_color() };
            ui.label(egui::RichText::new(format!("exclusions: {exc_n}")).size(15.0).color(e_color));
            ui.add_space(8.0);

            let (s_text, s_color) = if form.draw.seed_ok() {
                ("seed \u{2713}", egui::Color32::from_rgb(100, 200, 100))
            } else {
                ("seed \u{2014}", ui.visuals().weak_text_color())
            };
            ui.label(egui::RichText::new(s_text).size(15.0).color(s_color));
        });

        if form.draw.has_self_intersection() {
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new("Self-intersecting polygon")
                    .size(15.0)
                    .color(ui.visuals().error_fg_color),
            );
        }
        if form.draw.exclusion_out_of_bounds {
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new("Exclusion must be within boundary.")
                    .size(13.0)
                    .color(ui.visuals().error_fg_color),
            );
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        if let Some(err) = &form.form_error.clone() {
            ui.label(
                egui::RichText::new(err)
                    .size(15.0)
                    .color(ui.visuals().error_fg_color),
            );
            ui.add_space(4.0);
        }

        let can_run = form.can_run(images);
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            if ui
                .add_enabled(can_run, egui::Button::new("Run").min_size(egui::vec2(60.0, 26.0)))
                .clicked()
            {
                let seed = form.draw.seed.unwrap();
                let boundary: Vec<[f64; 2]> = form.draw.boundary.as_ref().unwrap().to_nodes();
                let exclusions: Vec<Vec<[f64; 2]>> =
                    form.draw.exclusions.iter().map(|r| r.to_nodes()).collect();
                spawn = Some(MeshSpawnParams {
                    name: form.name.trim().to_string(),
                    image: Default::default(),
                    ref_path: images[form.ref_idx.unwrap()].clone(),
                    target_path: images[form.target_idx.unwrap()].clone(),
                    template_shape: form.template_shape.clone(),
                    template_size: form.template_size,
                    boundary,
                    exclusions,
                    seed: [seed.x as f64, seed.y as f64],
                    mesh_order: if form.gen_cfg.mesh_order == MeshOrder::First { 1 } else { 2 },
                    size_lower: form.gen_cfg.size_lower,
                    size_upper: form.gen_cfg.size_upper,
                    target_nodes: form.gen_cfg.target_nodes,
                    method: form.solver.method,
                    subset_order: form.solver.order,
                    max_norm: form.solver.max_norm,
                    max_iterations: form.solver.max_iterations,
                    zncc_tol: form.solver.zncc_tol,
                    time: form.time.input().ok().flatten(),
                    masking: form.solver.masking,
                    texture: form.solver.texture,
                    still_path: (form.solver.masking == Masking::Adaptive)
                        .then(|| form.still_idx.map(|i| images[i].clone()))
                        .flatten(),
                });
                form.form_error = None;
            }
        });

        spawn
    }

    fn show_solve_progress_panel(&self, ui: &mut egui::Ui) -> Option<MeshSpawnParams> {
        let (progress, message) = {
            let s = self.solve_state.lock().unwrap();
            (s.progress, s.message.clone())
        };

        ui.add_space(8.0);
        ui.label(
            egui::RichText::new("Solving mesh\u{2026}")
                .size(16.0)
                .color(ui.visuals().text_color()),
        );
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(&message)
                .size(16.0)
                .color(ui.visuals().weak_text_color()),
        );
        ui.add_space(8.0);

        let available = ui.available_width();
        let (rect, _) =
            ui.allocate_exact_size(egui::vec2(available, 16.0), egui::Sense::hover());
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(3),
            ui.visuals().widgets.inactive.bg_fill,
        );
        if progress > 0.0 {
            let fill = egui::Rect::from_min_size(
                rect.min,
                egui::vec2(rect.width() * progress, rect.height()),
            );
            ui.painter().rect_filled(
                fill,
                egui::CornerRadius::same(3),
                egui::Color32::from_rgb(70, 130, 220),
            );
        }

        ui.add_space(12.0);
        if ui
            .add(egui::Button::new("Cancel").min_size(egui::vec2(60.0, 26.0)))
            .clicked()
        {
            self.cancel_solve();
        }

        None
    }
}

// ---------------------------------------------------------------------------
// Background thread
// ---------------------------------------------------------------------------

fn set_progress(state: &Arc<Mutex<MeshSolveState>>, progress: f32, msg: &str) {
    if let Ok(mut s) = state.lock() {
        s.progress = progress;
        s.message = msg.to_string();
    }
}

fn set_error(state: &Arc<Mutex<MeshSolveState>>, msg: String) {
    if let Ok(mut s) = state.lock() {
        s.result = Some(Err(msg));
        s.running = false;
        s.progress = 0.0;
    }
}

fn run_solve(
    params: MeshSpawnParams,
    state: Arc<Mutex<MeshSolveState>>,
    cancel: Arc<AtomicBool>,
) {
    set_progress(&state, 0.05, "Building local mask\u{2026}");
    let local_mask = LocalMask::new(params.template_shape.clone(), params.template_size as usize);
    let local_mask = match local_mask {
        Ok(t) => t,
        Err(e) => {
            set_error(&state, format!("Mask build error: {e}"));
            return;
        }
    };

    if cancel.load(Ordering::Relaxed) {
        if let Ok(mut s) = state.lock() { s.running = false; }
        return;
    }

    set_progress(&state, 0.15, "Loading reference image\u{2026}");
    let ref_img = match Image::from_file_blur(&params.ref_path, params.image.border, params.image.blur) {
        Ok(img) => Arc::new(img),
        Err(e) => {
            set_error(&state, format!("Reference image error: {e}"));
            return;
        }
    };

    if cancel.load(Ordering::Relaxed) {
        if let Ok(mut s) = state.lock() { s.running = false; }
        return;
    }

    set_progress(&state, 0.35, "Loading target image\u{2026}");
    let target_img = match Image::from_file_blur(&params.target_path, params.image.border, params.image.blur) {
        Ok(img) => Arc::new(img),
        Err(e) => {
            set_error(&state, format!("Target image error: {e}"));
            return;
        }
    };

    if cancel.load(Ordering::Relaxed) {
        if let Ok(mut s) = state.lock() { s.running = false; }
        return;
    }

    set_progress(&state, 0.50, "Generating mesh\u{2026}");
    let boundary_arr = Array2::from_shape_fn(
        (params.boundary.len(), 2),
        |(i, j)| params.boundary[i][j],
    );
    let exclusion_arrs: Vec<Array2<f64>> = params
        .exclusions
        .iter()
        .map(|ex| Array2::from_shape_fn((ex.len(), 2), |(i, j)| ex[i][j]))
        .collect();
    let exclusion_views: Vec<_> = exclusion_arrs.iter().map(|a| a.view()).collect();
    // drawn exclusions mask their pixels out of the subsets, as
    // PathRegion(region_mask_subsets=True), the Python default
    let excl_hard = vec![true; exclusion_arrs.len()];

    let mut mesh = match Mesh::new(
        boundary_arr.view(),
        true,
        &exclusion_views,
        &excl_hard,
        (params.size_lower, params.size_upper),
        params.target_nodes,
        params.mesh_order,
        Arc::clone(&ref_img),
        Arc::clone(&target_img),
    ) {
        Ok(m) => m,
        Err(e) => {
            set_error(&state, format!("Mesh generation error: {e}"));
            return;
        }
    };
    if let Err(e) = mesh.set_time(params.time.as_ref()) {
        set_error(&state, format!("Time error: {e}"));
        return;
    }

    let n_nodes = mesh.nodes().nrows();

    if cancel.load(Ordering::Relaxed) {
        if let Ok(mut s) = state.lock() { s.running = false; }
        return;
    }

    set_progress(&state, 0.65, &format!("Solving {n_nodes} nodes\u{2026}"));
    let p_len = if matches!(params.subset_order, SubsetOrder::First) { 1 } else { 2 };
    let cfg = SolveConfig {
        max_norm: params.max_norm,
        max_iterations: params.max_iterations,
        subset_order: p_len,
        tolerance: params.zncc_tol,
        method: match params.method {
            SolveMethod::Icgn => LibSolveMethod::Icgn,
            SolveMethod::Fagn => LibSolveMethod::Fagn,
        },
        override_active: false,
        masking: params.masking,
        texture: params.texture,
        ..Default::default()
    };
    let seed_warp = vec![0.0f64; 6 * p_len];
    let seed_cfg = SeedConfig {
        coord: params.seed,
        warp: seed_warp,
        tolerance: SeedConfig::DEFAULT_TOLERANCE,
    };

    // Adaptive masking with a still frame: solve the still pair (reference →
    // still frame) plainly on the same geometry; its residuals give the noise.
    if let Some(still_path) = &params.still_path {
        set_progress(&state, 0.6, "Solving the still pair\u{2026}");
        let still_img = match Image::from_file_blur(still_path, params.image.border, params.image.blur) {
            Ok(img) => Arc::new(img),
            Err(e) => {
                set_error(&state, format!("Still image error: {e}"));
                return;
            }
        };
        let still_mesh = Mesh::new(
            boundary_arr.view(), true, &exclusion_views, &excl_hard,
            (params.size_lower, params.size_upper), params.target_nodes, params.mesh_order,
            Arc::clone(&ref_img), Arc::clone(&still_img),
        );
        let mut still_mesh = match still_mesh {
            Ok(m) => m,
            Err(e) => {
                set_error(&state, format!("Still-pair mesh error: {e}"));
                return;
            }
        };
        let still_cfg = SolveConfig { masking: Masking::Uniform, ..cfg.clone() };
        let progress = crate::progress::GuiProgress::new(|f, msg| set_progress(&state, f, msg), &cancel, 0.6, 0.65);
        match still_mesh.solve(&local_mask, &seed_cfg, &still_cfg, Some(&progress)) {
            Ok(()) => mesh.set_noise(Some(StillPair {
                solution: Arc::clone(still_mesh.solution().expect("solved")),
                f_img: Arc::clone(&ref_img),
                g_img: still_img,
            })),
            Err(geopyv_dev::Error::Cancelled) => {
                if let Ok(mut s) = state.lock() { s.running = false; }
                return;
            }
            Err(e) => {
                set_error(&state, format!("Still-pair solve error: {e}"));
                return;
            }
        }
    }

    let progress = crate::progress::GuiProgress::new(|f, msg| set_progress(&state, f, msg), &cancel, 0.65, 1.0);
    match mesh.solve(&local_mask, &seed_cfg, &cfg, Some(&progress)) {
        Ok(()) => {
            let solution = (**mesh.solution().expect("solve() succeeded, solution must be Some")).clone();
            if let Ok(mut s) = state.lock() {
                s.result = Some(Ok(solution));
                s.progress = 1.0;
                s.message = "Done".to_string();
                s.running = false;
            }
        }
        Err(geopyv_dev::Error::Cancelled) => {
            if let Ok(mut s) = state.lock() {
                s.running = false;
            }
        }
        Err(e) => {
            set_error(&state, format!("Solve error: {e}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Colormap overlay rendering
// ---------------------------------------------------------------------------

/// Compute per-node scalar values for the given plot type; with `rate`,
/// displacements become velocities (÷ the pair's Δt; NaN without times).
/// With `cal`, displacements are in its board units (see
/// `CameraModel::object_displacements`).
pub fn extract_nodal_values(
    sol: &MeshSolution,
    plot: MeshPlotType,
    rate: bool,
    cal: Option<&geopyv_dev::calibration::CameraModel>,
) -> Vec<f64> {
    match plot {
        MeshPlotType::CZncc => sol.c_zncc.to_vec(),
        MeshPlotType::Iterations => sol.iterations.iter().map(|&v| v as f64).collect(),
        MeshPlotType::Norms => sol.norms.to_vec(),
        MeshPlotType::Noise | MeshPlotType::StillMismatch | MeshPlotType::Correction => {
            seam_values(sol, plot).unwrap_or_else(|| vec![f64::NAN; sol.nodes.nrows()])
        }
        _ => {
            let dt = rate.then(|| sol.dt().unwrap_or(f64::NAN));
            match cal {
                Some(c) => displacement_values(&c.object_displacements(sol.nodes.view(), sol.displacements.view()), plot, dt),
                None => displacement_values(&sol.displacements, plot, dt),
            }
        }
    }
}

/// Per-node adaptive-masking values (`None` if the solve was not adaptive, or
/// for the frame 0–1 mismatch without a still pair).
pub fn seam_values(sol: &MeshSolution, plot: MeshPlotType) -> Option<Vec<f64>> {
    let sm = sol.seams.as_ref()?;
    match plot {
        MeshPlotType::Noise => Some(sm.noise_scale.to_vec()),
        MeshPlotType::StillMismatch => sm.still_mismatch.as_ref().map(|a| a.to_vec()),
        MeshPlotType::Correction => Some(
            (0..sol.nodes.nrows())
                .map(|i| {
                    (sol.displacements[[i, 0]] - sm.plain_warps[[i, 0]])
                        .hypot(sol.displacements[[i, 1]] - sm.plain_warps[[i, 1]])
                })
                .collect(),
        ),
        _ => None,
    }
}

/// Radio buttons for the adaptive-masking plots available on `sol`.
pub fn seam_plot_radios(ui: &mut egui::Ui, plot: &mut MeshPlotType, sol: &MeshSolution) {
    let Some(sm) = sol.seams.as_ref() else { return };
    ui.horizontal_wrapped(|ui| {
        ui.radio_value(plot, MeshPlotType::Noise, "Noise");
        ui.add_enabled_ui(sm.still_mismatch.is_some(), |ui| {
            ui.radio_value(plot, MeshPlotType::StillMismatch, "Still mismatch");
        })
        .response
        .on_disabled_hover_text("Needs a still pair");
        ui.radio_value(plot, MeshPlotType::Correction, "Correction");
    });
}

/// Summary rows for an adaptive solve.
pub fn seam_summary(ui: &mut egui::Ui, sol: &MeshSolution) {
    let Some(sm) = sol.seams.as_ref() else { return };
    let src = match sm.noise_source {
        NoiseSource::StillPair => "still pair".to_string(),
        NoiseSource::SeedPatch { sigma } => format!("seed patch ({sigma:.2} grey)"),
        NoiseSource::Default { sigma } => format!("default ({sigma} grey)"),
    };
    meta_row(ui, "Noise", &src);
    meta_row(ui, "Flagged", &sm.flagged.iter().filter(|&&v| v).count().to_string());
    meta_row(ui, "Sent on", &sm.sent.iter().filter(|&&v| v).count().to_string());
    let count = |a: geopyv_dev::seam::SeamAction| {
        sm.records.iter().filter(|r| r.as_ref().is_some_and(|r| r.action == a)).count()
    };
    use geopyv_dev::seam::SeamAction as A;
    meta_row(ui, "Cut", &(count(A::Cut) + count(A::Cut2) + count(A::CutOrder2)).to_string());
    meta_row(ui, "Order 2", &(count(A::Order2) + count(A::CutOrder2)).to_string());
    meta_row(
        ui,
        "Moved",
        &sm.records.iter().filter(|r| r.as_ref().is_some_and(|r| r.moved.is_some())).count().to_string(),
    );
}

/// Cut lines (red) and nodes coloured by action, over the mesh.
pub fn render_seam_overlay(painter: &egui::Painter, sol: &MeshSolution, coord: &ImageCoord) {
    use geopyv_dev::seam::SeamAction as A;
    let Some(sm) = sol.seams.as_ref() else { return };
    let half = sol.template_sizes.as_ref().map_or(10.0, |t| 0.5 * t[0] as f64);
    let line = egui::Stroke::new(1.5, egui::Color32::from_rgb(214, 40, 40));
    for (i, rec) in sm.records.iter().enumerate() {
        let Some(rec) = rec else { continue };
        let (x, y) = (sol.nodes[[i, 0]], sol.nodes[[i, 1]]);
        let colour = match rec.action {
            A::Nothing => egui::Color32::from_rgb(74, 111, 165),
            A::Order2 => egui::Color32::from_rgb(42, 157, 143),
            A::Cut => egui::Color32::from_rgb(231, 111, 81),
            A::CutOrder2 => egui::Color32::from_rgb(155, 93, 229),
            A::Cut2 => egui::Color32::from_rgb(214, 40, 40),
        };
        painter.circle_filled(coord.to_screen(egui::pos2(x as f32, y as f32)), 2.5, colour);
        for l in &rec.lines {
            let (n0, n1) = (l.theta.cos(), l.theta.sin());
            let (mx, my) = (x + l.c * n0, y + l.c * n1);
            let a = coord.to_screen(egui::pos2((mx + half * n1) as f32, (my - half * n0) as f32));
            let b = coord.to_screen(egui::pos2((mx - half * n1) as f32, (my + half * n0) as f32));
            painter.line_segment([a, b], line);
        }
    }
}

/// Per-node `u_x` / `u_y` / `|u|` of a displacement field `(N, 2)`, divided
/// by `dt` when given.
pub fn displacement_values(disp: &ndarray::Array2<f64>, plot: MeshPlotType, dt: Option<f64>) -> Vec<f64> {
    let scale = dt.map_or(1.0, |dt| if dt == 0.0 { f64::NAN } else { 1.0 / dt });
    disp.rows()
        .into_iter()
        .map(|r| {
            let v = match plot {
                MeshPlotType::Uy => r[1],
                MeshPlotType::UMag => r[0].hypot(r[1]),
                _ => r[0],
            };
            v * scale
        })
        .collect()
}

/// Colorbar label: displacements gain their unit (`px`, or the
/// calibration's units), per second for velocities.
pub fn plot_label(plot: MeshPlotType, rate: bool, calibration: Option<&geopyv_dev::calibration::CameraModel>) -> String {
    let is_disp = matches!(plot, MeshPlotType::Ux | MeshPlotType::Uy | MeshPlotType::UMag);
    let unit = calibration.map_or("px", |c| c.units.as_str());
    match (is_disp, rate) {
        (true, true) => format!("{} ({unit}/s)", plot.label()),
        (true, false) => format!("{} ({unit})", plot.label()),
        _ => plot.label().to_string(),
    }
}

/// Derive a coordinate transform for displaying the mesh without an image underlay.
pub fn mesh_coord_from_bounds(sol: &MeshSolution, viewport: egui::Rect) -> ImageCoord {
    crate::overlay::coord_from_points(
        sol.nodes.rows().into_iter().map(|r| [r[0], r[1]]),
        viewport,
    )
}

/// Render the coloured-triangle mesh overlay onto `painter`.
pub fn render_mesh_overlay(
    painter: &egui::Painter,
    sol: &MeshSolution,
    values: &[f64],
    vmin: f64,
    vmax: f64,
    cmap: ColormapType,
    show_wireframe: bool,
    show_node_indices: bool,
    coord: &ImageCoord,
    deformed: bool,
    alpha: u8,
) {
    let n_nodes = sol.nodes.nrows();
    let n_elems = sol.elements.nrows();

    if n_nodes == 0 || n_elems == 0 {
        return;
    }

    // Screen-space positions for all nodes: where they were built, or
    // (`deformed`) moved by their displacements, in the target image.
    let positions: Vec<egui::Pos2> = (0..n_nodes)
        .map(|i| {
            let (mut x, mut y) = (sol.nodes[[i, 0]], sol.nodes[[i, 1]]);
            if deformed {
                let (u, v) = (sol.displacements[[i, 0]], sol.displacements[[i, 1]]);
                if u.is_finite() && v.is_finite() {
                    x += u;
                    y += v;
                }
            }
            coord.to_screen(egui::pos2(x as f32, y as f32))
        })
        .collect();

    // Per-node colours (`alpha` for image underlay blending).
    let colors: Vec<egui::Color32> = values
        .iter()
        .map(|&v| {
            let c = colormap::map_value(v, vmin, vmax, cmap);
            egui::Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
        })
        .collect();

    // Build smooth-shaded epaint::Mesh (per-vertex colour, shared nodes).
    let mut mesh = egui::epaint::Mesh::default();
    for i in 0..n_nodes {
        mesh.vertices.push(egui::epaint::Vertex {
            pos: positions[i],
            uv: egui::epaint::WHITE_UV,
            color: colors[i],
        });
    }
    for e in 0..n_elems {
        let n0 = sol.elements[[e, 0]] as u32;
        let n1 = sol.elements[[e, 1]] as u32;
        let n2 = sol.elements[[e, 2]] as u32;
        mesh.indices.extend_from_slice(&[n0, n1, n2]);
    }
    painter.add(egui::Shape::mesh(mesh));

    // Wireframe edges.
    if show_wireframe {
        let stroke = egui::Stroke::new(
            0.5_f32,
            egui::Color32::from_rgba_unmultiplied(200, 200, 200, 80),
        );
        for e in 0..n_elems {
            let p0 = positions[sol.elements[[e, 0]]];
            let p1 = positions[sol.elements[[e, 1]]];
            let p2 = positions[sol.elements[[e, 2]]];
            painter.line_segment([p0, p1], stroke);
            painter.line_segment([p1, p2], stroke);
            painter.line_segment([p2, p0], stroke);
        }
    }

    // Node index labels.
    if show_node_indices {
        let font = egui::FontId::new(9.0, egui::FontFamily::Proportional);
        for i in 0..n_nodes {
            painter.text(
                positions[i],
                egui::Align2::CENTER_CENTER,
                i.to_string(),
                font.clone(),
                egui::Color32::WHITE,
            );
        }
    }
}

pub use crate::overlay::{format_sci, render_colorbar};

// ---------------------------------------------------------------------------
// UI helpers
// ---------------------------------------------------------------------------

fn section_header(ui: &mut egui::Ui, label: &str) {
    ui.label(
        egui::RichText::new(label)
            .size(15.0)
            .color(ui.visuals().weak_text_color()),
    );
    ui.add_space(2.0);
}

fn meta_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(format!("{label}:"))
                .size(16.0)
                .color(ui.visuals().weak_text_color()),
        );
        ui.label(egui::RichText::new(value).size(15.0));
    });
    ui.add_space(2.0);
}
