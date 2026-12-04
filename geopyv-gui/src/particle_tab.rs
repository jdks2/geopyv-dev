use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use eframe::egui;

use geopyv_dev::io::GeopyvObject;
use geopyv_dev::particle::{Particle, ParticleConfig, ParticleSolution, ParticleSource};

use crate::draw::{ActiveDrawMode, DrawState};
use crate::field_view::FieldViewState;
use crate::image_viewer::{HoverInfo, ImageViewer, TextureCache};

// ---------------------------------------------------------------------------
// New particle form
// ---------------------------------------------------------------------------

pub struct NewParticleForm {
    pub name: String,
    pub seq_idx: Option<usize>,
    pub ref_image_idx: Option<usize>,
    pub draw: DrawState,
    pub lagrangian: bool,
    pub strain_method: StrainChoice,
    /// Solve in a calibration's units (`None`: px).
    pub calibration: Option<(PathBuf, geopyv_dev::calibration::CameraModel)>,
    pub form_error: Option<String>,
}

/// `Particle.solve(strain_method=...)` / `Field.solve(strain_method=...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrainChoice {
    #[default]
    OverlappingSubsets,
    ElementSubsets,
}

impl StrainChoice {
    pub fn core(self) -> geopyv_dev::particle::StrainMethod {
        match self {
            StrainChoice::OverlappingSubsets => geopyv_dev::particle::StrainMethod::Subsets,
            StrainChoice::ElementSubsets => geopyv_dev::particle::StrainMethod::ElementWarps,
        }
    }
}

/// The "Strain method:" row of a Particle / Field form.
pub fn strain_method_row(ui: &mut egui::Ui, choice: &mut StrainChoice) {
    ui.label(lbl("Strain method:")).on_hover_text(crate::help::tip("Strain method:"));
    ui.horizontal(|ui| {
        ui.radio_value(choice, StrainChoice::OverlappingSubsets, "Overlapping subsets")
            .on_hover_text("Average the displacement of every subset whose local mask holds the particle.");
        ui.radio_value(choice, StrainChoice::ElementSubsets, "Element subsets")
            .on_hover_text("Average the displacement of the subsets at the corners of the element holding the particle.");
    });
    ui.end_row();
}

impl Default for NewParticleForm {
    fn default() -> Self {
        Self {
            name: String::new(),
            seq_idx: None,
            ref_image_idx: None,
            draw: DrawState::new(),
            lagrangian: true,
            strain_method: StrainChoice::default(),
            calibration: None,
            form_error: None,
        }
    }
}

impl NewParticleForm {
    fn can_run(&self, sequences: &[PathBuf]) -> bool {
        let name_ok = !self.name.trim().is_empty()
            && !self.name.contains('/')
            && !self.name.contains('\\');
        let seq_ok = self.seq_idx.map(|i| i < sequences.len()).unwrap_or(false);
        name_ok && seq_ok && self.draw.point_ok()
    }
}

// ---------------------------------------------------------------------------
// Background solve state
// ---------------------------------------------------------------------------

pub struct ParticleSolveState {
    pub running: bool,
    pub progress: f32,
    pub message: String,
    pub cancel: Arc<AtomicBool>,
    pub result: Option<Result<ParticleSolution, String>>,
}

impl ParticleSolveState {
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

pub struct ParticleSpawnParams {
    pub name: String,
    pub sequence_path: PathBuf,
    pub coord: [f64; 2],
    pub track: bool,
    pub strain_method: StrainChoice,
    /// Solve in a calibration's units (`None`: px).
    pub calibration: Option<geopyv_dev::calibration::CameraModel>,
    pub particles_dir: PathBuf,
}

// ---------------------------------------------------------------------------
// Tab state
// ---------------------------------------------------------------------------

pub struct ParticleTabState {
    pub view: FieldViewState,
    pub new_form: NewParticleForm,
    pub image_viewer: ImageViewer,
    pub solve_state: Arc<Mutex<ParticleSolveState>>,
    pub pending_save_name: Option<String>,
}

impl ParticleTabState {
    pub fn new() -> Self {
        Self {
            view: FieldViewState::for_particles(),
            new_form: NewParticleForm::default(),
            image_viewer: ImageViewer::new(),
            solve_state: Arc::new(Mutex::new(ParticleSolveState::new())),
            pending_save_name: None,
        }
    }

    pub fn is_solving(&self) -> bool {
        self.solve_state.lock().map(|s| s.running).unwrap_or(false)
    }

    pub fn check_solve_complete(
        &mut self,
    ) -> Option<Result<(ParticleSolution, String), String>> {
        let mut state = self.solve_state.lock().unwrap();
        if state.running || state.result.is_none() {
            return None;
        }
        let result = state.result.take()?;
        let name = self.pending_save_name.take().unwrap_or_default();
        Some(result.map(|sol| (sol, name)))
    }

    pub fn spawn_solve(&mut self, params: ParticleSpawnParams) {
        self.pending_save_name = Some(params.name.clone());
        let mut state = self.solve_state.lock().unwrap();
        state.running = true;
        state.progress = 0.0;
        state.message = "Starting\u{2026}".to_string();
        state.cancel = Arc::new(AtomicBool::new(false));
        state.result = None;
        let cancel = state.cancel.clone();
        drop(state);
        let shared = self.solve_state.clone();
        std::thread::spawn(move || run_solve(params, shared, cancel));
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
            return self.view.show_central(ui, viewer_rect, selected_path, cache);
        }
        self.view.cancel_png();

        // New mode: reference image with PlacePoint.
        if self.new_form.ref_image_idx.is_none() && !images.is_empty() {
            self.new_form.ref_image_idx = Some(0);
        }

        let image_path = self.new_form.ref_image_idx
            .and_then(|i| images.get(i))
            .cloned();

        let hover = if let Some(path) = image_path {
            let draw = if !solve_running { Some(&mut self.new_form.draw) } else { None };
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                self.image_viewer.show(ui, &path, cache, draw)
            })
            .inner
        } else {
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                ui.painter()
                    .rect_filled(viewer_rect, 0.0, egui::Color32::from_rgb(15, 15, 15));
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new("No images in project")
                            .size(16.0)
                            .color(ui.visuals().weak_text_color()),
                    );
                });
            });
            None
        };

        if solve_running {
            show_progress_overlay(ui, viewer_rect, &self.solve_state);
        }

        hover
    }

    // -----------------------------------------------------------------------
    // Right pane — view mode: the shared Field/Particle plot panels
    // -----------------------------------------------------------------------

    pub fn show_right_view(&mut self, ui: &mut egui::Ui, selected_path: Option<&Path>, out_dir: &Path) {
        self.view.show_right(ui, selected_path, out_dir);
    }

    // -----------------------------------------------------------------------
    // Right pane — new mode (§9.5)
    // -----------------------------------------------------------------------

    pub fn show_right_new(
        &mut self,
        ui: &mut egui::Ui,
        images: &[PathBuf],
        sequences: &[PathBuf],
        calibrations: &[PathBuf],
    ) -> Option<ParticleSpawnParams> {
        if self.is_solving() {
            let (progress, message) = {
                let s = self.solve_state.lock().unwrap();
                (s.progress, s.message.clone())
            };
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new("Solving particle\u{2026}")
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
            return None;
        }

        let form = &mut self.new_form;
        let mut spawn: Option<ParticleSpawnParams> = None;

        // Name, sequence, reference image.
        egui::Grid::new("particle_new_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .min_col_width(72.0)
            .show(ui, |ui| {
                ui.label(lbl("Name:")).on_hover_text(crate::help::tip("Name:"));
                ui.add(egui::TextEdit::singleline(&mut form.name).desired_width(150.0));
                ui.end_row();

                ui.label(lbl("Sequence:")).on_hover_text(crate::help::tip("Sequence:"));
                let seq_label = form
                    .seq_idx
                    .and_then(|i| sequences.get(i))
                    .and_then(|p| p.file_stem())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "\u{2014}".to_string());
                egui::ComboBox::from_id_salt("particle_seq")
                    .selected_text(&seq_label)
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for (i, p) in sequences.iter().enumerate() {
                            let name = p
                                .file_stem()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            ui.selectable_value(&mut form.seq_idx, Some(i), name);
                        }
                    });
                ui.end_row();

                ui.label(lbl("Ref image:")).on_hover_text(crate::help::tip("Ref image:"));
                let img_label = form
                    .ref_image_idx
                    .and_then(|i| images.get(i))
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "\u{2014}".to_string());
                egui::ComboBox::from_id_salt("particle_ref_img")
                    .selected_text(&img_label)
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for (i, p) in images.iter().enumerate() {
                            let name = p
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            ui.selectable_value(&mut form.ref_image_idx, Some(i), name);
                        }
                    });
                ui.end_row();
            });

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // Coordinate placement.
        section_header(ui, "Coordinate");
        ui.add_space(3.0);

        let pt_active = form.draw.mode == Some(ActiveDrawMode::Point);
        let btn_pt = egui::Button::new(
            egui::RichText::new(if pt_active { "Placing\u{2026}" } else { "Place point \u{25b6}" })
                .size(16.0),
        )
        .selected(pt_active);
        if ui.add(btn_pt).clicked() {
            if pt_active {
                form.draw.cancel();
            } else {
                form.draw.start(ActiveDrawMode::Point);
            }
        }
        ui.add_space(3.0);
        match form.draw.point {
            Some(p) => {
                ui.label(
                    egui::RichText::new(format!("x: {:.1}   y: {:.1}", p.x, p.y))
                        .size(16.0)
                        .color(egui::Color32::from_rgb(100, 200, 100)),
                );
            }
            None => {
                ui.label(
                    egui::RichText::new("Click image to place")
                        .size(16.0)
                        .color(ui.visuals().weak_text_color()),
                );
            }
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        // Mode and parameters.
        section_header(ui, "Description");
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.radio_value(&mut form.lagrangian, true, "Lagrangian");
            ui.radio_value(&mut form.lagrangian, false, "Eulerian");
        });

        ui.add_space(4.0);
        egui::Grid::new("particle_params_grid")
            .num_columns(2)
            .spacing([8.0, 4.0])
            .min_col_width(72.0)
            .show(ui, |ui| strain_method_row(ui, &mut form.strain_method));
        ui.add_space(4.0);
        crate::calibration_tab::calibration_combo(ui, "particle_units", "Units:", "px", calibrations, &mut form.calibration);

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

        let can_run = form.can_run(sequences);
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            if ui
                .add_enabled(can_run, egui::Button::new("Run").min_size(egui::vec2(60.0, 26.0)))
                .clicked()
            {
                let pt = form.draw.point.unwrap();
                spawn = Some(ParticleSpawnParams {
                    name: form.name.trim().to_string(),
                    sequence_path: sequences[form.seq_idx.unwrap()].clone(),
                    coord: [pt.x as f64, pt.y as f64],
                    track: form.lagrangian,
                    strain_method: form.strain_method,
                    calibration: form.calibration.as_ref().map(|c| c.1.clone()),
                    particles_dir: PathBuf::new(), // filled in main_window
                });
                form.form_error = None;
            }
        });

        spawn
    }
}

fn show_progress_overlay(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    state: &Arc<Mutex<ParticleSolveState>>,
) {
    let (progress, message) = {
        let s = state.lock().unwrap();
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

    ui.painter()
        .rect_filled(rect, 0.0, egui::Color32::from_rgba_premultiplied(0, 0, 0, 160));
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

// ---------------------------------------------------------------------------
// Background solve thread
// ---------------------------------------------------------------------------

fn set_progress(state: &Arc<Mutex<ParticleSolveState>>, progress: f32, msg: &str) {
    if let Ok(mut s) = state.lock() {
        s.progress = progress;
        s.message = msg.to_string();
    }
}

fn set_error(state: &Arc<Mutex<ParticleSolveState>>, msg: String) {
    if let Ok(mut s) = state.lock() {
        s.result = Some(Err(msg));
        s.running = false;
        s.progress = 0.0;
    }
}

fn run_solve(
    params: ParticleSpawnParams,
    state: Arc<Mutex<ParticleSolveState>>,
    cancel: Arc<AtomicBool>,
) {
    set_progress(&state, 0.05, "Loading sequence\u{2026}");

    let seq_sol = match geopyv_dev::io::load(&params.sequence_path) {
        Ok(GeopyvObject::Sequence(s)) => s,
        Ok(_) => {
            set_error(&state, "File is not a sequence".to_string());
            return;
        }
        Err(e) => {
            set_error(&state, format!("Could not load sequence: {e}"));
            return;
        }
    };

    let n_meshes = seq_sol.n_meshes();
    if n_meshes == 0 {
        set_error(&state, "Sequence contains no mesh solutions".to_string());
        return;
    }

    let mesh_order = seq_sol.mesh_order;
    let initial_warp = vec![0.0f64; 6 * mesh_order as usize];
    let cfg = ParticleConfig { strain_method: params.strain_method.core(), ..Default::default() };

    let source = ParticleSource::Sequence(Arc::new(seq_sol));
    let mut particle = match Particle::new(source, params.coord, &initial_warp, 1.0, params.track) {
        Ok(p) => p,
        Err(e) => {
            set_error(&state, format!("Particle init error: {e}"));
            return;
        }
    };

    if cancel.load(Ordering::Relaxed) {
        if let Ok(mut s) = state.lock() {
            s.running = false;
        }
        return;
    }

    set_progress(&state, 0.1, "Solving\u{2026}");

    if let Err(e) = particle.solve(&cfg, params.calibration.as_ref()) {
        set_error(&state, format!("Solve error: {e}"));
        return;
    }

    let solution = particle.finalize(&cfg, params.calibration.as_ref());

    set_progress(&state, 1.0, "Done");
    if let Ok(mut s) = state.lock() {
        s.result = Some(Ok(solution));
        s.running = false;
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn lbl(text: &str) -> egui::RichText {
    egui::RichText::new(text).size(16.0)
}

fn section_header(ui: &mut egui::Ui, label: &str) {
    ui.label(
        egui::RichText::new(label)
            .size(15.0)
            .color(ui.visuals().weak_text_color()),
    );
    ui.add_space(2.0);
}
