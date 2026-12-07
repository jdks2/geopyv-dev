use std::path::PathBuf;
use std::time::SystemTime;

use eframe::egui;

use crate::calibration_tab::{CalibrationBackend, CalibrationTabState};
use crate::image_viewer::{HoverInfo, ImageViewer, TextureCache};
use crate::field_tab::{FieldSpawnParams, FieldTabState};
use crate::mesh_tab::{MeshSpawnParams, MeshTabState};
use crate::particle_tab::{ParticleSpawnParams, ParticleTabState};
use crate::project::Project;
use crate::sequence_tab::{SequenceSpawnParams, SequenceTabState};
use crate::subset_tab::{SubsetSpawnParams, SubsetTabState};

// ---------------------------------------------------------------------------
// Tab
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Images,
    Calibration,
    Subsets,
    Meshes,
    Sequences,
    Particles,
    Fields,
}

impl Tab {
    const ALL: &'static [Tab] = &[
        Tab::Images,
        Tab::Calibration,
        Tab::Subsets,
        Tab::Meshes,
        Tab::Sequences,
        Tab::Particles,
        Tab::Fields,
    ];

    fn label(self) -> &'static str {
        match self {
            Tab::Images => "Images",
            Tab::Calibration => "Calibration",
            Tab::Subsets => "Subsets",
            Tab::Meshes => "Meshes",
            Tab::Sequences => "Sequences",
            Tab::Particles => "Particles",
            Tab::Fields => "Fields",
        }
    }
}

// ---------------------------------------------------------------------------
// Pane mode
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneMode {
    View,
    New,
}

// ---------------------------------------------------------------------------
// File entry (left pane list item)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct FileEntry {
    pub path: PathBuf,
    /// Short display name (stem for .pyv/.json, full filename for images).
    pub display: String,
    /// Compact relative age string.
    pub age: String,
    /// Whether this entry is a directory (Meshes sequence folders).
    pub is_dir: bool,
}

// ---------------------------------------------------------------------------
// Left pane state
// ---------------------------------------------------------------------------

pub struct LeftPaneState {
    pub entries: Vec<FileEntry>,
    pub selected: Option<usize>,
    last_tab: Option<Tab>,
}

impl LeftPaneState {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            selected: None,
            last_tab: None,
        }
    }

    pub fn refresh(&mut self, tab: Tab, project: &Project, force: bool) {
        if !force && self.last_tab == Some(tab) {
            return;
        }

        self.entries = match tab {
            Tab::Images => project
                .list_images()
                .into_iter()
                .map(|p| {
                    let display = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    FileEntry {
                        age: file_age(&p),
                        is_dir: false,
                        display,
                        path: p,
                    }
                })
                .collect(),

            Tab::Calibration => project
                .list_calibrations()
                .into_iter()
                .map(file_entry_stem)
                .collect(),

            Tab::Subsets => project
                .list_subsets()
                .into_iter()
                .map(file_entry_stem)
                .collect(),

            Tab::Meshes => {
                let meshes = project.list_meshes();
                let standalone = meshes.standalone.into_iter().map(file_entry_stem);
                let folders = meshes.sequence_folders.into_iter().map(|p| {
                    let display = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    FileEntry {
                        age: String::new(),
                        is_dir: true,
                        display: format!("{display}/"),
                        path: p,
                    }
                });
                standalone.chain(folders).collect()
            }

            Tab::Sequences => project
                .list_sequences()
                .into_iter()
                .map(file_entry_stem)
                .collect(),

            Tab::Particles => project
                .list_particles()
                .into_iter()
                .map(file_entry_stem)
                .collect(),

            Tab::Fields => project
                .list_fields()
                .into_iter()
                .map(file_entry_stem)
                .collect(),
        };

        if self.last_tab != Some(tab) {
            self.selected = None;
        }
        self.last_tab = Some(tab);
    }
}

// ---------------------------------------------------------------------------
// Middle pane state
// ---------------------------------------------------------------------------

pub struct MiddlePaneState {
    pub image_viewer: ImageViewer,
}

impl MiddlePaneState {
    fn new() -> Self {
        Self {
            image_viewer: ImageViewer::new(),
        }
    }
}



// ---------------------------------------------------------------------------
// Main window
// ---------------------------------------------------------------------------

pub struct MainWindow {
    pub active_tab: Tab,
    pub mode: PaneMode,
    pub left: LeftPaneState,
    pub middle: MiddlePaneState,
    pub subset: SubsetTabState,
    pub mesh: MeshTabState,
    pub sequence: SequenceTabState,
    pub particle: ParticleTabState,
    pub field: FieldTabState,
    pub calibration: CalibrationTabState,
    pub texture_cache: TextureCache,
    pending_refresh: bool,
    pub error_modal: Option<String>,
    delete_confirm: Option<(PathBuf, String)>,
    /// The Images tab's border box (`None`: showing the project's value).
    border_text: Option<String>,
}

impl MainWindow {
    pub fn new(calibration: Option<std::sync::Arc<CalibrationBackend>>) -> Self {
        Self {
            active_tab: Tab::Images,
            mode: PaneMode::View,
            left: LeftPaneState::new(),
            middle: MiddlePaneState::new(),
            subset: SubsetTabState::new(),
            mesh: MeshTabState::new(),
            sequence: SequenceTabState::new(),
            particle: ParticleTabState::new(),
            field: FieldTabState::new(),
            calibration: CalibrationTabState::new(calibration),
            texture_cache: TextureCache::new(),
            pending_refresh: false,
            error_modal: None,
            delete_confirm: None,
            border_text: None,
        }
    }

    pub fn show(&mut self, ctx: &egui::Context, project: &mut Project) {
        self.left.refresh(self.active_tab, project, false);

        // Request continuous repaint while a solve is running.
        if self.subset.is_solving()
            || self.mesh.is_solving()
            || self.sequence.is_solving()
            || self.particle.is_solving()
            || self.field.is_solving()
            || self.calibration.is_solving()
        {
            ctx.request_repaint();
        }

        // Poll subset solve completion.
        if let Some(outcome) = self.subset.check_solve_complete() {
            match outcome {
                Ok((solution, name)) => {
                    let save_path = project.subsets_dir().join(format!("{name}.pyv"));
                    if let Err(e) = geopyv_dev::io::save(
                        &save_path,
                        &geopyv_dev::io::GeopyvObject::Subset(solution.clone()),
                    ) {
                        self.error_modal = Some(format!("Save error: {e}"));
                    } else {
                        self.subset.view.solution = Some(solution);
                        self.subset.view.loaded_path = Some(save_path);
                        self.mode = PaneMode::View;
                        self.pending_refresh = true;
                    }
                }
                Err(e) => {
                    self.error_modal = Some(e);
                }
            }
        }

        // Poll mesh solve completion.
        if let Some(outcome) = self.mesh.check_solve_complete() {
            match outcome {
                Ok((solution, name)) => {
                    let save_path = project.meshes_dir().join(format!("{name}.pyv"));
                    if let Err(e) = geopyv_dev::io::save(
                        &save_path,
                        &geopyv_dev::io::GeopyvObject::Mesh(solution.clone()),
                    ) {
                        self.error_modal = Some(format!("Save error: {e}"));
                    } else {
                        self.mesh.view.solution = Some(solution);
                        self.mesh.view.loaded_path = Some(save_path);
                        self.mesh.view.nodal_cache = None;
                        self.mode = PaneMode::View;
                        self.pending_refresh = true;
                    }
                }
                Err(e) => {
                    self.error_modal = Some(e);
                }
            }
        }

        // Poll sequence solve completion.
        if let Some(outcome) = self.sequence.check_solve_complete() {
            match outcome {
                Ok((solution, name, image_paths)) => {
                    self.sequence.view.adaptive_frame = None;
                    self.sequence.view.solution = Some(solution);
                    self.sequence.view.loaded_path =
                        Some(project.sequences_dir().join(format!("{name}.pyv")));
                    self.sequence.view.image_paths = image_paths;
                    self.sequence.view.current_frame = 0;
                    self.sequence.view.nodal_cache = None;
                    self.sequence.view.animate = false;
                    self.mode = PaneMode::View;
                    self.pending_refresh = true;
                }
                Err(e) => {
                    self.error_modal = Some(e);
                }
            }
        }

        // Poll particle solve completion.
        if let Some(outcome) = self.particle.check_solve_complete() {
            match outcome {
                Ok((solution, name)) => {
                    let save_path = project.particles_dir().join(format!("{name}.pyv"));
                    if let Err(e) = geopyv_dev::io::save(
                        &save_path,
                        &geopyv_dev::io::GeopyvObject::Particle(solution.clone()),
                    ) {
                        self.error_modal = Some(format!("Save error: {e}"));
                    } else {
                        self.particle.view.set_particle(Some(save_path), solution);
                        self.mode = PaneMode::View;
                        self.pending_refresh = true;
                    }
                }
                Err(e) => {
                    self.error_modal = Some(e);
                }
            }
        }

        // Poll calibration solve completion.
        if let Some(outcome) = self.calibration.check_solve_complete() {
            match outcome {
                Ok((calibration, name)) => {
                    let save_path = project.calibrations_dir().join(format!("{name}.pyv"));
                    if let Err(e) = geopyv_dev::io::save(&save_path, &geopyv_dev::io::GeopyvObject::Calibration(calibration.clone())) {
                        self.error_modal = Some(format!("Save error: {e}"));
                    } else {
                        self.calibration.view.set_solution(Some(save_path), calibration.solution);
                        self.mode = PaneMode::View;
                        self.pending_refresh = true;
                    }
                }
                Err(e) => {
                    self.error_modal = Some(format!("Calibration failed: {e}"));
                }
            }
        }

        // Poll field solve completion.
        if let Some(outcome) = self.field.check_solve_complete() {
            match outcome {
                Ok((solution, name)) => {
                    let save_path = project.fields_dir().join(format!("{name}.pyv"));
                    if let Err(e) = geopyv_dev::io::save(
                        &save_path,
                        &geopyv_dev::io::GeopyvObject::Field(solution.clone()),
                    ) {
                        self.error_modal = Some(format!("Save error: {e}"));
                    } else {
                        self.field.view.set_solution(Some(save_path), Some(solution));
                        self.mode = PaneMode::View;
                        self.pending_refresh = true;
                    }
                }
                Err(e) => {
                    self.error_modal = Some(e);
                }
            }
        }

        // Snapshot cheap values before panel closures borrow self.
        let selected_path: Option<PathBuf> = self
            .left
            .selected
            .and_then(|i| self.left.entries.get(i))
            .map(|e| e.path.clone());
        let selected_index = self.left.selected;
        let images = project.list_images();
        let subsets_dir = project.subsets_dir();
        let meshes_dir = project.meshes_dir();
        let sequences_dir = project.sequences_dir();
        let sequences = project.list_sequences();
        let particles_dir = project.particles_dir();
        let fields_dir = project.fields_dir();
        let out_dir = project.out_dir();
        let calibrations = project.list_calibrations();
        let board_images = project.list_calibration_images();
        let board_dir = project.images_calibration_dir();
        let calibrations_dir = project.calibrations_dir();

        // Ctrl+S — trigger Save for the active tab.
        let ctrl_s = ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::S));
        if ctrl_s {
            if self.active_tab == Tab::Fields {
                self.field.action_save(&out_dir, selected_path.as_deref());
            }
            if self.active_tab == Tab::Subsets && self.mode == PaneMode::View {
                self.subset_action_save(&out_dir, ctx);
            }
        }

        // Handle egui screenshot events (for subset view save).
        let screenshot: Option<std::sync::Arc<egui::ColorImage>> =
            ctx.input(|i| {
                i.events.iter().find_map(|e| {
                    if let egui::Event::Screenshot { image, .. } = e {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            });
        if let Some(img) = screenshot {
            if let Some(result) = self.subset.handle_screenshot(&img) {
                if let Err(e) = result {
                    self.error_modal = Some(e);
                }
            }
        }

        egui::TopBottomPanel::top("tab_bar")
            .exact_height(32.0)
            .show(ctx, |ui| {
                self.show_tab_bar(ui);
            });

        egui::SidePanel::left("left_pane")
            .resizable(true)
            .default_width(200.0)
            .width_range(140.0..=400.0)
            .show(ctx, |ui| {
                self.show_left_pane(ui, project);
            });

        let mut right_subset_spawn: Option<SubsetSpawnParams> = None;
        let mut right_mesh_spawn: Option<MeshSpawnParams> = None;
        let mut right_sequence_spawn: Option<SequenceSpawnParams> = None;
        let mut right_particle_spawn: Option<ParticleSpawnParams> = None;
        let mut right_field_spawn: Option<FieldSpawnParams> = None;
        let mut image_config = project.meta.image;
        egui::SidePanel::right("right_pane")
            .resizable(true)
            .default_width(260.0)
            .width_range(180.0..=500.0)
            .show(ctx, |ui| {
                (
                    right_subset_spawn,
                    right_mesh_spawn,
                    right_sequence_spawn,
                    right_particle_spawn,
                    right_field_spawn,
                ) = self.show_right_pane(
                    ui,
                    selected_path.as_deref(),
                    selected_index,
                    &images,
                    &sequences,
                    &out_dir,
                    &PanePaths { calibrations: &calibrations, board_images: &board_images, board_dir: &board_dir, calibrations_dir: &calibrations_dir },
                    &mut image_config,
                );
            });

        if image_config != project.meta.image {
            if let Err(e) = project.set_image_config(image_config) {
                self.error_modal = Some(format!("Could not save the image settings: {e}"));
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            self.show_central(ui, selected_path.as_deref(), &images, &board_images);
        });

        // Handle Run from subset form.
        if let Some(mut params) = right_subset_spawn {
            params.image = project.meta.image;
            let dest = subsets_dir.join(format!("{}.pyv", params.name));
            if dest.exists() {
                self.subset.new_form.form_error =
                    Some(format!("\"{}\" already exists — choose a different name", params.name));
            } else {
                self.subset.spawn_solve(params);
            }
        }

        // Handle Run from mesh form.
        if let Some(mut params) = right_mesh_spawn {
            params.image = project.meta.image;
            let dest = project.meshes_dir().join(format!("{}.pyv", params.name));
            if dest.exists() {
                self.mesh.new_form.form_error =
                    Some(format!("\"{}\" already exists — choose a different name", params.name));
            } else {
                self.mesh.spawn_solve(params);
            }
        }

        // Handle Run from sequence form.
        if let Some(mut params) = right_sequence_spawn {
            params.image = project.meta.image;
            let seq_dest = sequences_dir.join(format!("{}.pyv", params.name));
            if seq_dest.exists() {
                self.sequence.new_form.form_error =
                    Some(format!("\"{}\" already exists — choose a different name", params.name));
            } else {
                let mesh_subdir = meshes_dir.join(&params.name);
                if let Err(e) = std::fs::create_dir_all(&mesh_subdir) {
                    self.sequence.new_form.form_error =
                        Some(format!("Could not create Meshes subfolder: {e}"));
                } else {
                    params.mesh_subdir = mesh_subdir;
                    params.sequences_dir = sequences_dir.clone();
                    self.sequence.spawn_solve(params);
                }
            }
        }

        // Handle Run from particle form.
        if let Some(mut params) = right_particle_spawn {
            let dest = particles_dir.join(format!("{}.pyv", params.name));
            if dest.exists() {
                self.particle.new_form.form_error = Some(format!(
                    "\"{}\" already exists — choose a different name",
                    params.name
                ));
            } else {
                params.particles_dir = particles_dir.clone();
                self.particle.spawn_solve(params);
            }
        }

        // Handle Run from field form.
        if let Some(mut params) = right_field_spawn {
            let dest = fields_dir.join(format!("{}.pyv", params.name));
            if dest.exists() {
                self.field.new_form.form_error = Some(format!(
                    "\"{}\" already exists — choose a different name",
                    params.name
                ));
            } else {
                params.fields_dir = fields_dir.clone();
                self.field.spawn_solve(params);
            }
        }

        if self.pending_refresh {
            self.pending_refresh = false;
            self.left.refresh(self.active_tab, project, true);
        }

        // Error modal.
        self.show_error_modal(ctx);
        self.show_delete_modal(ctx);
    }

    fn show_error_modal(&mut self, ctx: &egui::Context) {
        let Some(msg) = self.error_modal.clone() else {
            return;
        };
        let mut open = true;
        egui::Window::new("Error")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label(&msg);
                ui.add_space(8.0);
                if ui.button("OK").clicked() {
                    self.error_modal = None;
                }
            });
        if !open {
            self.error_modal = None;
        }
    }

    fn show_delete_modal(&mut self, ctx: &egui::Context) {
        let Some((ref path, ref name)) = self.delete_confirm.clone() else {
            return;
        };
        egui::Window::new("Confirm Delete")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.label(format!("Are you sure you want to delete {}?", name));
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(
                        "Warning: Any higher structures dependent on this file will crash.",
                    )
                    .color(ui.visuals().warn_fg_color),
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new("Yes").min_size(egui::vec2(60.0, 24.0)))
                        .clicked()
                    {
                        let _ = if path.is_dir() {
                            std::fs::remove_dir_all(path)
                        } else {
                            std::fs::remove_file(path)
                        };
                        self.left.selected = None;
                        self.delete_confirm = None;
                        self.pending_refresh = true;
                    }
                    if ui
                        .add(egui::Button::new("Cancel").min_size(egui::vec2(60.0, 24.0)))
                        .clicked()
                    {
                        self.delete_confirm = None;
                    }
                });
            });
    }

    // -----------------------------------------------------------------------
    // Tab bar
    // -----------------------------------------------------------------------

    fn show_tab_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            ui.add_space(4.0);
            for &tab in Tab::ALL {
                let selected = self.active_tab == tab;
                let text = egui::RichText::new(tab.label()).size(15.0);
                let btn = egui::Button::new(text).selected(selected).corner_radius(4.0);
                if ui.add(btn).clicked() && !selected {
                    self.active_tab = tab;
                    self.mode = PaneMode::View;
                }
                ui.add_space(2.0);
            }
        });
    }

    // -----------------------------------------------------------------------
    // Left pane — file list + action buttons
    // -----------------------------------------------------------------------

    fn show_left_pane(&mut self, ui: &mut egui::Ui, project: &mut Project) {
        let tab = self.active_tab;

        egui::TopBottomPanel::bottom("left_buttons")
            .exact_height(36.0)
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(6, 4)))
            .show_inside(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let has_selection = self.left.selected.is_some();

                    if ui
                        .add_enabled(
                            has_selection,
                            egui::Button::new("Open").min_size(egui::vec2(54.0, 24.0)),
                        )
                        .clicked()
                    {
                        self.mode = PaneMode::View;
                    }

                    if tab == Tab::Images {
                        if ui.button("Import").clicked() {
                            self.action_import(project);
                        }
                    } else if tab == Tab::Calibration && ui.button("Import").clicked() {
                        self.action_import_calibration(project);
                    }
                    if tab != Tab::Images && ui.button("New").clicked() {
                        self.left.selected = None;
                        self.mode = PaneMode::New;
                        if self.active_tab == Tab::Meshes {
                            self.mesh.new_form = crate::mesh_tab::NewMeshForm::default();
                            self.mesh.image_viewer = crate::image_viewer::ImageViewer::new();
                        }
                    }

                    if ui
                        .add_enabled(
                            has_selection,
                            egui::Button::new("Delete").min_size(egui::vec2(54.0, 24.0)),
                        )
                        .clicked()
                    {
                        if let Some(entry) =
                            self.left.selected.and_then(|i| self.left.entries.get(i))
                        {
                            self.delete_confirm =
                                Some((entry.path.clone(), entry.display.clone()));
                        }
                    }
                });
            });

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());

                if self.left.entries.is_empty() {
                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new("(empty)")
                                .size(14.0)
                                .color(ui.visuals().weak_text_color()),
                        );
                    });
                    return;
                }

                for (i, entry) in self.left.entries.iter().enumerate() {
                    let selected = self.left.selected == Some(i);

                    let row_rect = egui::Rect::from_min_size(
                        ui.cursor().min,
                        egui::vec2(ui.available_width(), 22.0),
                    );

                    let response = ui.allocate_rect(row_rect, egui::Sense::click());

                    if response.clicked() {
                        self.left.selected = Some(i);
                    }
                    if response.double_clicked() {
                        self.left.selected = Some(i);
                        self.mode = PaneMode::View;
                    }

                    if selected {
                        ui.painter().rect_filled(
                            row_rect,
                            egui::CornerRadius::same(3),
                            ui.visuals().selection.bg_fill,
                        );
                    } else if response.hovered() {
                        ui.painter().rect_filled(
                            row_rect,
                            egui::CornerRadius::same(3),
                            ui.visuals().widgets.hovered.bg_fill,
                        );
                    }

                    let text_color = if selected {
                        ui.visuals().selection.stroke.color
                    } else if entry.is_dir {
                        ui.visuals().hyperlink_color
                    } else {
                        ui.visuals().text_color()
                    };

                    let galley_name = ui.painter().layout_no_wrap(
                        entry.display.clone(),
                        egui::FontId::new(15.0, egui::FontFamily::Proportional),
                        text_color,
                    );
                    let galley_age = ui.painter().layout_no_wrap(
                        entry.age.clone(),
                        egui::FontId::new(13.0, egui::FontFamily::Proportional),
                        ui.visuals().weak_text_color(),
                    );

                    let px = 6.0;
                    let name_pos =
                        row_rect.min + egui::vec2(px, (22.0 - galley_name.size().y) * 0.5);
                    let age_pos = egui::pos2(
                        row_rect.max.x - galley_age.size().x - px,
                        row_rect.min.y + (22.0 - galley_age.size().y) * 0.5,
                    );

                    ui.painter().galley(name_pos, galley_name, text_color);
                    ui.painter()
                        .galley(age_pos, galley_age, ui.visuals().weak_text_color());
                }
            });
    }

    // -----------------------------------------------------------------------
    // Central panel — image viewer (Images tab) + status bar
    // -----------------------------------------------------------------------

    fn show_central(
        &mut self,
        ui: &mut egui::Ui,
        selected_path: Option<&std::path::Path>,
        images: &[PathBuf],
        board_images: &[PathBuf],
    ) {
        let tab = self.active_tab;
        let available = ui.available_rect_before_wrap();
        let status_h = 22.0;

        let viewer_rect = egui::Rect::from_min_max(
            available.min,
            egui::pos2(available.max.x, available.max.y - status_h),
        );
        let status_rect = egui::Rect::from_min_max(
            egui::pos2(available.min.x, available.max.y - status_h),
            available.max,
        );

        // Image viewer (Images tab) or stub for other tabs.
        let hover: Option<HoverInfo> = match (tab, selected_path) {
            (Tab::Images, Some(path)) => {
                let viewer = &mut self.middle.image_viewer;
                let cache = &mut self.texture_cache;
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    viewer.show(ui, path, cache, None)
                })
                .inner
            }
            (Tab::Images, None) => {
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    ui.painter().rect_filled(
                        viewer_rect,
                        0.0,
                        egui::Color32::from_rgb(15, 15, 15),
                    );
                    ui.centered_and_justified(|ui| {
                        ui.label(
                            egui::RichText::new("Select an image from the list")
                                .size(16.0)
                                .color(ui.visuals().weak_text_color()),
                        );
                    });
                });
                None
            }
            (Tab::Calibration, _) => {
                let mode = self.mode;
                let cache = &mut self.texture_cache;
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    self.calibration.show_central(ui, viewer_rect, mode, selected_path, board_images, cache)
                })
                .inner
            }
            (Tab::Subsets, _) => {
                let mode = self.mode;
                let cache = &mut self.texture_cache;
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    self.subset.show_central(
                        ui,
                        viewer_rect,
                        mode,
                        selected_path,
                        images,
                        cache,
                    )
                })
                .inner
            }

            (Tab::Meshes, _) => {
                let mode = self.mode;
                let cache = &mut self.texture_cache;
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    self.mesh.show_central(
                        ui,
                        viewer_rect,
                        mode,
                        selected_path,
                        images,
                        cache,
                    )
                })
                .inner
            }

            (Tab::Sequences, _) => {
                let mode = self.mode;
                let cache = &mut self.texture_cache;
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    self.sequence.show_central(
                        ui,
                        viewer_rect,
                        mode,
                        selected_path,
                        images,
                        cache,
                    )
                })
                .inner
            }

            (Tab::Particles, _) => {
                let mode = self.mode;
                let cache = &mut self.texture_cache;
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    self.particle.show_central(
                        ui,
                        viewer_rect,
                        mode,
                        selected_path,
                        images,
                        cache,
                    )
                })
                .inner
            }

            (Tab::Fields, _) => {
                let mode = self.mode;
                let cache = &mut self.texture_cache;
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(viewer_rect), |ui| {
                    self.field.show_central(
                        ui,
                        viewer_rect,
                        mode,
                        selected_path,
                        cache,
                    )
                })
                .inner
            }
        };

        // Status bar.
        ui.painter()
            .rect_filled(status_rect, 0.0, ui.visuals().faint_bg_color);

        let status_text = match &hover {
            Some(h) => format!(
                "x: {}   y: {}   intensity: {}",
                h.pixel_x, h.pixel_y, h.intensity
            ),
            None => "\u{2014}".to_string(),
        };

        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(status_rect), |ui| {
            ui.horizontal_centered(|ui| {
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(status_text)
                        .size(14.0)
                        .color(ui.visuals().weak_text_color()),
                );
            });
        });
    }

    // -----------------------------------------------------------------------
    // Right pane — Images metadata; stubs for other tabs
    // -----------------------------------------------------------------------

    fn show_right_pane(
        &mut self,
        ui: &mut egui::Ui,
        selected_path: Option<&std::path::Path>,
        selected_index: Option<usize>,
        images: &[PathBuf],
        sequences: &[PathBuf],
        out_dir: &std::path::Path,
        paths: &PanePaths<'_>,
        image_config: &mut geopyv_dev::image::ImageConfig,
    ) -> (
        Option<SubsetSpawnParams>,
        Option<MeshSpawnParams>,
        Option<SequenceSpawnParams>,
        Option<ParticleSpawnParams>,
        Option<FieldSpawnParams>,
    ) {
        let tab = self.active_tab;
        let mode = self.mode;

        egui::TopBottomPanel::bottom("right_save_buttons")
            .exact_height(36.0)
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(6, 4)))
            .show_inside(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    if ui.button("Save").clicked() {
                        if tab == Tab::Fields {
                            self.field.action_save(out_dir, selected_path);
                        } else if tab == Tab::Subsets && mode == PaneMode::View {
                            self.subset_action_save(out_dir, ui.ctx());
                        }
                    }
                    if ui.button("Save As\u{2026}").clicked() {
                        if tab == Tab::Fields {
                            self.field.action_save_as(selected_path);
                        } else if tab == Tab::Subsets && mode == PaneMode::View {
                            self.subset_action_save_as(ui.ctx());
                        }
                    }
                    if tab == Tab::Meshes && mode == PaneMode::View {
                        if ui.button("Export As\u{2026}").clicked() {
                            self.mesh_action_export_as();
                        }
                    }
                });
            });

        let mut subset_spawn: Option<SubsetSpawnParams> = None;
        let mut mesh_spawn: Option<MeshSpawnParams> = None;
        let mut sequence_spawn: Option<SequenceSpawnParams> = None;
        let mut particle_spawn: Option<ParticleSpawnParams> = None;
        let mut field_spawn: Option<FieldSpawnParams> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(8.0);
                match (tab, mode, selected_path) {
                    (Tab::Images, _, Some(path)) => {
                        self.show_image_settings(ui, image_config);
                        self.show_right_image_meta(ui, path, selected_index);
                    }
                    (Tab::Images, _, None) => {
                        self.show_image_settings(ui, image_config);
                        ui.label(
                            egui::RichText::new("No image selected")
                                .size(15.0)
                                .color(ui.visuals().weak_text_color()),
                        );
                    }
                    (Tab::Calibration, PaneMode::View, _) => {
                        self.calibration.show_right_view(ui, selected_path);
                    }
                    (Tab::Calibration, PaneMode::New, _) => {
                        self.calibration.show_right_new(ui, paths.board_images, paths.board_dir, paths.calibrations_dir);
                    }
                    (Tab::Subsets, PaneMode::View, _) => {
                        self.subset.show_right_view(ui, selected_path);
                    }
                    (Tab::Subsets, PaneMode::New, _) => {
                        subset_spawn = self.subset.show_right_new(ui, images);
                    }
                    (Tab::Meshes, PaneMode::View, _) => {
                        self.mesh.show_right_view(ui, selected_path, paths.calibrations);
                    }
                    (Tab::Meshes, PaneMode::New, _) => {
                        mesh_spawn = self.mesh.show_right_new(ui, images);
                    }
                    (Tab::Sequences, PaneMode::View, _) => {
                        self.sequence.show_right_view(ui, selected_path, paths.calibrations);
                    }
                    (Tab::Sequences, PaneMode::New, _) => {
                        sequence_spawn = self.sequence.show_right_new(ui, images);
                    }
                    (Tab::Particles, PaneMode::View, _) => {
                        self.particle.show_right_view(ui, selected_path, out_dir);
                    }
                    (Tab::Particles, PaneMode::New, _) => {
                        particle_spawn = self.particle.show_right_new(ui, images, sequences, paths.calibrations);
                    }
                    (Tab::Fields, PaneMode::View, _) => {
                        self.field.show_right_view(ui, selected_path, out_dir);
                    }
                    (Tab::Fields, PaneMode::New, _) => {
                        field_spawn = self.field.show_right_new(ui, sequences, paths.calibrations);
                    }
                }
            });

        (subset_spawn, mesh_spawn, sequence_spawn, particle_spawn, field_spawn)
    }

    /// How every solve loads its images, as `Image(path, blur=, border=)`.
    fn show_image_settings(&mut self, ui: &mut egui::Ui, image: &mut geopyv_dev::image::ImageConfig) {
        ui.label(egui::RichText::new("Image loading").size(15.0).color(ui.visuals().weak_text_color()));
        ui.label(
            egui::RichText::new("Used by every Subset, Mesh and Sequence solve")
                .size(13.0)
                .color(ui.visuals().weak_text_color()),
        );
        ui.add_space(4.0);
        ui.checkbox(&mut image.blur, egui::RichText::new("Blur").size(16.0)).on_hover_text(
            "Smooth each image with a 5\u{d7}5 Gaussian (\u{3c3} = 1.1) as it is loaded, \
             to reduce noise. Default on.",
        );
        let text = self.border_text.get_or_insert_with(|| image.border.to_string());
        let mut error = None;
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Border (px):").size(16.0));
            ui.add(egui::TextEdit::singleline(text).desired_width(60.0)).on_hover_text(
                "Padding, in pixels, added around each image before its interpolation \
                 coefficients are computed. Default 20; at least 3.",
            );
        });
        match text.trim().parse::<usize>() {
            Ok(v) if v >= 3 => image.border = v,
            _ => error = Some("Border must be a whole number of at least 3"),
        }
        if let Some(e) = error {
            ui.label(egui::RichText::new(e).size(13.0).color(ui.visuals().error_fg_color));
        }
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
    }

    fn show_right_image_meta(
        &self,
        ui: &mut egui::Ui,
        path: &std::path::Path,
        index: Option<usize>,
    ) {
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let extension = path
            .extension()
            .map(|e| e.to_string_lossy().to_uppercase())
            .unwrap_or_default();
        let file_size = std::fs::metadata(path)
            .map(|m| format_file_size(m.len()))
            .unwrap_or_else(|_| "—".to_string());
        let dims = self.middle.image_viewer.dimensions();

        meta_row(ui, "File", &filename);
        meta_row(
            ui,
            "Size",
            &dims
                .map(|(w, h)| format!("{w} \u{d7} {h} px"))
                .unwrap_or_else(|| "\u{2014}".to_string()),
        );
        meta_row(ui, "File size", &file_size);
        meta_row(
            ui,
            "Index",
            &index
                .map(|i| format!("{}", i))
                .unwrap_or_else(|| "\u{2014}".to_string()),
        );
        meta_row(ui, "Format", &extension);
    }

    // -----------------------------------------------------------------------
    // Import action (Images tab)
    // -----------------------------------------------------------------------

    /// Copy a calibration `.pyv` (e.g. saved from a script) into the project.
    fn action_import_calibration(&mut self, project: &mut Project) {
        let Some(src) = rfd::FileDialog::new()
            .set_title("Import a calibration")
            .add_filter("geopyv calibration", &["pyv"])
            .pick_file()
        else {
            return;
        };
        if let Err(e) = crate::calibration_tab::load_calibration(&src) {
            self.error_modal = Some(e);
            return;
        }
        let Some(name) = src.file_name() else { return };
        let dest = project.calibrations_dir().join(name);
        if dest.exists() {
            self.error_modal = Some(format!("{} already exists in Calibrations", name.to_string_lossy()));
            return;
        }
        if let Err(e) = std::fs::copy(&src, &dest) {
            self.error_modal = Some(format!("Import failed: {e}"));
            return;
        }
        self.left.refresh(Tab::Calibration, project, true);
    }

    fn action_import(&mut self, project: &mut Project) {
        let Some(paths) = rfd::FileDialog::new()
            .set_title("Import images")
            .add_filter("Images", &["png", "tif", "tiff", "bmp", "jpg", "jpeg"])
            .pick_files()
        else {
            return;
        };

        let dest = project.images_data_dir();
        for src in &paths {
            let Some(fname) = src.file_name() else {
                continue;
            };
            let _ = std::fs::copy(src, dest.join(fname));
        }

        self.left.refresh(Tab::Images, project, true);
    }

    // -----------------------------------------------------------------------
    // Subset save actions
    // -----------------------------------------------------------------------

    fn subset_save_path(&self, out_dir: &std::path::Path) -> Option<std::path::PathBuf> {
        let sol = self.subset.view.solution.as_ref()?;
        let stem = sol.ref_image
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "subset".to_string());
        let mode_str = match self.subset.view.active_plot {
            crate::subset_tab::SubsetPlotMode::Displacement => "displacement",
            crate::subset_tab::SubsetPlotMode::Inspect => "inspect",
            crate::subset_tab::SubsetPlotMode::Convergence => "convergence",
        };
        Some(out_dir.join(format!("{stem}_{mode_str}.png")))
    }

    fn subset_action_save(&mut self, out_dir: &std::path::Path, ctx: &egui::Context) {
        if let Some(path) = self.subset_save_path(out_dir) {
            self.subset.request_save(path, ctx);
        }
    }

    fn subset_action_save_as(&mut self, ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .set_title("Save plot")
            .add_filter("PNG image", &["png"])
            .save_file()
        else {
            return;
        };
        self.subset.request_save(path, ctx);
    }

    fn mesh_action_export_as(&mut self) {
        let Some(sol) = self.mesh.view.solution.as_ref() else { return; };
        let Some(path) = rfd::FileDialog::new()
            .set_title("Export mesh CSV")
            .add_filter("CSV", &["csv"])
            .save_file()
        else {
            return;
        };

        let n = sol.nodes.nrows();
        let mut rows: Vec<String> = Vec::with_capacity(n + 1);
        rows.push(
            "node,x,y,u_x,u_y,u_mag,c_zncc,iterations,norms"
                .to_string(),
        );

        for i in 0..n {
            let x   = sol.nodes[[i, 0]];
            let y   = sol.nodes[[i, 1]];
            let ux  = sol.displacements[[i, 0]];
            let uy  = sol.displacements[[i, 1]];
            let mag = (ux * ux + uy * uy).sqrt();
            let czn = sol.c_zncc[i];
            let itr = sol.iterations[i];
            let nrm = sol.norms[i];
            rows.push(format!(
                "{i},{x:.6},{y:.6},{ux:.6},{uy:.6},{mag:.6},{czn:.6},{itr},{nrm:.6}"
            ));
        }

        if let Err(e) = std::fs::write(&path, rows.join("\n")) {
            self.error_modal = Some(format!("Export failed: {e}"));
        }
    }

}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Project paths the right pane needs beyond the image lists.
pub struct PanePaths<'a> {
    pub calibrations: &'a [PathBuf],
    pub board_images: &'a [PathBuf],
    pub board_dir: &'a std::path::Path,
    pub calibrations_dir: &'a std::path::Path,
}

fn file_entry_stem(path: PathBuf) -> FileEntry {
    let display = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    FileEntry {
        age: file_age(&path),
        is_dir: false,
        display,
        path,
    }
}

fn file_age(path: &std::path::Path) -> String {
    let Ok(meta) = std::fs::metadata(path) else {
        return String::new();
    };
    let Ok(modified) = meta.modified() else {
        return String::new();
    };
    let Ok(elapsed) = SystemTime::now().duration_since(modified) else {
        return "now".to_string();
    };
    let secs = elapsed.as_secs();
    if secs < 60 {
        return "now".to_string();
    }
    if secs < 3600 {
        return format!("{}m", secs / 60);
    }
    if secs < 86400 {
        return format!("{}h", secs / 3600);
    }
    let days = secs / 86400;
    if days < 7 {
        return format!("{days}d");
    }
    if days < 30 {
        return format!("{}w", days / 7);
    }
    if days < 365 {
        return format!("{}mo", days / 30);
    }
    format!("{}y", days / 365)
}

fn format_file_size(bytes: u64) -> String {
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    if bytes < 1024 * 1024 {
        return format!("{:.1} KB", bytes as f64 / 1024.0);
    }
    if bytes < 1024 * 1024 * 1024 {
        return format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0));
    }
    format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn meta_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(format!("{label}:"))
                .size(14.0)
                .color(ui.visuals().weak_text_color()),
        );
        ui.label(egui::RichText::new(value).size(15.0));
    });
    ui.add_space(2.0);
}

