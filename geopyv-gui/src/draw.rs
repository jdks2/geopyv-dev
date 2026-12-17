use eframe::egui;

// ---------------------------------------------------------------------------
// Coordinate converter (image ↔ screen)
// ---------------------------------------------------------------------------

/// Converts between image-pixel space and screen space, given the current
/// pan offset and zoom of the image viewer.
#[derive(Clone, Copy)]
pub struct ImageCoord {
    pub canvas_center: egui::Pos2,
    pub offset: egui::Vec2,
    pub zoom: f32,
    pub img_size: egui::Vec2,
}

impl ImageCoord {
    pub fn to_screen(&self, img: egui::Pos2) -> egui::Pos2 {
        (self.canvas_center.to_vec2()
            + self.offset
            + img.to_vec2() * self.zoom
            - self.img_size * self.zoom * 0.5)
            .to_pos2()
    }

    pub fn to_image(&self, screen: egui::Pos2) -> egui::Pos2 {
        let rel = screen.to_vec2()
            - self.canvas_center.to_vec2()
            - self.offset
            + self.img_size * self.zoom * 0.5;
        (rel / self.zoom).to_pos2()
    }
}

// ---------------------------------------------------------------------------
// Draw mode
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveDrawMode {
    Boundary,
    Exclusion,
    Seed,
    /// Single coordinate (Subset / Particle).
    Point,
}

// ---------------------------------------------------------------------------
// Shape sub-mode
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DrawShapeMode {
    Rectangular,
    Circular,
    #[default]
    Free,
}

// ---------------------------------------------------------------------------
// Committed region
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum DrawnRegion {
    Polygon(Vec<egui::Pos2>),
    Rect { a: egui::Pos2, b: egui::Pos2 },
    Circle { centre: egui::Pos2, radius: f32, n_points: usize },
}

impl DrawnRegion {
    /// Vertices in image-pixel space, suitable for passing to `define_roi` etc.
    pub fn to_nodes(&self) -> Vec<[f64; 2]> {
        self.to_egui_verts()
            .iter()
            .map(|p| [p.x as f64, p.y as f64])
            .collect()
    }

    /// Vertices in egui Pos2 (image-pixel space).
    pub fn to_egui_verts(&self) -> Vec<egui::Pos2> {
        match self {
            DrawnRegion::Polygon(verts) => verts.clone(),
            DrawnRegion::Rect { a, b } => vec![
                *a,
                egui::pos2(b.x, a.y),
                *b,
                egui::pos2(a.x, b.y),
            ],
            DrawnRegion::Circle { centre, radius, n_points } => (0..*n_points)
                .map(|i| {
                    let angle =
                        2.0 * std::f32::consts::PI * i as f32 / *n_points as f32;
                    egui::pos2(
                        centre.x + radius * angle.cos(),
                        centre.y + radius * angle.sin(),
                    )
                })
                .collect(),
        }
    }

    pub fn contains(&self, p: egui::Pos2) -> bool {
        match self {
            DrawnRegion::Polygon(verts) => point_in_polygon(p, verts),
            DrawnRegion::Rect { a, b } => {
                let min_x = a.x.min(b.x);
                let max_x = a.x.max(b.x);
                let min_y = a.y.min(b.y);
                let max_y = a.y.max(b.y);
                p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y
            }
            DrawnRegion::Circle { centre, radius, .. } => centre.distance(p) <= *radius,
        }
    }
}

// ---------------------------------------------------------------------------
// Draw state
// ---------------------------------------------------------------------------

pub struct DrawState {
    /// Active interaction mode; `None` means display-only (no input handling).
    pub mode: Option<ActiveDrawMode>,

    // Committed results accumulated during a form session.
    pub boundary: Option<DrawnRegion>,
    pub exclusions: Vec<DrawnRegion>,
    /// Seed point in image coords.
    pub seed: Option<egui::Pos2>,
    /// Single coordinate in image coords (Subset / Particle).
    pub point: Option<egui::Pos2>,

    pub shape_mode: DrawShapeMode,
    pub circle_n_points: usize,
    /// Set when a Rect/Circle exclusion is rejected for being outside the boundary.
    pub exclusion_out_of_bounds: bool,

    // In-progress state.
    in_progress: Vec<egui::Pos2>,
    self_intersects: bool,
    /// Last cursor position in screen space (for snap indicator).
    cursor_screen: Option<egui::Pos2>,
    /// Ortho lock: constrain next click to H or V from last vertex.
    ortho_lock: bool,
}

/// Screen-space snap distance in pixels.
const SNAP_PX: f32 = 8.0;
/// Crosshair arm length in pixels.
const CROSSHAIR_ARM: f32 = 10.0;

impl DrawState {
    pub fn new() -> Self {
        Self {
            mode: None,
            boundary: None,
            exclusions: Vec::new(),
            seed: None,
            point: None,
            shape_mode: DrawShapeMode::Free,
            circle_n_points: 20,
            exclusion_out_of_bounds: false,
            in_progress: Vec::new(),
            self_intersects: false,
            cursor_screen: None,
            ortho_lock: false,
        }
    }

    /// Activate a draw mode (clears the in-progress buffer).
    pub fn start(&mut self, mode: ActiveDrawMode) {
        self.mode = Some(mode);
        self.in_progress.clear();
        self.self_intersects = false;
        self.cursor_screen = None;
        self.ortho_lock = false;
    }

    /// Deactivate drawing without committing in-progress work.
    pub fn cancel(&mut self) {
        self.mode = None;
        self.in_progress.clear();
        self.self_intersects = false;
        self.exclusion_out_of_bounds = false;
        self.ortho_lock = false;
    }

    /// Clear in-progress vertices (e.g. when shape mode changes).
    pub fn reset_in_progress(&mut self) {
        self.in_progress.clear();
        self.self_intersects = false;
        self.ortho_lock = false;
    }

    /// Remove the last in-progress vertex (Ctrl+Z / right-click).
    pub fn undo_vertex(&mut self) {
        self.in_progress.pop();
        self.update_intersection();
    }

    pub fn boundary_ok(&self) -> bool {
        self.boundary.is_some()
    }

    pub fn seed_ok(&self) -> bool {
        self.seed.is_some()
    }

    pub fn point_ok(&self) -> bool {
        self.point.is_some()
    }

    /// True when the in-progress free polygon is self-intersecting.
    pub fn has_self_intersection(&self) -> bool {
        self.self_intersects
    }

    // -----------------------------------------------------------------------
    // Input handling — called from ImageViewer::show
    // -----------------------------------------------------------------------

    pub fn handle(
        &mut self,
        ui: &mut egui::Ui,
        response: &egui::Response,
        coord: &ImageCoord,
    ) {
        let Some(mode) = self.mode else {
            return;
        };

        let (ctrl_z, escape) = ui.input(|i| {
            (
                i.modifiers.ctrl && i.key_pressed(egui::Key::Z),
                i.key_pressed(egui::Key::Escape),
            )
        });

        if escape {
            self.cancel();
            return;
        }
        if ctrl_z {
            self.undo_vertex();
        }

        self.cursor_screen = response.hover_pos();

        match mode {
            ActiveDrawMode::Boundary | ActiveDrawMode::Exclusion => {
                self.handle_polygon(ui, response, coord, mode);
            }
            ActiveDrawMode::Seed => {
                self.handle_seed(response, coord);
            }
            ActiveDrawMode::Point => {
                self.handle_point(response, coord);
            }
        }
    }

    fn handle_polygon(
        &mut self,
        ui: &mut egui::Ui,
        response: &egui::Response,
        coord: &ImageCoord,
        mode: ActiveDrawMode,
    ) {
        match self.shape_mode {
            DrawShapeMode::Rectangular => self.handle_polygon_rect(response, coord, mode),
            DrawShapeMode::Circular => self.handle_polygon_circle(response, coord, mode),
            DrawShapeMode::Free => self.handle_polygon_free(ui, response, coord, mode),
        }
    }

    fn handle_polygon_rect(
        &mut self,
        response: &egui::Response,
        coord: &ImageCoord,
        mode: ActiveDrawMode,
    ) {
        if response.clicked_by(egui::PointerButton::Secondary) {
            self.in_progress.clear();
            return;
        }
        if !response.clicked_by(egui::PointerButton::Primary) {
            return;
        }
        let Some(cursor) = response.interact_pointer_pos() else {
            return;
        };
        let img_pos = coord.to_image(cursor);

        if self.in_progress.is_empty() {
            self.in_progress.push(img_pos);
        } else {
            let a = self.in_progress[0];
            let region = DrawnRegion::Rect { a, b: img_pos };
            if mode == ActiveDrawMode::Exclusion {
                if let Some(boundary) = &self.boundary {
                    if !region.to_egui_verts().iter().all(|&v| boundary.contains(v)) {
                        self.exclusion_out_of_bounds = true;
                        self.in_progress.clear();
                        return;
                    }
                }
            }
            self.commit_region(mode, region);
        }
    }

    fn handle_polygon_circle(
        &mut self,
        response: &egui::Response,
        coord: &ImageCoord,
        mode: ActiveDrawMode,
    ) {
        if response.clicked_by(egui::PointerButton::Secondary) {
            self.in_progress.clear();
            return;
        }
        if !response.clicked_by(egui::PointerButton::Primary) {
            return;
        }
        let Some(cursor) = response.interact_pointer_pos() else {
            return;
        };
        let img_pos = coord.to_image(cursor);

        if self.in_progress.is_empty() {
            self.in_progress.push(img_pos);
        } else {
            let centre = self.in_progress[0];
            let radius = centre.distance(img_pos);
            let n_points = self.circle_n_points;
            let region = DrawnRegion::Circle { centre, radius, n_points };
            if mode == ActiveDrawMode::Exclusion {
                if let Some(boundary) = &self.boundary {
                    if !region.to_egui_verts().iter().all(|&v| boundary.contains(v)) {
                        self.exclusion_out_of_bounds = true;
                        self.in_progress.clear();
                        return;
                    }
                }
            }
            self.commit_region(mode, region);
        }
    }

    fn handle_polygon_free(
        &mut self,
        ui: &mut egui::Ui,
        response: &egui::Response,
        coord: &ImageCoord,
        mode: ActiveDrawMode,
    ) {
        if response.clicked_by(egui::PointerButton::Secondary) {
            self.undo_vertex();
            return;
        }

        if ui.input(|i| i.key_pressed(egui::Key::Space)) {
            self.ortho_lock = !self.ortho_lock;
            return;
        }

        if !response.clicked_by(egui::PointerButton::Primary) {
            return;
        }

        let Some(cursor_raw) = response.interact_pointer_pos() else {
            return;
        };

        // When ortho lock is active, constrain click to H or V from last vertex.
        let cursor = if self.ortho_lock {
            if let Some(&last_img) = self.in_progress.last() {
                apply_ortho_lock(coord.to_screen(last_img), cursor_raw)
            } else {
                cursor_raw
            }
        } else {
            cursor_raw
        };

        if self.in_progress.len() >= 3 {
            let first_screen = coord.to_screen(self.in_progress[0]);
            if cursor.distance(first_screen) < SNAP_PX {
                self.commit_polygon_free(mode);
                return;
            }
        }

        let img_pos = coord.to_image(cursor);

        if mode == ActiveDrawMode::Exclusion {
            if let Some(b) = &self.boundary {
                if !b.contains(img_pos) {
                    return;
                }
            }
        }

        self.in_progress.push(img_pos);
        self.update_intersection();
    }

    fn handle_seed(&mut self, response: &egui::Response, coord: &ImageCoord) {
        if !response.clicked_by(egui::PointerButton::Primary) {
            return;
        }
        let Some(cursor) = response.interact_pointer_pos() else {
            return;
        };
        let img_pos = coord.to_image(cursor);
        if let Some(b) = &self.boundary {
            if !b.contains(img_pos) {
                return;
            }
        }
        self.seed = Some(img_pos);
        self.mode = None;
    }

    fn handle_point(&mut self, response: &egui::Response, coord: &ImageCoord) {
        if !response.clicked_by(egui::PointerButton::Primary) {
            return;
        }
        let Some(cursor) = response.interact_pointer_pos() else {
            return;
        };
        self.point = Some(coord.to_image(cursor));
        self.mode = None;
    }

    fn commit_region(&mut self, mode: ActiveDrawMode, region: DrawnRegion) {
        match mode {
            ActiveDrawMode::Boundary => self.boundary = Some(region),
            ActiveDrawMode::Exclusion => self.exclusions.push(region),
            _ => {}
        }
        self.in_progress.clear();
        self.mode = None;
    }

    fn commit_polygon_free(&mut self, mode: ActiveDrawMode) {
        if self.in_progress.len() < 3 || self.self_intersects {
            return;
        }
        let region = DrawnRegion::Polygon(self.in_progress.drain(..).collect());
        match mode {
            ActiveDrawMode::Boundary => self.boundary = Some(region),
            ActiveDrawMode::Exclusion => self.exclusions.push(region),
            _ => {}
        }
        self.self_intersects = false;
        self.ortho_lock = false;
        self.mode = None;
    }

    fn update_intersection(&mut self) {
        self.self_intersects = polygon_self_intersects(&self.in_progress);
    }

    // -----------------------------------------------------------------------
    // Rendering — called from ImageViewer::show
    // -----------------------------------------------------------------------

    pub fn render(&self, painter: &egui::Painter, coord: &ImageCoord) {
        if let Some(b) = &self.boundary {
            paint_region(painter, coord, b, BOUNDARY_FILL, BOUNDARY_STROKE, 2.0);
        }

        for ex in &self.exclusions {
            paint_region(painter, coord, ex, EXCLUSION_FILL, EXCLUSION_STROKE, 2.0);
        }

        if let Some(s) = self.seed {
            paint_crosshair_plus(painter, coord.to_screen(s), SEED_COLOR);
        }

        if let Some(p) = self.point {
            paint_crosshair_x(painter, coord.to_screen(p), SEED_COLOR);
        }

        if !self.in_progress.is_empty() || self.shape_mode != DrawShapeMode::Free {
            self.render_in_progress(painter, coord);
        }
    }

    fn render_in_progress(&self, painter: &egui::Painter, coord: &ImageCoord) {
        let Some(mode) = self.mode else {
            return;
        };

        let (fill_color, stroke_color) = match mode {
            ActiveDrawMode::Boundary => (BOUNDARY_FILL, BOUNDARY_STROKE),
            ActiveDrawMode::Exclusion => (EXCLUSION_FILL, EXCLUSION_STROKE),
            _ => (BOUNDARY_FILL, BOUNDARY_STROKE),
        };

        match self.shape_mode {
            DrawShapeMode::Rectangular => {
                if let (Some(&anchor), Some(cursor)) =
                    (self.in_progress.first(), self.cursor_screen)
                {
                    let anchor_s = coord.to_screen(anchor);
                    let b_s = cursor;
                    let corners = vec![
                        anchor_s,
                        egui::pos2(b_s.x, anchor_s.y),
                        b_s,
                        egui::pos2(anchor_s.x, b_s.y),
                    ];
                    painter.add(egui::Shape::Path(egui::epaint::PathShape {
                        points: corners,
                        closed: true,
                        fill: fill_color,
                        stroke: egui::Stroke::new(2.0_f32, stroke_color).into(),
                    }));
                }
            }

            DrawShapeMode::Circular => {
                if let (Some(&anchor), Some(cursor)) =
                    (self.in_progress.first(), self.cursor_screen)
                {
                    let anchor_s = coord.to_screen(anchor);
                    let radius = anchor_s.distance(cursor);
                    painter.circle(
                        anchor_s,
                        radius,
                        fill_color,
                        egui::Stroke::new(2.0_f32, stroke_color),
                    );
                }
            }

            DrawShapeMode::Free => {
                let screen_pts: Vec<egui::Pos2> = self
                    .in_progress
                    .iter()
                    .map(|&p| coord.to_screen(p))
                    .collect();

                let (fill_color, stroke_color) = if self.self_intersects {
                    (INVALID_FILL, INVALID_STROKE)
                } else {
                    (fill_color, stroke_color)
                };

                if screen_pts.len() >= 2 {
                    painter.add(egui::Shape::Path(egui::epaint::PathShape::line(
                        screen_pts.clone(),
                        egui::Stroke::new(2.0_f32, stroke_color),
                    )));
                }

                if screen_pts.len() >= 3 {
                    fill_polygon(painter, &screen_pts, fill_color);
                }

                for &pt in &screen_pts {
                    painter.circle_filled(pt, 3.0, stroke_color);
                }

                if screen_pts.len() >= 3 {
                    if let Some(cursor) = self.cursor_screen {
                        if cursor.distance(screen_pts[0]) < SNAP_PX * 2.0 {
                            painter.circle_stroke(
                                screen_pts[0],
                                SNAP_PX,
                                egui::Stroke::new(1.5_f32, stroke_color),
                            );
                        }
                    }
                }

                if let (Some(last), Some(cursor_raw)) = (screen_pts.last(), self.cursor_screen) {
                    let cursor = if self.ortho_lock {
                        apply_ortho_lock(*last, cursor_raw)
                    } else {
                        cursor_raw
                    };
                    painter.add(egui::Shape::dashed_line(
                        &[*last, cursor],
                        egui::Stroke::new(1.0_f32, stroke_color.linear_multiply(0.6)),
                        6.0,
                        3.0,
                    ));
                    if self.ortho_lock {
                        painter.circle_filled(cursor, 4.0, stroke_color);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Ortho lock helper
// ---------------------------------------------------------------------------

/// Snap `cursor` to the nearest H or V axis through `last` (screen space).
fn apply_ortho_lock(last: egui::Pos2, cursor: egui::Pos2) -> egui::Pos2 {
    if (cursor.x - last.x).abs() >= (cursor.y - last.y).abs() {
        egui::pos2(cursor.x, last.y) // horizontal
    } else {
        egui::pos2(last.x, cursor.y) // vertical
    }
}

// ---------------------------------------------------------------------------
// Painting helpers
// ---------------------------------------------------------------------------

fn paint_region(
    painter: &egui::Painter,
    coord: &ImageCoord,
    region: &DrawnRegion,
    fill: egui::Color32,
    stroke_color: egui::Color32,
    stroke_width: f32,
) {
    match region {
        DrawnRegion::Polygon(verts) => {
            paint_polygon(painter, coord, verts, fill, stroke_color, stroke_width);
        }
        DrawnRegion::Rect { a, b } => {
            let corners = vec![
                coord.to_screen(*a),
                coord.to_screen(egui::pos2(b.x, a.y)),
                coord.to_screen(*b),
                coord.to_screen(egui::pos2(a.x, b.y)),
            ];
            if corners.len() < 3 {
                return;
            }
            painter.add(egui::Shape::Path(egui::epaint::PathShape {
                points: corners,
                closed: true,
                fill,
                stroke: egui::Stroke::new(stroke_width, stroke_color).into(),
            }));
        }
        DrawnRegion::Circle { centre, radius, .. } => {
            let screen_centre = coord.to_screen(*centre);
            let screen_radius = radius * coord.zoom;
            painter.circle(
                screen_centre,
                screen_radius,
                fill,
                egui::Stroke::new(stroke_width, stroke_color),
            );
        }
    }
}

fn paint_polygon(
    painter: &egui::Painter,
    coord: &ImageCoord,
    verts: &[egui::Pos2],
    fill: egui::Color32,
    stroke_color: egui::Color32,
    stroke_width: f32,
) {
    let screen_pts: Vec<egui::Pos2> = verts.iter().map(|&p| coord.to_screen(p)).collect();
    if screen_pts.len() < 3 {
        return;
    }
    // egui only fills convex paths correctly, so fill via triangles and
    // draw the outline separately.
    fill_polygon(painter, &screen_pts, fill);
    painter.add(egui::Shape::closed_line(
        screen_pts,
        egui::Stroke::new(stroke_width, stroke_color),
    ));
}

/// Fill a simple (possibly concave) polygon by ear-clipping it into
/// triangles. `egui::epaint::PathShape` fills assume a convex outline and
/// would otherwise paint across any notch.
fn fill_polygon(painter: &egui::Painter, pts: &[egui::Pos2], fill: egui::Color32) {
    if pts.len() < 3 || fill.a() == 0 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    for &p in pts {
        mesh.colored_vertex(p, fill);
    }
    for [a, b, c] in triangulate_polygon(pts) {
        mesh.add_triangle(a, b, c);
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Ear-clipping triangulation of a simple polygon given in either winding
/// order. Returns index triples into `pts`. If no ear can be found (a
/// self-intersecting or degenerate outline) the remainder is fanned so the
/// call always terminates.
fn triangulate_polygon(pts: &[egui::Pos2]) -> Vec<[u32; 3]> {
    let n = pts.len();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    if n < 3 {
        return tris;
    }
    let area2: f32 = (0..n)
        .map(|i| {
            let (p, q) = (pts[i], pts[(i + 1) % n]);
            p.x * q.y - q.x * p.y
        })
        .sum();
    let sign = if area2 >= 0.0 { 1.0 } else { -1.0 };

    let mut idx: Vec<usize> = (0..n).collect();
    while idx.len() > 3 {
        let m = idx.len();
        let ear = (0..m).find(|&i| {
            let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            let (pa, pb, pc) = (pts[a], pts[b], pts[c]);
            if sign * cross2d(pa, pb, pc) <= 0.0 {
                return false; // reflex or collinear corner
            }
            !idx.iter().any(|&j| {
                j != a && j != b && j != c && point_in_triangle(pts[j], pa, pb, pc, sign)
            })
        });
        match ear {
            Some(i) => {
                let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
                tris.push([a as u32, b as u32, c as u32]);
                idx.remove(i);
            }
            None => break,
        }
    }
    for k in 1..idx.len().saturating_sub(1) {
        tris.push([idx[0] as u32, idx[k] as u32, idx[k + 1] as u32]);
    }
    tris
}

/// Closed point-in-triangle test for a triangle wound with orientation `sign`.
fn point_in_triangle(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2, c: egui::Pos2, sign: f32) -> bool {
    sign * cross2d(a, b, p) >= 0.0 && sign * cross2d(b, c, p) >= 0.0 && sign * cross2d(c, a, p) >= 0.0
}

fn paint_crosshair_plus(painter: &egui::Painter, center: egui::Pos2, color: egui::Color32) {
    let s = egui::Stroke::new(2.0_f32, color);
    painter.line_segment(
        [center - egui::vec2(CROSSHAIR_ARM, 0.0), center + egui::vec2(CROSSHAIR_ARM, 0.0)],
        s,
    );
    painter.line_segment(
        [center - egui::vec2(0.0, CROSSHAIR_ARM), center + egui::vec2(0.0, CROSSHAIR_ARM)],
        s,
    );
}

fn paint_crosshair_x(painter: &egui::Painter, center: egui::Pos2, color: egui::Color32) {
    let d = CROSSHAIR_ARM / std::f32::consts::SQRT_2;
    let s = egui::Stroke::new(2.0_f32, color);
    painter.line_segment(
        [center - egui::vec2(d, d), center + egui::vec2(d, d)],
        s,
    );
    painter.line_segment(
        [center - egui::vec2(d, -d), center + egui::vec2(d, -d)],
        s,
    );
}

// ---------------------------------------------------------------------------
// Colours
// ---------------------------------------------------------------------------

const BOUNDARY_FILL: egui::Color32 = egui::Color32::from_rgba_premultiplied(0, 180, 60, 35);
const BOUNDARY_STROKE: egui::Color32 = egui::Color32::from_rgb(0, 210, 70);
const EXCLUSION_FILL: egui::Color32 = egui::Color32::from_rgba_premultiplied(200, 40, 0, 35);
const EXCLUSION_STROKE: egui::Color32 = egui::Color32::from_rgb(220, 60, 0);
const INVALID_FILL: egui::Color32 = egui::Color32::from_rgba_premultiplied(255, 0, 0, 40);
const INVALID_STROKE: egui::Color32 = egui::Color32::from_rgb(255, 50, 50);
const SEED_COLOR: egui::Color32 = egui::Color32::WHITE;

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// Ray-casting point-in-polygon test.
pub fn point_in_polygon(p: egui::Pos2, polygon: &[egui::Pos2]) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let vi = polygon[i];
        let vj = polygon[j];
        if ((vi.y > p.y) != (vj.y > p.y))
            && (p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// O(n²) self-intersection test for an open polygon (not yet closed).
fn polygon_self_intersects(verts: &[egui::Pos2]) -> bool {
    let n = verts.len();
    if n < 4 {
        return false;
    }
    for i in 0..n - 1 {
        let p1 = verts[i];
        let p2 = verts[i + 1];
        let start = if i == 0 { 2 } else { i + 2 };
        for j in start..n - 1 {
            let p3 = verts[j];
            let p4 = verts[j + 1];
            if segments_intersect(p1, p2, p3, p4) {
                return true;
            }
        }
    }
    false
}

fn cross2d(p1: egui::Pos2, p2: egui::Pos2, p3: egui::Pos2) -> f32 {
    (p2.x - p1.x) * (p3.y - p1.y) - (p2.y - p1.y) * (p3.x - p1.x)
}

fn on_segment(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> bool {
    p.x.min(a.x).min(b.x) <= p.x + f32::EPSILON
        && p.x <= a.x.max(b.x) + f32::EPSILON
        && p.y.min(a.y).min(b.y) <= p.y + f32::EPSILON
        && p.y <= a.y.max(b.y) + f32::EPSILON
}

fn segments_intersect(p1: egui::Pos2, p2: egui::Pos2, p3: egui::Pos2, p4: egui::Pos2) -> bool {
    let d1 = cross2d(p3, p4, p1);
    let d2 = cross2d(p3, p4, p2);
    let d3 = cross2d(p1, p2, p3);
    let d4 = cross2d(p1, p2, p4);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }

    if d1 == 0.0 && on_segment(p1, p3, p4) {
        return true;
    }
    if d2 == 0.0 && on_segment(p2, p3, p4) {
        return true;
    }
    if d3 == 0.0 && on_segment(p3, p1, p2) {
        return true;
    }
    if d4 == 0.0 && on_segment(p4, p1, p2) {
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri_area(t: [u32; 3], p: &[egui::Pos2]) -> f32 {
        0.5 * cross2d(p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]).abs()
    }

    /// A U-shaped region (square with a notch cut from the top edge): the
    /// fill must cover the polygon's own area, not its convex hull, and no
    /// triangle may lie in the notch.
    #[test]
    fn concave_fill_excludes_notch() {
        let u: Vec<egui::Pos2> = [
            (0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (3.0, 4.0),
            (3.0, 1.0), (1.0, 1.0), (1.0, 4.0), (0.0, 4.0),
        ]
        .iter()
        .map(|&(x, y)| egui::pos2(x, y))
        .collect();
        for pts in [u.clone(), u.iter().rev().copied().collect::<Vec<_>>()] {
            let tris = triangulate_polygon(&pts);
            assert_eq!(tris.len(), pts.len() - 2);
            let area: f32 = tris.iter().map(|&t| tri_area(t, &pts)).sum();
            assert!((area - 10.0).abs() < 1e-4, "area {area}, hull would be 16");
            for t in &tris {
                let c = (pts[t[0] as usize].to_vec2() + pts[t[1] as usize].to_vec2() + pts[t[2] as usize].to_vec2()) / 3.0;
                assert!(point_in_polygon(c.to_pos2(), &pts), "triangle outside polygon");
            }
        }
    }

    /// A self-intersecting outline (bow-tie) must still terminate.
    #[test]
    fn degenerate_outline_terminates() {
        let bow: Vec<egui::Pos2> = [(0.0, 0.0), (2.0, 2.0), (2.0, 0.0), (0.0, 2.0)]
            .iter()
            .map(|&(x, y)| egui::pos2(x, y))
            .collect();
        assert_eq!(triangulate_polygon(&bow).len(), 2);
    }
}
