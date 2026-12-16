//! WASM bindings for Eunoia diagram generation
//!
//! This crate provides WebAssembly bindings for the eunoia library,
//! enabling Euler and Venn diagram generation in web browsers.
//!
//! # FFI-safety lint
//!
//! The shape constructor panics (`Circle::new` / `Ellipse::new` /
//! `Square::new`) abort the WASM module on invalid input, which is a
//! one-way trip from JavaScript's perspective. The local `clippy.toml`
//! puts those constructors on the `disallowed-methods` list so that any
//! call from this crate becomes a clippy error pointing at the
//! corresponding `try_new` variant. Downstream binding crates
//! (R/Python/Julia) can copy that file verbatim.

#![deny(clippy::disallowed_methods)]
// FFI surface: each WASM-exported `generate_*` function takes the full set of
// fitter knobs as positional arguments because wasm-bindgen does not support
// idiomatic Rust struct parameters across the boundary. Bundling them into a
// helper struct would force JS callers to round-trip a JS object across the
// wasm-bindgen ABI on every call. The argument count is deliberate.
#![allow(clippy::too_many_arguments)]

use eunoia::geometry::shapes::{Circle, Ellipse, Rectangle, RotatedRectangle, Square};
use eunoia::geometry::traits::Polygonize;
use eunoia::loss::LossType;
use eunoia::{DiagramError, VennDiagram};
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
use console_error_panic_hook;

mod optimizer;

pub use optimizer::WasmOptimizer;

/// Loss-function options for WASM, mirroring `eunoia::loss::LossType`.
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub enum WasmLossType {
    SumSquared,
    SumAbsolute,
    SumAbsoluteRegionError,
    SumSquaredRegionError,
    MaxAbsolute,
    MaxSquared,
    RootMeanSquared,
    Stress,
    DiagError,
}

impl From<WasmLossType> for LossType {
    fn from(loss: WasmLossType) -> Self {
        match loss {
            WasmLossType::SumSquared => LossType::SumSquared,
            WasmLossType::SumAbsolute => LossType::SumAbsolute,
            WasmLossType::SumAbsoluteRegionError => LossType::SumAbsoluteRegionError,
            WasmLossType::SumSquaredRegionError => LossType::SumSquaredRegionError,
            WasmLossType::MaxAbsolute => LossType::MaxAbsolute,
            WasmLossType::MaxSquared => LossType::MaxSquared,
            WasmLossType::RootMeanSquared => LossType::RootMeanSquared,
            WasmLossType::Stress => LossType::Stress,
            WasmLossType::DiagError => LossType::DiagError,
        }
    }
}

/// Initialize WASM module
#[wasm_bindgen(start)]
pub fn init() {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();
}

/// Holds the auxiliary diagnostics derived from a fitted `Layout`,
/// in a form ready to attach to a WASM result struct.
struct LayoutDiagnostics {
    stress: f64,
    diag_error: f64,
    iterations: usize,
    region_error_json: String,
    residuals_json: String,
}

/// Compute one `(label_x, label_y)` per set via the canonical
/// `PlotData::set_anchors` entry point, returning a map from set name to
/// the hole-aware pole of inaccessibility of that set's exclusive region.
fn compute_set_label_anchors<S>(
    layout: &eunoia::Layout<S>,
    spec: &eunoia::spec::DiagramSpec,
) -> std::collections::HashMap<String, (f64, f64)>
where
    S: eunoia::geometry::traits::DiagramShape + Polygonize + Copy + 'static,
{
    let plot = layout.plot_data(spec, eunoia::plotting::PlotOptions::default());
    plot.set_anchors
        .into_iter()
        .map(|(name, point)| (name, (point.x(), point.y())))
        .collect()
}

/// Build a core [`eunoia::spec::DiagramSpec`] from the WASM-side spec list,
/// input-type string, and optional complement value. Centralises the parsing
/// shared by every `generate_*` entry point.
fn build_diagram_spec(
    specs: &[DiagramSpec],
    input_type: &str,
    complement: Option<f64>,
) -> Result<eunoia::spec::DiagramSpec, JsValue> {
    use eunoia::spec::{DiagramSpecBuilder, InputType};

    let input_type_enum = match input_type {
        "exclusive" => InputType::Exclusive,
        "inclusive" => InputType::Inclusive,
        _ => {
            return Err(JsValue::from_str(
                "Invalid input type. Must be 'exclusive' or 'inclusive'",
            ));
        }
    };

    let mut builder = DiagramSpecBuilder::new();
    for spec in specs {
        let input = spec.input.trim();
        let size = spec.size;
        if !size.is_finite() || size < 0.0 {
            let error = DiagramError::InvalidValue {
                combination: spec.input.clone(),
                value: size,
            };
            return Err(JsValue::from_str(&format!("Failed to build spec: {error}")));
        }
        if input.is_empty() {
            continue;
        }
        let sets: Vec<&str> = input.split('&').map(|s| s.trim()).collect();
        builder = match sets.len() {
            0 => builder,
            1 => builder.set(sets[0], size),
            _ => builder.intersection(&sets, size),
        };
    }
    if let Some(c) = complement {
        builder = builder.complement(c);
    }

    builder
        .input_type(input_type_enum)
        .build()
        .map_err(|e| JsValue::from_str(&format!("Failed to build spec: {e}")))
}

/// Convert the optional `Rectangle` container from a fitted layout into a
/// [`WasmRectangle`] for the WASM surface.
fn container_to_wasm<S>(layout: &eunoia::Layout<S>) -> Option<WasmRectangle>
where
    S: eunoia::geometry::traits::DiagramShape + Copy + 'static,
{
    layout.container().map(|rect| {
        let cx = rect.center().x();
        let cy = rect.center().y();
        WasmRectangle {
            x: cx,
            y: cy,
            width: rect.width(),
            height: rect.height(),
            label_x: cx,
            label_y: cy,
            label: String::new(),
        }
    })
}

fn extract_diagnostics<S>(layout: &eunoia::Layout<S>) -> Result<LayoutDiagnostics, JsValue>
where
    S: eunoia::geometry::traits::DiagramShape + Copy + 'static,
{
    let region_error: std::collections::HashMap<String, f64> = layout
        .region_error()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let residuals: std::collections::HashMap<String, f64> = layout
        .residuals()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    Ok(LayoutDiagnostics {
        stress: layout.stress(),
        diag_error: layout.diag_error(),
        iterations: layout.iterations(),
        region_error_json: serde_json::to_string(&region_error)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        residuals_json: serde_json::to_string(&residuals)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// A circle representation for WASM with label.
///
/// `label_x` / `label_y` carry the per-set label anchor (the pole of
/// inaccessibility of `shape \ ⋃ others`, computed via `PlotData::set_anchors`).
/// They default to the shape centre when no anchor is provided — for example
/// when constructed directly from JS via [`WasmCircle::new`].
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmCircle {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub label_x: f64,
    pub label_y: f64,
    label: String,
}

#[wasm_bindgen]
impl WasmCircle {
    #[wasm_bindgen(constructor)]
    pub fn new(x: f64, y: f64, radius: f64, label: String) -> Self {
        Self {
            x,
            y,
            radius,
            label_x: x,
            label_y: y,
            label,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.label.clone()
    }
}

/// An ellipse representation for WASM with label.
///
/// See [`WasmCircle`] for `label_x` / `label_y` semantics.
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmEllipse {
    pub x: f64,
    pub y: f64,
    pub semi_major: f64,
    pub semi_minor: f64,
    pub rotation: f64,
    pub label_x: f64,
    pub label_y: f64,
    label: String,
}

#[wasm_bindgen]
impl WasmEllipse {
    #[wasm_bindgen(constructor)]
    pub fn new(
        x: f64,
        y: f64,
        semi_major: f64,
        semi_minor: f64,
        rotation: f64,
        label: String,
    ) -> Self {
        Self {
            x,
            y,
            semi_major,
            semi_minor,
            rotation,
            label_x: x,
            label_y: y,
            label,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.label.clone()
    }
}

/// An axis-aligned square representation for WASM with label.
///
/// See [`WasmCircle`] for `label_x` / `label_y` semantics.
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmSquare {
    pub x: f64,
    pub y: f64,
    pub side: f64,
    pub label_x: f64,
    pub label_y: f64,
    label: String,
}

#[wasm_bindgen]
impl WasmSquare {
    #[wasm_bindgen(constructor)]
    pub fn new(x: f64, y: f64, side: f64, label: String) -> Self {
        Self {
            x,
            y,
            side,
            label_x: x,
            label_y: y,
            label,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.label.clone()
    }
}

/// An axis-aligned rectangle representation for WASM with label.
///
/// See [`WasmCircle`] for `label_x` / `label_y` semantics.
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmRectangle {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub label_x: f64,
    pub label_y: f64,
    label: String,
}

#[wasm_bindgen]
impl WasmRectangle {
    #[wasm_bindgen(constructor)]
    pub fn new(x: f64, y: f64, width: f64, height: f64, label: String) -> Self {
        Self {
            x,
            y,
            width,
            height,
            label_x: x,
            label_y: y,
            label,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.label.clone()
    }
}

/// An oriented (rotated) rectangle representation for WASM with label.
///
/// The rotation-bearing sibling of [`WasmRectangle`]: same `x`/`y`/`width`/
/// `height` plus `rotation` (radians, counterclockwise from +x). See
/// [`WasmCircle`] for `label_x` / `label_y` semantics.
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmRotatedRectangle {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub rotation: f64,
    pub label_x: f64,
    pub label_y: f64,
    label: String,
}

#[wasm_bindgen]
impl WasmRotatedRectangle {
    #[wasm_bindgen(constructor)]
    pub fn new(x: f64, y: f64, width: f64, height: f64, rotation: f64, label: String) -> Self {
        Self {
            x,
            y,
            width,
            height,
            rotation,
            label_x: x,
            label_y: y,
            label,
        }
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.label.clone()
    }
}

/// A point in 2D space
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmPoint {
    pub x: f64,
    pub y: f64,
}

#[wasm_bindgen]
impl WasmPoint {
    #[wasm_bindgen(constructor)]
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// A polygon representation for visualization
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmPolygon {
    vertices: Vec<WasmPoint>,
    label: String,
}

#[wasm_bindgen]
impl WasmPolygon {
    #[wasm_bindgen(getter)]
    pub fn vertices(&self) -> Vec<WasmPoint> {
        self.vertices.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> String {
        self.label.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn area(&self) -> f64 {
        // Calculate using shoelace formula
        if self.vertices.len() < 3 {
            return 0.0;
        }

        let mut area = 0.0;
        let n = self.vertices.len();

        for i in 0..n {
            let j = (i + 1) % n;
            area += self.vertices[i].x * self.vertices[j].y;
            area -= self.vertices[j].x * self.vertices[i].y;
        }

        (area / 2.0).abs()
    }

    /// Calculate the centroid (geometric center) of the polygon.
    #[wasm_bindgen]
    pub fn centroid(&self) -> WasmPoint {
        if self.vertices.is_empty() {
            return WasmPoint { x: 0.0, y: 0.0 };
        }

        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut area = 0.0;
        let n = self.vertices.len();

        for i in 0..n {
            let j = (i + 1) % n;
            let cross =
                self.vertices[i].x * self.vertices[j].y - self.vertices[j].x * self.vertices[i].y;
            area += cross;
            cx += (self.vertices[i].x + self.vertices[j].x) * cross;
            cy += (self.vertices[i].y + self.vertices[j].y) * cross;
        }

        area *= 0.5;
        if area.abs() < 1e-10 {
            cx = self.vertices.iter().map(|p| p.x).sum::<f64>() / n as f64;
            cy = self.vertices.iter().map(|p| p.y).sum::<f64>() / n as f64;
        } else {
            cx /= 6.0 * area;
            cy /= 6.0 * area;
        }

        WasmPoint { x: cx, y: cy }
    }

    /// Find the pole of inaccessibility (visual center) of the polygon.
    ///
    /// This is the most distant internal point from the polygon outline,
    /// which is better for label placement than the centroid for complex shapes.
    ///
    /// # Arguments
    ///
    /// * `precision` - Tolerance (smaller = more accurate but slower). Default: 1.0
    #[wasm_bindgen]
    pub fn pole_of_inaccessibility(&self, precision: f64) -> WasmPoint {
        use eunoia::geometry::primitives::Point;
        use eunoia::geometry::shapes::Polygon;

        // Convert to eunoia Polygon
        let points: Vec<Point> = self.vertices.iter().map(|p| Point::new(p.x, p.y)).collect();

        let polygon = Polygon::new(points);
        let pole = polygon.pole_of_inaccessibility(precision);

        WasmPoint {
            x: pole.x(),
            y: pole.y(),
        }
    }
}

/// A diagram specification entry (set combination and size)
#[wasm_bindgen]
#[derive(Clone)]
pub struct DiagramSpec {
    input: String,
    size: f64,
}

#[wasm_bindgen]
impl DiagramSpec {
    #[wasm_bindgen(constructor)]
    pub fn new(input: String, size: f64) -> Self {
        Self { input, size }
    }

    #[wasm_bindgen(getter)]
    pub fn input(&self) -> String {
        self.input.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn size(&self) -> f64 {
        self.size
    }
}

/// Result with ellipses and debug info
#[wasm_bindgen]
pub struct EllipseResult {
    ellipses: Vec<WasmEllipse>,
    loss: f64,
    target_areas_json: String,
    fitted_areas_json: String,
}

#[wasm_bindgen]
impl EllipseResult {
    #[wasm_bindgen(getter)]
    pub fn ellipses(&self) -> Vec<WasmEllipse> {
        self.ellipses.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[wasm_bindgen(getter)]
    pub fn target_areas_json(&self) -> String {
        self.target_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn fitted_areas_json(&self) -> String {
        self.fitted_areas_json.clone()
    }
}

/// Result with squares and debug info
#[wasm_bindgen]
pub struct SquareResult {
    squares: Vec<WasmSquare>,
    loss: f64,
    target_areas_json: String,
    fitted_areas_json: String,
}

#[wasm_bindgen]
impl SquareResult {
    #[wasm_bindgen(getter)]
    pub fn squares(&self) -> Vec<WasmSquare> {
        self.squares.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[wasm_bindgen(getter)]
    pub fn target_areas_json(&self) -> String {
        self.target_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn fitted_areas_json(&self) -> String {
        self.fitted_areas_json.clone()
    }
}

/// Result with rectangles and debug info
#[wasm_bindgen]
pub struct RectangleResult {
    rectangles: Vec<WasmRectangle>,
    loss: f64,
    target_areas_json: String,
    fitted_areas_json: String,
}

#[wasm_bindgen]
impl RectangleResult {
    #[wasm_bindgen(getter)]
    pub fn rectangles(&self) -> Vec<WasmRectangle> {
        self.rectangles.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[wasm_bindgen(getter)]
    pub fn target_areas_json(&self) -> String {
        self.target_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn fitted_areas_json(&self) -> String {
        self.fitted_areas_json.clone()
    }
}

/// Result with rotated rectangles and debug info
#[wasm_bindgen]
pub struct RotatedRectangleResult {
    rotated_rectangles: Vec<WasmRotatedRectangle>,
    loss: f64,
    target_areas_json: String,
    fitted_areas_json: String,
}

#[wasm_bindgen]
impl RotatedRectangleResult {
    #[wasm_bindgen(getter)]
    pub fn rotated_rectangles(&self) -> Vec<WasmRotatedRectangle> {
        self.rotated_rectangles.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }

    #[wasm_bindgen(getter)]
    pub fn target_areas_json(&self) -> String {
        self.target_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn fitted_areas_json(&self) -> String {
        self.fitted_areas_json.clone()
    }
}

/// Result with polygons and debug info
#[wasm_bindgen]
pub struct PolygonResult {
    polygons: Vec<WasmPolygon>,
    circles: Vec<WasmCircle>,
    ellipses: Vec<WasmEllipse>,
    squares: Vec<WasmSquare>,
    rectangles: Vec<WasmRectangle>,
    rotated_rectangles: Vec<WasmRotatedRectangle>,
    /// Optional jointly-optimised container rectangle, present when the spec
    /// carried a complement. Renderers should draw this as the diagram's
    /// universe outline.
    container: Option<WasmRectangle>,
    pub loss: f64,
    pub stress: f64,
    pub diag_error: f64,
    pub iterations: usize,
    target_areas_json: String,
    fitted_areas_json: String,
    region_error_json: String,
    residuals_json: String,
}

#[wasm_bindgen]
impl PolygonResult {
    #[wasm_bindgen(getter)]
    pub fn polygons(&self) -> Vec<WasmPolygon> {
        self.polygons.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn circles(&self) -> Vec<WasmCircle> {
        self.circles.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn ellipses(&self) -> Vec<WasmEllipse> {
        self.ellipses.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn squares(&self) -> Vec<WasmSquare> {
        self.squares.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rectangles(&self) -> Vec<WasmRectangle> {
        self.rectangles.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rotated_rectangles(&self) -> Vec<WasmRotatedRectangle> {
        self.rotated_rectangles.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn container(&self) -> Option<WasmRectangle> {
        self.container.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn target_areas_json(&self) -> String {
        self.target_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn fitted_areas_json(&self) -> String {
        self.fitted_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn region_error_json(&self) -> String {
        self.region_error_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn residuals_json(&self) -> String {
        self.residuals_json.clone()
    }
}

/// A connected component of a region: one CCW outer boundary and zero or
/// more CW hole rings (other regions cutting through this piece).
///
/// Orientations are normalised by the core library so renderers can draw
/// each piece with `fill-rule: nonzero` (the SVG default) without further
/// classification on the consumer side.
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmRegionPiece {
    outer: WasmPolygon,
    holes: Vec<WasmPolygon>,
}

#[wasm_bindgen]
impl WasmRegionPiece {
    #[wasm_bindgen(getter)]
    pub fn outer(&self) -> WasmPolygon {
        self.outer.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn holes(&self) -> Vec<WasmPolygon> {
        self.holes.clone()
    }

    /// Net area of the piece — outer area minus hole areas.
    #[wasm_bindgen(getter)]
    pub fn area(&self) -> f64 {
        let outer_area = self.outer.area();
        let hole_area: f64 = self.holes.iter().map(|h| h.area()).sum();
        (outer_area - hole_area).max(0.0)
    }
}

/// A single region as a list of connected [`WasmRegionPiece`]s plus a
/// hole-aware label anchor for the region as a whole.
#[wasm_bindgen]
#[derive(Clone)]
pub struct WasmRegion {
    pub label_x: f64,
    pub label_y: f64,
    combination: String,
    pieces: Vec<WasmRegionPiece>,
}

#[wasm_bindgen]
impl WasmRegion {
    #[wasm_bindgen(getter)]
    pub fn combination(&self) -> String {
        self.combination.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn pieces(&self) -> Vec<WasmRegionPiece> {
        self.pieces.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn total_area(&self) -> f64 {
        self.pieces.iter().map(|p| p.area()).sum()
    }
}

/// Convert a core `Polygon` into a `WasmPolygon` with the given label.
fn polygon_to_wasm(poly: &eunoia::geometry::shapes::Polygon, label: &str) -> WasmPolygon {
    let vertices: Vec<WasmPoint> = poly
        .vertices()
        .iter()
        .map(|p| WasmPoint::new(p.x(), p.y()))
        .collect();
    WasmPolygon {
        vertices,
        label: label.to_string(),
    }
}

/// Convert a core `RegionPiece` into a `WasmRegionPiece`. The ring-level
/// `WasmPolygon::label` is left empty: the meaningful label for a region
/// piece is the region's combination, which lives on `WasmRegion`.
fn region_piece_to_wasm(piece: &eunoia::plotting::RegionPiece) -> WasmRegionPiece {
    WasmRegionPiece {
        outer: polygon_to_wasm(&piece.outer, ""),
        holes: piece.holes.iter().map(|h| polygon_to_wasm(h, "")).collect(),
    }
}

/// Collection of region polygons for visualization.
///
/// `set_anchors_json` is a JSON string mapping set name → `[x, y]`, computed
/// from `PlotData::set_anchors`. Use it for per-set labels in region-mode
/// rendering (e.g. when a set has no exclusive region of its own).
///
/// `set_anchor_regions_json` is a JSON string mapping set name → region
/// combination string (e.g. `"A"`, `"A&B"`), computed from
/// `PlotData::set_anchor_regions`. It records which region each set label was
/// anchored to so consumers can pair a set's label with the matching region
/// without comparing anchor coordinates. Sets that fell back to the bare-shape
/// POI are omitted.
///
/// `shape_outlines_json` is a JSON string mapping set name → a closed ring of
/// `[x, y]` pairs, computed from `PlotData::shape_outlines`. Region
/// decomposition clips shapes against each other, so the per-set silhouette
/// can't be recovered from the region pieces without a union pass — this
/// carries it directly. Two uses: seam-free per-set strokes drawn over the
/// region fills, and driving [`place_set_labels`], which needs each set's own
/// outline to hug.
#[wasm_bindgen]
pub struct WasmRegionPolygons {
    regions: Vec<WasmRegion>,
    /// Optional jointly-optimised container rectangle, present when the spec
    /// carried a complement.
    container: Option<WasmRectangle>,
    pub loss: f64,
    pub stress: f64,
    pub diag_error: f64,
    pub iterations: usize,
    target_areas_json: String,
    fitted_areas_json: String,
    region_error_json: String,
    residuals_json: String,
    set_anchors_json: String,
    set_anchor_regions_json: String,
    shape_outlines_json: String,
}

#[wasm_bindgen]
impl WasmRegionPolygons {
    #[wasm_bindgen(getter)]
    pub fn regions(&self) -> Vec<WasmRegion> {
        self.regions.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn target_areas_json(&self) -> String {
        self.target_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn fitted_areas_json(&self) -> String {
        self.fitted_areas_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn region_error_json(&self) -> String {
        self.region_error_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn residuals_json(&self) -> String {
        self.residuals_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.regions.len()
    }

    #[wasm_bindgen(getter)]
    pub fn set_anchors_json(&self) -> String {
        self.set_anchors_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn set_anchor_regions_json(&self) -> String {
        self.set_anchor_regions_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn shape_outlines_json(&self) -> String {
        self.shape_outlines_json.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn container(&self) -> Option<WasmRectangle> {
        self.container.clone()
    }
}

type AnchorMap = std::collections::HashMap<String, (f64, f64)>;
type SetAnchorRegionMap = std::collections::HashMap<String, String>;
/// Per-set polygonised shape outline, as a closed ring of `[x, y]` pairs.
/// Mirrors [`eunoia::plotting::PlotData::shape_outlines`]; serialised into
/// `WasmRegionPolygons::shape_outlines_json` so region-mode callers can drive
/// [`place_set_labels`] without a second fit.
type OutlineMap = std::collections::HashMap<String, Vec<[f64; 2]>>;

/// Compute one `(label_x, label_y)` per region (hole-aware), a name → `(x, y)`
/// map for per-set labels, and a name → region-combo map recording which region
/// each set label was anchored to — all sourced from
/// [`eunoia::plotting::PlotData`].
fn compute_region_label_anchors<S>(
    layout: &eunoia::Layout<S>,
    spec: &eunoia::spec::DiagramSpec,
) -> (AnchorMap, AnchorMap, SetAnchorRegionMap, OutlineMap)
where
    S: eunoia::geometry::traits::DiagramShape + Polygonize + Copy + 'static,
{
    let plot = layout.plot_data(spec, eunoia::plotting::PlotOptions::default());
    let region_anchors = plot
        .region_anchors
        .into_iter()
        .map(|(combo, p)| (combo, (p.x(), p.y())))
        .collect();
    let set_anchors = plot
        .set_anchors
        .into_iter()
        .map(|(name, p)| (name, (p.x(), p.y())))
        .collect();
    let shape_outlines = plot
        .shape_outlines
        .into_iter()
        .map(|(name, poly)| {
            let ring: Vec<[f64; 2]> = poly.vertices().iter().map(|v| [v.x(), v.y()]).collect();
            (name, ring)
        })
        .collect();
    (
        region_anchors,
        set_anchors,
        plot.set_anchor_regions,
        shape_outlines,
    )
}

/// Generate a simple test layout for debugging
#[wasm_bindgen]
pub fn generate_test_layout() -> Vec<WasmCircle> {
    vec![
        WasmCircle::new(100.0, 100.0, 50.0, "A".to_string()),
        WasmCircle::new(150.0, 100.0, 40.0, "B".to_string()),
        WasmCircle::new(125.0, 150.0, 30.0, "C".to_string()),
    ]
}

/// Compute initial layout (placeholder for now)
#[wasm_bindgen]
pub fn compute_layout(n_sets: usize) -> Vec<WasmCircle> {
    // Placeholder: return test circles
    (0..n_sets)
        .map(|i| {
            let angle = (i as f64) * 2.0 * std::f64::consts::PI / (n_sets as f64);
            let x = 200.0 + 100.0 * angle.cos();
            let y = 200.0 + 100.0 * angle.sin();
            let label = format!("{}", (b'A' + i as u8) as char);
            WasmCircle::new(x, y, 50.0, label)
        })
        .collect()
}

/// Generate ellipse layout from diagram specification
#[wasm_bindgen]
pub fn generate_ellipses_from_spec(
    specs: Vec<DiagramSpec>,
    input_type: String,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    complement: Option<f64>,
) -> Result<EllipseResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Ellipse>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;

    let wasm_ellipses: Vec<WasmEllipse> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|shape: &Ellipse| {
                WasmEllipse::new(
                    shape.center().x(),
                    shape.center().y(),
                    shape.semi_major(),
                    shape.semi_minor(),
                    shape.rotation(),
                    name.to_string(),
                )
            })
        })
        .collect();

    // Extract areas from the same layout (no refitting!)
    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(EllipseResult {
        ellipses: wasm_ellipses,
        loss: layout.loss(),
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate square layout from diagram specification.
///
/// Mirrors [`generate_ellipses_from_spec`] for axis-aligned [`Square`]s. Each
/// fitted square is parameterised as `[x, y, side]`.
#[wasm_bindgen]
pub fn generate_from_spec_square(
    specs: Vec<DiagramSpec>,
    input_type: String,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    complement: Option<f64>,
) -> Result<SquareResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Square>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;

    let wasm_squares: Vec<WasmSquare> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|shape: &Square| {
                WasmSquare::new(
                    shape.center().x(),
                    shape.center().y(),
                    shape.side(),
                    name.to_string(),
                )
            })
        })
        .collect();

    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(SquareResult {
        squares: wasm_squares,
        loss: layout.loss(),
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate rectangle layout from diagram specification.
///
/// Mirrors [`generate_from_spec_square`] for axis-aligned [`Rectangle`]s.
/// Each fitted rectangle is parameterised as `[x, y, width, height]`.
#[wasm_bindgen]
pub fn generate_from_spec_rectangle(
    specs: Vec<DiagramSpec>,
    input_type: String,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    complement: Option<f64>,
) -> Result<RectangleResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Rectangle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;

    let wasm_rectangles: Vec<WasmRectangle> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|shape: &Rectangle| {
                WasmRectangle::new(
                    shape.center().x(),
                    shape.center().y(),
                    shape.width(),
                    shape.height(),
                    name.to_string(),
                )
            })
        })
        .collect();

    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(RectangleResult {
        rectangles: wasm_rectangles,
        loss: layout.loss(),
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate oriented-rectangle layout from a diagram specification.
///
/// Mirrors [`generate_from_spec_rectangle`] for [`RotatedRectangle`]s. Each
/// fitted shape is parameterised as `[x, y, width, height, rotation]`. When no
/// `optimizer` is supplied the shape's capability-driven derivative-free
/// default pool applies (Nelder-Mead + CMA-ES) — see
/// `DiagramShape::SUPPORTS_ANALYTIC_GRADIENT`.
#[wasm_bindgen]
pub fn generate_from_spec_rotated_rectangle(
    specs: Vec<DiagramSpec>,
    input_type: String,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    complement: Option<f64>,
) -> Result<RotatedRectangleResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<RotatedRectangle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;

    let wasm_rotated_rectangles: Vec<WasmRotatedRectangle> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|shape: &RotatedRectangle| {
                WasmRotatedRectangle::new(
                    shape.center().x(),
                    shape.center().y(),
                    shape.width(),
                    shape.height(),
                    shape.rotation(),
                    name.to_string(),
                )
            })
        })
        .collect();

    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(RotatedRectangleResult {
        rotated_rectangles: wasm_rotated_rectangles,
        loss: layout.loss(),
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate circle layout and convert to polygons for rendering
#[wasm_bindgen]
pub fn generate_circles_as_polygons(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Circle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;
    let set_anchors = compute_set_label_anchors(&layout, &diagram_spec);

    let wasm_circles: Vec<WasmCircle> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|circle: &Circle| {
                let cx = circle.center().x();
                let cy = circle.center().y();
                let (label_x, label_y) = set_anchors.get(name).copied().unwrap_or((cx, cy));
                WasmCircle {
                    x: cx,
                    y: cy,
                    radius: circle.radius(),
                    label_x,
                    label_y,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let wasm_polygons: Vec<WasmPolygon> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|circle: &Circle| {
                let polygon = circle.polygonize(n_vertices);
                let vertices: Vec<WasmPoint> = polygon
                    .vertices()
                    .iter()
                    .map(|p| WasmPoint::new(p.x(), p.y()))
                    .collect();
                WasmPolygon {
                    vertices,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    // Extract areas from the same layout (no refitting!)
    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(PolygonResult {
        polygons: wasm_polygons,
        circles: wasm_circles,
        ellipses: vec![],
        squares: vec![],
        rectangles: vec![],
        rotated_rectangles: vec![],
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
    })
}

/// Generate ellipse layout and convert to polygons for rendering
#[wasm_bindgen]
pub fn generate_ellipses_as_polygons(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Ellipse>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;
    let set_anchors = compute_set_label_anchors(&layout, &diagram_spec);

    let wasm_ellipses: Vec<WasmEllipse> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|ellipse: &Ellipse| {
                let cx = ellipse.center().x();
                let cy = ellipse.center().y();
                let (label_x, label_y) = set_anchors.get(name).copied().unwrap_or((cx, cy));
                WasmEllipse {
                    x: cx,
                    y: cy,
                    semi_major: ellipse.semi_major(),
                    semi_minor: ellipse.semi_minor(),
                    rotation: ellipse.rotation(),
                    label_x,
                    label_y,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let wasm_polygons: Vec<WasmPolygon> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|ellipse: &Ellipse| {
                let polygon = ellipse.polygonize(n_vertices);
                let vertices: Vec<WasmPoint> = polygon
                    .vertices()
                    .iter()
                    .map(|p| WasmPoint::new(p.x(), p.y()))
                    .collect();
                WasmPolygon {
                    vertices,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    // Extract areas from the same layout (no refitting!)
    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(PolygonResult {
        polygons: wasm_polygons,
        circles: vec![],
        ellipses: wasm_ellipses,
        squares: vec![],
        rectangles: vec![],
        rotated_rectangles: vec![],
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
    })
}

/// Generate square layout and convert to polygons for rendering
#[wasm_bindgen]
pub fn generate_squares_as_polygons(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Square>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;
    let set_anchors = compute_set_label_anchors(&layout, &diagram_spec);

    let wasm_squares: Vec<WasmSquare> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|square: &Square| {
                let cx = square.center().x();
                let cy = square.center().y();
                let (label_x, label_y) = set_anchors.get(name).copied().unwrap_or((cx, cy));
                WasmSquare {
                    x: cx,
                    y: cy,
                    side: square.side(),
                    label_x,
                    label_y,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let wasm_polygons: Vec<WasmPolygon> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|square: &Square| {
                let polygon = square.polygonize(n_vertices);
                let vertices: Vec<WasmPoint> = polygon
                    .vertices()
                    .iter()
                    .map(|p| WasmPoint::new(p.x(), p.y()))
                    .collect();
                WasmPolygon {
                    vertices,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(PolygonResult {
        polygons: wasm_polygons,
        circles: vec![],
        ellipses: vec![],
        squares: wasm_squares,
        rectangles: vec![],
        rotated_rectangles: vec![],
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
    })
}

/// Generate rectangle layout and convert to polygons for rendering.
#[wasm_bindgen]
pub fn generate_rectangles_as_polygons(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Rectangle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;
    let set_anchors = compute_set_label_anchors(&layout, &diagram_spec);

    let wasm_rectangles: Vec<WasmRectangle> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|rect: &Rectangle| {
                let cx = rect.center().x();
                let cy = rect.center().y();
                let (label_x, label_y) = set_anchors.get(name).copied().unwrap_or((cx, cy));
                WasmRectangle {
                    x: cx,
                    y: cy,
                    width: rect.width(),
                    height: rect.height(),
                    label_x,
                    label_y,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let wasm_polygons: Vec<WasmPolygon> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|rect: &Rectangle| {
                let polygon = rect.polygonize(n_vertices);
                let vertices: Vec<WasmPoint> = polygon
                    .vertices()
                    .iter()
                    .map(|p| WasmPoint::new(p.x(), p.y()))
                    .collect();
                WasmPolygon {
                    vertices,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(PolygonResult {
        polygons: wasm_polygons,
        circles: vec![],
        ellipses: vec![],
        squares: vec![],
        rectangles: wasm_rectangles,
        rotated_rectangles: vec![],
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
    })
}

/// Generate oriented-rectangle layout and convert to polygons for rendering.
///
/// Mirrors [`generate_rectangles_as_polygons`] for [`RotatedRectangle`]s; the
/// per-set parameters land in `rotated_rectangles`.
#[wasm_bindgen]
pub fn generate_rotated_rectangles_as_polygons(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<RotatedRectangle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;
    let set_anchors = compute_set_label_anchors(&layout, &diagram_spec);

    let wasm_rotated_rectangles: Vec<WasmRotatedRectangle> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|rect: &RotatedRectangle| {
                let cx = rect.center().x();
                let cy = rect.center().y();
                let (label_x, label_y) = set_anchors.get(name).copied().unwrap_or((cx, cy));
                WasmRotatedRectangle {
                    x: cx,
                    y: cy,
                    width: rect.width(),
                    height: rect.height(),
                    rotation: rect.rotation(),
                    label_x,
                    label_y,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let wasm_polygons: Vec<WasmPolygon> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|rect: &RotatedRectangle| {
                let polygon = rect.polygonize(n_vertices);
                let vertices: Vec<WasmPoint> = polygon
                    .vertices()
                    .iter()
                    .map(|p| WasmPoint::new(p.x(), p.y()))
                    .collect();
                WasmPolygon {
                    vertices,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(PolygonResult {
        polygons: wasm_polygons,
        circles: vec![],
        ellipses: vec![],
        squares: vec![],
        rectangles: vec![],
        rotated_rectangles: wasm_rotated_rectangles,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
    })
}

/// Generate region polygons from circles (for filled diagram visualization)
#[wasm_bindgen]
pub fn generate_region_polygons_circles(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Circle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;

    // Get region polygons.
    let (region_anchors_map, set_anchors_map, set_anchor_regions_map, shape_outlines_map) =
        compute_region_label_anchors(&layout, &diagram_spec);
    let region_polygons = layout.region_polygons(&diagram_spec, n_vertices);

    // Convert to WASM types: each region carries explicit outer + holes
    // pieces and the hole-aware label anchor for the region as a whole.
    let mut wasm_regions = Vec::new();
    for (combination, pieces) in region_polygons.iter() {
        let combo_key = combination.to_string();
        let wasm_pieces: Vec<WasmRegionPiece> = pieces.iter().map(region_piece_to_wasm).collect();
        let (label_x, label_y) = region_anchors_map
            .get(&combo_key)
            .copied()
            .unwrap_or((0.0, 0.0));
        wasm_regions.push(WasmRegion {
            label_x,
            label_y,
            combination: combo_key,
            pieces: wasm_pieces,
        });
    }

    // Get target and fitted areas, converting Combination keys to strings
    let target_areas: std::collections::HashMap<String, f64> = layout
        .requested()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();

    Ok(WasmRegionPolygons {
        regions: wasm_regions,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
        set_anchors_json: serde_json::to_string(&set_anchors_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        set_anchor_regions_json: serde_json::to_string(&set_anchor_regions_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        shape_outlines_json: serde_json::to_string(&shape_outlines_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate region polygons from ellipses (for filled diagram visualization)
#[wasm_bindgen]
pub fn generate_region_polygons_ellipses(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Ellipse>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;

    // Get region polygons.
    let (region_anchors_map, set_anchors_map, set_anchor_regions_map, shape_outlines_map) =
        compute_region_label_anchors(&layout, &diagram_spec);
    let region_polygons = layout.region_polygons(&diagram_spec, n_vertices);

    // Convert to WASM types: each region carries explicit outer + holes
    // pieces and the hole-aware label anchor for the region as a whole.
    let mut wasm_regions = Vec::new();
    for (combination, pieces) in region_polygons.iter() {
        let combo_key = combination.to_string();
        let wasm_pieces: Vec<WasmRegionPiece> = pieces.iter().map(region_piece_to_wasm).collect();
        let (label_x, label_y) = region_anchors_map
            .get(&combo_key)
            .copied()
            .unwrap_or((0.0, 0.0));
        wasm_regions.push(WasmRegion {
            label_x,
            label_y,
            combination: combo_key,
            pieces: wasm_pieces,
        });
    }

    // Get target and fitted areas, converting Combination keys to strings
    let target_areas: std::collections::HashMap<String, f64> = layout
        .requested()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();

    Ok(WasmRegionPolygons {
        regions: wasm_regions,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
        set_anchors_json: serde_json::to_string(&set_anchors_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        set_anchor_regions_json: serde_json::to_string(&set_anchor_regions_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        shape_outlines_json: serde_json::to_string(&shape_outlines_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate region polygons from squares (for filled diagram visualization)
#[wasm_bindgen]
pub fn generate_region_polygons_squares(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Square>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;

    let (region_anchors_map, set_anchors_map, set_anchor_regions_map, shape_outlines_map) =
        compute_region_label_anchors(&layout, &diagram_spec);
    let region_polygons = layout.region_polygons(&diagram_spec, n_vertices);

    let mut wasm_regions = Vec::new();
    for (combination, pieces) in region_polygons.iter() {
        let combo_key = combination.to_string();
        let wasm_pieces: Vec<WasmRegionPiece> = pieces.iter().map(region_piece_to_wasm).collect();
        let (label_x, label_y) = region_anchors_map
            .get(&combo_key)
            .copied()
            .unwrap_or((0.0, 0.0));
        wasm_regions.push(WasmRegion {
            label_x,
            label_y,
            combination: combo_key,
            pieces: wasm_pieces,
        });
    }

    let target_areas: std::collections::HashMap<String, f64> = layout
        .requested()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();

    Ok(WasmRegionPolygons {
        regions: wasm_regions,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
        set_anchors_json: serde_json::to_string(&set_anchors_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        set_anchor_regions_json: serde_json::to_string(&set_anchor_regions_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        shape_outlines_json: serde_json::to_string(&shape_outlines_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate region polygons from rectangles (for filled diagram visualization)
#[wasm_bindgen]
pub fn generate_region_polygons_rectangles(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<Rectangle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;

    let (region_anchors_map, set_anchors_map, set_anchor_regions_map, shape_outlines_map) =
        compute_region_label_anchors(&layout, &diagram_spec);
    let region_polygons = layout.region_polygons(&diagram_spec, n_vertices);

    let mut wasm_regions = Vec::new();
    for (combination, pieces) in region_polygons.iter() {
        let combo_key = combination.to_string();
        let wasm_pieces: Vec<WasmRegionPiece> = pieces.iter().map(region_piece_to_wasm).collect();
        let (label_x, label_y) = region_anchors_map
            .get(&combo_key)
            .copied()
            .unwrap_or((0.0, 0.0));
        wasm_regions.push(WasmRegion {
            label_x,
            label_y,
            combination: combo_key,
            pieces: wasm_pieces,
        });
    }

    let target_areas: std::collections::HashMap<String, f64> = layout
        .requested()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();

    Ok(WasmRegionPolygons {
        regions: wasm_regions,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
        set_anchors_json: serde_json::to_string(&set_anchors_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        set_anchor_regions_json: serde_json::to_string(&set_anchor_regions_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        shape_outlines_json: serde_json::to_string(&shape_outlines_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Generate region polygons from oriented rectangles (filled visualization).
///
/// Mirrors [`generate_region_polygons_rectangles`] for [`RotatedRectangle`]s.
#[wasm_bindgen]
pub fn generate_region_polygons_rotated_rectangles(
    specs: Vec<DiagramSpec>,
    input_type: String,
    n_vertices: usize,
    seed: Option<u64>,
    optimizer: Option<WasmOptimizer>,
    loss_type: Option<WasmLossType>,
    tolerance: Option<f64>,
    restarts: Option<usize>,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, complement)?;

    let mut fitter = Fitter::<RotatedRectangle>::new(&diagram_spec);
    if let Some(s) = seed {
        fitter = fitter.seed(s);
    }
    if let Some(opt) = optimizer {
        fitter = fitter.optimizer(opt.into());
    }
    if let Some(lt) = loss_type {
        fitter = fitter.loss_type(lt.into());
    }
    if let Some(tol) = tolerance {
        fitter = fitter.tolerance(tol);
    }
    if let Some(r) = restarts {
        fitter = fitter.n_restarts(r);
    }
    let layout = fitter
        .fit()
        .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    let diagnostics = extract_diagnostics(&layout)?;

    let (region_anchors_map, set_anchors_map, set_anchor_regions_map, shape_outlines_map) =
        compute_region_label_anchors(&layout, &diagram_spec);
    let region_polygons = layout.region_polygons(&diagram_spec, n_vertices);

    let mut wasm_regions = Vec::new();
    for (combination, pieces) in region_polygons.iter() {
        let combo_key = combination.to_string();
        let wasm_pieces: Vec<WasmRegionPiece> = pieces.iter().map(region_piece_to_wasm).collect();
        let (label_x, label_y) = region_anchors_map
            .get(&combo_key)
            .copied()
            .unwrap_or((0.0, 0.0));
        wasm_regions.push(WasmRegion {
            label_x,
            label_y,
            combination: combo_key,
            pieces: wasm_pieces,
        });
    }

    let target_areas: std::collections::HashMap<String, f64> = layout
        .requested()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();

    Ok(WasmRegionPolygons {
        regions: wasm_regions,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
        set_anchors_json: serde_json::to_string(&set_anchors_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        set_anchor_regions_json: serde_json::to_string(&set_anchor_regions_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        shape_outlines_json: serde_json::to_string(&shape_outlines_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Per-set shape parameter arrays for a Venn [`PolygonResult`]. Exactly one
/// vector is populated, matching the diagram's shape; the others stay empty.
#[derive(Default)]
struct VennShapeParams {
    circles: Vec<WasmCircle>,
    ellipses: Vec<WasmEllipse>,
    squares: Vec<WasmSquare>,
    rectangles: Vec<WasmRectangle>,
    rotated_rectangles: Vec<WasmRotatedRectangle>,
}

/// Assemble a polygon-mode [`PolygonResult`] for the canonical Venn layout of
/// shape `S` and `n` sets.
///
/// The shape-agnostic work (polygonisation, areas, diagnostics, container)
/// lives here; `build_params` materialises the shape-specific parameter array
/// for the concrete `S`. No fitting is performed — the layout is the hardcoded
/// canonical arrangement, and loss/stress/diag-error are reported against the
/// synthetic spec (every region requested at area `1.0`) with no optimization
/// meaning.
fn venn_polygon_result<S, F>(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
    build_params: F,
) -> Result<PolygonResult, JsValue>
where
    S: eunoia::geometry::traits::DiagramShape + Polygonize + Copy + 'static,
    F: FnOnce(
        &eunoia::Layout<S>,
        &eunoia::spec::DiagramSpec,
        &std::collections::HashMap<String, (f64, f64)>,
    ) -> VennShapeParams,
{
    let mut venn = VennDiagram::<S>::new(n).map_err(|e| JsValue::from_str(&format!("{e}")))?;
    if let Some(c) = complement {
        venn = venn
            .complement(c)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    }
    let (layout, diagram_spec) = venn.into_layout_and_spec();
    let diagnostics = extract_diagnostics(&layout)?;
    let set_anchors = compute_set_label_anchors(&layout, &diagram_spec);

    let wasm_polygons: Vec<WasmPolygon> = diagram_spec
        .set_names()
        .iter()
        .filter_map(|name| {
            layout.shape_for_set(name).map(|shape: &S| {
                let polygon = shape.polygonize(n_vertices);
                let vertices: Vec<WasmPoint> = polygon
                    .vertices()
                    .iter()
                    .map(|p| WasmPoint::new(p.x(), p.y()))
                    .collect();
                WasmPolygon {
                    vertices,
                    label: name.to_string(),
                }
            })
        })
        .collect();

    let params = build_params(&layout, &diagram_spec, &set_anchors);

    let target_areas: std::collections::HashMap<String, f64> = diagram_spec
        .exclusive_areas()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();
    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(combo, &area)| (combo.to_string(), area))
        .collect();

    Ok(PolygonResult {
        polygons: wasm_polygons,
        circles: params.circles,
        ellipses: params.ellipses,
        squares: params.squares,
        rectangles: params.rectangles,
        rotated_rectangles: params.rotated_rectangles,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
    })
}

/// Canonical n-set circle Venn diagram (`n ∈ {1, 2, 3}`), per-set outlines as
/// polygons plus the circle parameters. See `venn_polygon_result` for the
/// metric caveats.
#[wasm_bindgen]
pub fn generate_venn_polygons_circles(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    venn_polygon_result::<Circle, _>(n, n_vertices, complement, |layout, spec, anchors| {
        let circles = spec
            .set_names()
            .iter()
            .filter_map(|name| {
                layout.shape_for_set(name).map(|circle: &Circle| {
                    let cx = circle.center().x();
                    let cy = circle.center().y();
                    let (label_x, label_y) = anchors.get(name).copied().unwrap_or((cx, cy));
                    WasmCircle {
                        x: cx,
                        y: cy,
                        radius: circle.radius(),
                        label_x,
                        label_y,
                        label: name.to_string(),
                    }
                })
            })
            .collect();
        VennShapeParams {
            circles,
            ..Default::default()
        }
    })
}

/// Canonical n-set ellipse Venn diagram (`n ∈ {1..=5}`), per-set outlines as
/// polygons plus the ellipse parameters. See `venn_polygon_result` for the
/// metric caveats.
#[wasm_bindgen]
pub fn generate_venn_polygons_ellipses(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    venn_polygon_result::<Ellipse, _>(n, n_vertices, complement, |layout, spec, anchors| {
        let ellipses = spec
            .set_names()
            .iter()
            .filter_map(|name| {
                layout.shape_for_set(name).map(|ellipse: &Ellipse| {
                    let cx = ellipse.center().x();
                    let cy = ellipse.center().y();
                    let (label_x, label_y) = anchors.get(name).copied().unwrap_or((cx, cy));
                    WasmEllipse {
                        x: cx,
                        y: cy,
                        semi_major: ellipse.semi_major(),
                        semi_minor: ellipse.semi_minor(),
                        rotation: ellipse.rotation(),
                        label_x,
                        label_y,
                        label: name.to_string(),
                    }
                })
            })
            .collect();
        VennShapeParams {
            ellipses,
            ..Default::default()
        }
    })
}

/// Canonical n-set square Venn diagram (`n ∈ {1, 2, 3}`), per-set outlines as
/// polygons plus the square parameters. See `venn_polygon_result` for the
/// metric caveats.
#[wasm_bindgen]
pub fn generate_venn_polygons_squares(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    venn_polygon_result::<Square, _>(n, n_vertices, complement, |layout, spec, anchors| {
        let squares = spec
            .set_names()
            .iter()
            .filter_map(|name| {
                layout.shape_for_set(name).map(|square: &Square| {
                    let cx = square.center().x();
                    let cy = square.center().y();
                    let (label_x, label_y) = anchors.get(name).copied().unwrap_or((cx, cy));
                    WasmSquare {
                        x: cx,
                        y: cy,
                        side: square.side(),
                        label_x,
                        label_y,
                        label: name.to_string(),
                    }
                })
            })
            .collect();
        VennShapeParams {
            squares,
            ..Default::default()
        }
    })
}

/// Canonical n-set rectangle Venn diagram (`n ∈ {1, 2, 3}`), per-set outlines
/// as polygons plus the rectangle parameters. See `venn_polygon_result` for
/// the metric caveats.
#[wasm_bindgen]
pub fn generate_venn_polygons_rectangles(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    venn_polygon_result::<Rectangle, _>(n, n_vertices, complement, |layout, spec, anchors| {
        let rectangles = spec
            .set_names()
            .iter()
            .filter_map(|name| {
                layout.shape_for_set(name).map(|rect: &Rectangle| {
                    let cx = rect.center().x();
                    let cy = rect.center().y();
                    let (label_x, label_y) = anchors.get(name).copied().unwrap_or((cx, cy));
                    WasmRectangle {
                        x: cx,
                        y: cy,
                        width: rect.width(),
                        height: rect.height(),
                        label_x,
                        label_y,
                        label: name.to_string(),
                    }
                })
            })
            .collect();
        VennShapeParams {
            rectangles,
            ..Default::default()
        }
    })
}

/// Canonical n-set oriented-rectangle Venn diagram (`n ∈ {1, 2, 3}`, φ = 0),
/// per-set outlines as polygons plus the rotated-rectangle parameters. See
/// `venn_polygon_result` for the metric caveats.
#[wasm_bindgen]
pub fn generate_venn_polygons_rotated_rectangles(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<PolygonResult, JsValue> {
    venn_polygon_result::<RotatedRectangle, _>(
        n,
        n_vertices,
        complement,
        |layout, spec, anchors| {
            let rotated_rectangles = spec
                .set_names()
                .iter()
                .filter_map(|name| {
                    layout.shape_for_set(name).map(|rect: &RotatedRectangle| {
                        let cx = rect.center().x();
                        let cy = rect.center().y();
                        let (label_x, label_y) = anchors.get(name).copied().unwrap_or((cx, cy));
                        WasmRotatedRectangle {
                            x: cx,
                            y: cy,
                            width: rect.width(),
                            height: rect.height(),
                            rotation: rect.rotation(),
                            label_x,
                            label_y,
                            label: name.to_string(),
                        }
                    })
                })
                .collect();
            VennShapeParams {
                rotated_rectangles,
                ..Default::default()
            }
        },
    )
}

/// Assemble a region-mode [`WasmRegionPolygons`] for the canonical Venn layout
/// of shape `S` and `n` sets. Region output carries no shape parameters, so
/// the body is fully shape-agnostic apart from constructing `VennDiagram::<S>`.
fn venn_region_result<S>(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue>
where
    S: eunoia::geometry::traits::DiagramShape + Polygonize + Copy + 'static,
{
    let mut venn = VennDiagram::<S>::new(n).map_err(|e| JsValue::from_str(&format!("{e}")))?;
    if let Some(c) = complement {
        venn = venn
            .complement(c)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?;
    }
    let (layout, diagram_spec) = venn.into_layout_and_spec();
    let diagnostics = extract_diagnostics(&layout)?;

    let (region_anchors_map, set_anchors_map, set_anchor_regions_map, shape_outlines_map) =
        compute_region_label_anchors(&layout, &diagram_spec);
    let region_polygons = layout.region_polygons(&diagram_spec, n_vertices);

    let mut wasm_regions = Vec::new();
    for (combination, pieces) in region_polygons.iter() {
        let combo_key = combination.to_string();
        let wasm_pieces: Vec<WasmRegionPiece> = pieces.iter().map(region_piece_to_wasm).collect();
        let (label_x, label_y) = region_anchors_map
            .get(&combo_key)
            .copied()
            .unwrap_or((0.0, 0.0));
        wasm_regions.push(WasmRegion {
            label_x,
            label_y,
            combination: combo_key,
            pieces: wasm_pieces,
        });
    }

    let target_areas: std::collections::HashMap<String, f64> = layout
        .requested()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let fitted_areas: std::collections::HashMap<String, f64> = layout
        .fitted()
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();

    Ok(WasmRegionPolygons {
        regions: wasm_regions,
        container: container_to_wasm(&layout),
        loss: layout.loss(),
        stress: diagnostics.stress,
        diag_error: diagnostics.diag_error,
        iterations: diagnostics.iterations,
        target_areas_json: serde_json::to_string(&target_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        fitted_areas_json: serde_json::to_string(&fitted_areas)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        region_error_json: diagnostics.region_error_json,
        residuals_json: diagnostics.residuals_json,
        set_anchors_json: serde_json::to_string(&set_anchors_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        set_anchor_regions_json: serde_json::to_string(&set_anchor_regions_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
        shape_outlines_json: serde_json::to_string(&shape_outlines_map)
            .map_err(|e| JsValue::from_str(&format!("{e}")))?,
    })
}

/// Canonical n-set circle Venn diagram (`n ∈ {1, 2, 3}`), decomposed into
/// per-region exclusive polygons.
#[wasm_bindgen]
pub fn generate_venn_regions_circles(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    venn_region_result::<Circle>(n, n_vertices, complement)
}

/// Canonical n-set ellipse Venn diagram (`n ∈ {1..=5}`), decomposed into
/// per-region exclusive polygons.
#[wasm_bindgen]
pub fn generate_venn_regions_ellipses(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    venn_region_result::<Ellipse>(n, n_vertices, complement)
}

/// Canonical n-set square Venn diagram (`n ∈ {1, 2, 3}`), decomposed into
/// per-region exclusive polygons.
#[wasm_bindgen]
pub fn generate_venn_regions_squares(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    venn_region_result::<Square>(n, n_vertices, complement)
}

/// Canonical n-set rectangle Venn diagram (`n ∈ {1, 2, 3}`), decomposed into
/// per-region exclusive polygons.
#[wasm_bindgen]
pub fn generate_venn_regions_rectangles(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    venn_region_result::<Rectangle>(n, n_vertices, complement)
}

/// Canonical n-set oriented-rectangle Venn diagram (`n ∈ {1, 2, 3}`, φ = 0),
/// decomposed into per-region exclusive polygons.
#[wasm_bindgen]
pub fn generate_venn_regions_rotated_rectangles(
    n: usize,
    n_vertices: usize,
    complement: Option<f64>,
) -> Result<WasmRegionPolygons, JsValue> {
    venn_region_result::<RotatedRectangle>(n, n_vertices, complement)
}

/// Strategy-driven label placement on already-decomposed region polygons
/// (no re-fit).
///
/// `polygons_json` is a JSON object keyed
/// by canonical combination string (use `""` for the complement region),
/// where each value is an array of pieces:
/// `{ "outer": [[x, y], ...], "holes": [[[x, y], ...], ...] }`.
///
/// `container_json` is the jointly-fitted complement container, when the
/// spec carried one — `{"x", "y", "width", "height"}` (centre + extents,
/// matching [`WasmRectangle`]). Pass `None` when no complement was fit.
///
/// `sizes_json` is `{ combination: [w, h] }`.
///
/// `strategy_json` is an optional JSON object — when `None`, the default
/// straight-leader / raycast strategy is used. The accepted shape is:
///
/// ```json
/// {
///   "leader": {
///     "type": "straight",
///     "placement": "Raycast" | "ForceDirected" | "Matched",
///     "margin": 5.0,
///     "iterations": 200
///   },
///   "precision": 0.01,
///   "tether": "Poi" | "Boundary",
///   "leaderGap": 0.0
/// }
/// ```
///
/// `leader` ties the edge type to its placement algorithm. `type` is
/// `"straight"` (omit `leader` entirely for the default) or `"elbow"`; for
/// straight leaders the `placement` selects the exterior solver — `"Raycast"`
/// (default), `"ForceDirected"`, or `"Matched"` (boundary-labeling: an
/// order-preserving, crossing-free slot ring). `margin` applies to all three
/// (the per-region proportional default kicks in when omitted). `iterations`
/// only affects `ForceDirected` (defaults to 200). `leaderGap` is the visible
/// gap (in the same coordinate
/// units as the label sizes) between the leader-line tip and the label's
/// bounding box; defaults to `0.0` (leader stops exactly at the box edge).
/// Negative values are clamped to `0.0`.
///
/// All three straight strategies refine their final exit directions to reduce
/// the rendered leader's distance through foreign regions, while preserving
/// label clearance and matched angular order. Enclosed regions can require
/// some traversal. Elbow leaders use their separate column placement.
///
/// Returns a JSON object mapping each placed region to `{ "anchor": [x, y],
/// "kind": "...", "tether"?: [x, y], "leaderEnd"?: [x, y],
/// "leaderWaypoints"?: [[x, y], ...] }`. Regions with degenerate input (no
/// POI, invalid label dimensions, etc.) are absent. `leaderEnd` is the point
/// on the label's bounding box where the leader line should terminate.
/// `leaderWaypoints` are the intermediate vertices of the leader polyline
/// between `tether` and `leaderEnd`; absent for straight leaders (draw
/// `tether → leaderEnd` directly) and populated by future elbow leaders.
#[wasm_bindgen]
pub fn place_region_labels(
    polygons_json: String,
    container_json: Option<String>,
    sizes_json: String,
    strategy_json: Option<String>,
) -> Result<String, JsValue> {
    use eunoia::geometry::primitives::Point;
    use eunoia::geometry::shapes::{Polygon, Rectangle};
    use eunoia::plotting::{
        ElbowOptions, ExteriorPolicy, LeaderStrategy, PlacementKind, PlacementStrategy,
        RegionPiece, RegionPolygons, TetherSource, classify_into_pieces, place_labels,
    };
    use eunoia::spec::Combination;

    #[derive(serde::Deserialize)]
    struct PieceJson {
        outer: Vec<[f64; 2]>,
        holes: Vec<Vec<[f64; 2]>>,
    }

    #[derive(serde::Deserialize)]
    struct ContainerJson {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    /// Leader strategy: the edge type plus the placement algorithm for it.
    /// Mirrors [`eunoia::plotting::LeaderStrategy`]. `type: "straight"`
    /// (default) uses `placement` to select the straight-edge exterior
    /// solver; `type: "elbow"` uses the column-based orthogonal-leader
    /// algorithm (`placement`/`iterations` are ignored).
    #[derive(serde::Deserialize, Default)]
    #[serde(default)]
    struct LeaderJson {
        /// Edge type: `"straight"` (default) or `"elbow"`.
        r#type: Option<String>,
        /// Placement algorithm for straight leaders: `"Raycast"` (default),
        /// `"ForceDirected"`, or `"Matched"`. Ignored for `"elbow"`.
        placement: Option<String>,
        /// Margin around the diagram (both edge types).
        margin: Option<f64>,
        /// Iteration cap for `ForceDirected`; ignored otherwise.
        iterations: Option<usize>,
        /// Minimum vertical centre-to-centre spacing between stacked elbow
        /// labels; ignored for straight leaders.
        #[serde(rename = "minGap")]
        min_gap: Option<f64>,
    }

    #[derive(serde::Deserialize, Default)]
    #[serde(default)]
    struct StrategyJson {
        /// Leader strategy. Absent → straight leaders with raycast placement.
        leader: Option<LeaderJson>,
        precision: Option<f64>,
        /// `"Poi"` (default) or `"Boundary"`; controls where the exterior
        /// leader tether attaches to the source region.
        tether: Option<String>,
        /// Visible gap between the leader tip and the label box edge; see
        /// [`eunoia::plotting::PlacementStrategy::leader_gap`].
        #[serde(rename = "leaderGap")]
        leader_gap: Option<f64>,
    }

    #[derive(serde::Serialize)]
    struct PlacementJson {
        anchor: [f64; 2],
        kind: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        tether: Option<[f64; 2]>,
        #[serde(skip_serializing_if = "Option::is_none", rename = "leaderEnd")]
        leader_end: Option<[f64; 2]>,
        /// Intermediate leader-polyline vertices between `tether` and
        /// `leaderEnd`. Empty (and omitted) for straight leaders.
        #[serde(skip_serializing_if = "Vec::is_empty", rename = "leaderWaypoints")]
        leader_waypoints: Vec<[f64; 2]>,
    }

    let regions_in: std::collections::HashMap<String, Vec<PieceJson>> =
        serde_json::from_str(&polygons_json)
            .map_err(|e| JsValue::from_str(&format!("invalid polygons_json: {e}")))?;
    let sizes: std::collections::HashMap<String, (f64, f64)> = serde_json::from_str(&sizes_json)
        .map_err(|e| JsValue::from_str(&format!("invalid sizes_json: {e}")))?;

    let container = container_json
        .as_deref()
        .map(|s| {
            serde_json::from_str::<ContainerJson>(s)
                .map_err(|e| JsValue::from_str(&format!("invalid container_json: {e}")))
        })
        .transpose()?
        .map(|c| Rectangle::new(Point::new(c.x, c.y), c.width, c.height));

    let strategy_in: StrategyJson = match strategy_json.as_deref() {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| JsValue::from_str(&format!("invalid strategy_json: {e}")))?,
        None => StrategyJson::default(),
    };

    let leader_in = strategy_in.leader.unwrap_or_default();
    let leader = match leader_in.r#type.as_deref() {
        None | Some("straight") => {
            let exterior = match leader_in.placement.as_deref() {
                None | Some("Raycast") => ExteriorPolicy::Raycast {
                    margin: leader_in.margin,
                },
                Some("Nearby") => ExteriorPolicy::Nearby {
                    margin: leader_in.margin,
                },
                Some("ForceDirected") => ExteriorPolicy::ForceDirected {
                    margin: leader_in.margin,
                    iterations: leader_in.iterations,
                },
                Some("Matched") => ExteriorPolicy::Matched {
                    margin: leader_in.margin,
                },
                Some(other) => {
                    return Err(JsValue::from_str(&format!(
                        "invalid strategy.leader.placement '{other}' (expected 'Raycast', 'Nearby', 'ForceDirected', or 'Matched')"
                    )));
                }
            };
            LeaderStrategy::Straight(exterior)
        }
        Some("elbow") => LeaderStrategy::Elbow(
            ElbowOptions::default()
                .margin(leader_in.margin)
                .min_gap(leader_in.min_gap),
        ),
        Some(other) => {
            return Err(JsValue::from_str(&format!(
                "invalid strategy.leader.type '{other}' (expected 'straight' or 'elbow')"
            )));
        }
    };
    let tether = match strategy_in.tether.as_deref() {
        None | Some("Poi") => TetherSource::Poi,
        Some("Boundary") => TetherSource::Boundary,
        Some(other) => {
            return Err(JsValue::from_str(&format!(
                "invalid strategy.tether '{other}' (expected 'Poi' or 'Boundary')"
            )));
        }
    };
    let strategy = PlacementStrategy::default()
        .leader(leader)
        .precision(strategy_in.precision.unwrap_or(0.01))
        .tether(tether)
        .leader_gap(strategy_in.leader_gap.unwrap_or(0.0));

    let to_polygon = |pts: Vec<[f64; 2]>| -> Polygon {
        Polygon::new(pts.into_iter().map(|p| Point::new(p[0], p[1])).collect())
    };

    let mut region_map: std::collections::HashMap<Combination, Vec<RegionPiece>> =
        std::collections::HashMap::with_capacity(regions_in.len());
    for (key, pieces_json) in regions_in {
        let combo: Combination = match key.parse() {
            Ok(c) => c,
            Err(_) => continue,
        };
        // `RegionPiece` is `#[non_exhaustive]` and must not be hand-built;
        // rebuild each piece through the public classifier (outer + holes as a
        // flat ring list), which re-derives the outer/holes pairing.
        let pieces: Vec<RegionPiece> = pieces_json
            .into_iter()
            .flat_map(|p| {
                let mut rings = vec![to_polygon(p.outer)];
                rings.extend(p.holes.into_iter().map(to_polygon));
                classify_into_pieces(rings)
            })
            .collect();
        region_map.insert(combo, pieces);
    }
    let regions = RegionPolygons::from_map(region_map);

    let placements = place_labels(&regions, &sizes, container.as_ref(), &strategy);

    let mut out: std::collections::HashMap<String, PlacementJson> =
        std::collections::HashMap::with_capacity(placements.len());
    for (key, p) in placements {
        let kind_str = match p.kind {
            PlacementKind::Interior => "Interior",
            PlacementKind::ExteriorRaycast => "ExteriorRaycast",
            PlacementKind::ExteriorNearby => "ExteriorNearby",
            PlacementKind::ExteriorForceDirected => "ExteriorForceDirected",
            PlacementKind::ExteriorElbow => "ExteriorElbow",
            PlacementKind::ExteriorMatched => "ExteriorMatched",
            PlacementKind::ExteriorSet => "ExteriorSet",
            // `PlacementKind` is `#[non_exhaustive]`; surface unknown future
            // kinds rather than failing to compile when one is added.
            _ => "Unknown",
        };
        out.insert(
            key,
            PlacementJson {
                anchor: [p.anchor.x(), p.anchor.y()],
                kind: kind_str,
                tether: p.tether.map(|t| [t.x(), t.y()]),
                leader_end: p.leader_end.map(|t| [t.x(), t.y()]),
                leader_waypoints: p.leader_waypoints.iter().map(|t| [t.x(), t.y()]).collect(),
            },
        );
    }

    serde_json::to_string(&out).map_err(|e| JsValue::from_str(&format!("{e}")))
}

/// Exterior **set**-label placement — one label per set, hugging that set's
/// own shape, with no leader line.
///
/// The sibling of [`place_region_labels`]. That one is keyed by region and
/// sends a label that doesn't fit out to the diagram exterior on a leader
/// line; this one is keyed by set and keeps the label at its shape's side,
/// rotating around the outline to the angle with the most free space.
///
/// `outlines_json` is `{ set: [[x, y], ...] }` — one closed ring per set,
/// exactly the `shapeOutlines` of a `plot_data` result. `sizes_json` is
/// `{ set: [w, h] }`. `container_json` is the jointly-fitted complement
/// container when the spec carried one (`{"x", "y", "width", "height"}`,
/// centre + extents, matching [`WasmRectangle`]); labels that fit inside it
/// are preferred over ones that spill out. Pass `None` otherwise.
///
/// `strategy_json` is optional — when `None`, the defaults apply. Shape:
///
/// ```json
/// {
///   "margin": 0.5,
///   "angularSteps": 180,
///   "obstacles": [{ "x": 0.0, "y": 0.0, "width": 0.4, "height": 0.2 }],
///   "precision": 0.01
/// }
/// ```
///
/// `margin` is the gap between the outline and the near edge of the label
/// box; omit it for a per-set default of half the label height.
/// `angularSteps` is the number of candidate angles swept around each shape
/// (default 180, i.e. 2° steps; values under 8 are clamped up).
/// `obstacles` are extra keep-out boxes (centre + full extents, the same
/// convention `place_glyphs` uses) — pass the measured region-label boxes
/// here so set labels avoid them.
///
/// For nested sets, the sweep favors keeping the inner label inside the
/// enclosing outline, clear of its boundary, while still outside its own shape.
/// Shape clearance remains best-effort when space is tight or the collision
/// guard moves a label.
///
/// Returns `{ set: { "anchor": [x, y], "kind": "ExteriorSet" } }`. Sets
/// missing from either input map, or carrying a non-finite / non-positive
/// size or a degenerate outline, are absent from the result. No `tether`,
/// `leaderEnd`, or `leaderWaypoints` are emitted: the label is adjacent to
/// its shape, so there is no leader to draw.
#[wasm_bindgen]
pub fn place_set_labels(
    outlines_json: String,
    container_json: Option<String>,
    sizes_json: String,
    strategy_json: Option<String>,
) -> Result<String, JsValue> {
    use eunoia::geometry::primitives::Point;
    use eunoia::geometry::shapes::{Polygon, Rectangle};
    use eunoia::plotting::{SetLabelStrategy, place_set_labels as core_place_set_labels};

    #[derive(serde::Deserialize)]
    struct ContainerJson {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    #[derive(serde::Deserialize)]
    struct RectJson {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    #[derive(serde::Deserialize, Default)]
    #[serde(default)]
    struct StrategyJson {
        margin: Option<f64>,
        #[serde(rename = "angularSteps")]
        angular_steps: Option<usize>,
        obstacles: Option<Vec<RectJson>>,
        precision: Option<f64>,
    }

    #[derive(serde::Serialize)]
    struct PlacementJson {
        anchor: [f64; 2],
        kind: &'static str,
    }

    let outlines_in: std::collections::HashMap<String, Vec<[f64; 2]>> =
        serde_json::from_str(&outlines_json)
            .map_err(|e| JsValue::from_str(&format!("invalid outlines_json: {e}")))?;
    let sizes: std::collections::HashMap<String, (f64, f64)> = serde_json::from_str(&sizes_json)
        .map_err(|e| JsValue::from_str(&format!("invalid sizes_json: {e}")))?;

    let container = container_json
        .as_deref()
        .map(|s| {
            serde_json::from_str::<ContainerJson>(s)
                .map_err(|e| JsValue::from_str(&format!("invalid container_json: {e}")))
        })
        .transpose()?
        .map(|c| Rectangle::new(Point::new(c.x, c.y), c.width, c.height));

    let strategy_in: StrategyJson = match strategy_json.as_deref() {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| JsValue::from_str(&format!("invalid strategy_json: {e}")))?,
        None => StrategyJson::default(),
    };

    let mut strategy = SetLabelStrategy::default()
        .margin(strategy_in.margin)
        .precision(strategy_in.precision.unwrap_or(0.01));
    if let Some(steps) = strategy_in.angular_steps {
        strategy = strategy.angular_steps(steps);
    }
    if let Some(obstacles) = strategy_in.obstacles {
        strategy = strategy.obstacles(
            obstacles
                .into_iter()
                .map(|r| Rectangle::new(Point::new(r.x, r.y), r.width, r.height))
                .collect(),
        );
    }

    let outlines: std::collections::HashMap<String, Polygon> = outlines_in
        .into_iter()
        .map(|(name, ring)| {
            (
                name,
                Polygon::new(ring.into_iter().map(|p| Point::new(p[0], p[1])).collect()),
            )
        })
        .collect();

    let placements = core_place_set_labels(&outlines, &sizes, container.as_ref(), &strategy);

    let out: std::collections::HashMap<String, PlacementJson> = placements
        .into_iter()
        .map(|(key, p)| {
            (
                key,
                PlacementJson {
                    anchor: [p.anchor.x(), p.anchor.y()],
                    kind: "ExteriorSet",
                },
            )
        })
        .collect();

    serde_json::to_string(&out).map_err(|e| JsValue::from_str(&format!("{e}")))
}

/// Bounding box of every placed label box.
///
/// `placements_json` is `{ [combination: string]: { anchor: [x, y], kind:
/// string, tether?: [x, y], leaderEnd?: [x, y] } }` — exactly the shape
/// returned by [`place_region_labels`]. `sizes_json` is `{ [combination: string]: [w,
/// h] }`.
///
/// Returns the JSON-encoded `{x, y, width, height}` of the union AABB
/// (centre + extents, matching [`WasmRectangle`]) or `null` when no
/// placement contributed (empty input, sizes missing, or every entry
/// invalid).
///
/// Useful in resize loops: the canvas extent for an Euler/Venn diagram
/// is `union(region_bbox, container?, placements_bbox)`. JS callers can
/// drive the size → place → measure → re-place fixed point in their
/// own loop using this helper.
#[wasm_bindgen]
pub fn placements_bbox(
    placements_json: String,
    sizes_json: String,
) -> Result<Option<String>, JsValue> {
    use eunoia::geometry::primitives::Point;
    use eunoia::plotting::{LabelPlacement, placements_bbox as core_placements_bbox};

    #[derive(serde::Deserialize)]
    struct PlacementJson {
        anchor: [f64; 2],
        #[serde(default)]
        #[allow(dead_code)] // tether is part of the public JSON shape but ignored here
        kind: Option<String>,
        #[serde(default)]
        #[allow(dead_code)]
        tether: Option<[f64; 2]>,
    }

    #[derive(serde::Serialize)]
    struct BboxJson {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    let placements_in: std::collections::HashMap<String, PlacementJson> =
        serde_json::from_str(&placements_json)
            .map_err(|e| JsValue::from_str(&format!("invalid placements_json: {e}")))?;
    let sizes: std::collections::HashMap<String, (f64, f64)> = serde_json::from_str(&sizes_json)
        .map_err(|e| JsValue::from_str(&format!("invalid sizes_json: {e}")))?;

    let placements: std::collections::HashMap<String, LabelPlacement> = placements_in
        .into_iter()
        .map(|(k, p)| {
            // The kind field doesn't affect bbox computation (only anchor +
            // size do), and `LabelPlacement` is `#[non_exhaustive]`, so use
            // the anchor-only `interior` constructor as the sentinel.
            let placement = LabelPlacement::interior(Point::new(p.anchor[0], p.anchor[1]));
            (k, placement)
        })
        .collect();

    let bbox = match core_placements_bbox(&placements, &sizes) {
        Some(r) => r,
        None => return Ok(None),
    };
    let payload = BboxJson {
        x: bbox.center().x(),
        y: bbox.center().y(),
        width: bbox.width(),
        height: bbox.height(),
    };
    serde_json::to_string(&payload)
        .map(Some)
        .map_err(|e| JsValue::from_str(&format!("{e}")))
}

fn glyph_obstacle_policy(value: Option<&str>) -> Result<eunoia::plotting::ObstaclePolicy, JsValue> {
    use eunoia::plotting::ObstaclePolicy;
    match value {
        None | Some("BestEffort") => Ok(ObstaclePolicy::BestEffort),
        Some("Strict") => Ok(ObstaclePolicy::Strict),
        Some(other) => Err(JsValue::from_str(&format!(
            "invalid options.obstaclePolicy '{other}' (expected 'BestEffort' or 'Strict')"
        ))),
    }
}

/// Glyph placement on already-decomposed region polygons (no re-fit):
/// equally-sized circular marks, one per data unit, packed inside each
/// region (eulerGlyphs-style).
///
/// `polygons_json` uses the same wire format as [`place_region_labels`]: a
/// JSON object keyed by canonical combination string (use `""` for the
/// complement region), where each value is an array of pieces
/// `{ "outer": [[x, y], ...], "holes": [[[x, y], ...], ...] }`.
///
/// `counts_json` is `{ combination: count }` with non-negative integer
/// counts. Regions with no matching count (or zero) are skipped; count keys
/// with no matching region are ignored.
///
/// `options_json` is an optional JSON object — when `None`, the defaults
/// (uniform arrangement, auto radius) are used. The accepted shape is:
///
/// ```json
/// {
///   "arrangement": "Uniform" | "Rectangular" | "LowDiscrepancy" | "Random",
///   "radius": 0.05,
///   "gap": 0.25,
///   "seed": 0,
///   "precision": 0.01,
///   "maxAttempts": 300,
///   "obstaclePolicy": "BestEffort" | "Strict",
///   "obstacles": [{ "x": 0.0, "y": 0.0, "width": 0.4, "height": 0.2 }]
/// }
/// ```
///
/// Omit `radius` for the auto mode: the largest radius at which every
/// region holds its full count, found by bisection. With an explicit
/// `radius`, overflowing regions place as many glyphs as fit and report the
/// shortfall. `gap` is extra breathing room as a fraction of the radius,
/// applied both between glyphs (minimum center-to-center distance is
/// `2r * (1 + gap)`) and against the region boundary (centers keep a
/// clearance of `r * (1 + gap)` to every ring). `seed` and `maxAttempts`
/// only affect the `"Random"` arrangement. `boundaryGap` overrides `gap`
/// for boundary and obstacle clearance without changing dot spacing.
///
/// `obstacles` are diagram-wide keep-out boxes (center + full extents, the
/// same shape as the container elsewhere in this API) that glyph centers
/// clear by `r * (1 + gap)` — typically the caller's measured label boxes,
/// since labels are painted over glyphs. The auto-radius shrinks to honor
/// them but not below half the radius it would have chosen without, so one
/// cramped region cannot shrink the whole diagram. Degenerate boxes are
/// ignored.
///
/// `obstaclePolicy` defaults to `"BestEffort"`, which permits overlap when
/// glyphs do not fit. `"Strict"` requires clearance and reports any shortfall
/// in `unplaced`, including in automatic mode. Both policies retain the
/// automatic radius floor of half the radius chosen without obstacles.
///
/// Returns a JSON object `{ "radius": r, "positions": { combination:
/// [[x, y], ...] }, "unplaced"?: { combination: count } }`. `unplaced` is
/// omitted when every glyph was placed.
#[wasm_bindgen]
pub fn place_region_glyphs(
    polygons_json: String,
    counts_json: String,
    options_json: Option<String>,
) -> Result<String, JsValue> {
    use eunoia::geometry::primitives::Point;
    use eunoia::geometry::shapes::{Polygon, Rectangle};
    use eunoia::plotting::{
        GlyphArrangement, GlyphOptions, RegionPiece, RegionPolygons, classify_into_pieces,
        place_glyphs,
    };
    use eunoia::spec::Combination;

    #[derive(serde::Deserialize)]
    struct PieceJson {
        outer: Vec<[f64; 2]>,
        holes: Vec<Vec<[f64; 2]>>,
    }

    /// Center + full extents, matching the container wire format.
    #[derive(serde::Deserialize)]
    struct RectJson {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    #[derive(serde::Deserialize, Default)]
    #[serde(default)]
    struct OptionsJson {
        /// `"Uniform"` (default), `"Rectangular"`, `"LowDiscrepancy"`, or `"Random"`.
        arrangement: Option<String>,
        /// Glyph radius; omit for the auto (feasibility-bisection) mode.
        radius: Option<f64>,
        gap: Option<f64>,
        #[serde(rename = "boundaryGap")]
        boundary_gap: Option<f64>,
        seed: Option<u64>,
        precision: Option<f64>,
        #[serde(rename = "maxAttempts")]
        max_attempts: Option<u32>,
        /// Keep-out boxes; degenerate ones are dropped by the core rather
        /// than rejected, so an empty label's `0 x 0` box is harmless.
        obstacles: Option<Vec<RectJson>>,
        #[serde(rename = "obstaclePolicy")]
        obstacle_policy: Option<String>,
    }

    #[derive(serde::Serialize)]
    struct GlyphsJson {
        radius: f64,
        positions: std::collections::BTreeMap<String, Vec<[f64; 2]>>,
        #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        unplaced: std::collections::BTreeMap<String, usize>,
    }

    let regions_in: std::collections::HashMap<String, Vec<PieceJson>> =
        serde_json::from_str(&polygons_json)
            .map_err(|e| JsValue::from_str(&format!("invalid polygons_json: {e}")))?;
    let counts: std::collections::HashMap<String, usize> = serde_json::from_str(&counts_json)
        .map_err(|e| JsValue::from_str(&format!("invalid counts_json: {e}")))?;

    let options_in: OptionsJson = match options_json.as_deref() {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| JsValue::from_str(&format!("invalid options_json: {e}")))?,
        None => OptionsJson::default(),
    };
    let arrangement = match options_in.arrangement.as_deref() {
        None | Some("Uniform") => GlyphArrangement::Uniform,
        Some("Rectangular") => GlyphArrangement::Rectangular,
        Some("LowDiscrepancy") => GlyphArrangement::LowDiscrepancy,
        Some("Random") => GlyphArrangement::Random,
        Some(other) => {
            return Err(JsValue::from_str(&format!(
                "invalid options.arrangement '{other}' (expected 'Uniform', 'Rectangular', 'LowDiscrepancy', or 'Random')"
            )));
        }
    };
    let mut options = GlyphOptions::default()
        .obstacle_policy(glyph_obstacle_policy(
            options_in.obstacle_policy.as_deref(),
        )?)
        .arrangement(arrangement)
        .radius(options_in.radius)
        .boundary_gap(options_in.boundary_gap);
    if let Some(gap) = options_in.gap {
        options = options.gap(gap);
    }
    if let Some(seed) = options_in.seed {
        options = options.seed(seed);
    }
    if let Some(precision) = options_in.precision {
        options = options.precision(precision);
    }
    if let Some(max_attempts) = options_in.max_attempts {
        options = options.max_attempts(max_attempts);
    }
    if let Some(obstacles) = options_in.obstacles {
        options = options.obstacles(
            obstacles
                .into_iter()
                .map(|r| Rectangle::new(Point::new(r.x, r.y), r.width, r.height)),
        );
    }

    let to_polygon = |pts: Vec<[f64; 2]>| -> Polygon {
        Polygon::new(pts.into_iter().map(|p| Point::new(p[0], p[1])).collect())
    };

    let mut region_map: std::collections::HashMap<Combination, Vec<RegionPiece>> =
        std::collections::HashMap::with_capacity(regions_in.len());
    for (key, pieces_json) in regions_in {
        let combo: Combination = match key.parse() {
            Ok(c) => c,
            Err(_) => continue,
        };
        // `RegionPiece` is `#[non_exhaustive]` and must not be hand-built;
        // rebuild each piece through the public classifier (outer + holes as a
        // flat ring list), which re-derives the outer/holes pairing.
        let pieces: Vec<RegionPiece> = pieces_json
            .into_iter()
            .flat_map(|p| {
                let mut rings = vec![to_polygon(p.outer)];
                rings.extend(p.holes.into_iter().map(to_polygon));
                classify_into_pieces(rings)
            })
            .collect();
        region_map.insert(combo, pieces);
    }
    let regions = RegionPolygons::from_map(region_map);

    let result = place_glyphs(&regions, &counts, &options);

    let payload = GlyphsJson {
        radius: result.radius,
        positions: result
            .positions
            .into_iter()
            .map(|(k, pts)| (k, pts.into_iter().map(|p| [p.x(), p.y()]).collect()))
            .collect(),
        unplaced: result.unplaced.into_iter().collect(),
    };
    serde_json::to_string(&payload).map_err(|e| JsValue::from_str(&format!("{e}")))
}

/// Pack per-item text boxes (member names) inside decomposed regions.
///
/// The rectangular-footprint sibling of [`place_region_glyphs`]: instead of a
/// count and a shared radius, the caller supplies the `w × h` box it measured
/// for every item and gets back one rectangle per item plus the single
/// diagram-wide `scale` those boxes were packed at. Re-render the text at
/// `fontSize * scale`.
///
/// `polygons_json` has the same shape as for `place_region_glyphs`:
/// `{ combination: [{ "outer": [[x, y], ...], "holes": [[[x, y], ...]] }] }`,
/// keyed by canonical combination string (`""` for the complement region).
///
/// `sizes_json` is `{ combination: [[w, h], ...] }`, **in the order the
/// caller wants the items placed** — the packer consumes each region's list
/// in order and stops at the first item that fits nowhere, so `boxes[key]` is
/// always a prefix of `sizes[key]`. Non-finite or negative extents are
/// clamped to zero rather than rejected (an empty name measures `0 × 0`).
///
/// `options_json` is optional:
/// `{ "arrangement": "Uniform" | "Rectangular" | "LowDiscrepancy" | "Random", "scale": 0.8, "minScale": 0.35,
/// "gap": 0.25, "seed": 0, "precision": 0.01, "maxAttempts": 300,
/// "obstaclePolicy": "BestEffort" | "Strict",
/// "obstacles": [{ "x": .., "y": .., "width": .., "height": .. }] }`.
/// Omit `scale` for the auto mode, which bisects for the largest factor in
/// `[minScale, 1.0]` at which every region holds all of its items — it only
/// ever shrinks, since the caller owns the reference font size. `gap` is a
/// fraction of the row height. `obstacles` and `obstaclePolicy` behave as in
/// `place_region_glyphs`: `"BestEffort"` (default) allows overlap;
/// `"Strict"` requires clearance and reports overflow in `unplaced` while
/// preserving the size floors, even in automatic mode.
/// Set `targetAspectRatio` to a positive width-to-height ratio (e.g. `1.0`)
/// to balance uniform rows at the selected scale. It is a preference after
/// maximizing the placed prefix; omitted, non-positive, or non-finite values
/// retain the first complete packing. Ignored for `"Random"`.
///
/// Returns `{ "scale": k, "boxes": { combination: [[cx, cy, w, h], ...] },
/// "unplaced"?: { combination: count } }`. `unplaced` is omitted when every
/// item was placed.
#[wasm_bindgen]
pub fn place_region_glyph_boxes(
    polygons_json: String,
    sizes_json: String,
    options_json: Option<String>,
) -> Result<String, JsValue> {
    use eunoia::geometry::primitives::Point;
    use eunoia::geometry::shapes::{Polygon, Rectangle};
    use eunoia::plotting::{
        GlyphArrangement, GlyphBoxOptions, RegionPiece, RegionPolygons, classify_into_pieces,
        place_glyph_boxes,
    };
    use eunoia::spec::Combination;

    #[derive(serde::Deserialize)]
    struct PieceJson {
        outer: Vec<[f64; 2]>,
        holes: Vec<Vec<[f64; 2]>>,
    }

    /// Center + full extents, matching the container wire format.
    #[derive(serde::Deserialize)]
    struct RectJson {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    #[derive(serde::Deserialize, Default)]
    #[serde(default)]
    struct OptionsJson {
        /// `"Uniform"` (default, row/shelf packing) or `"Random"`.
        arrangement: Option<String>,
        #[serde(rename = "targetAspectRatio")]
        target_aspect_ratio: Option<f64>,
        /// Diagram-wide box scale; omit for the auto (bisection) mode.
        scale: Option<f64>,
        #[serde(rename = "minScale")]
        min_scale: Option<f64>,
        gap: Option<f64>,
        seed: Option<u64>,
        precision: Option<f64>,
        #[serde(rename = "maxAttempts")]
        max_attempts: Option<u32>,
        obstacles: Option<Vec<RectJson>>,
        #[serde(rename = "obstaclePolicy")]
        obstacle_policy: Option<String>,
    }

    #[derive(serde::Serialize)]
    struct BoxesJson {
        scale: f64,
        /// `[cx, cy, w, h]` per item, mirroring `positions`' `[x, y]` pairs.
        boxes: std::collections::BTreeMap<String, Vec<[f64; 4]>>,
        #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        unplaced: std::collections::BTreeMap<String, usize>,
    }

    let regions_in: std::collections::HashMap<String, Vec<PieceJson>> =
        serde_json::from_str(&polygons_json)
            .map_err(|e| JsValue::from_str(&format!("invalid polygons_json: {e}")))?;
    let sizes: std::collections::HashMap<String, Vec<(f64, f64)>> =
        serde_json::from_str(&sizes_json)
            .map_err(|e| JsValue::from_str(&format!("invalid sizes_json: {e}")))?;

    let options_in: OptionsJson = match options_json.as_deref() {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| JsValue::from_str(&format!("invalid options_json: {e}")))?,
        None => OptionsJson::default(),
    };
    let arrangement = match options_in.arrangement.as_deref() {
        None | Some("Uniform") => GlyphArrangement::Uniform,
        Some("Rectangular") => GlyphArrangement::Rectangular,
        Some("LowDiscrepancy") => GlyphArrangement::LowDiscrepancy,
        Some("Random") => GlyphArrangement::Random,
        Some(other) => {
            return Err(JsValue::from_str(&format!(
                "invalid options.arrangement '{other}' (expected 'Uniform', 'Rectangular', 'LowDiscrepancy', or 'Random')"
            )));
        }
    };
    let mut options = GlyphBoxOptions::default()
        .obstacle_policy(glyph_obstacle_policy(
            options_in.obstacle_policy.as_deref(),
        )?)
        .arrangement(arrangement)
        .target_aspect_ratio(options_in.target_aspect_ratio)
        .scale(options_in.scale);
    if let Some(min_scale) = options_in.min_scale {
        options = options.min_scale(min_scale);
    }
    if let Some(gap) = options_in.gap {
        options = options.gap(gap);
    }
    if let Some(seed) = options_in.seed {
        options = options.seed(seed);
    }
    if let Some(precision) = options_in.precision {
        options = options.precision(precision);
    }
    if let Some(max_attempts) = options_in.max_attempts {
        options = options.max_attempts(max_attempts);
    }
    if let Some(obstacles) = options_in.obstacles {
        options = options.obstacles(
            obstacles
                .into_iter()
                .map(|r| Rectangle::new(Point::new(r.x, r.y), r.width, r.height)),
        );
    }

    let to_polygon = |pts: Vec<[f64; 2]>| -> Polygon {
        Polygon::new(pts.into_iter().map(|p| Point::new(p[0], p[1])).collect())
    };

    let mut region_map: std::collections::HashMap<Combination, Vec<RegionPiece>> =
        std::collections::HashMap::with_capacity(regions_in.len());
    for (key, pieces_json) in regions_in {
        let combo: Combination = match key.parse() {
            Ok(c) => c,
            Err(_) => continue,
        };
        // `RegionPiece` is `#[non_exhaustive]`; rebuild through the public
        // classifier, exactly as `place_region_glyphs` does.
        let pieces: Vec<RegionPiece> = pieces_json
            .into_iter()
            .flat_map(|p| {
                let mut rings = vec![to_polygon(p.outer)];
                rings.extend(p.holes.into_iter().map(to_polygon));
                classify_into_pieces(rings)
            })
            .collect();
        region_map.insert(combo, pieces);
    }
    let regions = RegionPolygons::from_map(region_map);

    let result = place_glyph_boxes(&regions, &sizes, &options);

    let payload = BoxesJson {
        scale: result.scale,
        boxes: result
            .boxes
            .into_iter()
            .map(|(k, rects)| {
                let quads = rects
                    .into_iter()
                    .map(|r| [r.center().x(), r.center().y(), r.width(), r.height()])
                    .collect();
                (k, quads)
            })
            .collect(),
        unplaced: result.unplaced.into_iter().collect(),
    };
    serde_json::to_string(&payload).map_err(|e| JsValue::from_str(&format!("{e}")))
}

// ---------------------------------------------------------------------------
// Trajectory recording (docs pipeline animation)
//
// `record_trajectory` re-runs a single deterministic fit attempt with the core
// `Fitter::fit_recording` diagnostics path and serializes the per-iteration
// optimizer trajectory (random init → MDS → final) to JSON for replay. It is
// intentionally NOT part of the high-level `euler()`/`venn()` API — the TS
// `@jolars/eunoia/trajectory` wrapper exposes it as an experimental entry
// point that powers the `fitter-pipeline` docs page.
// ---------------------------------------------------------------------------

/// Result of [`record_trajectory`]: a JSON string of recorded frames.
#[wasm_bindgen]
pub struct TrajectoryResult {
    frames_json: String,
}

#[wasm_bindgen]
impl TrajectoryResult {
    /// JSON array of frames in playback order. Each frame is
    /// `{ "stage": "init"|"mds"|"final", "iteration": u, "cost": f, "shapes": [...] }`,
    /// where each shape is a circle `{ "x", "y", "r", "label" }` or an ellipse
    /// `{ "x", "y", "a", "b", "phi", "label" }`.
    #[wasm_bindgen(getter)]
    pub fn frames_json(&self) -> String {
        self.frames_json.clone()
    }
}

fn trajectory_frames_json_circle(
    rec: &eunoia::fitter::recording::FitRecording<Circle>,
) -> serde_json::Value {
    let frames: Vec<serde_json::Value> = rec
        .frames
        .iter()
        .map(|f| {
            let shapes: Vec<serde_json::Value> = f
                .shapes
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    serde_json::json!({
                        "x": c.center().x(),
                        "y": c.center().y(),
                        "r": c.radius(),
                        "label": rec.set_names.get(i).cloned().unwrap_or_default(),
                    })
                })
                .collect();
            serde_json::json!({
                "stage": f.stage.as_str(),
                "iteration": f.iteration,
                "cost": f.cost,
                "shapes": shapes,
            })
        })
        .collect();
    serde_json::Value::Array(frames)
}

fn trajectory_frames_json_ellipse(
    rec: &eunoia::fitter::recording::FitRecording<Ellipse>,
) -> serde_json::Value {
    let frames: Vec<serde_json::Value> = rec
        .frames
        .iter()
        .map(|f| {
            let shapes: Vec<serde_json::Value> = f
                .shapes
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    serde_json::json!({
                        "x": e.center().x(),
                        "y": e.center().y(),
                        "a": e.semi_major(),
                        "b": e.semi_minor(),
                        "phi": e.rotation(),
                        "label": rec.set_names.get(i).cloned().unwrap_or_default(),
                    })
                })
                .collect();
            serde_json::json!({
                "stage": f.stage.as_str(),
                "iteration": f.iteration,
                "cost": f.cost,
                "shapes": shapes,
            })
        })
        .collect();
    serde_json::Value::Array(frames)
}

/// Record the per-iteration fitter trajectory (random init → MDS → final) for a
/// single deterministic attempt, for the docs pipeline animation.
///
/// `shape` must be `"circle"` or `"ellipse"`; `seed` makes the run reproducible
/// (a fresh seed re-rolls the random start). Returns the frames as JSON — see
/// [`TrajectoryResult::frames_json`].
#[wasm_bindgen]
pub fn record_trajectory(
    specs: Vec<DiagramSpec>,
    input_type: String,
    shape: String,
    seed: u64,
) -> Result<TrajectoryResult, JsValue> {
    use eunoia::fitter::Fitter;

    let diagram_spec = build_diagram_spec(&specs, &input_type, None)?;

    let frames_value = match shape.as_str() {
        "circle" => {
            let rec = Fitter::<Circle>::new(&diagram_spec)
                .seed(seed)
                .fit_recording()
                .map_err(|e| JsValue::from_str(&format!("{e}")))?;
            trajectory_frames_json_circle(&rec)
        }
        "ellipse" => {
            let rec = Fitter::<Ellipse>::new(&diagram_spec)
                .seed(seed)
                .fit_recording()
                .map_err(|e| JsValue::from_str(&format!("{e}")))?;
            trajectory_frames_json_ellipse(&rec)
        }
        other => {
            return Err(JsValue::from_str(&format!(
                "Unsupported shape '{other}' for trajectory; use 'circle' or 'ellipse'"
            )));
        }
    };

    let frames_json =
        serde_json::to_string(&frames_value).map_err(|e| JsValue::from_str(&format!("{e}")))?;
    Ok(TrajectoryResult { frames_json })
}
