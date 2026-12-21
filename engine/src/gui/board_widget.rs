//! Chessboard widget: draws the board and pieces, handles square clicks,
//! right clicks and drag-and-drop.
//!
//! Square indexing follows the engine: a1 = 0, b1 = 1, ..., h8 = 63. When the
//! board is not flipped, rank 8 is drawn at the top; when flipped, rank 1 is.

use eframe::egui;
use crate::board::{piece_color, piece_type, Position, PAWN, WHITE};

use crate::gui::pieces::PieceSet;

// ---------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------

/// Light square color (warm off-white).
const LIGHT_SQUARE: egui::Color32 = egui::Color32::from_rgb(234, 219, 200);
/// Dark square color (warm brown).
const DARK_SQUARE: egui::Color32 = egui::Color32::from_rgb(169, 122, 86);
/// Tint over the two squares of the last played move.
const LAST_MOVE_TINT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(206, 210, 92, 100);
/// Tint over the currently selected square.
const SELECTED_TINT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(90, 150, 230, 120);
/// Ring around the selected square.
const SELECTED_RING: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(96, 168, 255, 230);
/// Tint over the square a dragged piece came from.
const DRAG_ORIGIN_TINT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(96, 168, 255, 90);
/// Tint over the king square when it is in check.
const CHECK_TINT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(215, 55, 50, 130);
/// Glow drawn around a king in check.
const CHECK_GLOW: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(235, 70, 55, 95);
/// Marker on an empty legal target square.
const TARGET_DOT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(30, 30, 30, 110);
/// Ring around a legal target that is occupied (a capture).
const TARGET_RING: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(30, 30, 30, 120);
/// Dark outer frame around the board.
const FRAME_DARK: egui::Color32 = egui::Color32::from_rgb(78, 52, 34);
/// Light bevel just inside the frame.
const FRAME_LIGHT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(255, 255, 255, 36);
/// Arrow shaft for the current hint.
const HINT_ARROW: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(82, 156, 255, 190);
/// Arrow head for the current hint.
const HINT_ARROW_HEAD: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(82, 156, 255, 220);

// ---------------------------------------------------------------------------
// Public interface (shared contract, see docs/GUI.md)
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
pub struct BoardState {
    pub selected: Option<u8>,
    pub legal_targets: Vec<u8>,
    pub last_move: Option<(u8, u8)>,
    pub check_square: Option<u8>,
    pub flipped: bool,
    /// Arrow to draw for the current hint, if any.
    pub hint_move: Option<(u8, u8)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardResponse {
    None,
    Click(u8),
    RightClick(u8),
    /// A completed drag from one square to another.
    Drag { from: u8, to: u8 },
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// Side length of one square: the board is 8x8 squares fitted into the
/// smaller dimension of `board_rect`.
fn square_side(board_rect: egui::Rect) -> f32 {
    (board_rect.width().min(board_rect.height()) / 8.0).max(0.0)
}

/// Board coordinates of `sq` as (column, row) counted from the top-left of
/// the drawn board, honoring `flipped`.
fn grid_coords(sq: u8, flipped: bool) -> (u8, u8) {
    let file = sq & 7;
    let rank = sq >> 3;
    if flipped {
        (7 - file, rank)
    } else {
        (file, 7 - rank)
    }
}

/// Rectangle of one square inside the board area.
pub fn square_rect(board_rect: egui::Rect, sq: u8, flipped: bool) -> egui::Rect {
    if sq >= 64 {
        return egui::Rect::NOTHING;
    }
    let side = square_side(board_rect);
    let (col, row) = grid_coords(sq, flipped);
    let min = board_rect.min + egui::vec2(col as f32 * side, row as f32 * side);
    egui::Rect::from_min_size(min, egui::vec2(side, side))
}

/// Which square contains `pos`, if any.
pub fn square_at(board_rect: egui::Rect, pos: egui::Pos2, flipped: bool) -> Option<u8> {
    let side = square_side(board_rect);
    if side <= 0.0 || !side.is_finite() {
        return None;
    }
    let local = pos - board_rect.min;
    let span = side * 8.0;
    if !(0.0..span).contains(&local.x) || !(0.0..span).contains(&local.y) {
        return None;
    }
    let col = (local.x / side) as u8;
    let row = (local.y / side) as u8;
    let (file, rank) = if flipped {
        (7 - col, row)
    } else {
        (col, 7 - row)
    };
    Some(rank * 8 + file)
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

/// `color` with its RGB channels shifted by `delta` (clamped), used for the
/// subtle per-square gradient.
fn shade(color: egui::Color32, delta: i16) -> egui::Color32 {
    let adj = |c: u8| (c as i16 + delta).clamp(0, 255) as u8;
    egui::Color32::from_rgb(adj(color.r()), adj(color.g()), adj(color.b()))
}

/// How a legal target is marked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetMarker {
    /// Small dot: a quiet move.
    Dot,
    /// Ring: a capture.
    Ring,
}

/// True when `target` is the en-passant square for a capture available to
/// the side to move: empty, equal to `pos.ep`, with one of our pawns sitting
/// diagonally behind it.
fn is_en_passant_target(pos: &Position, target: u8) -> bool {
    if target >= 64 || pos.ep != target || pos.piece_at(target) != 0 {
        return false;
    }
    let us = pos.side_to_move();
    // The capturing pawn is one rank behind the target square.
    let behind = if us == WHITE {
        target.checked_sub(8)
    } else {
        target.checked_add(8)
    };
    let Some(behind) = behind.filter(|&sq| sq < 64) else {
        return false;
    };
    let file = target & 7;
    for df in [-1i8, 1] {
        let f = file as i8 + df;
        if !(0..8).contains(&f) {
            continue;
        }
        let sq = (behind & 0b1111_1000) | f as u8;
        let pc = pos.piece_at(sq);
        if pc != 0 && piece_type(pc) == PAWN && piece_color(pc) == us {
            return true;
        }
    }
    false
}

/// Ring for captures (including en passant, which lands on an empty square),
/// dot for quiet moves.
fn target_marker(pos: &Position, target: u8) -> TargetMarker {
    if target < 64 && (pos.piece_at(target) != 0 || is_en_passant_target(pos, target)) {
        TargetMarker::Ring
    } else {
        TargetMarker::Dot
    }
}

/// Cursor to show over the board: grabbing while dragging, a grab hand over
/// pieces of the side to move, a pointing hand over targets.
fn cursor_icon(
    dragging: bool,
    hovered: Option<u8>,
    pos: &Position,
    state: &BoardState,
) -> egui::CursorIcon {
    if dragging {
        return egui::CursorIcon::Grabbing;
    }
    let Some(sq) = hovered else {
        return egui::CursorIcon::Default;
    };
    let piece = pos.piece_at(sq);
    if piece != 0 && piece_color(piece) == pos.side_to_move() {
        egui::CursorIcon::Grab
    } else if state.selected == Some(sq) || state.legal_targets.contains(&sq) {
        egui::CursorIcon::PointingHand
    } else {
        egui::CursorIcon::Default
    }
}

/// Response for a released primary drag that started on `from`.
fn drag_response(from: Option<u8>, released_on: Option<u8>) -> BoardResponse {
    match (from, released_on) {
        // Released over a different square: a real drag.
        (Some(from), Some(to)) if to != from => BoardResponse::Drag { from, to },
        // Released back on the origin (or just a nudge): a click.
        (Some(from), Some(_)) => BoardResponse::Click(from),
        // Released outside the board or no tracked origin: nothing.
        _ => BoardResponse::None,
    }
}

/// Geometry of the hint arrow: (shaft start, shaft end, head triangle).
/// `None` when both ends coincide or the square size is degenerate.
fn arrow_geometry(
    from: egui::Pos2,
    to: egui::Pos2,
    side: f32,
) -> Option<(egui::Pos2, egui::Pos2, [egui::Pos2; 3])> {
    let delta = to - from;
    let len = delta.length();
    if !len.is_finite() || len < 1.0 || side <= 0.0 {
        return None;
    }
    let dir = delta / len;
    let head_len = (side * 0.34).min(len * 0.5);
    let head_half = (side * 0.16).min(len * 0.22);
    let base = to - dir * head_len;
    let shaft_end = to - dir * (head_len * 0.85);
    let normal = egui::vec2(-dir.y, dir.x);
    Some((
        from,
        shaft_end,
        [to, base + normal * head_half, base - normal * head_half],
    ))
}

// ---------------------------------------------------------------------------
// Painting
// ---------------------------------------------------------------------------

/// Paints one board square with a subtle vertical gradient.
fn paint_square(painter: &egui::Painter, rect: egui::Rect, base: egui::Color32) {
    let top = shade(base, 7);
    let bottom = shade(base, -7);
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.right_bottom(), bottom);
    mesh.colored_vertex(rect.left_bottom(), bottom);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(egui::Shape::mesh(mesh));
}

/// Soft red glow around a king in check.
fn paint_check_glow(painter: &egui::Painter, rect: egui::Rect, side: f32) {
    let center = rect.center();
    // Un-premultiply once: Color32 stores premultiplied channels.
    let [r, g, b, base_alpha] = CHECK_GLOW.to_srgba_unmultiplied();
    for i in 0..4 {
        let t = i as f32 / 3.0;
        let radius = side * (0.30 + 0.17 * t);
        let alpha = (base_alpha as f32 * (1.0 - t * 0.7)) as u8;
        let color = egui::Color32::from_rgba_unmultiplied(r, g, b, alpha);
        painter.circle_stroke(center, radius, egui::Stroke::new(side * 0.07, color));
    }
}

/// Coordinate label with a faint shadow so it reads on both square colors.
fn paint_coord(
    painter: &egui::Painter,
    pos: egui::Pos2,
    align: egui::Align2,
    text: char,
    font: &egui::FontId,
    color: egui::Color32,
) {
    painter.text(
        pos + egui::vec2(0.5, 0.75),
        align,
        text,
        font.clone(),
        egui::Color32::from_black_alpha(80),
    );
    painter.text(pos, align, text, font.clone(), color);
}

// ---------------------------------------------------------------------------
// Widget
// ---------------------------------------------------------------------------

/// Draws the board and returns the interaction response.
pub fn show_board(
    ui: &mut egui::Ui,
    pos: &Position,
    state: &BoardState,
    pieces: &PieceSet,
    size: f32,
) -> BoardResponse {
    let (board_rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    // Explicit, stable id: auto ids shift when the surrounding UI changes
    // (e.g. the move list growing), which silently loses clicks.
    let id = egui::Id::new("pawnstorm_chessboard");
    let response = ui.interact(board_rect, id, egui::Sense::click_and_drag());
    let painter = ui.painter_at(board_rect);
    let side = square_side(board_rect);

    // -- drag bookkeeping ---------------------------------------------------
    // Responses are rebuilt every frame, so the square a press started on is
    // kept in egui's memory until the button is released.
    let drag_id = id.with("drag_from");
    let mut drag_from: Option<u8> = ui.ctx().data(|d| d.get_temp::<u8>(drag_id));
    if ui.input(|i| i.pointer.primary_pressed()) && response.is_pointer_button_down_on() {
        drag_from = response
            .interact_pointer_pos()
            .and_then(|p| square_at(board_rect, p, state.flipped))
            .filter(|&sq| pos.piece_at(sq) != 0);
        if let Some(sq) = drag_from {
            ui.ctx().data_mut(|d| {
                d.insert_temp(drag_id, sq);
            });
        } else {
            ui.ctx().data_mut(|d| {
                d.remove_temp::<u8>(drag_id);
            });
        }
    }
    let dragging = response.dragged() && drag_from.is_some();
    let pointer_pos = response
        .interact_pointer_pos()
        .or_else(|| ui.input(|i| i.pointer.interact_pos()));
    let drag_over = if dragging {
        pointer_pos.and_then(|p| square_at(board_rect, p, state.flipped))
    } else {
        None
    };

    // Hover feedback: grab over movable pieces, pointing hand over targets.
    let hovered = response
        .hover_pos()
        .and_then(|p| square_at(board_rect, p, state.flipped));
    ui.ctx()
        .set_cursor_icon(cursor_icon(response.dragged(), hovered, pos, state));

    // -- squares, highlights and coordinates --------------------------------
    for sq in 0..64u8 {
        let rect = square_rect(board_rect, sq, state.flipped);
        let light = ((sq & 7) + (sq >> 3)) % 2 == 1;
        paint_square(&painter, rect, if light { LIGHT_SQUARE } else { DARK_SQUARE });

        if let Some((from, to)) = state.last_move {
            if sq == from || sq == to {
                painter.rect_filled(rect, 0.0, LAST_MOVE_TINT);
            }
        }
        if dragging && drag_from == Some(sq) {
            painter.rect_filled(rect, 0.0, DRAG_ORIGIN_TINT);
        }
        if state.selected == Some(sq) {
            painter.rect_filled(rect, 0.0, SELECTED_TINT);
            painter.rect_stroke(
                rect.shrink((side * 0.035).max(1.0)),
                2.0,
                egui::Stroke::new((side * 0.045).max(2.0), SELECTED_RING),
                egui::StrokeKind::Inside,
            );
        }
        if state.check_square == Some(sq) {
            painter.rect_filled(rect, 0.0, CHECK_TINT);
        }
        if let Some(to) = drag_over {
            if to == sq && drag_from != Some(sq) && state.legal_targets.contains(&to) {
                painter.rect_stroke(
                    rect.shrink((side * 0.08).max(2.0)),
                    3.0,
                    egui::Stroke::new((side * 0.04).max(2.0), SELECTED_RING),
                    egui::StrokeKind::Inside,
                );
            }
        }

        // Coordinates along the left and bottom edges of the drawn board.
        let (col, row) = grid_coords(sq, state.flipped);
        let label_font = egui::FontId::proportional((side * 0.19).max(1.0));
        let label_color = if light { DARK_SQUARE } else { LIGHT_SQUARE };
        if row == 7 {
            paint_coord(
                &painter,
                rect.right_bottom() - egui::vec2(side * 0.07, side * 0.05),
                egui::Align2::RIGHT_BOTTOM,
                (b'a' + (sq & 7)) as char,
                &label_font,
                label_color,
            );
        }
        if col == 0 {
            paint_coord(
                &painter,
                rect.left_top() + egui::vec2(side * 0.07, side * 0.05),
                egui::Align2::LEFT_TOP,
                (b'1' + (sq >> 3)) as char,
                &label_font,
                label_color,
            );
        }
    }

    // Glow after the squares so neighbouring squares do not paint over it.
    if let Some(sq) = state.check_square {
        if sq < 64 {
            paint_check_glow(&painter, square_rect(board_rect, sq, state.flipped), side);
        }
    }

    // Crisp frame: dark wood with a light inner bevel.
    let board_area = egui::Rect::from_min_size(board_rect.min, egui::vec2(side * 8.0, side * 8.0));
    let frame_width = (side * 0.045).clamp(2.0, 4.0);
    painter.rect_stroke(
        board_area,
        2.0,
        egui::Stroke::new(frame_width, FRAME_DARK),
        egui::StrokeKind::Inside,
    );
    painter.rect_stroke(
        board_area.shrink(frame_width),
        1.0,
        egui::Stroke::new(1.0, FRAME_LIGHT),
        egui::StrokeKind::Inside,
    );

    // -- pieces -------------------------------------------------------------
    for sq in 0..64u8 {
        let piece = pos.piece_at(sq);
        // While dragging, the piece follows the pointer instead.
        if piece != 0 && !(dragging && drag_from == Some(sq)) {
            let rect = square_rect(board_rect, sq, state.flipped);
            pieces.draw_piece(&painter, rect.center(), side, piece);
        }
    }

    // -- legal move markers -------------------------------------------------
    for &target in &state.legal_targets {
        if target >= 64 {
            continue;
        }
        let rect = square_rect(board_rect, target, state.flipped);
        match target_marker(pos, target) {
            TargetMarker::Ring => {
                painter.circle_stroke(
                    rect.center(),
                    side * 0.42,
                    egui::Stroke::new((side * 0.06).max(1.5), TARGET_RING),
                );
            }
            TargetMarker::Dot => {
                painter.circle_filled(rect.center(), side * 0.14, TARGET_DOT);
            }
        }
    }

    // -- hint arrow (on top of pieces) --------------------------------------
    if let Some((from, to)) = state.hint_move {
        if from < 64 && to < 64 {
            let a = square_rect(board_rect, from, state.flipped).center();
            let b = square_rect(board_rect, to, state.flipped).center();
            if let Some((start, shaft_end, head)) = arrow_geometry(a, b, side) {
                painter.line_segment(
                    [start, shaft_end],
                    egui::Stroke::new((side * 0.09).max(2.0), HINT_ARROW),
                );
                painter.add(egui::Shape::convex_polygon(
                    head.to_vec(),
                    HINT_ARROW_HEAD,
                    egui::Stroke::NONE,
                ));
            }
        }
    }

    // -- dragged piece ghost ------------------------------------------------
    if dragging {
        if let (Some(from), Some(pointer)) = (drag_from, pointer_pos) {
            let piece = pos.piece_at(from);
            if piece != 0 {
                pieces.draw_piece_ghost(&painter, pointer, side, piece);
            }
        }
    }

    // -- response -----------------------------------------------------------
    if response.drag_stopped() {
        let released_on = pointer_pos.and_then(|p| square_at(board_rect, p, state.flipped));
        ui.ctx().data_mut(|d| {
            d.remove_temp::<u8>(drag_id);
        });
        return drag_response(drag_from, released_on);
    }
    if response.clicked() {
        ui.ctx().data_mut(|d| {
            d.remove_temp::<u8>(drag_id);
        });
        if let Some(pointer) = response.interact_pointer_pos() {
            if let Some(sq) = square_at(board_rect, pointer, state.flipped) {
                return BoardResponse::Click(sq);
            }
        }
    }
    if response.secondary_clicked() {
        if let Some(pointer) = response.interact_pointer_pos() {
            if let Some(sq) = square_at(board_rect, pointer, state.flipped) {
                return BoardResponse::RightClick(sq);
            }
        }
    }
    BoardResponse::None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board() -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(400.0, 400.0))
    }

    fn assert_pos_eq(a: egui::Pos2, b: egui::Pos2) {
        assert!((a - b).length() < 1e-4, "{a:?} != {b:?}");
    }

    fn raw_input() -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 800.0),
            )),
            ..Default::default()
        }
    }

    fn primary_button(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        }
    }

    /// Lays the board out once and returns its rect.
    fn measure_board(ctx: &egui::Context, pos: &Position, pieces: &PieceSet) -> egui::Rect {
        let state = BoardState::default();
        let mut board_rect = egui::Rect::NOTHING;
        let mut output = ctx.run_ui(raw_input(), |ui| {
            let _ = show_board(ui, pos, &state, pieces, 700.0);
            board_rect = ui.min_rect();
        });
        output.textures_delta.clear();
        board_rect
    }

    #[test]
    fn simulated_click_returns_the_clicked_square() {
        let ctx = egui::Context::default();
        let pos = Position::startpos();
        let state = BoardState::default();
        let pieces = crate::gui::pieces::PieceSet::new(&ctx);
        let board_rect = measure_board(&ctx, &pos, &pieces);
        assert!(board_rect.width() > 0.0);

        let side = board_rect.width().min(board_rect.height()) / 8.0;
        // e2 (square 12): file 4, rank 1 -> column 4, row 6 from the top.
        let click = board_rect.min + egui::vec2(4.5 * side, 6.5 * side);

        // Pass 2: press on the square (egui detects a click on release).
        let mut input = raw_input();
        input.events = vec![egui::Event::PointerMoved(click), primary_button(click, true)];
        let mut result = BoardResponse::None;
        let mut output = ctx.run_ui(input, |ui| {
            result = show_board(ui, &pos, &state, &pieces, 700.0);
        });
        output.textures_delta.clear();

        // Pass 3: release over the same square.
        let mut input = raw_input();
        input.events = vec![primary_button(click, false)];
        let mut output = ctx.run_ui(input, |ui| {
            result = show_board(ui, &pos, &state, &pieces, 700.0);
        });
        output.textures_delta.clear();
        assert_eq!(result, BoardResponse::Click(12));
    }

    #[test]
    fn simulated_drag_returns_drag_between_squares() {
        let ctx = egui::Context::default();
        let pos = Position::startpos();
        let state = BoardState::default();
        let pieces = crate::gui::pieces::PieceSet::new(&ctx);
        let board_rect = measure_board(&ctx, &pos, &pieces);
        let side = board_rect.width().min(board_rect.height()) / 8.0;

        let e2 = board_rect.min + egui::vec2(4.5 * side, 6.5 * side);
        let e4 = board_rect.min + egui::vec2(4.5 * side, 4.5 * side);

        // Press on e2.
        let mut input = raw_input();
        input.events = vec![egui::Event::PointerMoved(e2), primary_button(e2, true)];
        let mut result = BoardResponse::None;
        let mut output = ctx.run_ui(input, |ui| {
            result = show_board(ui, &pos, &state, &pieces, 700.0);
        });
        output.textures_delta.clear();
        assert_eq!(result, BoardResponse::None);

        // Move to e4: far enough to start a drag.
        let mut input = raw_input();
        input.events = vec![egui::Event::PointerMoved(e4)];
        let mut output = ctx.run_ui(input, |ui| {
            result = show_board(ui, &pos, &state, &pieces, 700.0);
        });
        output.textures_delta.clear();
        assert_eq!(result, BoardResponse::None);

        // Release over e4.
        let mut input = raw_input();
        input.events = vec![primary_button(e4, false)];
        let mut output = ctx.run_ui(input, |ui| {
            result = show_board(ui, &pos, &state, &pieces, 700.0);
        });
        output.textures_delta.clear();
        assert_eq!(result, BoardResponse::Drag { from: 12, to: 28 });
    }

    #[test]
    fn simulated_right_click_returns_right_click() {
        let ctx = egui::Context::default();
        let pos = Position::startpos();
        let state = BoardState::default();
        let pieces = crate::gui::pieces::PieceSet::new(&ctx);
        let board_rect = measure_board(&ctx, &pos, &pieces);
        let side = board_rect.width().min(board_rect.height()) / 8.0;
        let e2 = board_rect.min + egui::vec2(4.5 * side, 6.5 * side);

        let secondary = |pressed| egui::Event::PointerButton {
            pos: e2,
            button: egui::PointerButton::Secondary,
            pressed,
            modifiers: Default::default(),
        };
        for events in [vec![egui::Event::PointerMoved(e2), secondary(true)], vec![secondary(false)]] {
            let mut input = raw_input();
            input.events = events;
            let mut result = BoardResponse::None;
            let mut output = ctx.run_ui(input, |ui| {
                result = show_board(ui, &pos, &state, &pieces, 700.0);
            });
            output.textures_delta.clear();
            if result != BoardResponse::None {
                assert_eq!(result, BoardResponse::RightClick(12));
                return;
            }
        }
        panic!("secondary click was never reported");
    }

    #[test]
    fn square_side_is_one_eighth() {
        let rect = square_rect(board(), 27, false);
        assert!((rect.width() - 50.0).abs() < 1e-4);
        assert!((rect.height() - 50.0).abs() < 1e-4);
    }

    #[test]
    fn non_square_board_uses_smaller_dimension() {
        let wide = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 400.0));
        let rect = square_rect(wide, 0, false);
        assert!((rect.width() - 50.0).abs() < 1e-4);
        assert!((rect.height() - 50.0).abs() < 1e-4);
    }

    #[test]
    fn a1_bottom_left_h8_top_right_unflipped() {
        let b = board();
        assert_pos_eq(square_rect(b, 0, false).min, egui::pos2(10.0, 370.0));
        assert_pos_eq(square_rect(b, 63, false).min, egui::pos2(360.0, 20.0));
    }

    #[test]
    fn flipped_swaps_corners() {
        let b = board();
        // Black's view: a1 is top-right, h8 is bottom-left.
        assert_pos_eq(square_rect(b, 0, true).min, egui::pos2(360.0, 20.0));
        assert_pos_eq(square_rect(b, 63, true).min, egui::pos2(10.0, 370.0));
    }

    #[test]
    fn e4_is_column_4_row_4_unflipped() {
        // e4 = rank 3, file 4 -> 4th column from the left, 4th row from the top.
        let rect = square_rect(board(), 28, false);
        assert_pos_eq(rect.min, egui::pos2(10.0 + 4.0 * 50.0, 20.0 + 4.0 * 50.0));
    }

    #[test]
    fn e5_is_row_3_unflipped() {
        // e5 = rank 4, file 4 -> 4th column, 3rd row from the top.
        let rect = square_rect(board(), 36, false);
        assert_pos_eq(rect.min, egui::pos2(10.0 + 4.0 * 50.0, 20.0 + 3.0 * 50.0));
    }

    #[test]
    fn out_of_range_square_has_no_rect() {
        assert_eq!(square_rect(board(), 64, false), egui::Rect::NOTHING);
        assert_eq!(square_rect(board(), u8::MAX, true), egui::Rect::NOTHING);
    }

    #[test]
    fn square_at_roundtrips_all_squares() {
        let b = board();
        for flipped in [false, true] {
            for sq in 0..64u8 {
                let center = square_rect(b, sq, flipped).center();
                assert_eq!(
                    square_at(b, center, flipped),
                    Some(sq),
                    "square {sq}, flipped {flipped}"
                );
            }
        }
    }

    #[test]
    fn square_at_outside_is_none() {
        let b = board();
        assert_eq!(square_at(b, egui::pos2(9.0, 100.0), false), None);
        assert_eq!(square_at(b, egui::pos2(100.0, 19.0), false), None);
        assert_eq!(square_at(b, egui::pos2(411.0, 100.0), false), None);
        assert_eq!(square_at(b, egui::pos2(100.0, 421.0), false), None);
    }

    #[test]
    fn square_at_ignores_area_outside_board_when_rect_is_not_square() {
        let wide = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 400.0));
        // Inside the allocated rect but beyond the 8x8 squares.
        assert_eq!(square_at(wide, egui::pos2(500.0, 100.0), false), None);
        // Inside the square area: column 2, row 2 from the top -> c6.
        assert_eq!(square_at(wide, egui::pos2(100.0, 100.0), false), Some(42));
    }

    #[test]
    fn square_at_edges() {
        let b = board();
        // Just inside the bottom-right corner is h1 (file 7, rank 0).
        let inside = b.min + egui::vec2(400.0 - 0.01, 400.0 - 0.01);
        assert_eq!(square_at(b, inside, false), Some(7));
        // Exactly on the right edge is outside.
        assert_eq!(square_at(b, b.min + egui::vec2(400.0, 399.0), false), None);
    }

    #[test]
    fn drag_release_semantics() {
        // Different square: a drag.
        assert_eq!(
            drag_response(Some(12), Some(28)),
            BoardResponse::Drag { from: 12, to: 28 }
        );
        // Back on the origin: treated as a click.
        assert_eq!(drag_response(Some(12), Some(12)), BoardResponse::Click(12));
        // Released off the board: aborted.
        assert_eq!(drag_response(Some(12), None), BoardResponse::None);
        // No tracked origin (drag started on an empty square).
        assert_eq!(drag_response(None, Some(28)), BoardResponse::None);
    }

    #[test]
    fn en_passant_target_detected_for_both_colors() {
        // After 1.e4 a6 2.e5 d5: white pawn e5, black pawn d5, ep square d6.
        let white = Position::from_fen(
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        )
        .expect("valid fen");
        assert_eq!(white.ep, 43); // d6
        assert!(is_en_passant_target(&white, 43));
        // The black pawn on d5 is not the ep square.
        assert!(!is_en_passant_target(&white, 35));
        // A random empty square is not it either.
        assert!(!is_en_passant_target(&white, 28));

        // Same idea with black to move: white pawn e4, black pawn d4, ep e3.
        let black = Position::from_fen(
            "rnbqkbnr/pppp1ppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2",
        )
        .expect("valid fen");
        assert_eq!(black.ep, 20); // e3
        assert!(is_en_passant_target(&black, 20));
    }

    #[test]
    fn ep_target_is_marked_with_a_ring() {
        let pos = Position::from_fen(
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        )
        .expect("valid fen");
        // En passant lands on an empty square but still gets a capture ring.
        assert_eq!(target_marker(&pos, 43), TargetMarker::Ring);
        // A quiet empty square gets a dot.
        assert_eq!(target_marker(&pos, 44), TargetMarker::Dot);
        // An occupied square gets a ring.
        assert_eq!(target_marker(&pos, 35), TargetMarker::Ring);
    }

    #[test]
    fn cursor_reflects_pieces_targets_and_drag() {
        let pos = Position::startpos();
        let mut state = BoardState::default();
        // e2 holds a white pawn and white is to move.
        assert_eq!(
            cursor_icon(false, Some(12), &pos, &state),
            egui::CursorIcon::Grab
        );
        // e7 holds a black pawn: not movable.
        assert_eq!(
            cursor_icon(false, Some(52), &pos, &state),
            egui::CursorIcon::Default
        );
        // A legal target gets a pointing hand.
        state.legal_targets = vec![28];
        assert_eq!(
            cursor_icon(false, Some(28), &pos, &state),
            egui::CursorIcon::PointingHand
        );
        // While dragging the cursor is grabbing.
        assert_eq!(
            cursor_icon(true, Some(12), &pos, &state),
            egui::CursorIcon::Grabbing
        );
        assert_eq!(
            cursor_icon(false, None, &pos, &state),
            egui::CursorIcon::Default
        );
    }

    #[test]
    fn hint_arrow_geometry_points_at_target() {
        let from = egui::pos2(100.0, 100.0);
        let to = egui::pos2(100.0, 200.0);
        let (start, shaft_end, head) = arrow_geometry(from, to, 50.0).expect("arrow");
        assert_pos_eq(start, from);
        // The head tip is exactly on the target center.
        assert_pos_eq(head[0], to);
        // Shaft stops before the head, starting at the origin.
        assert!(shaft_end.y > from.y && shaft_end.y < to.y);
        // Head base is behind the tip and symmetric around the shaft.
        assert!(head[1].y < to.y && head[2].y < to.y);
        assert!(((head[1].x - to.x).abs() - (head[2].x - to.x).abs()).abs() < 1e-4);
    }

    #[test]
    fn hint_arrow_needs_two_distinct_points() {
        let p = egui::pos2(10.0, 20.0);
        assert_eq!(arrow_geometry(p, p, 50.0), None);
        assert_eq!(arrow_geometry(p, egui::pos2(10.0, 20.5), 50.0), None);
    }

    #[test]
    fn shade_clamps_channels() {
        let base = egui::Color32::from_rgb(10, 120, 250);
        let lighter = shade(base, 20);
        assert_eq!((lighter.r(), lighter.g(), lighter.b()), (30, 140, 255));
        let darker = shade(base, -20);
        assert_eq!((darker.r(), darker.g(), darker.b()), (0, 100, 230));
    }
}
