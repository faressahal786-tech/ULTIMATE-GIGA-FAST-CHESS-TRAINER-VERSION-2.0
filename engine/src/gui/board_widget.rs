//! Chessboard widget: draws the board and pieces, handles square clicks.
//!
//! Square indexing follows the engine: a1 = 0, b1 = 1, ..., h8 = 63. When the
//! board is not flipped, rank 8 is drawn at the top; when flipped, rank 1 is.

use eframe::egui;
use crate::board::Position;

use crate::gui::pieces::PieceSet;

/// Light square color (warm off-white).
const LIGHT_SQUARE: egui::Color32 = egui::Color32::from_rgb(234, 219, 200);
/// Dark square color (warm brown).
const DARK_SQUARE: egui::Color32 = egui::Color32::from_rgb(169, 122, 86);
/// Tint over the two squares of the last played move.
const LAST_MOVE_TINT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(206, 210, 92, 100);
/// Tint over the currently selected square.
const SELECTED_TINT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(90, 150, 230, 120);
/// Tint over the king square when it is in check.
const CHECK_TINT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(215, 55, 50, 150);
/// Marker on an empty legal target square.
const TARGET_DOT: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(30, 30, 30, 110);
/// Ring around a legal target that is occupied (a capture).
const TARGET_RING: egui::Color32 = egui::Color32::from_rgba_unmultiplied_const(30, 30, 30, 120);

#[derive(Default, Clone)]
pub struct BoardState {
    pub selected: Option<u8>,
    pub legal_targets: Vec<u8>,
    pub last_move: Option<(u8, u8)>,
    pub check_square: Option<u8>,
    pub flipped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoardResponse {
    None,
    Click(u8),
}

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

/// Draws the board and returns the click response.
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
    let response = ui.interact(
        board_rect,
        egui::Id::new("pawnstorm_chessboard"),
        egui::Sense::click(),
    );
    let painter = ui.painter_at(board_rect);
    let side = square_side(board_rect);

    // Squares, highlights and coordinates.
    for sq in 0..64u8 {
        let rect = square_rect(board_rect, sq, state.flipped);
        let light = ((sq & 7) + (sq >> 3)) % 2 == 1;
        painter.rect_filled(rect, 0.0, if light { LIGHT_SQUARE } else { DARK_SQUARE });

        if let Some((from, to)) = state.last_move {
            if sq == from || sq == to {
                painter.rect_filled(rect, 0.0, LAST_MOVE_TINT);
            }
        }
        if state.selected == Some(sq) {
            painter.rect_filled(rect, 0.0, SELECTED_TINT);
        }
        if state.check_square == Some(sq) {
            painter.rect_filled(rect, 0.0, CHECK_TINT);
        }

        // Coordinates along the left and bottom edges of the drawn board.
        let (col, row) = grid_coords(sq, state.flipped);
        let label_font = egui::FontId::proportional((side * 0.2).max(1.0));
        let label_color = if light { DARK_SQUARE } else { LIGHT_SQUARE };
        if row == 7 {
            painter.text(
                rect.right_bottom() - egui::vec2(side * 0.06, side * 0.04),
                egui::Align2::RIGHT_BOTTOM,
                (b'a' + (sq & 7)) as char,
                label_font.clone(),
                label_color,
            );
        }
        if col == 0 {
            painter.text(
                rect.left_top() + egui::vec2(side * 0.06, side * 0.04),
                egui::Align2::LEFT_TOP,
                (b'1' + (sq >> 3)) as char,
                label_font,
                label_color,
            );
        }
    }

    // Pieces.
    for sq in 0..64u8 {
        let piece = pos.piece_at(sq);
        if piece != 0 {
            let rect = square_rect(board_rect, sq, state.flipped);
            pieces.draw_piece(&painter, rect.center(), side, piece);
        }
    }

    // Legal move markers: dots for quiet moves, rings for captures.
    for &target in &state.legal_targets {
        if target >= 64 {
            continue;
        }
        let rect = square_rect(board_rect, target, state.flipped);
        let center = rect.center();
        if pos.piece_at(target) != 0 {
            painter.circle_stroke(
                center,
                side * 0.42,
                egui::Stroke::new((side * 0.06).max(1.0), TARGET_RING),
            );
        } else {
            painter.circle_filled(center, side * 0.15, TARGET_DOT);
        }
    }

    // Thin frame around the 8x8 area.
    let board_area = egui::Rect::from_min_size(board_rect.min, egui::vec2(side * 8.0, side * 8.0));
    painter.rect_stroke(
        board_area,
        2.0,
        egui::Stroke::new(1.0, egui::Color32::from_black_alpha(120)),
        egui::StrokeKind::Inside,
    );

    if response.clicked() {
        if let Some(pointer) = response.interact_pointer_pos() {
            if let Some(sq) = square_at(board_rect, pointer, state.flipped) {
                return BoardResponse::Click(sq);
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

    #[test]
    fn simulated_click_returns_the_clicked_square() {
        let ctx = egui::Context::default();
        let pos = Position::startpos();
        let state = BoardState::default();
        let pieces = crate::gui::pieces::PieceSet::new(&ctx);
        let mut board_rect = egui::Rect::NOTHING;

        // Pass 1: measure where the board lands and register the widget.
        let mut output = ctx.run_ui(raw_input(), |ui| {
            let _ = show_board(ui, &pos, &state, &pieces, 700.0);
            board_rect = ui.min_rect();
        });
        output.textures_delta.clear();
        assert!(board_rect.width() > 0.0);

        let side = board_rect.width().min(board_rect.height()) / 8.0;
        // e2 (square 12): file 4, rank 1 -> column 4, row 6 from the top.
        let click = board_rect.min + egui::vec2(4.5 * side, 6.5 * side);

        // Pass 2: press on the square (egui detects a click on release).
        let mut input = raw_input();
        input.events = vec![
            egui::Event::PointerMoved(click),
            egui::Event::PointerButton {
                pos: click,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: Default::default(),
            },
        ];
        let mut result = BoardResponse::None;
        let mut output = ctx.run_ui(input, |ui| {
            result = show_board(ui, &pos, &state, &pieces, 700.0);
        });
        output.textures_delta.clear();

        // Pass 3: release over the same square.
        let mut input = raw_input();
        input.events = vec![egui::Event::PointerButton {
            pos: click,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        }];
        let mut output = ctx.run_ui(input, |ui| {
            result = show_board(ui, &pos, &state, &pieces, 700.0);
        });
        output.textures_delta.clear();
        assert_eq!(result, BoardResponse::Click(12));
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
}
