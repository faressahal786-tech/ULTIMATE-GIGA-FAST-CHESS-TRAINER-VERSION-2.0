//! Piece glyphs and drawing. No image assets: the solid Unicode chess glyphs
//! are rendered through a font fallback (Segoe UI Symbol on Windows), with
//! plain letters as the last resort.

use std::sync::Arc;

use eframe::egui;

/// Name of the font family registered for the chess glyphs.
const GLYPH_FAMILY: &str = "pawnstorm_chess_glyphs";
/// Key of the symbol font inside the font database.
const GLYPH_FONT_KEY: &str = "pawnstorm_segoe_ui_symbol";
/// Windows system font that contains the solid chess glyphs.
const SYSTEM_GLYPH_FONT: &str = r"C:\Windows\Fonts\seguisym.ttf";

pub struct PieceSet {
    /// Font family used for the piece glyphs.
    pub font_family: String,
}

impl PieceSet {
    pub fn new(ctx: &egui::Context) -> Self {
        let mut fonts = egui::FontDefinitions::default();

        // The proportional family as shipped by egui, used as the fallback
        // chain for the dedicated chess family.
        let default_proportional = fonts
            .families
            .get(&egui::FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();

        let mut chess_family: Vec<String> = Vec::new();
        if let Ok(bytes) = std::fs::read(SYSTEM_GLYPH_FONT) {
            fonts.font_data.insert(
                GLYPH_FONT_KEY.to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            // Put the symbol font first for the board, and append it to the
            // proportional fallbacks so other widgets can use the glyphs too.
            chess_family.push(GLYPH_FONT_KEY.to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push(GLYPH_FONT_KEY.to_owned());
        }
        chess_family.extend(default_proportional);

        // Always register the family (even without the symbol font) so the
        // board can request it unconditionally and fall back gracefully.
        fonts.families.insert(
            egui::FontFamily::Name(GLYPH_FAMILY.into()),
            chess_family,
        );

        ctx.set_fonts(fonts);

        PieceSet {
            font_family: GLYPH_FAMILY.to_owned(),
        }
    }

    /// Solid glyph for a mailbox piece (color in bit 3, type in bits 0..2).
    pub fn glyph(piece: u8) -> char {
        match piece & 7 {
            1 => '\u{265F}', // pawn
            2 => '\u{265E}', // knight
            3 => '\u{265D}', // bishop
            4 => '\u{265C}', // rook
            5 => '\u{265B}', // queen
            6 => '\u{265A}', // king
            _ => ' ',
        }
    }

    pub fn draw_piece(
        &self,
        painter: &egui::Painter,
        center: egui::Pos2,
        size: f32,
        piece: u8,
    ) {
        if (piece & 7) == 0 || size <= 0.0 {
            return;
        }
        let glyph = Self::glyph(piece);
        let font_size = size * 0.78;
        let font = egui::FontId::new(
            font_size,
            egui::FontFamily::Name(self.font_family.clone().into()),
        );
        let white = (piece & 8) == 0;

        // Soft drop shadow keeps the glyph readable on both square colors.
        painter.text(
            center + egui::vec2(size * 0.015, size * 0.03),
            egui::Align2::CENTER_CENTER,
            glyph,
            font.clone(),
            egui::Color32::from_black_alpha(70),
        );

        // White pieces are near-white with a dark outline, black pieces
        // near-black with a light outline, so both stay visible everywhere.
        let (fill, outline) = if white {
            (
                egui::Color32::from_rgb(250, 250, 246),
                egui::Color32::from_rgb(35, 30, 25),
            )
        } else {
            (
                egui::Color32::from_rgb(28, 26, 24),
                egui::Color32::from_rgb(235, 232, 220),
            )
        };

        // Outline: stamp the glyph in a ring around the center, then draw the
        // filled glyph on top.
        let ring = (size * 0.035).max(0.75);
        const DIRECTIONS: [(f32, f32); 8] = [
            (-1.0, 0.0),
            (1.0, 0.0),
            (0.0, -1.0),
            (0.0, 1.0),
            (-0.7, -0.7),
            (0.7, -0.7),
            (-0.7, 0.7),
            (0.7, 0.7),
        ];
        for (dx, dy) in DIRECTIONS {
            painter.text(
                center + egui::vec2(dx * ring, dy * ring),
                egui::Align2::CENTER_CENTER,
                glyph,
                font.clone(),
                outline,
            );
        }
        painter.text(
            center,
            egui::Align2::CENTER_CENTER,
            glyph,
            font,
            fill,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_for_each_piece_type() {
        assert_eq!(PieceSet::glyph(1), '\u{265F}'); // pawn
        assert_eq!(PieceSet::glyph(2), '\u{265E}'); // knight
        assert_eq!(PieceSet::glyph(3), '\u{265D}'); // bishop
        assert_eq!(PieceSet::glyph(4), '\u{265C}'); // rook
        assert_eq!(PieceSet::glyph(5), '\u{265B}'); // queen
        assert_eq!(PieceSet::glyph(6), '\u{265A}'); // king
    }

    #[test]
    fn glyph_ignores_color_bit() {
        for piece_type in 1..=6u8 {
            let white = PieceSet::glyph(piece_type);
            let black = PieceSet::glyph(piece_type | 8);
            assert_eq!(white, black, "type {piece_type}");
            assert_ne!(white, ' ');
        }
    }

    #[test]
    fn glyph_masks_invalid_piece() {
        assert_eq!(PieceSet::glyph(0), ' ');
        assert_eq!(PieceSet::glyph(8), ' ');
        assert_eq!(PieceSet::glyph(7), ' ');
        assert_eq!(PieceSet::glyph(255), ' ');
    }
}
