//! Application shell: layout, wiring between the board widget, the game
//! state and the engine session.
//!
//! The UI aims to be usable without reading anything: the status card always
//! spells out the next step, every control has a tooltip that mentions its
//! keyboard shortcut, and the first launch shows a short welcome window.

use eframe::egui;
use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, RichText, Stroke,
    TextStyle,
};

use crate::board::{piece_color, Move, Position, BISHOP, KNIGHT, PAWN, QUEEN, ROOK};

use crate::gui::{
    board_widget::{show_board, BoardResponse, BoardState},
    engine_session::{EngineEvent, EngineSession},
    game::{Game, GameStatus, PlayerSide},
    pieces::PieceSet,
};

use crate::gui::settings::{Difficulty, Settings};

// ---------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------

const BG_WINDOW: Color32 = Color32::from_rgb(20, 20, 24);
const BG_PANEL: Color32 = Color32::from_rgb(28, 28, 34);
const BG_CARD: Color32 = Color32::from_rgb(36, 36, 44);
const ACCENT: Color32 = Color32::from_rgb(110, 184, 255);
const TEXT: Color32 = Color32::from_rgb(226, 226, 232);
const MUTED: Color32 = Color32::from_rgb(146, 146, 158);
const GOOD: Color32 = Color32::from_rgb(132, 208, 150);
const WARN: Color32 = Color32::from_rgb(244, 128, 118);

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Width of the vertical evaluation bar drawn next to the board.
const EVAL_BAR_WIDTH: f32 = 20.0;

/// Keys that can trigger a shortcut (see [`shortcut_for`]).
const SHORTCUT_KEYS: [egui::Key; 7] = [
    egui::Key::N,
    egui::Key::U,
    egui::Key::H,
    egui::Key::F,
    egui::Key::Escape,
    egui::Key::Questionmark,
    egui::Key::F1,
];

/// Centipawn values for pawn..king, used for the material readout.
const PIECE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 0];

/// The four promotion choices, in display order: (piece type, label).
const PROMOTION_CHOICES: [(u8, &str); 4] = [
    (QUEEN as u8, "Queen"),
    (ROOK as u8, "Rook"),
    (BISHOP as u8, "Bishop"),
    (KNIGHT as u8, "Knight"),
];

/// SAN and PGN are implemented in `san.rs`.
const SAN_READY: bool = true;

/// The `game.rs` analysis helpers are implemented.
const GAME_ANALYSIS_READY: bool = true;

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

/// Pending pawn promotion: the player must pick a piece before it is played.
#[derive(Clone, Debug)]
struct PromotionPrompt {
    from: u8,
    to: u8,
    /// Legal promotion moves from `from` to `to` (one per piece).
    options: Vec<Move>,
}

pub struct ChessApp {
    pub game: Game,
    pub engine: EngineSession,
    pub pieces: PieceSet,
    pub board_state: BoardState,
    pub last_info: Option<EngineEvent>,
    pub weights: Option<String>,

    /// Selected strength preset and its custom slider value.
    difficulty: Difficulty,
    custom_depth: u32,

    /// Text currently typed into the NNUE weights path field.
    weights_input: String,
    /// Side picked in the "New game" combo box.
    side_choice: PlayerSide,
    /// Side the player actually has in the running game.
    player_side: PlayerSide,
    /// Best move of the last hint search, shown but not played.
    hint: Option<Move>,
    /// The search currently running was started by the Hint button.
    hint_pending: bool,
    /// Zobrist key of the position the running search was started on; the
    /// engine's answer is stale (and ignored) if the position has changed.
    search_key: Option<u64>,
    engine_error: Option<String>,

    /// Last loaded/persisted settings; rewritten whenever something changes.
    settings: Settings,
    help_seen: bool,
    show_onboarding: bool,
    show_help: bool,
    /// Promotion picker currently open, if any.
    promotion: Option<PromotionPrompt>,
    /// Winner color when the player resigned (the game then counts as lost).
    resigned: Option<usize>,
    /// Short "FEN copied" / "PGN copied" feedback under the copy buttons.
    copied: Option<String>,
}

impl ChessApp {
    /// Installs the dark Pawnstorm theme (palette, fonts, spacing).
    pub fn install_theme(ctx: &egui::Context) {
        ctx.set_theme(egui::Theme::Dark);

        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG_PANEL;
        visuals.window_fill = BG_PANEL;
        visuals.extreme_bg_color = Color32::from_rgb(16, 16, 20);
        visuals.faint_bg_color = Color32::from_rgb(38, 38, 46);
        visuals.override_text_color = Some(TEXT);
        visuals.selection.bg_fill = Color32::from_rgb(52, 88, 124);
        visuals.selection.stroke = Stroke::new(1.0, ACCENT);
        visuals.hyperlink_color = ACCENT;
        visuals.window_stroke = Stroke::new(1.0, Color32::from_rgb(54, 54, 64));

        let widgets = &mut visuals.widgets;
        widgets.noninteractive.fg_stroke = Stroke::new(1.0, MUTED);
        widgets.inactive.weak_bg_fill = Color32::from_rgb(44, 44, 54);
        widgets.inactive.bg_fill = Color32::from_rgb(52, 52, 62);
        widgets.inactive.corner_radius = CornerRadius::same(6);
        widgets.hovered.weak_bg_fill = Color32::from_rgb(56, 56, 68);
        widgets.hovered.bg_fill = Color32::from_rgb(64, 64, 78);
        widgets.hovered.corner_radius = CornerRadius::same(6);
        widgets.active.weak_bg_fill = Color32::from_rgb(58, 84, 112);
        widgets.active.bg_fill = Color32::from_rgb(64, 96, 128);
        widgets.active.corner_radius = CornerRadius::same(6);
        ctx.set_visuals_of(egui::Theme::Dark, visuals);

        ctx.style_mut_of(egui::Theme::Dark, |style| {
            style.spacing.item_spacing = egui::vec2(8.0, 7.0);
            style.spacing.button_padding = egui::vec2(10.0, 6.0);
            style.spacing.slider_width = 150.0;
            style
                .text_styles
                .insert(TextStyle::Heading, FontId::new(23.0, FontFamily::Proportional));
            style
                .text_styles
                .insert(TextStyle::Body, FontId::new(14.5, FontFamily::Proportional));
            style
                .text_styles
                .insert(TextStyle::Button, FontId::new(14.5, FontFamily::Proportional));
            style
                .text_styles
                .insert(TextStyle::Small, FontId::new(12.0, FontFamily::Proportional));
            style
                .text_styles
                .insert(TextStyle::Monospace, FontId::new(13.5, FontFamily::Monospace));
        });
    }

    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::install_theme(&cc.egui_ctx);
        let settings = Settings::load();
        let mut game = Game::new(settings.player_side);
        if game.flipped() != settings.flipped {
            game.flip();
        }
        let pieces = PieceSet::new(&cc.egui_ctx);
        let mut engine = EngineSession::new(None, 32);
        if let Some(path) = &settings.weights {
            engine.set_weights(Some(path.clone()));
        }
        let mut board_state = BoardState::default();
        board_state.flipped = game.flipped();
        ChessApp {
            game,
            engine,
            pieces,
            board_state,
            last_info: None,
            weights: settings.weights.clone(),
            difficulty: settings.difficulty,
            custom_depth: settings.custom_depth.clamp(1, 12),
            weights_input: settings.weights.clone().unwrap_or_default(),
            side_choice: settings.player_side,
            player_side: settings.player_side,
            hint: None,
            hint_pending: false,
            search_key: None,
            engine_error: None,
            help_seen: settings.help_seen,
            show_onboarding: !settings.help_seen,
            show_help: false,
            promotion: None,
            resigned: None,
            copied: None,
            settings,
        }
    }

    // -- small state queries ----------------------------------------------

    /// Search depth selected through the difficulty preset.
    fn depth(&self) -> u32 {
        self.difficulty.depth(self.custom_depth)
    }

    /// Color (0 = white, 1 = black) the player has in the running game.
    fn player_color(&self) -> usize {
        match self.player_side {
            PlayerSide::White => 0,
            PlayerSide::Black => 1,
        }
    }

    fn is_game_over(&self) -> bool {
        self.resigned.is_some() || !matches!(self.game.status(), GameStatus::Ongoing)
    }

    fn can_hint(&self) -> bool {
        matches!(self.game.status(), GameStatus::Ongoing)
            && self.game.player_turn()
            && !self.engine.is_searching()
            && self.resigned.is_none()
            && self.promotion.is_none()
    }

    fn any_modal(&self) -> bool {
        self.show_onboarding || self.show_help || self.promotion.is_some()
    }

    /// One-line description of what the player should do or expect next.
    fn guidance(&self) -> Guidance {
        guidance_for(
            &self.game.status(),
            self.game.player_turn(),
            self.game.position().in_check(),
            self.engine.is_searching() && !self.hint_pending,
            self.hint_pending,
            self.player_color() == 0,
            self.resigned.is_some(),
        )
    }

    /// Writes the current UI choices back into the settings file.
    fn persist(&mut self) {
        self.settings.difficulty = self.difficulty;
        self.settings.custom_depth = self.custom_depth.clamp(1, 12);
        self.settings.weights = self.weights.clone();
        self.settings.player_side = self.player_side;
        self.settings.help_seen = self.help_seen;
        self.settings.flipped = self.game.flipped();
        // A settings file that cannot be written must not break the game.
        let _ = self.settings.save();
    }

    // -- engine plumbing ---------------------------------------------------

    /// Polls the engine once per frame and keeps it busy when it is its turn.
    fn tick(&mut self, ctx: &egui::Context) {
        for event in self.engine.poll() {
            match event {
                EngineEvent::Info {
                    depth,
                    score,
                    nodes,
                    pv,
                } => {
                    if self.search_key.is_some() {
                        self.last_info = Some(EngineEvent::Info {
                            depth,
                            score,
                            nodes,
                            pv,
                        });
                    }
                }
                EngineEvent::BestMove(mv) => self.on_best_move(mv),
                EngineEvent::Error(err) => {
                    self.engine_error = Some(err);
                    self.search_key = None;
                    self.hint_pending = false;
                }
            }
        }

        self.maybe_engine_move();

        if self.engine.is_searching() {
            ctx.request_repaint();
        }
    }

    /// If the engine is to move, start a search (unless one is already running).
    fn maybe_engine_move(&mut self) {
        if self.search_key.is_some()
            || self.hint_pending
            || self.engine.is_searching()
            || self.engine_error.is_some()
            || self.resigned.is_some()
            || self.promotion.is_some()
        {
            return;
        }
        if !matches!(self.game.status(), GameStatus::Ongoing) || self.game.player_turn() {
            return;
        }
        self.start_search(false);
    }

    fn start_search(&mut self, hint: bool) {
        if self.engine.is_searching() {
            self.engine.stop();
        }
        self.last_info = None;
        self.engine_error = None;
        self.search_key = Some(self.game.position().key);
        self.hint_pending = hint;
        self.board_state.hint_move = None;
        if hint {
            self.hint = None;
        }
        self.engine
            .search(self.game.position().clone(), self.depth());
    }

    /// Abandons a running search; any late answer is ignored via `search_key`.
    fn cancel_search(&mut self) {
        if self.engine.is_searching() {
            self.engine.stop();
        }
        self.search_key = None;
        self.hint_pending = false;
        self.last_info = None;
    }

    fn on_best_move(&mut self, mv: Move) {
        let expected = self.search_key.take();
        let was_hint = std::mem::take(&mut self.hint_pending);
        self.last_info = None;

        // The position changed while the engine was thinking: drop the answer.
        if mv.is_none() || expected != Some(self.game.position().key) {
            return;
        }
        if was_hint {
            self.hint = Some(mv);
            self.board_state.hint_move = Some((mv.from(), mv.to()));
            return;
        }
        if matches!(self.game.status(), GameStatus::Ongoing) {
            self.game.push_move(mv);
            self.hint = None;
            self.board_state.hint_move = None;
            self.sync_board();
        }
    }

    // -- board state -------------------------------------------------------

    /// Re-derives the widget state from the game (last move, check, flip).
    fn sync_board(&mut self) {
        self.board_state.flipped = self.game.flipped();
        self.board_state.last_move = self
            .game
            .history()
            .last()
            .map(|(_, mv)| (mv.from(), mv.to()));
        self.board_state.hint_move = self.hint.map(|mv| (mv.from(), mv.to()));
        self.update_check_square();
    }

    fn update_check_square(&mut self) {
        let pos = self.game.position();
        self.board_state.check_square = if pos.in_check() {
            Some(pos.king_sq(pos.side_to_move()))
        } else {
            None
        };
    }

    fn select_square(&mut self, sq: u8) {
        self.board_state.selected = Some(sq);
        self.board_state.legal_targets = self.game.legal_targets(sq);
    }

    fn clear_selection(&mut self) {
        self.board_state.selected = None;
        self.board_state.legal_targets.clear();
    }

    // -- actions -----------------------------------------------------------

    /// Routes what the board widget reported this frame.
    fn on_board_response(&mut self, response: BoardResponse) {
        match response {
            BoardResponse::None => {}
            BoardResponse::Click(sq) => self.on_square_click(sq),
            // Right click drops the current selection.
            BoardResponse::RightClick(_) => self.clear_selection(),
            // A completed drag behaves exactly like a click pair.
            BoardResponse::Drag { from, to } => self.on_drag(from, to),
        }
    }

    fn on_square_click(&mut self, sq: u8) {
        if !matches!(self.game.status(), GameStatus::Ongoing)
            || !self.game.player_turn()
            || self.resigned.is_some()
        {
            return;
        }

        let pos = self.game.position();
        let piece = pos.piece_at(sq);
        let own_piece = piece != 0 && piece_color(piece) == pos.side_to_move();

        match click_action(
            self.board_state.selected,
            &self.board_state.legal_targets,
            own_piece,
            sq,
        ) {
            ClickAction::Select(sq) => self.select_square(sq),
            ClickAction::Clear => self.clear_selection(),
            ClickAction::Play { from, to } => {
                self.clear_selection();
                self.play_or_prompt(from, to);
            }
        }
    }

    fn on_drag(&mut self, from: u8, to: u8) {
        if !matches!(self.game.status(), GameStatus::Ongoing)
            || !self.game.player_turn()
            || self.resigned.is_some()
        {
            return;
        }
        self.clear_selection();
        self.play_or_prompt(from, to);
    }

    /// Legal moves between two squares (a promotion has up to four). Uses the
    /// `game.rs` helper once it is implemented, a local filter until then.
    fn moves_between(&self, from: u8, to: u8) -> Vec<Move> {
        if GAME_ANALYSIS_READY {
            self.game.moves_from_to(from, to)
        } else {
            self.game
                .legal_moves()
                .into_iter()
                .filter(|mv| mv.from() == from && mv.to() == to)
                .collect()
        }
    }

    /// Plays `from`-`to`, or opens the promotion picker when the pawn can
    /// become more than one piece.
    fn play_or_prompt(&mut self, from: u8, to: u8) {
        let mut options = self.moves_between(from, to);
        if options.is_empty() {
            return;
        }
        if options.len() > 1 {
            // Strongest piece first so the picker order is predictable.
            options.sort_by_key(|mv| std::cmp::Reverse(mv.promo()));
            self.promotion = Some(PromotionPrompt { from, to, options });
            return;
        }
        self.play_move(options[0]);
    }

    /// Plays a legal move for the player and hands the turn to the engine.
    fn play_move(&mut self, mv: Move) {
        self.game.push_move(mv);
        self.hint = None;
        self.cancel_search();
        self.board_state.last_move = Some((mv.from(), mv.to()));
        self.board_state.hint_move = None;
        self.update_check_square();
        self.maybe_engine_move();
    }

    fn new_game(&mut self, side: PlayerSide) {
        self.cancel_search();
        self.game = Game::new(side);
        self.player_side = side;
        self.side_choice = side;
        self.hint = None;
        self.resigned = None;
        self.promotion = None;
        self.engine_error = None;
        self.clear_selection();
        self.board_state.hint_move = None;
        self.sync_board();
        self.persist();
        self.maybe_engine_move();
    }

    fn undo(&mut self) {
        self.cancel_search();
        self.game.undo_to_player();
        self.hint = None;
        self.resigned = None;
        self.promotion = None;
        self.engine_error = None;
        self.clear_selection();
        self.board_state.hint_move = None;
        self.sync_board();
        self.maybe_engine_move();
    }

    fn flip(&mut self) {
        self.game.flip();
        self.board_state.flipped = self.game.flipped();
        self.persist();
    }

    /// Ends the game as a loss for the player.
    fn resign(&mut self) {
        if self.is_game_over() {
            return;
        }
        self.cancel_search();
        self.clear_selection();
        self.hint = None;
        self.board_state.hint_move = None;
        self.resigned = Some(1 - self.player_color());
    }

    fn load_weights(&mut self) {
        let trimmed = self.weights_input.trim();
        let weights = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
        self.weights = weights.clone();
        self.engine.set_weights(weights);
        self.engine_error = None;
        self.persist();
    }

    // -- keyboard shortcuts ------------------------------------------------

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // Modals own the keyboard (Esc closes them) and a focused text field
        // must receive the typed characters instead.
        if self.any_modal() || ctx.text_edit_focused() {
            return;
        }
        let pressed: Vec<Shortcut> = ctx.input(|input| {
            SHORTCUT_KEYS
                .iter()
                .copied()
                .filter(|key| input.key_pressed(*key))
                .filter_map(shortcut_for)
                .collect()
        });
        for shortcut in pressed {
            match shortcut {
                Shortcut::NewGame => self.new_game(self.side_choice),
                Shortcut::Undo => {
                    if !self.game.history().is_empty() {
                        self.undo();
                    }
                }
                Shortcut::Hint => {
                    if self.can_hint() {
                        self.start_search(true);
                    }
                }
                Shortcut::Flip => self.flip(),
                Shortcut::Escape => self.clear_selection(),
                Shortcut::Help => self.show_help = true,
            }
        }
    }

    // -- layout ------------------------------------------------------------

    fn board_area(&mut self, ui: &mut egui::Ui) {
        if self.is_game_over() {
            self.game_over_banner(ui);
        }

        let avail = ui.available_size();
        let bar_space = EVAL_BAR_WIDTH + 8.0;
        // Room for the captured-pieces rows and the material line.
        let analysis_space = 62.0;
        let raw = (avail.x - bar_space)
            .min(avail.y - analysis_space)
            .max(64.0);
        // Snap to a whole number of squares so every square is exactly equal.
        let size = ((raw / 8.0).floor() * 8.0).max(64.0);
        let top_pad = ((avail.y - analysis_space - size) * 0.5).max(0.0);

        ui.vertical_centered(|ui| {
            ui.add_space(top_pad);
            ui.horizontal(|ui| {
                self.eval_bar(ui, size);
                let response = show_board(
                    ui,
                    self.game.position(),
                    &self.board_state,
                    &self.pieces,
                    size,
                );
                self.on_board_response(response);
            });
            ui.add_space(4.0);
            self.captured_rows(ui);
        });
    }

    /// Vertical evaluation bar: white's share grows from the bottom.
    fn eval_bar(&self, ui: &mut egui::Ui, height: f32) {
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(EVAL_BAR_WIDTH, height),
            egui::Sense::hover(),
        );
        let white_cp = self.white_eval();
        if ui.is_rect_visible(rect) {
            let painter = ui.painter();
            let dark = Color32::from_rgb(46, 40, 36);
            let light = Color32::from_rgb(232, 228, 218);
            painter.rect_filled(rect, CornerRadius::same(4), dark);
            let white_height = rect.height() * eval_bar_share(white_cp);
            if white_height > 0.0 {
                let white_rect = egui::Rect::from_min_max(
                    egui::pos2(rect.left(), rect.bottom() - white_height),
                    rect.right_bottom(),
                );
                painter.rect_filled(white_rect, CornerRadius::same(4), light);
            }
            // Marker at the even position.
            let mid = rect.center().y;
            painter.line_segment(
                [
                    egui::pos2(rect.left(), mid),
                    egui::pos2(rect.right(), mid),
                ],
                Stroke::new(1.0, Color32::from_black_alpha(90)),
            );
            painter.rect_stroke(
                rect,
                CornerRadius::same(4),
                Stroke::new(1.0, Color32::from_black_alpha(120)),
                egui::StrokeKind::Inside,
            );
        }
        let text = match white_cp {
            Some(cp) => format!("{} pawns", format_score(cp)),
            None => "no evaluation yet".to_owned(),
        };
        response.on_hover_text(format!(
            "Evaluation: {text} (positive = White better). \
             White's share grows from the bottom, black's from the top."
        ));
    }

    /// Captured pieces of both sides plus the material balance.
    fn captured_rows(&self, ui: &mut egui::Ui) {
        let (by_white, by_black) = self.captured();
        let material = self.material_white_advantage();
        ui.horizontal(|ui| {
            ui.label(RichText::new("White captured").small().color(MUTED));
            self.piece_glyphs(ui, &by_white);
            ui.add_space(14.0);
            ui.label(RichText::new("Black captured").small().color(MUTED));
            self.piece_glyphs(ui, &by_black);
        });
        let (text, color) = if material == 0 {
            ("Material: even".to_owned(), MUTED)
        } else if material > 0 {
            (
                format!("Material: White +{:.1}", material as f32 / 100.0),
                GOOD,
            )
        } else {
            (
                format!("Material: Black +{:.1}", -material as f32 / 100.0),
                WARN,
            )
        };
        ui.label(RichText::new(text).small().color(color));
    }

    fn piece_glyphs(&self, ui: &mut egui::Ui, counts: &[u32; 6]) {
        let family = FontFamily::Name(self.pieces.font_family.clone().into());
        let mut any = false;
        for (idx, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            any = true;
            let glyph = PieceSet::glyph(idx as u8 + 1);
            ui.label(
                RichText::new(glyph.to_string())
                    .font(FontId::new(17.0, family.clone()))
                    .color(TEXT),
            );
            if count > 1 {
                ui.label(RichText::new(format!("x{count}")).small().color(MUTED));
            }
        }
        if !any {
            ui.label(RichText::new("-").small().color(MUTED));
        }
    }

    /// Result banner with a big "New game" button once the game is over.
    fn game_over_banner(&mut self, ui: &mut egui::Ui) {
        let guidance = self.guidance();
        Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(guidance.text())
                            .strong()
                            .size(16.0)
                            .color(guidance.color()),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let button = egui::Button::new(RichText::new("New game").strong())
                            .min_size(egui::vec2(130.0, 32.0));
                        if ui
                            .add(button)
                            .on_hover_text("Start a fresh game (N)")
                            .clicked()
                        {
                            self.new_game(self.side_choice);
                        }
                    });
                });
            });
        ui.add_space(6.0);
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("PAWNSTORM")
                    .heading()
                    .strong()
                    .color(ACCENT),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button(RichText::new("?").strong())
                    .on_hover_text("Help - how to play and every shortcut (?)")
                    .clicked()
                {
                    self.show_help = true;
                }
                ui.label(RichText::new("native").small().color(MUTED));
            });
        });
        ui.label(
            RichText::new("a quiet game of chess")
                .small()
                .italics()
                .color(MUTED),
        );

        self.status_section(ui);
        self.engine_section(ui);

        // Reserve the controls at the bottom; the move list fills the rest.
        egui::Panel::bottom("controls_panel")
            .resizable(false)
            .show_separator_line(false)
            .frame(Frame::NONE)
            .show(ui, |ui| {
                ui.add_space(4.0);
                ui.separator();
                self.controls(ui);
            });

        self.moves_section(ui);
    }

    fn status_section(&self, ui: &mut egui::Ui) {
        section_header(ui, "Status");
        Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let guidance = self.guidance();
                ui.horizontal(|ui| {
                    if matches!(
                        guidance,
                        Guidance::EngineThinking | Guidance::HintThinking
                    ) {
                        ui.spinner();
                    }
                    ui.label(
                        RichText::new(guidance.text())
                            .strong()
                            .size(15.0)
                            .color(guidance.color()),
                    );
                });
                let pos = self.game.position();
                ui.label(
                    RichText::new(format!(
                        "{} to move - you are {}",
                        color_name(pos.side_to_move()),
                        color_name(self.player_color())
                    ))
                    .small()
                    .color(MUTED),
                );
                if let Some(hint) = self.hint {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("Hint: {}", describe_move(hint)))
                            .strong()
                            .color(ACCENT),
                    );
                }
            });
    }

    fn engine_section(&self, ui: &mut egui::Ui) {
        section_header(ui, "Engine");
        Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                match &self.last_info {
                    Some(EngineEvent::Info {
                        depth,
                        score,
                        nodes,
                        pv,
                    }) => {
                        let white_cp =
                            white_perspective(*score, self.game.position().side_to_move());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("depth {depth}")).monospace());
                            ui.label(
                                RichText::new(format_score(white_cp))
                                    .monospace()
                                    .strong()
                                    .color(score_color(white_cp)),
                            )
                            .on_hover_text("Evaluation in pawns from White's point of view");
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{} nodes", format_nodes(*nodes)))
                                        .monospace()
                                        .small()
                                        .color(MUTED),
                                );
                            });
                        });
                        let pv = pv
                            .iter()
                            .map(|m| format!("{m:?}"))
                            .collect::<Vec<_>>()
                            .join(" ");
                        ui.label(
                            RichText::new(if pv.is_empty() { "pv -".to_owned() } else { pv })
                                .monospace()
                                .small()
                                .color(MUTED),
                        );
                    }
                    _ if self.engine.is_searching() || self.hint_pending => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(
                                RichText::new(if self.hint_pending {
                                    "looking for a hint..."
                                } else {
                                    "engine thinking..."
                                })
                                .color(MUTED),
                            );
                        });
                    }
                    _ => {
                        ui.label(
                            RichText::new(format!(
                                "idle - {} at depth {}",
                                self.difficulty.label(),
                                self.depth()
                            ))
                            .color(MUTED),
                        );
                    }
                }
                if let Some(err) = &self.engine_error {
                    ui.label(RichText::new(err).small().color(WARN));
                }
            });
    }

    fn moves_section(&self, ui: &mut egui::Ui) {
        section_header(ui, "Moves");
        let history = self.game.history();
        let labels = self.history_labels();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if history.is_empty() {
                    ui.label(
                        RichText::new("no moves yet - play on the board")
                            .italics()
                            .color(MUTED),
                    );
                    return;
                }
                egui::Grid::new("move_list")
                    .num_columns(2)
                    .spacing([12.0, 3.0])
                    .show(ui, |ui| {
                        for (idx, ((pos, _), label)) in history.iter().zip(labels.iter()).enumerate() {
                            let last = idx + 1 == history.len();
                            let number = if pos.side_to_move() == 0 {
                                format!("{}.", pos.fullmove)
                            } else {
                                format!("{}...", pos.fullmove)
                            };
                            ui.monospace(RichText::new(number).color(MUTED));
                            let text = RichText::new(label).monospace();
                            ui.label(if last {
                                text.strong().color(ACCENT)
                            } else {
                                text
                            });
                            ui.end_row();
                        }
                    });
            });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let can_undo = !self.game.history().is_empty();
        let can_hint = self.can_hint();
        let can_resign = !self.is_game_over();
        let mut persist = false;
        let mut start_new_game = false;

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(can_undo, egui::Button::new("Undo"))
                .on_hover_text("Take back your last move (U)")
                .clicked()
            {
                self.undo();
            }
            if ui
                .add_enabled(can_hint, egui::Button::new("Hint"))
                .on_hover_text("Ask the engine for the best move (H)")
                .clicked()
            {
                self.start_search(true);
            }
            if ui
                .button("Flip board")
                .on_hover_text("Turn the board around (F)")
                .clicked()
            {
                self.flip();
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("side_choice")
                .selected_text(match self.side_choice {
                    PlayerSide::White => "Play as White",
                    PlayerSide::Black => "Play as Black",
                })
                .width(140.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.side_choice, PlayerSide::White, "White");
                    ui.selectable_value(&mut self.side_choice, PlayerSide::Black, "Black");
                })
                .response
                .on_hover_text("The side you play in the next game");
            if ui
                .button("New game")
                .on_hover_text("Start a fresh game (N)")
                .clicked()
            {
                start_new_game = true;
            }
        });
        if start_new_game {
            self.new_game(self.side_choice);
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Difficulty").small().color(MUTED));
            let mut choice = self.difficulty;
            egui::ComboBox::from_id_salt("difficulty_choice")
                .selected_text(choice.label())
                .width(100.0)
                .show_ui(ui, |ui| {
                    for preset in Difficulty::PRESETS {
                        let text = match preset.preset_depth() {
                            Some(depth) => format!("{} (depth {depth})", preset.label()),
                            None => format!("{} (your slider)", preset.label()),
                        };
                        ui.selectable_value(&mut choice, preset, text);
                    }
                })
                .response
                .on_hover_text("How deeply the engine searches - deeper is stronger but slower");
            if choice != self.difficulty {
                self.difficulty = choice;
                persist = true;
            }
        });
        if self.difficulty == Difficulty::Custom {
            let response =
                ui.add(egui::Slider::new(&mut self.custom_depth, 1..=12).text("Custom depth"));
            if response.changed() {
                persist = true;
            }
            response.on_hover_text("Search depth used by the Custom preset");
        }

        ui.add_space(4.0);
        ui.label(RichText::new("NNUE weights").small().color(MUTED));
        ui.horizontal(|ui| {
            let button_width = 52.0;
            ui.add(
                egui::TextEdit::singleline(&mut self.weights_input)
                    .hint_text("path to weights (optional)")
                    .desired_width((ui.available_width() - button_width - 8.0).max(80.0)),
            )
            .on_hover_text(
                "Path to a .psw NNUE weights file; leave empty for the classical evaluator",
            );
            if ui
                .button("Load")
                .on_hover_text("Load the weights file into the engine")
                .clicked()
            {
                self.load_weights();
            }
        });
        let evaluator = match &self.weights {
            Some(path) => RichText::new(short_path(path)).small().color(ACCENT),
            None => RichText::new("classical evaluator").small().color(MUTED),
        };
        ui.label(evaluator);

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .button("Copy FEN")
                .on_hover_text("Copy the current position as a FEN string")
                .clicked()
            {
                ui.ctx().copy_text(self.game.position().to_fen());
                self.copied = Some("FEN copied to the clipboard".to_owned());
            }
            if ui
                .button("Copy PGN")
                .on_hover_text("Copy the whole game as PGN")
                .clicked()
            {
                ui.ctx().copy_text(self.pgn_text());
                self.copied = Some("PGN copied to the clipboard".to_owned());
            }
            if ui
                .add_enabled(can_resign, egui::Button::new("Resign"))
                .on_hover_text("End the game as a loss")
                .clicked()
            {
                self.resign();
            }
        });
        if let Some(message) = &self.copied {
            ui.label(RichText::new(message).small().color(GOOD));
        }

        if persist {
            self.persist();
        }
    }

    // -- modals ------------------------------------------------------------

    fn modals(&mut self, ctx: &egui::Context) {
        if self.show_onboarding {
            self.onboarding_modal(ctx);
        }
        if self.show_help {
            self.help_modal(ctx);
        }
        if self.promotion.is_some() {
            self.promotion_modal(ctx);
        }
    }

    fn onboarding_modal(&mut self, ctx: &egui::Context) {
        let mut play = false;
        let mut open_help = false;
        let modal = egui::Modal::new(egui::Id::unique("onboarding_modal"))
            .frame(modal_frame())
            .show(ctx, |ui| {
                ui.set_max_width(440.0);
                ui.vertical_centered(|ui| {
                    ui.heading(RichText::new("Welcome to Pawnstorm").color(ACCENT));
                    ui.label(
                        RichText::new("A quiet game of chess against a small engine.")
                            .color(MUTED),
                    );
                });
                ui.add_space(12.0);
                bullet(ui, "Click a piece, then a highlighted square to move.");
                bullet(ui, "The engine replies automatically - a spinner shows while it thinks.");
                bullet(ui, "Use the buttons on the right for hints, undo, difficulty and more.");
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    let button = egui::Button::new(RichText::new("Got it - play").strong())
                        .min_size(egui::vec2(120.0, 32.0));
                    if ui
                        .add(button)
                        .on_hover_text("Dismiss this welcome window and start playing")
                        .clicked()
                    {
                        play = true;
                    }
                    if ui
                        .button("Open help")
                        .on_hover_text("Read how to play and all shortcuts")
                        .clicked()
                    {
                        open_help = true;
                    }
                });
            });
        let closed = modal.should_close();
        if play || open_help || closed {
            self.show_onboarding = false;
            self.help_seen = true;
            if open_help {
                self.show_help = true;
            }
            self.persist();
        }
    }

    fn help_modal(&mut self, ctx: &egui::Context) {
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::unique("help_modal"))
            .frame(modal_frame())
            .show(ctx, |ui| {
                ui.set_max_width(520.0);
                ui.horizontal(|ui| {
                    ui.heading(RichText::new("Pawnstorm help").color(ACCENT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .button("Close")
                            .on_hover_text("Close this help (Esc)")
                            .clicked()
                        {
                            close = true;
                        }
                    });
                });
                ui.add_space(4.0);
                help_content(ui);
            });
        if close || modal.should_close() {
            self.show_help = false;
        }
    }

    fn promotion_modal(&mut self, ctx: &egui::Context) {
        let Some(prompt) = self.promotion.clone() else {
            return;
        };
        let mut chosen: Option<Move> = None;
        let modal = egui::Modal::new(egui::Id::unique("promotion_modal"))
            .frame(modal_frame())
            .show(ctx, |ui| {
                ui.set_max_width(320.0);
                ui.heading(RichText::new("Promote to").color(ACCENT));
                ui.label(
                    RichText::new(format!(
                        "Your pawn on {} can reach {}.",
                        square_name(prompt.from),
                        square_name(prompt.to)
                    ))
                    .small()
                    .color(MUTED),
                );
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    for (promo, label) in PROMOTION_CHOICES {
                        if ui
                            .button(label)
                            .on_hover_text(format!(
                                "Promote the pawn to a {}",
                                label.to_lowercase()
                            ))
                            .clicked()
                        {
                            chosen = choose_promotion(&prompt.options, promo);
                        }
                    }
                });
            });
        if let Some(mv) = chosen {
            self.promotion = None;
            self.play_move(mv);
        } else if modal.should_close() {
            self.promotion = None;
        }
    }

    // -- derived text ------------------------------------------------------

    /// Move list labels: SAN once the `game.rs` helper is implemented, UCI
    /// until then.
    fn history_labels(&self) -> Vec<String> {
        if GAME_ANALYSIS_READY {
            self.game.history_san()
        } else {
            self.game
                .history()
                .iter()
                .map(|(_, mv)| format!("{mv:?}"))
                .collect()
        }
    }

    /// Captured material per side (white, black), from the real helper once
    /// it is implemented and from the move history until then.
    fn captured(&self) -> ([u32; 6], [u32; 6]) {
        if GAME_ANALYSIS_READY {
            self.game.captured_pieces()
        } else {
            captured_from_history(self.game.history())
        }
    }

    /// Material balance in centipawns from White's perspective. Uses
    /// `Game::material_balance` (player perspective) once implemented and a
    /// local count until then.
    fn material_white_advantage(&self) -> i32 {
        if GAME_ANALYSIS_READY {
            let balance = self.game.material_balance();
            if self.player_color() == 0 {
                balance
            } else {
                -balance
            }
        } else {
            material_white_minus_black(self.game.position())
        }
    }

    /// Engine score in centipawns from White's point of view.
    fn white_eval(&self) -> Option<i32> {
        match &self.last_info {
            Some(EngineEvent::Info { score, .. }) => Some(white_perspective(
                *score,
                self.game.position().side_to_move(),
            )),
            _ => None,
        }
    }

    /// PGN of the whole game (local fallback while `san.rs` is a stub).
    fn pgn_text(&self) -> String {
        let history = self.game.history();
        let start = history
            .first()
            .map(|(pos, _)| *pos)
            .unwrap_or(*self.game.position());
        let moves: Vec<Move> = history.iter().map(|(_, mv)| *mv).collect();
        if GAME_ANALYSIS_READY {
            return self.game.to_pgn();
        }
        if SAN_READY {
            return crate::san::moves_to_pgn(&start, &moves);
        }

        let white = if self.player_color() == 0 { "You" } else { "Pawnstorm" };
        let black = if self.player_color() == 1 { "You" } else { "Pawnstorm" };
        let result = result_string(&self.game.status(), self.resigned);
        let mut text = format!(
            "[Event \"Casual game\"]\n[Site \"Pawnstorm\"]\n[White \"{white}\"]\n[Black \"{black}\"]\n[Result \"{result}\"]\n\n"
        );
        let mut needs_number = true;
        for (pos, mv) in history {
            if pos.side_to_move() == 0 {
                text.push_str(&format!("{}. ", pos.fullmove));
            } else if needs_number {
                text.push_str(&format!("{}... ", pos.fullmove));
            }
            text.push_str(&format!("{mv:?} "));
            needs_number = pos.side_to_move() == 1;
        }
        text.push_str(result);
        text.push('\n');
        text
    }
}

impl eframe::App for ChessApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_shortcuts(&ctx);
        self.tick(&ctx);

        egui::Panel::right("side_panel")
            .exact_size(300.0)
            .resizable(false)
            .show_separator_line(false)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::same(14)),
            )
            .show(ui, |ui| self.side_panel(ui));

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_WINDOW)
                    .inner_margin(Margin::same(14)),
            )
            .show(ui, |ui| self.board_area(ui));

        self.modals(&ctx);
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        BG_WINDOW.to_normalized_gamma_f32()
    }
}

// ---------------------------------------------------------------------------
// Click logic (pure, unit-testable)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClickAction {
    Select(u8),
    Clear,
    Play { from: u8, to: u8 },
}

/// Decides what a click on `sq` means given the current selection.
fn click_action(
    selected: Option<u8>,
    legal_targets: &[u8],
    own_piece: bool,
    sq: u8,
) -> ClickAction {
    match selected {
        Some(from) if sq == from => ClickAction::Clear,
        Some(from) if legal_targets.contains(&sq) => ClickAction::Play { from, to: sq },
        Some(_) if own_piece => ClickAction::Select(sq),
        Some(_) => ClickAction::Clear,
        None if own_piece => ClickAction::Select(sq),
        None => ClickAction::Clear,
    }
}

// ---------------------------------------------------------------------------
// Shortcuts (pure, unit-testable)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shortcut {
    NewGame,
    Undo,
    Hint,
    Flip,
    Escape,
    Help,
}

/// Maps a key press to the action it triggers.
fn shortcut_for(key: egui::Key) -> Option<Shortcut> {
    use egui::Key;
    match key {
        Key::N => Some(Shortcut::NewGame),
        Key::U => Some(Shortcut::Undo),
        Key::H => Some(Shortcut::Hint),
        Key::F => Some(Shortcut::Flip),
        Key::Escape => Some(Shortcut::Escape),
        Key::Questionmark | Key::F1 => Some(Shortcut::Help),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Guidance (pure, unit-testable)
// ---------------------------------------------------------------------------

/// What the status card tells the player, in plain words.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Guidance {
    YourMove,
    YourMoveCheck,
    EngineThinking,
    HintThinking,
    CheckmateWin,
    CheckmateLoss,
    Stalemate,
    Draw(String),
    ResignedLoss,
}

impl Guidance {
    fn text(&self) -> String {
        match self {
            Guidance::YourMove => {
                "Your move - click a piece, then a highlighted square".to_owned()
            }
            Guidance::YourMoveCheck => {
                "Check! Your move - get your king to safety".to_owned()
            }
            Guidance::EngineThinking => "Engine is thinking...".to_owned(),
            Guidance::HintThinking => "Looking for a hint...".to_owned(),
            Guidance::CheckmateWin => "Checkmate - you win!".to_owned(),
            Guidance::CheckmateLoss => "Checkmate - the engine wins.".to_owned(),
            Guidance::Stalemate => "Draw by stalemate.".to_owned(),
            Guidance::Draw(reason) => format!("Draw by {reason}."),
            Guidance::ResignedLoss => "You resigned - the engine wins.".to_owned(),
        }
    }

    fn color(&self) -> Color32 {
        match self {
            Guidance::YourMove | Guidance::EngineThinking | Guidance::HintThinking => TEXT,
            Guidance::YourMoveCheck => WARN,
            Guidance::CheckmateWin => GOOD,
            Guidance::CheckmateLoss | Guidance::ResignedLoss => WARN,
            Guidance::Stalemate | Guidance::Draw(_) => TEXT,
        }
    }
}

/// Chooses the guidance line from the game state.
#[allow(clippy::too_many_arguments)]
fn guidance_for(
    status: &GameStatus,
    player_turn: bool,
    in_check: bool,
    engine_thinking: bool,
    hint_thinking: bool,
    player_white: bool,
    resigned: bool,
) -> Guidance {
    if resigned {
        return Guidance::ResignedLoss;
    }
    match status {
        GameStatus::Checkmate(winner) => {
            if (*winner == 0) == player_white {
                Guidance::CheckmateWin
            } else {
                Guidance::CheckmateLoss
            }
        }
        GameStatus::Stalemate => Guidance::Stalemate,
        GameStatus::Draw(reason) => Guidance::Draw(reason.clone()),
        GameStatus::Ongoing => {
            if hint_thinking {
                Guidance::HintThinking
            } else if engine_thinking || !player_turn {
                Guidance::EngineThinking
            } else if in_check {
                Guidance::YourMoveCheck
            } else {
                Guidance::YourMove
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Analysis helpers (pure, unit-testable)
// ---------------------------------------------------------------------------

/// White's share (0..=1) of the evaluation bar for a score in centipawns from
/// White's point of view, clamped to +/-5 pawns. `None` draws it even.
fn eval_bar_share(white_cp: Option<i32>) -> f32 {
    const CLAMP_CP: i32 = 500;
    let cp = white_cp.unwrap_or(0).clamp(-CLAMP_CP, CLAMP_CP);
    0.5 + cp as f32 / (2.0 * CLAMP_CP as f32)
}

/// Converts a score reported for the side to move into White's perspective.
fn white_perspective(score: i32, side_to_move: usize) -> i32 {
    if side_to_move == 0 {
        score
    } else {
        -score
    }
}

/// Material balance in centipawns, positive = White is ahead.
fn material_white_minus_black(pos: &Position) -> i32 {
    let mut score = 0;
    for sq in 0..64u8 {
        let piece = pos.piece_at(sq);
        if piece == 0 {
            continue;
        }
        let value = PIECE_VALUES[(piece & 7) as usize - 1];
        if piece_color(piece) == 0 {
            score += value;
        } else {
            score -= value;
        }
    }
    score
}

/// The piece captured by `mv` in `pos`, 0 for a quiet move (en passant aware).
fn captured_piece_on(pos: &Position, mv: Move) -> u8 {
    let direct = pos.piece_at(mv.to());
    if direct != 0 {
        return direct;
    }
    let moved = pos.piece_at(mv.from());
    // A pawn moving diagonally onto an empty square took en passant.
    if (moved & 7) as usize == PAWN && (mv.from() & 7) != (mv.to() & 7) {
        let captured_sq = if pos.side_to_move() == 0 {
            mv.to().wrapping_sub(8)
        } else {
            mv.to() + 8
        };
        return pos.piece_at(captured_sq);
    }
    0
}

/// Counts captured pieces per side (index 0..6 = pawn..king) by replaying the
/// move history. Fallback for `Game::captured_pieces` while it is a stub.
fn captured_from_history(history: &[(Position, Move)]) -> ([u32; 6], [u32; 6]) {
    let mut by_white = [0u32; 6];
    let mut by_black = [0u32; 6];
    for (pos, mv) in history {
        let captured = captured_piece_on(pos, *mv);
        if captured == 0 {
            continue;
        }
        let slot = ((captured & 7) as usize - 1).min(5);
        if pos.side_to_move() == 0 {
            by_white[slot] += 1;
        } else {
            by_black[slot] += 1;
        }
    }
    (by_white, by_black)
}

/// Picks the promotion move for `promo` (a piece type) out of the legal
/// options between two squares.
fn choose_promotion(options: &[Move], promo: u8) -> Option<Move> {
    options.iter().copied().find(|mv| mv.promo() == promo)
}

/// PGN result tag for the current state.
fn result_string(status: &GameStatus, resigned_winner: Option<usize>) -> &'static str {
    if let Some(winner) = resigned_winner {
        return if winner == 0 { "1-0" } else { "0-1" };
    }
    match status {
        GameStatus::Ongoing => "*",
        GameStatus::Checkmate(0) => "1-0",
        GameStatus::Checkmate(_) => "0-1",
        GameStatus::Stalemate | GameStatus::Draw(_) => "1/2-1/2",
    }
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn section_header(ui: &mut egui::Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(
        RichText::new(text.to_uppercase())
            .small()
            .strong()
            .color(MUTED),
    );
}

fn color_name(color: usize) -> &'static str {
    if color == 0 {
        "White"
    } else {
        "Black"
    }
}

fn score_color(score: i32) -> Color32 {
    if score > 20 {
        GOOD
    } else if score < -20 {
        WARN
    } else {
        TEXT
    }
}

fn format_score(cp: i32) -> String {
    if cp.abs() >= 10_000 {
        if cp > 0 {
            "mate".to_owned()
        } else {
            "-mate".to_owned()
        }
    } else {
        format!("{:+.2}", cp as f32 / 100.0)
    }
}

fn format_nodes(nodes: u64) -> String {
    if nodes >= 1_000_000 {
        format!("{:.1}M", nodes as f64 / 1_000_000.0)
    } else if nodes >= 1_000 {
        format!("{:.1}k", nodes as f64 / 1_000.0)
    } else {
        nodes.to_string()
    }
}

fn short_path(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_owned())
}

/// Human square name, e.g. `e2`.
fn square_name(sq: u8) -> String {
    let file = (b'a' + (sq & 7)) as char;
    let rank = (b'1' + (sq >> 3)) as char;
    format!("{file}{rank}")
}

/// Readable description of a move for the hint line, e.g. `e2 -> e4`.
fn describe_move(mv: Move) -> String {
    let promo = mv.promo() as usize;
    let promotion = if promo == KNIGHT {
        "=N"
    } else if promo == BISHOP {
        "=B"
    } else if promo == ROOK {
        "=R"
    } else if promo == QUEEN {
        "=Q"
    } else {
        ""
    };
    format!(
        "{} -> {}{promotion}",
        square_name(mv.from()),
        square_name(mv.to())
    )
}

fn modal_frame() -> Frame {
    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, Color32::from_rgb(60, 60, 72)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(18))
}

fn bullet(ui: &mut egui::Ui, text: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("•").strong().color(ACCENT));
        ui.label(text);
    });
}

/// Shared body of the help window.
fn help_content(ui: &mut egui::Ui) {
    ui.heading("How to play");
    ui.label(
        "You play against the Pawnstorm engine. Click one of your pieces, then click \
         one of the highlighted squares - or drag the piece there. The engine replies \
         by itself.",
    );
    ui.add_space(4.0);
    ui.label(
        RichText::new(
            "When a pawn reaches the last rank a small window asks which piece you want.",
        )
        .small()
        .color(MUTED),
    );

    ui.add_space(10.0);
    ui.heading("Shortcuts");
    egui::Grid::new("help_shortcuts")
        .num_columns(2)
        .spacing([18.0, 4.0])
        .show(ui, |ui| {
            for (key, what) in [
                ("N", "New game"),
                ("U", "Undo your last move"),
                ("H", "Hint from the engine"),
                ("F", "Flip the board"),
                ("Esc", "Clear selection / close this window"),
                ("? or F1", "Open this help"),
            ] {
                ui.label(RichText::new(key).monospace().strong().color(ACCENT));
                ui.label(what);
                ui.end_row();
            }
        });

    ui.add_space(10.0);
    ui.heading("Difficulty");
    ui.label(
        "Beginner searches 2 plies, Normal 6, Expert 11. Custom lets you pick any \
         depth from 1 to 12. Deeper is stronger but slower.",
    );
    ui.add_space(4.0);
    ui.label(
        RichText::new(
            "Tips: use Copy FEN / Copy PGN to save a game, and Resign to end one early.",
        )
        .small()
        .color(MUTED),
    );
}

// ---------------------------------------------------------------------------
// Headless test constructor
// ---------------------------------------------------------------------------

#[cfg(test)]
impl ChessApp {
    /// App with no window, no settings file and no onboarding.
    fn headless(ctx: &egui::Context) -> Self {
        ChessApp {
            game: Game::new(PlayerSide::White),
            engine: EngineSession::new(None, 8),
            pieces: PieceSet::new(ctx),
            board_state: BoardState::default(),
            last_info: None,
            weights: None,
            difficulty: Difficulty::Easy,
            custom_depth: 6,
            weights_input: String::new(),
            side_choice: PlayerSide::White,
            player_side: PlayerSide::White,
            hint: None,
            hint_pending: false,
            search_key: None,
            engine_error: None,
            settings: Settings::default(),
            help_seen: false,
            show_onboarding: false,
            show_help: false,
            promotion: None,
            resigned: None,
            copied: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn click_selects_then_plays() {
        assert_eq!(click_action(None, &[], true, 12), ClickAction::Select(12));
        assert_eq!(
            click_action(Some(12), &[28, 20], true, 28),
            ClickAction::Play { from: 12, to: 28 }
        );
    }

    #[test]
    fn click_reselects_clears_and_ignores_targets() {
        // Clicking another own piece reselects it.
        assert_eq!(
            click_action(Some(12), &[28], true, 6),
            ClickAction::Select(6)
        );
        // Clicking an empty / enemy square that is not a target clears.
        assert_eq!(click_action(Some(12), &[28], false, 44), ClickAction::Clear);
        // Clicking the selected square again deselects.
        assert_eq!(click_action(Some(12), &[28], false, 12), ClickAction::Clear);
        // Nothing selected and nothing own: no-op.
        assert_eq!(click_action(None, &[], false, 44), ClickAction::Clear);
    }

    #[test]
    fn legal_target_beats_reselection() {
        // Even if the target holds a piece, a legal capture is played.
        assert_eq!(
            click_action(Some(12), &[28], true, 28),
            ClickAction::Play { from: 12, to: 28 }
        );
    }

    #[test]
    fn node_counts_are_compact() {
        assert_eq!(format_nodes(0), "0");
        assert_eq!(format_nodes(999), "999");
        assert_eq!(format_nodes(1_500), "1.5k");
        assert_eq!(format_nodes(2_400_000), "2.4M");
    }

    #[test]
    fn shortcuts_map_to_actions() {
        use egui::Key;
        assert_eq!(shortcut_for(Key::N), Some(Shortcut::NewGame));
        assert_eq!(shortcut_for(Key::U), Some(Shortcut::Undo));
        assert_eq!(shortcut_for(Key::H), Some(Shortcut::Hint));
        assert_eq!(shortcut_for(Key::F), Some(Shortcut::Flip));
        assert_eq!(shortcut_for(Key::Escape), Some(Shortcut::Escape));
        assert_eq!(shortcut_for(Key::Questionmark), Some(Shortcut::Help));
        assert_eq!(shortcut_for(Key::F1), Some(Shortcut::Help));
        assert_eq!(shortcut_for(Key::A), None);
        // Every listened-to key is actually mapped.
        for key in SHORTCUT_KEYS {
            assert!(shortcut_for(key).is_some(), "{key:?} is listened to but unmapped");
        }
    }

    #[test]
    fn guidance_plain_words() {
        let ongoing = GameStatus::Ongoing;
        assert_eq!(
            guidance_for(&ongoing, true, false, false, false, true, false),
            Guidance::YourMove
        );
        assert_eq!(
            guidance_for(&ongoing, true, true, false, false, true, false),
            Guidance::YourMoveCheck
        );
        assert_eq!(
            guidance_for(&ongoing, false, false, true, false, true, false),
            Guidance::EngineThinking
        );
        assert_eq!(
            guidance_for(&ongoing, true, false, false, true, true, false),
            Guidance::HintThinking
        );
        assert_eq!(
            guidance_for(&GameStatus::Checkmate(0), false, false, false, false, true, false),
            Guidance::CheckmateWin
        );
        assert_eq!(
            guidance_for(&GameStatus::Checkmate(1), false, false, false, false, true, false),
            Guidance::CheckmateLoss
        );
        // Same mate, but the player is black: the verdict flips.
        assert_eq!(
            guidance_for(&GameStatus::Checkmate(1), false, false, false, false, false, false),
            Guidance::CheckmateWin
        );
        assert_eq!(
            guidance_for(&GameStatus::Stalemate, true, false, false, false, true, false),
            Guidance::Stalemate
        );
        assert_eq!(
            guidance_for(
                &GameStatus::Draw("50-move rule".to_owned()),
                true,
                false,
                false,
                false,
                true,
                false
            ),
            Guidance::Draw("50-move rule".to_owned())
        );
        // Resignation outranks everything else.
        assert_eq!(
            guidance_for(&ongoing, true, false, false, false, true, true),
            Guidance::ResignedLoss
        );
    }

    #[test]
    fn guidance_texts_say_what_to_do() {
        assert!(Guidance::YourMove.text().contains("click a piece"));
        assert!(Guidance::EngineThinking.text().contains("thinking"));
        assert!(Guidance::YourMoveCheck.text().starts_with("Check!"));
        assert!(Guidance::CheckmateWin.text().contains("you win"));
        assert!(Guidance::CheckmateLoss.text().contains("engine wins"));
        assert!(Guidance::Draw("threefold repetition".to_owned())
            .text()
            .contains("threefold repetition"));
    }

    #[test]
    fn eval_bar_is_clamped_to_five_pawns() {
        assert!((eval_bar_share(None) - 0.5).abs() < 1e-6);
        assert!((eval_bar_share(Some(0)) - 0.5).abs() < 1e-6);
        assert!((eval_bar_share(Some(250)) - 0.75).abs() < 1e-6);
        assert!((eval_bar_share(Some(500)) - 1.0).abs() < 1e-6);
        assert!((eval_bar_share(Some(100_000)) - 1.0).abs() < 1e-6);
        assert!((eval_bar_share(Some(-500)) - 0.0).abs() < 1e-6);
        assert!((eval_bar_share(Some(-100_000)) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn engine_score_is_shown_from_whites_view() {
        assert_eq!(white_perspective(120, 0), 120);
        assert_eq!(white_perspective(120, 1), -120);
        assert_eq!(white_perspective(-30, 0), -30);
        assert_eq!(white_perspective(-30, 1), 30);
    }

    #[test]
    fn squares_and_moves_are_named_readably() {
        assert_eq!(square_name(0), "a1");
        assert_eq!(square_name(12), "e2");
        assert_eq!(square_name(63), "h8");
        assert_eq!(describe_move(Move::new(12, 28)), "e2 -> e4");
        assert_eq!(
            describe_move(Move::with_promo(12, 28, QUEEN as u8)),
            "e2 -> e4=Q"
        );
        assert_eq!(
            describe_move(Move::with_promo(12, 28, KNIGHT as u8)),
            "e2 -> e4=N"
        );
    }

    #[test]
    fn material_counts_captures() {
        let mut game = Game::new(PlayerSide::White);
        assert_eq!(material_white_minus_black(game.position()), 0);
        game.push_move(Move::new(12, 28)); // e2e4
        game.push_move(Move::new(51, 35)); // d7d5
        game.push_move(Move::new(28, 35)); // exd5
        assert_eq!(material_white_minus_black(game.position()), 100);
        let (by_white, by_black) = captured_from_history(game.history());
        assert_eq!(by_white[0], 1, "white took a pawn");
        assert_eq!(by_black, [0; 6]);
    }

    #[test]
    fn captured_pawn_on_en_passant() {
        let mut game = Game::new(PlayerSide::White);
        for (from, to) in [(12u8, 28u8), (48, 40), (28, 36), (51, 35), (36, 43)] {
            let legal = game
                .legal_moves()
                .into_iter()
                .find(|mv| mv.from() == from && mv.to() == to)
                .unwrap_or_else(|| panic!("{from}->{to} should be legal"));
            game.push_move(legal);
        }
        let (by_white, by_black) = captured_from_history(game.history());
        assert_eq!(by_white[0], 1, "the en-passant pawn counts as captured");
        assert_eq!(by_black, [0; 6]);
        assert_eq!(material_white_minus_black(game.position()), 100);
    }

    #[test]
    fn promotion_options_and_choice() {
        let pos = Position::from_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1").unwrap();
        let game = Game::from_position(pos, true);
        let options: Vec<Move> = game
            .legal_moves()
            .into_iter()
            .filter(|mv| mv.from() == 48 && mv.to() == 56)
            .collect();
        assert_eq!(options.len(), 4, "queen, rook, bishop and knight");
        for (promo, label) in PROMOTION_CHOICES {
            assert!(
                choose_promotion(&options, promo).is_some(),
                "missing {label} promotion"
            );
        }
        assert_eq!(
            choose_promotion(&options, QUEEN as u8).map(|mv| mv.promo()),
            Some(QUEEN as u8)
        );
        // A pawn is not a promotion option.
        assert!(choose_promotion(&options, 1).is_none());
    }

    #[test]
    fn pgn_results_follow_the_status() {
        assert_eq!(result_string(&GameStatus::Ongoing, None), "*");
        assert_eq!(result_string(&GameStatus::Checkmate(0), None), "1-0");
        assert_eq!(result_string(&GameStatus::Checkmate(1), None), "0-1");
        assert_eq!(result_string(&GameStatus::Stalemate, None), "1/2-1/2");
        assert_eq!(
            result_string(&GameStatus::Draw("x".to_owned()), None),
            "1/2-1/2"
        );
        assert_eq!(result_string(&GameStatus::Ongoing, Some(0)), "1-0");
        assert_eq!(result_string(&GameStatus::Ongoing, Some(1)), "0-1");
    }

    #[test]
    fn pgn_export_contains_the_moves() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        app.play_move(Move::new(12, 28)); // e2e4
        let pgn = app.pgn_text();
        assert!(pgn.contains("[Result \"*\"]"), "{pgn}");
        assert!(pgn.contains("1. e4"), "{pgn}");
        assert_eq!(app.history_labels(), vec!["e4".to_owned()]);
    }

    #[test]
    fn onboarding_and_promotion_modals_render() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        app.show_onboarding = true;
        let raw_input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 700.0),
            )),
            ..Default::default()
        };
        let mut output = ctx.run_ui(raw_input(), |ui| app.modals(ui.ctx()));
        output.textures_delta.clear();
        assert!(app.show_onboarding, "without input the welcome window stays open");

        app.show_onboarding = false;
        app.promotion = Some(PromotionPrompt {
            from: 48,
            to: 56,
            options: PROMOTION_CHOICES
                .iter()
                .map(|(promo, _)| Move::with_promo(48, 56, *promo))
                .collect(),
        });
        let mut output = ctx.run_ui(raw_input(), |ui| app.modals(ui.ctx()));
        output.textures_delta.clear();
        assert!(app.promotion.is_some(), "without a choice the picker stays open");
    }
}

#[cfg(test)]
mod interaction_tests {
    use super::*;
    use egui::{Event, PointerButton, Pos2, Rect};

    fn pass(ctx: &egui::Context, app: &mut ChessApp, events: Vec<Event>) -> Rect {
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 800.0))),
            ..Default::default()
        };
        input.events = events;
        let mut board_rect = Rect::NOTHING;
        let mut output = ctx.run_ui(input, |ui| {
            app.board_area(ui);
            if let Some(resp) = ui.ctx().read_response(egui::Id::unique("pawnstorm_chessboard")) {
                board_rect = resp.rect;
            }
        });
        output.textures_delta.clear();
        board_rect
    }

    fn press_release(ctx: &egui::Context, app: &mut ChessApp, pos: Pos2) {
        pass(
            ctx,
            app,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                },
            ],
        );
        pass(
            ctx,
            app,
            vec![Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Default::default(),
            }],
        );
    }

    #[test]
    fn clicking_e2_then_e4_plays_the_move() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        let rect = pass(&ctx, &mut app, vec![]);
        assert!(rect.width() > 0.0, "board must be laid out");
        let e2 = crate::gui::board_widget::square_rect(rect, 12, false).center();
        let e4 = crate::gui::board_widget::square_rect(rect, 28, false).center();

        press_release(&ctx, &mut app, e2);
        assert_eq!(app.board_state.selected, Some(12), "clicking e2 selects the pawn");

        press_release(&ctx, &mut app, e4);
        assert_eq!(
            app.game.history().first().map(|(_, mv)| *mv),
            Some(Move::new(12, 28)),
            "clicking e4 plays e2e4"
        );
    }

    #[test]
    fn dragging_e2_to_e4_plays_the_move() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        let rect = pass(&ctx, &mut app, vec![]);
        let e2 = crate::gui::board_widget::square_rect(rect, 12, false).center();
        let e4 = crate::gui::board_widget::square_rect(rect, 28, false).center();

        // Press on e2 ...
        pass(
            &ctx,
            &mut app,
            vec![
                Event::PointerMoved(e2),
                Event::PointerButton {
                    pos: e2,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                },
            ],
        );
        // ... drag over e4 ...
        pass(&ctx, &mut app, vec![Event::PointerMoved(e4)]);
        // ... and release there.
        pass(
            &ctx,
            &mut app,
            vec![Event::PointerButton {
                pos: e4,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Default::default(),
            }],
        );

        assert_eq!(
            app.game.history().first().map(|(_, mv)| *mv),
            Some(Move::new(12, 28)),
            "dragging e2 to e4 plays e2e4"
        );
    }

    #[test]
    fn right_click_clears_the_selection() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        let rect = pass(&ctx, &mut app, vec![]);
        let e2 = crate::gui::board_widget::square_rect(rect, 12, false).center();

        press_release(&ctx, &mut app, e2);
        assert_eq!(app.board_state.selected, Some(12));

        for pressed in [true, false] {
            pass(
                &ctx,
                &mut app,
                vec![Event::PointerButton {
                    pos: e2,
                    button: PointerButton::Secondary,
                    pressed,
                    modifiers: Default::default(),
                }],
            );
        }
        assert_eq!(app.board_state.selected, None, "right click drops the selection");
    }

    #[test]
    fn clicking_a_promotion_opens_the_picker_instead_of_queening() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        // A position where White's a7 pawn can promote.
        let pos = Position::from_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1").unwrap();
        app.game = Game::from_position(pos, true);
        app.sync_board();

        let rect = pass(&ctx, &mut app, vec![]);
        let a7 = crate::gui::board_widget::square_rect(rect, 48, false).center();
        let a8 = crate::gui::board_widget::square_rect(rect, 56, false).center();
        press_release(&ctx, &mut app, a7);
        press_release(&ctx, &mut app, a8);

        let prompt = app.promotion.as_ref().expect("promotion picker opens");
        assert_eq!(prompt.options.len(), 4);
        assert!(app.game.history().is_empty(), "nothing played before the choice");
    }
}

#[cfg(test)]
mod panel_layout_tests {
    use super::*;
    use egui::{Event, PointerButton, Pos2, Rect};

    fn pass(ctx: &egui::Context, app: &mut ChessApp, events: Vec<Event>) -> Rect {
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1100.0, 760.0))),
            ..Default::default()
        };
        input.events = events;
        let mut board_rect = Rect::NOTHING;
        let mut output = ctx.run_ui(input, |ui| {
            egui::Panel::right("side_panel")
                .exact_size(300.0)
                .resizable(false)
                .show_separator_line(false)
                .frame(Frame::new().fill(BG_PANEL).inner_margin(Margin::same(14)))
                .show(ui, |ui| app.side_panel(ui));
            egui::CentralPanel::default()
                .frame(Frame::new().fill(BG_WINDOW).inner_margin(Margin::same(14)))
                .show(ui, |ui| app.board_area(ui));
            if let Some(resp) = ui.ctx().read_response(egui::Id::unique("pawnstorm_chessboard")) {
                board_rect = resp.rect;
            }
        });
        output.textures_delta.clear();
        board_rect
    }

    fn press_release(ctx: &egui::Context, app: &mut ChessApp, pos: Pos2) {
        pass(ctx, app, vec![
            Event::PointerMoved(pos),
            Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers: Default::default() },
        ]);
        pass(ctx, app, vec![Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, modifiers: Default::default() }]);
    }

    #[test]
    fn clicking_works_inside_the_real_panel_layout() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        let rect = pass(&ctx, &mut app, vec![]);
        assert!(rect.width() > 0.0);
        let e2 = crate::gui::board_widget::square_rect(rect, 12, false).center();
        let e4 = crate::gui::board_widget::square_rect(rect, 28, false).center();
        press_release(&ctx, &mut app, e2);
        assert_eq!(app.board_state.selected, Some(12));
        press_release(&ctx, &mut app, e4);
        assert_eq!(app.game.history().first().map(|(_, mv)| *mv), Some(Move::new(12, 28)));
    }
}
