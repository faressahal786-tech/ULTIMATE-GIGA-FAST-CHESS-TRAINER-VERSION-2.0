//! Application shell: layout, wiring between the board widget, the game
//! state and the engine session.

use eframe::egui;
use egui::{
    Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, RichText, Stroke,
    TextStyle,
};

use crate::board::{piece_color, Move};

use crate::gui::{
    board_widget::{show_board, BoardResponse, BoardState},
    engine_session::{EngineEvent, EngineSession},
    game::{Game, GameStatus, PlayerSide},
    pieces::PieceSet,
};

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
// App
// ---------------------------------------------------------------------------

pub struct ChessApp {
    pub game: Game,
    pub engine: EngineSession,
    pub pieces: PieceSet,
    pub board_state: BoardState,
    pub depth: u32,
    pub last_info: Option<EngineEvent>,
    pub weights: Option<String>,

    /// Text currently typed into the NNUE weights path field.
    weights_input: String,
    /// Side picked in the "New game" combo box.
    side_choice: PlayerSide,
    /// Best move of the last hint search, shown but not played.
    hint: Option<Move>,
    /// The search currently running was started by the Hint button.
    hint_pending: bool,
    /// Zobrist key of the position the running search was started on; the
    /// engine's answer is stale (and ignored) if the position has changed.
    search_key: Option<u64>,
    engine_error: Option<String>,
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
        let pieces = PieceSet::new(&cc.egui_ctx);
        ChessApp {
            game: Game::new(PlayerSide::White),
            engine: EngineSession::new(None, 32),
            pieces,
            board_state: BoardState::default(),
            depth: 8,
            last_info: None,
            weights: None,
            weights_input: String::new(),
            side_choice: PlayerSide::White,
            hint: None,
            hint_pending: false,
            search_key: None,
            engine_error: None,
        }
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
        if hint {
            self.hint = None;
        }
        self.engine
            .search(self.game.position().clone(), self.depth);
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
            return;
        }
        if matches!(self.game.status(), GameStatus::Ongoing) {
            self.game.push_move(mv);
            self.hint = None;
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

    fn on_square_click(&mut self, sq: u8) {
        if !matches!(self.game.status(), GameStatus::Ongoing) || !self.game.player_turn() {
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
                if let Some(mv) = self.game.try_play(from, to) {
                    self.hint = None;
                    self.cancel_search();
                    self.board_state.last_move = Some((mv.from(), mv.to()));
                    self.update_check_square();
                    self.maybe_engine_move();
                }
            }
        }
    }

    fn new_game(&mut self, side: PlayerSide) {
        self.cancel_search();
        self.game = Game::new(side);
        self.hint = None;
        self.engine_error = None;
        self.clear_selection();
        self.sync_board();
        self.maybe_engine_move();
    }

    fn undo(&mut self) {
        self.cancel_search();
        self.game.undo_to_player();
        self.hint = None;
        self.engine_error = None;
        self.clear_selection();
        self.sync_board();
        self.maybe_engine_move();
    }

    fn flip(&mut self) {
        self.game.flip();
        self.board_state.flipped = self.game.flipped();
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
    }

    // -- layout ------------------------------------------------------------

    fn board_area(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let raw = avail.x.min(avail.y).max(64.0);
        // Snap to a whole number of squares so every square is exactly equal.
        let size = ((raw / 8.0).floor() * 8.0).max(64.0);

        let response = ui
            .vertical_centered(|ui| {
                ui.add_space(((avail.y - size) * 0.5).max(0.0));
                show_board(
                    ui,
                    self.game.position(),
                    &self.board_state,
                    &self.pieces,
                    size,
                )
            })
            .inner;

        if let BoardResponse::Click(sq) = response {
            self.on_square_click(sq);
        }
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
                let pos = self.game.position();
                match self.game.status() {
                    GameStatus::Ongoing => {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!("{} to move", color_name(pos.side_to_move())))
                                    .strong()
                                    .size(16.0),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let who = if self.game.player_turn() { "you" } else { "engine" };
                                ui.label(RichText::new(who).small().color(MUTED));
                            });
                        });
                        if pos.in_check() {
                            ui.label(RichText::new("Check!").strong().color(WARN));
                        }
                    }
                    GameStatus::Checkmate(winner) => {
                        ui.label(RichText::new("Checkmate").strong().size(16.0).color(GOOD));
                        ui.label(format!("{} wins", color_name(winner)));
                    }
                    GameStatus::Stalemate => {
                        ui.label(RichText::new("Stalemate").strong().size(16.0));
                        ui.label(RichText::new("draw").color(MUTED));
                    }
                    GameStatus::Draw(reason) => {
                        ui.label(RichText::new("Draw").strong().size(16.0));
                        ui.label(RichText::new(reason).small().color(MUTED));
                    }
                }
                if let Some(hint) = self.hint {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("Hint: {hint:?}"))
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
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("depth {depth}")).monospace());
                            ui.label(
                                RichText::new(format!("{:+.2}", *score as f32 / 100.0))
                                    .monospace()
                                    .strong()
                                    .color(score_color(*score)),
                            );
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
                        ui.label(RichText::new("idle").color(MUTED));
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
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if history.is_empty() {
                    ui.label(RichText::new("no moves yet").italics().color(MUTED));
                    return;
                }
                egui::Grid::new("move_list")
                    .num_columns(2)
                    .spacing([12.0, 3.0])
                    .show(ui, |ui| {
                        for (idx, (pos, mv)) in history.iter().enumerate() {
                            let last = idx + 1 == history.len();
                            let number = if pos.side_to_move() == 0 {
                                format!("{}.", pos.fullmove)
                            } else {
                                format!("{}...", pos.fullmove)
                            };
                            ui.monospace(RichText::new(number).color(MUTED));
                            let text = RichText::new(format!("{mv:?}")).monospace();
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
        let can_hint = matches!(self.game.status(), GameStatus::Ongoing)
            && self.game.player_turn()
            && !self.engine.is_searching();

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(can_undo, egui::Button::new("Undo"))
                .clicked()
            {
                self.undo();
            }
            if ui
                .add_enabled(can_hint, egui::Button::new("Hint"))
                .clicked()
            {
                self.start_search(true);
            }
            if ui.button("Flip").clicked() {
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
                });
            if ui.button("New game").clicked() {
                self.new_game(self.side_choice);
            }
        });

        ui.add_space(2.0);
        ui.add(egui::Slider::new(&mut self.depth, 1..=12).text("Depth"));

        ui.add_space(4.0);
        ui.label(RichText::new("NNUE weights").small().color(MUTED));
        ui.horizontal(|ui| {
            let button_width = 52.0;
            ui.add(
                egui::TextEdit::singleline(&mut self.weights_input)
                    .hint_text("path to weights (optional)")
                    .desired_width((ui.available_width() - button_width - 8.0).max(80.0)),
            );
            if ui.button("Load").clicked() {
                self.load_weights();
            }
        });
        let evaluator = match &self.weights {
            Some(path) => RichText::new(short_path(path)).small().color(ACCENT),
            None => RichText::new("classical evaluator").small().color(MUTED),
        };
        ui.label(evaluator);
    }
}

impl eframe::App for ChessApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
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
}

#[cfg(test)]
mod interaction_tests {
    use super::*;
    use egui::{Event, PointerButton, Pos2, Rect};

    fn headless(ctx: &egui::Context) -> ChessApp {
        ChessApp {
            game: Game::new(PlayerSide::White),
            engine: EngineSession::new(None, 8),
            pieces: PieceSet::new(ctx),
            board_state: BoardState::default(),
            depth: 4,
            last_info: None,
            weights: None,
            weights_input: String::new(),
            side_choice: PlayerSide::White,
            hint: None,
            hint_pending: false,
            search_key: None,
            engine_error: None,
        }
    }

    fn pass(ctx: &egui::Context, app: &mut ChessApp, events: Vec<Event>) -> Rect {
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 800.0))),
            ..Default::default()
        };
        input.events = events;
        let mut board_rect = Rect::NOTHING;
        let mut output = ctx.run_ui(input, |ui| {
            app.board_area(ui);
            if let Some(resp) = ui.ctx().read_response(egui::Id::new("pawnstorm_chessboard")) {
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
        let mut app = headless(&ctx);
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
}

#[cfg(test)]
mod panel_layout_tests {
    use super::*;
    use egui::{Event, PointerButton, Pos2, Rect};

    fn headless(ctx: &egui::Context) -> ChessApp {
        ChessApp {
            game: Game::new(PlayerSide::White),
            engine: EngineSession::new(None, 8),
            pieces: PieceSet::new(ctx),
            board_state: BoardState::default(),
            depth: 4,
            last_info: None,
            weights: None,
            weights_input: String::new(),
            side_choice: PlayerSide::White,
            hint: None,
            hint_pending: false,
            search_key: None,
            engine_error: None,
        }
    }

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
            if let Some(resp) = ui.ctx().read_response(egui::Id::new("pawnstorm_chessboard")) {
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
        let mut app = headless(&ctx);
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
