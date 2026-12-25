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
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::board::{piece_color, Move, Position, BISHOP, KNIGHT, PAWN, QUEEN, ROOK};
use crate::rng::Rng;

use crate::gui::{
    board_widget::{show_board, BoardResponse, BoardState},
    engine_session::{EngineEvent, EngineSession},
    game::{Game, GameStatus, PlayerSide},
    pieces::PieceSet,
    training::{TrainingController, TrainingStatus},
};

use crate::gui::settings::{Difficulty, Settings, TimeControl, TrainingDevice};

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
const SHORTCUT_KEYS: [egui::Key; 8] = [
    egui::Key::N,
    egui::Key::U,
    egui::Key::H,
    egui::Key::F,
    egui::Key::A,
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

// Feature flags for `game.rs` / `training.rs` methods that were `todo!()`
// stubs. The app (and its tests) must never call a stub, so every call sits
// behind one of these flags. All three are implemented in this build.
const PGN_IMPORT_READY: bool = true;
const REDO_READY: bool = true;
const TRAINING_READY: bool = true;

/// How many principal variations analysis mode reports.
const ANALYSIS_LINES: usize = 3;

/// Height of the evaluation graph, in points.
const EVAL_GRAPH_HEIGHT: f32 = 56.0;

/// A MultiPV line found by analysis mode.
#[derive(Clone, Debug, PartialEq)]
struct AnalysisLine {
    /// Score in centipawns from White's point of view.
    white_score: i32,
    depth: u32,
    pv: Vec<Move>,
}

/// Side-panel tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum SideTab {
    #[default]
    Game,
    Analysis,
    Train,
    Games,
}

impl SideTab {
    const ALL: [(SideTab, &'static str); 4] = [
        (SideTab::Game, "Game"),
        (SideTab::Analysis, "Analysis"),
        (SideTab::Train, "Train"),
        (SideTab::Games, "Games"),
    ];

    fn tooltip(self) -> &'static str {
        match self {
            SideTab::Game => "The board controls, clocks and move list",
            SideTab::Analysis => "MultiPV analysis and the evaluation graph",
            SideTab::Train => "Train the neural network on this machine",
            SideTab::Games => "Import PGN games and load saved ones",
        }
    }
}

/// Two chess clocks, one per side, in seconds.
#[derive(Clone, Debug)]
struct ChessClock {
    white: f64,
    black: f64,
    increment: f64,
    enabled: bool,
}

impl ChessClock {
    fn new(control: TimeControl) -> ChessClock {
        let base = control.initial_secs().unwrap_or(0.0);
        ChessClock {
            white: base,
            black: base,
            increment: control.increment_secs(),
            enabled: control.initial_secs().is_some(),
        }
    }

    fn reset(&mut self, control: TimeControl) {
        *self = ChessClock::new(control);
    }

    fn seconds(&self, side: usize) -> f64 {
        if side == 0 {
            self.white
        } else {
            self.black
        }
    }

    fn set(&mut self, side: usize, value: f64) {
        if side == 0 {
            self.white = value;
        } else {
            self.black = value;
        }
    }

    /// Takes `dt` seconds off `side`. Returns true when it flags exactly now.
    fn tick(&mut self, side: usize, dt: f64) -> bool {
        if !self.enabled {
            return false;
        }
        let before = self.seconds(side);
        let after = tick_clock_value(before, dt);
        self.set(side, after);
        before > 0.0 && after <= 0.0
    }

    /// Adds the increment after `side` played a move.
    fn on_move(&mut self, side: usize) {
        if !self.enabled {
            return;
        }
        let after = clock_after_move(self.seconds(side), self.increment);
        self.set(side, after);
    }
}

/// Opening lines from `openings.txt`, as UCI move sequences from the start.
#[derive(Clone, Debug, Default)]
struct OpeningBook {
    lines: Vec<Vec<Move>>,
}

impl OpeningBook {
    /// Parses the book text: one line per opening, `#` starts a comment,
    /// malformed lines are skipped.
    fn parse(text: &str) -> OpeningBook {
        let mut lines = Vec::new();
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let moves: Option<Vec<Move>> = line.split_whitespace().map(parse_uci_move).collect();
            if let Some(moves) = moves {
                if !moves.is_empty() {
                    lines.push(moves);
                }
            }
        }
        OpeningBook { lines }
    }

    /// Reads a book file; a missing or unreadable file is an empty book.
    fn load(path: &Path) -> OpeningBook {
        match std::fs::read_to_string(path) {
            Ok(text) => OpeningBook::parse(&text),
            Err(_) => OpeningBook::default(),
        }
    }

    fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Every distinct book continuation that follows exactly `history`.
    fn continuations(&self, history: &[Move]) -> Vec<Move> {
        let mut out = Vec::new();
        for line in &self.lines {
            if line.len() > history.len() && line[..history.len()] == *history {
                let mv = line[history.len()];
                if !out.contains(&mv) {
                    out.push(mv);
                }
            }
        }
        out
    }

    /// A random continuation for `history`, if the book knows one.
    fn random_continuation(&self, history: &[Move], rng: &mut Rng) -> Option<Move> {
        let options = self.continuations(history);
        if options.is_empty() {
            return None;
        }
        Some(options[rng.below(options.len() as u32) as usize])
    }
}

/// Parses a UCI move like `e2e4` or `a7a8q`.
fn parse_uci_move(text: &str) -> Option<Move> {
    let bytes = text.as_bytes();
    if bytes.len() < 4 || bytes.len() > 5 {
        return None;
    }
    let square = |file: u8, rank: u8| -> Option<u8> {
        if !(b'a'..=b'h').contains(&file) || !(b'1'..=b'8').contains(&rank) {
            return None;
        }
        Some((rank - b'1') * 8 + (file - b'a'))
    };
    let from = square(bytes[0], bytes[1])?;
    let to = square(bytes[2], bytes[3])?;
    let promo = match bytes.get(4) {
        None => 0,
        Some(b'n') => KNIGHT as u8,
        Some(b'b') => BISHOP as u8,
        Some(b'r') => ROOK as u8,
        Some(b'q') => QUEEN as u8,
        Some(_) => return None,
    };
    Some(if promo == 0 {
        Move::new(from, to)
    } else {
        Move::with_promo(from, to, promo)
    })
}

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
    /// Clock preset, the running clocks and the winner after a flag.
    time_control: TimeControl,
    clocks: ChessClock,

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
    /// Winner color when a clock ran out.
    flagged: Option<usize>,
    /// Short "FEN copied" / "PGN copied" feedback under the copy buttons.
    copied: Option<String>,

    /// Which side-panel tab is open.
    side_tab: SideTab,
    /// Analysis mode: continuous MultiPV search of the current position.
    analysis_on: bool,
    analysis_lines: Vec<AnalysisLine>,
    /// Best moves already covered by `analysis_lines`; excluded from the next
    /// root move set so each search returns the next-best line.
    analysis_excluded: Vec<Move>,
    /// Position key the analysis belongs to (stale lines are dropped).
    analysis_key: Option<u64>,
    /// Search depth for analysis lines.
    analysis_depth: u32,
    /// A search started by analysis mode is in flight.
    analysis_pending: bool,
    /// Nothing more to search (mate, no legal moves, or a repeated line).
    analysis_finished: bool,
    /// Engine score after every move, from White's point of view. Index 0 is
    /// the starting position.
    evals: Vec<i32>,
    /// Opening book: on/off, the parsed lines and the RNG picking among them.
    book_on: bool,
    book: OpeningBook,
    book_rng: Rng,
    /// PGN paste modal.
    show_import: bool,
    pgn_input: String,
    pgn_error: Option<String>,
    /// `*.pgn` file names under `<project>/games`, newest first.
    saved_games: Vec<String>,
    /// The finished game of this session was already written to disk.
    saved_result: bool,
    /// Embedded training controls and their latest metrics.
    training: TrainingController,
    training_status: TrainingStatus,
    training_run_dir: String,
    training_generations: u32,
    /// Compute device chosen for the embedded trainer.
    training_device: TrainingDevice,
    training_error: Option<String>,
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
        let mut app = ChessApp {
            game,
            engine,
            pieces,
            board_state,
            last_info: None,
            weights: settings.weights.clone(),
            difficulty: settings.difficulty,
            custom_depth: settings.custom_depth.clamp(1, 12),
            time_control: settings.time_control,
            clocks: ChessClock::new(settings.time_control),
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
            flagged: None,
            copied: None,
            side_tab: SideTab::Game,
            analysis_on: false,
            analysis_lines: Vec::new(),
            analysis_excluded: Vec::new(),
            analysis_key: None,
            analysis_depth: 8,
            analysis_pending: false,
            analysis_finished: false,
            evals: vec![0],
            book_on: settings.book,
            book: OpeningBook::load(&project_root().join("openings.txt")),
            book_rng: Rng::new(time_seed()),
            show_import: false,
            pgn_input: String::new(),
            pgn_error: None,
            saved_games: Vec::new(),
            saved_result: false,
            training: TrainingController::new(),
            training_status: TrainingStatus::default(),
            training_run_dir: "runs/pawnstorm".to_owned(),
            training_generations: 10,
            training_device: settings.train_device,
            training_error: None,
            settings,
        };
        app.saved_games = list_saved_games(&games_dir());
        app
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
        self.resigned.is_some()
            || self.flagged.is_some()
            || !matches!(self.game.status(), GameStatus::Ongoing)
    }

    fn can_hint(&self) -> bool {
        matches!(self.game.status(), GameStatus::Ongoing)
            && self.game.player_turn()
            && !self.engine.is_searching()
            && self.resigned.is_none()
            && self.flagged.is_none()
            && self.promotion.is_none()
    }

    fn any_modal(&self) -> bool {
        self.show_onboarding
            || self.show_help
            || self.show_import
            || self.promotion.is_some()
    }

    /// One-line description of what the player should do or expect next.
    fn guidance(&self) -> Guidance {
        // A flag is the one ending `guidance_for` does not know about.
        if let Some(winner) = self.flagged {
            return Guidance::Flagged {
                player_won: winner == self.player_color(),
            };
        }
        guidance_for(
            &self.game.status(),
            self.game.player_turn(),
            self.game.position().in_check(),
            self.engine.is_searching() && !self.hint_pending && !self.analysis_pending,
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
        self.settings.time_control = self.time_control;
        self.settings.book = self.book_on;
        self.settings.train_device = self.training_device;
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
                    self.analysis_pending = false;
                }
            }
        }

        self.maybe_engine_move();
        self.analysis_step();
        self.tick_clock(ctx);
        self.maybe_autosave();

        if self.engine.is_searching() || self.clocks_running() {
            ctx.request_repaint();
        }
    }

    /// If the engine is to move, play a book move or start a search (unless a
    /// search is already running).
    fn maybe_engine_move(&mut self) {
        if self.search_key.is_some()
            || self.hint_pending
            || self.engine.is_searching()
            || self.engine_error.is_some()
            || self.resigned.is_some()
            || self.flagged.is_some()
            || self.promotion.is_some()
        {
            return;
        }
        if !matches!(self.game.status(), GameStatus::Ongoing) || self.game.player_turn() {
            return;
        }
        if self.book_on {
            if let Some(mv) = self.book_move() {
                self.play_engine_move(mv);
                return;
            }
        }
        self.start_search(false);
    }

    /// A random opening-book continuation for the moves played so far, kept
    /// only when it is legal in the current position.
    fn book_move(&mut self) -> Option<Move> {
        let history: Vec<Move> = self.game.history().iter().map(|(_, mv)| *mv).collect();
        let mv = self.book.random_continuation(&history, &mut self.book_rng)?;
        self.game.legal_moves().contains(&mv).then_some(mv)
    }

    /// Plays a move for the engine (a book reply, not a search result).
    fn play_engine_move(&mut self, mv: Move) {
        if !matches!(self.game.status(), GameStatus::Ongoing) {
            return;
        }
        let mover = self.game.position().side_to_move();
        let eval = self.best_known_white_eval();
        self.game.push_move(mv);
        self.evals.push(eval);
        self.clocks.on_move(mover);
        self.hint = None;
        self.board_state.hint_move = None;
        self.sync_board();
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
        // A hint/search takes over from analysis; analysis restarts later.
        self.analysis_pending = false;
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
        self.analysis_pending = false;
        self.last_info = None;
    }

    fn on_best_move(&mut self, mv: Move) {
        let expected = self.search_key.take();
        let info = self.last_info.take();

        // An analysis search ended: remember the line, not a game move.
        if std::mem::take(&mut self.analysis_pending) {
            if expected == Some(self.game.position().key) {
                match info {
                    Some(EngineEvent::Info { depth, score, pv, .. }) => {
                        self.push_analysis_line(depth, score, pv, mv)
                    }
                    _ if !mv.is_none() => self.push_analysis_line(0, 0, vec![mv], mv),
                    _ => self.analysis_finished = true,
                }
            }
            return;
        }

        let was_hint = std::mem::take(&mut self.hint_pending);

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
            let mover = self.game.position().side_to_move();
            let eval = match &info {
                Some(EngineEvent::Info { score, .. }) => white_perspective(*score, mover),
                _ => self.best_known_white_eval(),
            };
            self.game.push_move(mv);
            self.evals.push(eval);
            self.clocks.on_move(mover);
            self.hint = None;
            self.board_state.hint_move = None;
            self.sync_board();
        }
    }

    // -- analysis mode (MultiPV over sequential searches) ------------------

    /// Keeps analysis running: one search per PV line, each excluding the
    /// moves already reported.
    fn analysis_step(&mut self) {
        if !self.analysis_on {
            return;
        }
        let key = self.game.position().key;
        if self.analysis_key != Some(key) {
            self.reset_analysis(key);
        }
        if self.analysis_finished
            || self.analysis_lines.len() >= ANALYSIS_LINES
            || self.engine.is_searching()
            || self.hint_pending
            || self.resigned.is_some()
            || self.flagged.is_some()
            || self.promotion.is_some()
            || !matches!(self.game.status(), GameStatus::Ongoing)
            || !self.game.player_turn()
        {
            return;
        }
        let legal = self.game.legal_moves();
        let Some(root) = next_root_moves(&legal, &self.analysis_excluded) else {
            self.analysis_finished = true;
            return;
        };
        self.last_info = None;
        self.search_key = Some(key);
        self.analysis_pending = true;
        self.engine
            .search_with_root(self.game.position().clone(), self.analysis_depth.clamp(1, 12), Some(root));
    }

    fn reset_analysis(&mut self, key: u64) {
        self.analysis_lines.clear();
        self.analysis_excluded.clear();
        self.analysis_finished = false;
        self.analysis_key = Some(key);
        self.board_state.pv_arrows.clear();
    }

    /// Drops lines and arrows but keeps the Analysis toggle untouched.
    fn reset_analysis_state(&mut self) {
        self.analysis_pending = false;
        self.analysis_lines.clear();
        self.analysis_excluded.clear();
        self.analysis_finished = false;
        self.analysis_key = None;
        self.board_state.pv_arrows.clear();
    }

    /// Turns analysis mode on or off, stopping its search when it goes off.
    fn set_analysis(&mut self, on: bool) {
        if self.analysis_on == on {
            return;
        }
        self.analysis_on = on;
        if on {
            // Bring the lines into view: the toggle lives in several places.
            self.side_tab = SideTab::Analysis;
            self.analysis_key = None;
            return;
        }
        if self.analysis_pending {
            if self.engine.is_searching() {
                self.engine.stop();
            }
            // The late BestMove must not be mistaken for a game move.
            self.search_key = None;
            self.last_info = None;
        }
        self.reset_analysis_state();
    }

    /// Stores a finished MultiPV line and excludes its first move.
    fn push_analysis_line(&mut self, depth: u32, score: i32, pv: Vec<Move>, fallback: Move) {
        let side = self.game.position().side_to_move();
        let first = pv.first().copied().unwrap_or(fallback);
        if first.is_none() {
            self.analysis_finished = true;
            return;
        }
        if self.analysis_excluded.contains(&first) {
            // The root restriction did not take effect; stop instead of
            // searching the same line forever.
            self.analysis_finished = true;
            return;
        }
        self.analysis_excluded.push(first);
        self.analysis_lines.push(AnalysisLine {
            white_score: white_perspective(score, side),
            depth,
            pv,
        });
        self.sync_pv_arrows();
    }

    fn sync_pv_arrows(&mut self) {
        self.board_state.pv_arrows = pv_arrows(&self.analysis_lines);
    }

    // -- clocks ------------------------------------------------------------

    fn clocks_running(&self) -> bool {
        self.clocks.enabled
            && !self.is_game_over()
            && matches!(self.game.status(), GameStatus::Ongoing)
    }

    /// Counts the side-to-move clock down by the frame time and flags at 0.
    fn tick_clock(&mut self, ctx: &egui::Context) {
        if !self.clocks_running() {
            return;
        }
        // Clamp so a stalled window cannot lose minutes in one frame.
        let dt = ctx.input(|input| input.stable_dt).min(0.25) as f64;
        let side = self.game.position().side_to_move();
        if self.clocks.tick(side, dt) {
            self.flagged = Some(1 - side);
            self.cancel_search();
            self.clear_selection();
            self.hint = None;
            self.board_state.hint_move = None;
        }
    }

    // -- saving ------------------------------------------------------------

    /// Writes a finished game to `<project>/games` once, as a PGN.
    fn maybe_autosave(&mut self) {
        if self.saved_result || !self.is_game_over() || self.game.history().is_empty() {
            return;
        }
        self.saved_result = true;
        let dir = games_dir();
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let path = unique_game_path(&dir, epoch_secs());
        if std::fs::write(path, self.pgn_text()).is_ok() {
            self.refresh_saved_games();
        }
    }

    fn refresh_saved_games(&mut self) {
        self.saved_games = list_saved_games(&games_dir());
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
            || self.flagged.is_some()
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
            || self.flagged.is_some()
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
        let mover = self.game.position().side_to_move();
        let eval = self.best_known_white_eval();
        self.game.push_move(mv);
        self.evals.push(eval);
        self.clocks.on_move(mover);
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
        self.flagged = None;
        self.promotion = None;
        self.engine_error = None;
        self.clear_selection();
        self.board_state.hint_move = None;
        self.evals = vec![0];
        self.clocks.reset(self.time_control);
        self.saved_result = false;
        self.reset_analysis_state();
        self.sync_board();
        self.persist();
        self.maybe_engine_move();
    }

    fn undo(&mut self) {
        self.cancel_search();
        self.game.undo_to_player();
        self.hint = None;
        self.resigned = None;
        self.flagged = None;
        self.promotion = None;
        self.engine_error = None;
        self.clear_selection();
        self.board_state.hint_move = None;
        // One evaluation per position: keep the entries that still have a
        // position, drop the rest.
        self.evals.truncate(self.game.history().len() + 1);
        self.saved_result = false;
        self.reset_analysis_state();
        self.sync_board();
        self.maybe_engine_move();
    }

    /// Redoes the last undone move (only once `game.rs` implements it).
    fn redo(&mut self) {
        if !REDO_READY {
            return;
        }
        self.cancel_search();
        if self.game.redo() {
            // Keep one evaluation per move, like a played move.
            let eval = self.best_known_white_eval();
            self.evals.push(eval);
            self.sync_board();
            self.maybe_engine_move();
        }
    }

    fn can_redo(&self) -> bool {
        REDO_READY && self.game.can_redo()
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
        // Ctrl+Y redo needs a modifier, so it is handled apart from the
        // single-key shortcuts.
        if ctx.input(|input| input.modifiers.command && input.key_pressed(egui::Key::Y)) {
            self.redo();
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
                Shortcut::Analyze => self.set_analysis(!self.analysis_on),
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

        ui.add_space(2.0);
        ui.horizontal(|ui| {
            for (tab, label) in SideTab::ALL {
                if ui
                    .selectable_label(self.side_tab == tab, label)
                    .on_hover_text(tab.tooltip())
                    .clicked()
                {
                    self.side_tab = tab;
                }
            }
        });
        ui.separator();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| match self.side_tab {
                SideTab::Game => {
                    self.status_section(ui);
                    self.engine_section(ui);
                    self.moves_section(ui);
                    ui.separator();
                    self.controls(ui);
                }
                SideTab::Analysis => {
                    self.analysis_section(ui);
                    self.eval_section(ui);
                    self.engine_section(ui);
                }
                SideTab::Train => self.training_section(ui),
                SideTab::Games => {
                    self.past_games_section(ui);
                    self.moves_section(ui);
                }
            });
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
                            .size(14.0)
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
                            let label = if self.hint_pending {
                                "looking for a hint..."
                            } else if self.analysis_pending {
                                "analyzing..."
                            } else {
                                "engine thinking..."
                            };
                            ui.label(RichText::new(label).color(MUTED));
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

    fn analysis_section(&mut self, ui: &mut egui::Ui) {
        section_header(ui, "Analysis");
        Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let label = if self.analysis_on {
                        "Analyze: on"
                    } else {
                        "Analyze"
                    };
                    if ui
                        .selectable_label(self.analysis_on, label)
                        .on_hover_text(
                            "Continuously search the position and show up to 3 lines (A)",
                        )
                        .clicked()
                    {
                        self.set_analysis(!self.analysis_on);
                    }
                    if self.analysis_pending {
                        ui.spinner();
                    }
                });
                if self.analysis_on {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Depth").small().color(MUTED));
                        let response =
                            ui.add(egui::Slider::new(&mut self.analysis_depth, 1..=12));
                        if response.changed() {
                            self.reset_analysis_state();
                        }
                        response.on_hover_text("How deeply each analysis line is searched");
                    });
                }
                if !self.analysis_on {
                    ui.label(
                        RichText::new(
                            "Turn analysis on to see the engine's top 3 lines with scores.",
                        )
                        .small()
                        .color(MUTED),
                    );
                    return;
                }
                if self.analysis_lines.is_empty() {
                    ui.label(RichText::new("searching...").color(MUTED));
                    return;
                }
                let lines = self.analysis_lines.clone();
                for (index, line) in lines.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("{}.", index + 1))
                                .monospace()
                                .color(MUTED),
                        );
                        ui.label(
                            RichText::new(format_score(line.white_score))
                                .monospace()
                                .strong()
                                .color(score_color(line.white_score)),
                        );
                        ui.label(
                            RichText::new(format!("depth {}", line.depth))
                                .small()
                                .color(MUTED),
                        );
                    });
                    ui.label(
                        RichText::new(pv_text(&line.pv))
                            .monospace()
                            .small()
                            .color(TEXT),
                    );
                }
                ui.label(
                    RichText::new("The first move of each line is drawn on the board.")
                        .small()
                        .color(MUTED),
                );
            });
    }

    fn eval_section(&mut self, ui: &mut egui::Ui) {
        section_header(ui, "Evaluation graph");
        Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.eval_graph(ui);
            });
    }

    /// Small line chart of the engine score after every move.
    fn eval_graph(&self, ui: &mut egui::Ui) {
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width().max(60.0), EVAL_GRAPH_HEIGHT),
            egui::Sense::hover(),
        );
        let last = self.evals.last().copied().unwrap_or(0);
        if ui.is_rect_visible(rect) {
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(22, 22, 28));
            painter.line_segment(
                [
                    egui::pos2(rect.left(), rect.center().y),
                    egui::pos2(rect.right(), rect.center().y),
                ],
                Stroke::new(1.0, Color32::from_rgb(70, 70, 82)),
            );
            let points = eval_graph_points(&self.evals, rect.shrink2(egui::vec2(2.0, 2.0)));
            if let Some(last_point) = points.last().copied() {
                if points.len() >= 2 {
                    painter.add(egui::Shape::line(points, Stroke::new(1.6, ACCENT)));
                }
                painter.circle_filled(last_point, 2.6, ACCENT);
            }
        }
        response.on_hover_text(format!(
            "Engine score after every move, White's point of view ({} positions). Latest: {}",
            self.evals.len(),
            format_score(last),
        ));
    }

    fn past_games_section(&mut self, ui: &mut egui::Ui) {
        section_header(ui, "Past Games");
        ui.horizontal(|ui| {
            if ui
                .button("Import PGN")
                .on_hover_text("Paste a PGN game and load it")
                .clicked()
            {
                self.show_import = true;
                self.pgn_error = None;
            }
            if ui
                .button("Refresh")
                .on_hover_text("Re-read the games folder")
                .clicked()
            {
                self.refresh_saved_games();
            }
        });
        ui.label(
            RichText::new(format!("Saved games: {}", games_dir().display()))
                .small()
                .color(MUTED),
        );
        if let Some(err) = &self.pgn_error {
            ui.label(RichText::new(err).small().color(WARN));
        }
        if self.saved_games.is_empty() {
            ui.label(
                RichText::new("no saved games yet - finished games are saved here automatically")
                    .italics()
                    .small()
                    .color(MUTED),
            );
            return;
        }
        let names = self.saved_games.clone();
        for name in names.iter().take(12) {
            ui.horizontal(|ui| {
                ui.label(RichText::new(name).monospace().small());
                if ui
                    .add_enabled(PGN_IMPORT_READY, egui::Button::new("Load"))
                    .on_hover_text(if PGN_IMPORT_READY {
                        "Load this game into the board"
                    } else {
                        "PGN import is not available yet"
                    })
                    .clicked()
                {
                    self.load_saved_game(name);
                }
            });
        }
    }

    fn training_section(&mut self, ui: &mut egui::Ui) {
        section_header(ui, "Training");
        Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(
                    RichText::new(
                        "The native C++ trainer is CPU-only: Auto picks the best available \
                         device and CPU forces the processor. GPU (CUDA) needs a CUDA build \
                         of the trainer and is rejected otherwise.",
                    )
                    .small()
                    .color(MUTED),
                );
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Run dir").small().color(MUTED));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.training_run_dir)
                            .hint_text("runs/pawnstorm")
                            .desired_width((ui.available_width() - 8.0).max(80.0)),
                    )
                    .on_hover_text("Directory the trainer writes models and metrics to");
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Generations").small().color(MUTED));
                    ui.add(egui::DragValue::new(&mut self.training_generations).range(1..=1000))
                        .on_hover_text("How many self-play generations to train");
                    if !TRAINING_READY {
                        ui.label(RichText::new("(not available yet)").small().color(MUTED));
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Training device").small().color(MUTED));
                    let mut choice = self.training_device;
                    ui.add_enabled_ui(!self.training.is_running(), |ui| {
                        egui::ComboBox::from_id_salt("training_device_choice")
                            .selected_text(choice.label())
                            .width(230.0)
                            .show_ui(ui, |ui| {
                                for device in TrainingDevice::PRESETS {
                                    ui.selectable_value(&mut choice, device, device.label());
                                }
                            })
                            .response
                            .on_hover_text(
                                "Where the trainer computes: Auto picks the best available \
                                 device, CPU forces the processor. The C++ trainer is \
                                 CPU-only, so GPU (CUDA) is rejected unless it was built \
                                 with CUDA.",
                            );
                    });
                    if choice != self.training_device {
                        self.training_device = choice;
                        self.persist();
                    }
                });
                if TRAINING_READY {
                    let running = self.training.is_running();
                    ui.horizontal(|ui| {
                        if ui
                            .button(if running { "Stop" } else { "Start" })
                            .on_hover_text(if running {
                                "Stop the trainer"
                            } else {
                                "Start training in the background"
                            })
                            .clicked()
                        {
                            if running {
                                self.training.stop();
                            } else {
                                let root = project_root();
                                let run_dir = resolve_run_dir(&root, &self.training_run_dir);
                                match self.training.start(
                                    &root,
                                    &run_dir,
                                    self.training_generations,
                                    None,
                                    None,
                                    self.training_device.as_str(),
                                ) {
                                    Ok(()) => self.training_error = None,
                                    Err(err) => self.training_error = Some(err),
                                }
                            }
                        }
                        for (label, action, hint) in [
                            ("Pause", "pause", "Ask the trainer to pause"),
                            ("Resume", "resume", "Ask the trainer to resume"),
                            ("Save", "save", "Ask the trainer to save a checkpoint"),
                        ] {
                            if ui.button(label).on_hover_text(hint).clicked() {
                                if let Err(err) = self.training.control(action) {
                                    self.training_error = Some(err);
                                }
                            }
                        }
                    });
                    self.training_status = self.training.refresh();
                    let status = self.training_status.clone();
                    egui::Grid::new("training_metrics")
                        .num_columns(2)
                        .spacing([12.0, 3.0])
                        .show(ui, |ui| {
                            for (name, value) in [
                                ("status", status.status),
                                (
                                    "iteration",
                                    status
                                        .iteration
                                        .map(|v| v.to_string())
                                        .unwrap_or_else(|| "-".to_owned()),
                                ),
                                (
                                    "loss",
                                    status
                                        .loss
                                        .map(|v| format!("{v:.4}"))
                                        .unwrap_or_else(|| "-".to_owned()),
                                ),
                                (
                                    "Elo",
                                    status
                                        .elo
                                        .map(|v| format!("{v:.0}"))
                                        .unwrap_or_else(|| "-".to_owned()),
                                ),
                                (
                                    "games/s",
                                    status
                                        .games_per_sec
                                        .map(|v| format!("{v:.1}"))
                                        .unwrap_or_else(|| "-".to_owned()),
                                ),
                            ] {
                                ui.label(RichText::new(name).small().color(MUTED));
                                ui.monospace(value);
                                ui.end_row();
                            }
                        });
                } else {
                    ui.label(
                        RichText::new("Training controls are not available in this build yet.")
                            .italics()
                            .small()
                            .color(MUTED),
                    );
                }
                if let Some(err) = &self.training_error {
                    ui.label(RichText::new(err).small().color(WARN));
                }
            });
    }

    fn moves_section(&self, ui: &mut egui::Ui) {
        section_header(ui, "Moves");
        let history = self.game.history();
        let labels = self.history_labels();
        egui::ScrollArea::vertical()
            .max_height(200.0)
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

    /// The two clocks and the time-control preset.
    fn clock_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            self.clock_chip(ui, "You", self.player_color());
            self.clock_chip(ui, "Engine", 1 - self.player_color());
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Clock").small().color(MUTED));
            let mut choice = self.time_control;
            egui::ComboBox::from_id_salt("time_control_choice")
                .selected_text(choice.label())
                .width(92.0)
                .show_ui(ui, |ui| {
                    for preset in TimeControl::PRESETS {
                        ui.selectable_value(&mut choice, preset, preset.label());
                    }
                })
                .response
                .on_hover_text("Time control; changing it restarts the clocks");
            if choice != self.time_control {
                self.time_control = choice;
                self.clocks.reset(choice);
                self.persist();
            }
        });
    }

    fn clock_chip(&self, ui: &mut egui::Ui, name: &str, side: usize) {
        let active = matches!(self.game.status(), GameStatus::Ongoing)
            && self.resigned.is_none()
            && self.flagged.is_none()
            && self.game.position().side_to_move() == side;
        let seconds = self.clocks.seconds(side);
        let text = if self.clocks.enabled {
            format_clock(seconds)
        } else {
            "--:--".to_owned()
        };
        let color = if self.clocks.enabled && seconds < 20.0 {
            WARN
        } else if active {
            ACCENT
        } else {
            TEXT
        };
        Frame::new()
            .fill(if active {
                BG_CARD
            } else {
                Color32::from_rgb(30, 30, 36)
            })
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new(name).small().color(MUTED));
                    ui.label(
                        RichText::new(text)
                            .monospace()
                            .strong()
                            .size(16.0)
                            .color(color),
                    );
                });
            })
            .response
            .on_hover_text(if self.clocks.enabled {
                format!("{name}: {:.1} seconds left", self.clocks.seconds(side))
            } else {
                "No clock - pick a time control below".to_owned()
            });
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let can_undo = !self.game.history().is_empty();
        let can_redo = self.can_redo();
        let can_hint = self.can_hint();
        let can_resign = !self.is_game_over();
        let mut persist = false;
        let mut start_new_game = false;

        ui.add_space(4.0);
        self.clock_row(ui);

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
                .add_enabled(can_redo, egui::Button::new("Redo"))
                .on_hover_text(if REDO_READY {
                    "Replay the last undone move (Ctrl+Y)"
                } else {
                    "Redo is not available yet"
                })
                .clicked()
            {
                self.redo();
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
            let analyze = if self.analysis_on {
                "Analyze: on"
            } else {
                "Analyze"
            };
            if ui
                .selectable_label(self.analysis_on, analyze)
                .on_hover_text("Continuously search this position and show 3 lines (A)")
                .clicked()
            {
                self.set_analysis(!self.analysis_on);
            }
            if ui
                .selectable_label(self.book_on, "Opening book")
                .on_hover_text(
                    "Play moves from openings.txt while the game follows a known opening",
                )
                .clicked()
            {
                self.book_on = !self.book_on;
                persist = true;
            }
        });
        if self.book_on && self.book.is_empty() {
            ui.label(
                RichText::new("openings.txt is missing or empty - no book moves to play")
                    .small()
                    .color(WARN),
            );
        }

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
            let spacing = ui.spacing().item_spacing.x;
            ui.add(
                egui::TextEdit::singleline(&mut self.weights_input)
                    .hint_text("path to weights (optional)")
                    .desired_width((ui.available_width() - button_width - spacing).max(60.0)),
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
        if self.show_import {
            self.import_modal(ctx);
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
                bullet(ui, "Turn on Analyze for 3 engine lines, or use the Clocks, Opening book and Train tabs.");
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

    /// Paste-a-PGN window (the import itself waits for `Game::from_pgn`).
    fn import_modal(&mut self, ctx: &egui::Context) {
        let mut import = false;
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::unique("import_pgn_modal"))
            .frame(modal_frame())
            .show(ctx, |ui| {
                ui.set_max_width(520.0);
                ui.heading(RichText::new("Import PGN").color(ACCENT));
                ui.label(
                    RichText::new("Paste a game in PGN format (headers are optional).")
                        .small()
                        .color(MUTED),
                );
                ui.add_space(4.0);
                ui.add(
                    egui::TextEdit::multiline(&mut self.pgn_input)
                        .desired_rows(10)
                        .desired_width(f32::INFINITY)
                        .hint_text("1. e4 e5 2. Nf3 Nc6 3. Bb5 ..."),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let ready = PGN_IMPORT_READY && !self.pgn_input.trim().is_empty();
                    if ui
                        .add_enabled(ready, egui::Button::new("Import"))
                        .on_hover_text(if PGN_IMPORT_READY {
                            "Load the pasted game"
                        } else {
                            "PGN import is not available yet"
                        })
                        .clicked()
                    {
                        import = true;
                    }
                    if ui
                        .button("Close")
                        .on_hover_text("Close this window (Esc)")
                        .clicked()
                    {
                        close = true;
                    }
                });
                if !PGN_IMPORT_READY {
                    ui.label(
                        RichText::new("PGN import is not available in this build yet.")
                            .italics()
                            .small()
                            .color(MUTED),
                    );
                }
                if let Some(err) = &self.pgn_error {
                    ui.label(RichText::new(err).small().color(WARN));
                }
            });
        if import {
            self.import_pgn();
        }
        if close || modal.should_close() {
            self.show_import = false;
        }
    }

    /// Loads the pasted PGN into the board (guarded until it is implemented).
    fn import_pgn(&mut self) {
        if !PGN_IMPORT_READY {
            self.pgn_error = Some("PGN import is not available yet".to_owned());
            return;
        }
        let text = self.pgn_input.trim();
        if text.is_empty() {
            self.pgn_error = Some("paste a PGN game first".to_owned());
            return;
        }
        match Game::from_pgn(text) {
            Ok(game) => {
                self.adopt_game(game);
                self.pgn_input.clear();
                self.pgn_error = None;
                self.show_import = false;
            }
            Err(err) => self.pgn_error = Some(err),
        }
    }

    /// Loads a saved `games/*.pgn` file.
    fn load_saved_game(&mut self, name: &str) {
        if !PGN_IMPORT_READY {
            return;
        }
        let path = games_dir().join(name);
        match std::fs::read_to_string(&path) {
            Ok(text) => match Game::from_pgn(&text) {
                Ok(game) => {
                    self.adopt_game(game);
                    self.pgn_error = None;
                }
                Err(err) => self.pgn_error = Some(err),
            },
            Err(err) => {
                self.pgn_error = Some(format!("cannot read {}: {err}", path.display()));
            }
        }
    }

    /// Replaces the running game with an imported one.
    fn adopt_game(&mut self, game: Game) {
        self.cancel_search();
        self.game = game;
        // `Game::from_pgn` builds a White-perspective game, so the app's
        // notion of the player side has to follow.
        self.player_side = PlayerSide::White;
        self.side_choice = PlayerSide::White;
        self.hint = None;
        self.resigned = None;
        self.flagged = None;
        self.promotion = None;
        self.engine_error = None;
        self.clear_selection();
        self.board_state.hint_move = None;
        self.evals = vec![0];
        self.clocks.reset(self.time_control);
        // Finished imports are already on disk; ongoing ones are saved when
        // they end.
        self.saved_result = self.is_game_over();
        self.reset_analysis_state();
        self.sync_board();
        self.maybe_engine_move();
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
        if let Some(EngineEvent::Info { score, .. }) = &self.last_info {
            return Some(white_perspective(
                *score,
                self.game.position().side_to_move(),
            ));
        }
        if self.analysis_key == Some(self.game.position().key) {
            if let Some(line) = self.analysis_lines.first() {
                return Some(line.white_score);
            }
        }
        None
    }

    /// Best score the UI knows for the current position, White's view: the
    /// running search, the first analysis line, or plain material.
    fn best_known_white_eval(&self) -> i32 {
        self.white_eval()
            .unwrap_or_else(|| material_white_minus_black(self.game.position()))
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
            let pgn = self.game.to_pgn();
            // The final position alone does not know about resignations or
            // flags, so patch the result tag in.
            return match self.resigned.or(self.flagged) {
                Some(winner) => pgn_with_result(
                    pgn,
                    result_string(&self.game.status(), Some(winner)),
                ),
                None => pgn,
            };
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

        let available = ui.available_rect_before_wrap();
        let side_width = 340.0_f32.min(available.width() * 0.42);
        let split_x = available.max.x - side_width;
        let board_region = egui::Rect::from_min_max(available.min, egui::pos2(split_x, available.max.y));
        let side_region = egui::Rect::from_min_max(egui::pos2(split_x, available.min.y), available.max);

        // Two explicit child regions: egui's Panel::show advances the parent
        // cursor by its frame margin without shrinking available_rect_before_wrap(),
        // so mixing Panel + CentralPanel lets the board overlap the right UI.
        let side_builder = egui::UiBuilder::default()
            .max_rect(side_region)
            .layout(egui::Layout::top_down(egui::Align::LEFT));
        let mut side_ui = ui.new_child(side_builder);
        side_ui.set_clip_rect(side_region);
        Frame::new()
            .fill(BG_PANEL)
            .inner_margin(Margin::same(14))
            .show(&mut side_ui, |ui| self.side_panel(ui));

        let board_builder = egui::UiBuilder::default()
            .max_rect(board_region)
            .layout(egui::Layout::top_down(egui::Align::Center));
        let mut board_ui = ui.new_child(board_builder);
        board_ui.set_clip_rect(board_region);
        Frame::new()
            .fill(BG_WINDOW)
            .inner_margin(Margin::same(14))
            .show(&mut board_ui, |ui| self.board_area(ui));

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
    Analyze,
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
        Key::A => Some(Shortcut::Analyze),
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
    /// A clock ran out; `player_won` tells whose flag fell.
    Flagged { player_won: bool },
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
            Guidance::Flagged { player_won } => {
                if *player_won {
                    "The engine ran out of time - you win!".to_owned()
                } else {
                    "Your clock ran out - the engine wins.".to_owned()
                }
            }
        }
    }

    fn color(&self) -> Color32 {
        match self {
            Guidance::YourMove | Guidance::EngineThinking | Guidance::HintThinking => TEXT,
            Guidance::YourMoveCheck => WARN,
            Guidance::CheckmateWin => GOOD,
            Guidance::CheckmateLoss | Guidance::ResignedLoss => WARN,
            Guidance::Stalemate | Guidance::Draw(_) => TEXT,
            Guidance::Flagged { player_won } => {
                if *player_won {
                    GOOD
                } else {
                    WARN
                }
            }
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

/// Root moves for the next MultiPV search: every legal move whose line has
/// not been reported yet, in legal-move order. `None` when nothing is left.
fn next_root_moves(legal: &[Move], excluded: &[Move]) -> Option<Vec<Move>> {
    let remaining: Vec<Move> = legal
        .iter()
        .copied()
        .filter(|mv| !excluded.contains(mv))
        .collect();
    if remaining.is_empty() {
        None
    } else {
        Some(remaining)
    }
}

/// Arrow for each analysis line: its first move.
fn pv_arrows(lines: &[AnalysisLine]) -> Vec<(u8, u8)> {
    lines
        .iter()
        .filter_map(|line| line.pv.first().map(|mv| (mv.from(), mv.to())))
        .collect()
}

/// One clock tick: `remaining` seconds after `dt` seconds, never below zero.
fn tick_clock_value(remaining: f64, dt: f64) -> f64 {
    (remaining - dt.max(0.0)).max(0.0)
}

/// Clock value after a move: the increment is added to what is left.
fn clock_after_move(remaining: f64, increment: f64) -> f64 {
    (remaining + increment.max(0.0)).max(0.0)
}

/// Maps the evaluation history (centipawns, White's view) onto a rectangle,
/// clamped to +/-6 pawns so one blunder does not flatten the whole graph.
fn eval_graph_points(values: &[i32], rect: egui::Rect) -> Vec<egui::Pos2> {
    if values.is_empty() {
        return Vec::new();
    }
    const CLAMP_CP: f32 = 600.0;
    let n = values.len();
    let half_height = (rect.height() * 0.5 - 2.0).max(0.0);
    values
        .iter()
        .enumerate()
        .map(|(index, &cp)| {
            let x = if n <= 1 {
                rect.center().x
            } else {
                rect.left() + rect.width() * index as f32 / (n - 1) as f32
            };
            let clamped = (cp as f32).clamp(-CLAMP_CP, CLAMP_CP);
            let y = rect.center().y - clamped / CLAMP_CP * half_height;
            egui::pos2(x, y)
        })
        .collect()
}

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

/// `mm:ss` (minutes can pass 59 for long games), e.g. `3:04`.
fn format_clock(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    format!("{}:{:02}", total / 60, total % 60)
}

/// Principal variation as a compact move list.
fn pv_text(pv: &[Move]) -> String {
    if pv.is_empty() {
        return "-".to_owned();
    }
    pv.iter()
        .take(10)
        .map(|mv| format!("{mv:?}"))
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// Files and paths
// ---------------------------------------------------------------------------

/// Project root: `PAWNSTORM_ROOT` if set, else the nearest ancestor of the
/// current directory that holds `openings.txt` or `Cargo.toml`.
fn project_root() -> PathBuf {
    if let Some(root) = std::env::var_os("PAWNSTORM_ROOT") {
        if !root.is_empty() {
            return PathBuf::from(root);
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut dir = cwd.clone();
    for _ in 0..6 {
        if dir.join("openings.txt").is_file() || dir.join("Cargo.toml").is_file() {
            return dir;
        }
        if !dir.pop() {
            break;
        }
    }
    cwd
}

/// Where finished games are auto-saved and listed from.
fn games_dir() -> PathBuf {
    project_root().join("games")
}

/// A relative run directory is resolved against the project root.
fn resolve_run_dir(root: &Path, run_dir: &str) -> PathBuf {
    let path = PathBuf::from(run_dir.trim());
    if path.is_absolute() {
        path
    } else {
        root.join(path)
    }
}

/// Timestamped file name for an auto-saved game, e.g. `game-1766000000.pgn`.
/// The epoch seconds sort chronologically as plain text.
fn pgn_filename(epoch_secs: u64) -> String {
    format!("game-{epoch_secs}.pgn")
}

/// `pgn_filename(secs)` in `dir`, with a counter when that name is taken.
fn unique_game_path(dir: &Path, epoch_secs: u64) -> PathBuf {
    let mut path = dir.join(pgn_filename(epoch_secs));
    let mut counter = 1u32;
    while path.exists() {
        path = dir.join(format!("game-{epoch_secs}-{counter}.pgn"));
        counter += 1;
    }
    path
}

/// The `*.pgn` files in `dir`, newest (highest timestamp) first.
fn list_saved_games(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| name.to_ascii_lowercase().ends_with(".pgn"))
        .collect();
    names.sort();
    names.reverse();
    names
}

fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

fn time_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or(0x5EED_1234)
}

/// Rewrites the result tag and movetext terminator of a PGN.
fn pgn_with_result(mut pgn: String, result: &str) -> String {
    if let Some(head) = pgn.find("[Result \"") {
        if let Some(end) = pgn[head..].find(']') {
            pgn.replace_range(head..head + end + 1, &format!("[Result \"{result}\"]"));
        }
    }
    let trimmed = pgn.trim_end().len();
    if let Some(space) = pgn[..trimmed].rfind(char::is_whitespace) {
        pgn.replace_range(space + 1..trimmed, result);
    }
    pgn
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
                ("Ctrl+Y", "Redo the last undone move"),
                ("H", "Hint from the engine"),
                ("A", "Toggle analysis (3 engine lines)"),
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

    ui.add_space(10.0);
    ui.heading("More features");
    bullet(ui, "Analysis tab: up to 3 engine lines (MultiPV) with scores, drawn on the board.");
    bullet(ui, "Evaluation graph: the engine score after every move of the game.");
    bullet(ui, "Clock: pick Unlimited, 3+2, 5+0 or 10+0 - the clocks count down and flag.");
    bullet(ui, "Opening book: the engine follows openings.txt when the game matches a line.");
    bullet(ui, "Games tab: import a PGN or load an auto-saved game from the games folder.");
    bullet(ui, "Train tab: start and watch NNUE training with the native C++ trainer (CPU).");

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
            time_control: TimeControl::Unlimited,
            clocks: ChessClock::new(TimeControl::Unlimited),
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
            flagged: None,
            copied: None,
            side_tab: SideTab::Game,
            analysis_on: false,
            analysis_lines: Vec::new(),
            analysis_excluded: Vec::new(),
            analysis_key: None,
            analysis_depth: 8,
            analysis_pending: false,
            analysis_finished: false,
            evals: vec![0],
            book_on: false,
            book: OpeningBook::default(),
            book_rng: Rng::new(1),
            show_import: false,
            pgn_input: String::new(),
            pgn_error: None,
            saved_games: Vec::new(),
            saved_result: false,
            training: TrainingController::new(),
            training_status: TrainingStatus::default(),
            training_run_dir: "runs/pawnstorm".to_owned(),
            training_generations: 10,
            training_device: TrainingDevice::Auto,
            training_error: None,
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
        assert_eq!(shortcut_for(Key::A), Some(Shortcut::Analyze));
        assert_eq!(shortcut_for(Key::Escape), Some(Shortcut::Escape));
        assert_eq!(shortcut_for(Key::Questionmark), Some(Shortcut::Help));
        assert_eq!(shortcut_for(Key::F1), Some(Shortcut::Help));
        assert_eq!(shortcut_for(Key::Z), None);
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

    #[test]
    fn clock_ticks_the_side_to_move_and_flags() {
        let mut clock = ChessClock::new(TimeControl::ThreePlusTwo);
        assert!(clock.enabled);
        assert_eq!(clock.seconds(0), 180.0);
        assert_eq!(clock.seconds(1), 180.0);
        // White's clock runs while it is White's turn.
        assert!(!clock.tick(0, 1.5));
        assert_eq!(clock.seconds(0), 178.5);
        assert_eq!(clock.seconds(1), 180.0);
        // After White's move the 3+2 increment is added back.
        clock.on_move(0);
        assert_eq!(clock.seconds(0), 180.5);
        // Black ticks down and flags exactly when it reaches zero.
        assert!(!clock.tick(1, 179.0));
        assert!(clock.tick(1, 1.0));
        assert_eq!(clock.seconds(1), 0.0);
        // Extra time never goes below zero.
        assert!(!clock.tick(1, 5.0));
        assert_eq!(clock.seconds(1), 0.0);
        // Unlimited clocks never tick.
        let mut unlimited = ChessClock::new(TimeControl::Unlimited);
        assert!(!unlimited.enabled);
        assert!(!unlimited.tick(0, 10.0));
        assert_eq!(unlimited.seconds(0), 0.0);
    }

    #[test]
    fn clock_values_are_pure_and_clamped() {
        assert_eq!(tick_clock_value(10.0, 2.5), 7.5);
        assert_eq!(tick_clock_value(1.0, 5.0), 0.0);
        assert_eq!(tick_clock_value(1.0, -3.0), 1.0);
        assert_eq!(clock_after_move(3.0, 2.0), 5.0);
        assert_eq!(clock_after_move(3.0, -2.0), 3.0);
    }

    #[test]
    fn clocks_are_formatted_as_minutes_and_seconds() {
        assert_eq!(format_clock(180.0), "3:00");
        assert_eq!(format_clock(59.9), "0:59");
        assert_eq!(format_clock(0.0), "0:00");
        assert_eq!(format_clock(-5.0), "0:00");
        assert_eq!(format_clock(3725.0), "62:05");
    }

    #[test]
    fn multipv_excludes_found_lines_in_order() {
        let legal = [
            Move::new(12, 28),
            Move::new(12, 20),
            Move::new(6, 21),
            Move::new(1, 18),
        ];
        // First search: every legal move is available.
        assert_eq!(next_root_moves(&legal, &[]), Some(legal.to_vec()));
        // After finding e2e4, the next search excludes it but keeps the order.
        assert_eq!(next_root_moves(&legal, &[legal[0]]), Some(legal[1..].to_vec()));
        // Two lines found: still the rest, in order.
        assert_eq!(
            next_root_moves(&legal, &[legal[2], legal[0]]),
            Some(vec![legal[1], legal[3]])
        );
        // All moves covered: nothing left to search.
        assert_eq!(next_root_moves(&legal, &legal), None);
        assert_eq!(next_root_moves(&[], &[]), None);
    }

    #[test]
    fn pv_arrows_use_the_first_move_of_each_line() {
        let lines = vec![
            AnalysisLine {
                white_score: 30,
                depth: 5,
                pv: vec![Move::new(12, 28), Move::new(52, 36)],
            },
            AnalysisLine {
                white_score: 10,
                depth: 5,
                pv: vec![Move::new(6, 21)],
            },
            AnalysisLine {
                white_score: -20,
                depth: 5,
                pv: Vec::new(),
            },
        ];
        assert_eq!(pv_arrows(&lines), vec![(12, 28), (6, 21)]);
        assert!(pv_arrows(&[]).is_empty());
    }

    #[test]
    fn book_matches_history_prefixes() {
        let book = OpeningBook::parse(
            "# a comment\n\
             e2e4 e7e5 g1f3 b8c6\n\
             e2e4 e7e5 f2f4\n\
             e2e4 c7c5\n\
             d2d4 d7d5\n\
             not-a-move e7e5\n",
        );
        assert_eq!(book.lines.len(), 4, "the malformed line is skipped");
        // After 1.e4 there are two distinct continuations (e5, c5), no dupes.
        let after_e4 = book.continuations(&[Move::new(12, 28)]);
        assert_eq!(after_e4.len(), 2);
        assert!(after_e4.contains(&Move::new(52, 36))); // e7e5
        assert!(after_e4.contains(&Move::new(50, 34))); // c7c5
        // After 1.e4 e5 both lines continue: Nf3 and f4.
        let after_e5 = book.continuations(&[Move::new(12, 28), Move::new(52, 36)]);
        assert_eq!(after_e5.len(), 2);
        assert!(after_e5.contains(&Move::new(6, 21))); // g1f3
        assert!(after_e5.contains(&Move::new(13, 29))); // f2f4
        // A line that is already complete has no continuation.
        assert!(book
            .continuations(&[
                Move::new(12, 28),
                Move::new(52, 36),
                Move::new(13, 29)
            ])
            .is_empty());
        // The book never suggests a move for a position it does not know.
        let mut rng = Rng::new(7);
        assert!(book.random_continuation(&[Move::new(0, 0)], &mut rng).is_none());
        let pick = book.random_continuation(&[Move::new(12, 28)], &mut rng);
        assert!(pick == Some(Move::new(52, 36)) || pick == Some(Move::new(50, 34)));
    }

    #[test]
    fn uci_moves_parse_with_promotion() {
        assert_eq!(parse_uci_move("e2e4"), Some(Move::new(12, 28)));
        assert_eq!(
            parse_uci_move("a7a8q"),
            Some(Move::with_promo(48, 56, QUEEN as u8))
        );
        assert_eq!(
            parse_uci_move("a7a8n"),
            Some(Move::with_promo(48, 56, KNIGHT as u8))
        );
        assert_eq!(parse_uci_move("i2e4"), None);
        assert_eq!(parse_uci_move("e9e4"), None);
        assert_eq!(parse_uci_move("e2e"), None);
        assert_eq!(parse_uci_move(""), None);
    }

    #[test]
    fn pgn_filenames_are_timestamped() {
        assert_eq!(pgn_filename(1_766_000_000), "game-1766000000.pgn");
        // Timestamps sort chronologically as text.
        assert!(pgn_filename(1_700_000_000) < pgn_filename(1_766_000_000));
    }

    #[test]
    fn eval_graph_points_are_clamped_and_monotonic() {
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(100.0, 50.0));
        assert!(eval_graph_points(&[], rect).is_empty());
        let points = eval_graph_points(&[0, 600, -600, 100_000], rect);
        assert_eq!(points.len(), 4);
        // x grows evenly from left to right.
        assert!((points[0].x - 0.0).abs() < 1e-4);
        assert!((points[3].x - 100.0).abs() < 1e-4);
        assert!(points.windows(2).all(|pair| pair[0].x < pair[1].x));
        // 0 is the middle, +6 pawns the top, -6 pawns the bottom (clamped).
        assert!((points[0].y - 25.0).abs() < 1e-4);
        assert!((points[1].y - 2.0).abs() < 1e-4);
        assert!((points[2].y - 48.0).abs() < 1e-4);
        assert!((points[3].y - points[1].y).abs() < 1e-4, "huge scores clamp");
        // A single value sits in the middle.
        let single = eval_graph_points(&[0], rect);
        assert_eq!(single.len(), 1);
        assert!((single[0].x - 50.0).abs() < 1e-4);
    }

    #[test]
    fn pgn_result_is_patched() {
        let pgn = "[Event \"x\"]\n[Result \"*\"]\n\n1. e4 e5 *\n".to_owned();
        let patched = pgn_with_result(pgn, "1-0");
        assert!(patched.contains("[Result \"1-0\"]"), "{patched}");
        assert!(patched.trim_end().ends_with("1-0"), "{patched}");
        assert!(!patched.contains('*'), "{patched}");
    }

    #[test]
    fn redo_replays_an_undone_move() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        app.play_move(Move::new(12, 28)); // e2e4
        assert_eq!(app.game.history().len(), 1);
        app.undo();
        assert!(app.game.history().is_empty());
        assert!(app.can_redo());
        app.redo();
        assert_eq!(app.game.history().len(), 1);
        assert_eq!(app.game.history()[0].1, Move::new(12, 28));
        assert!(!app.can_redo());
    }

    #[test]
    fn pgn_import_replaces_the_game() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        app.pgn_input = "1. e4 e5 2. Nf3 Nc6".to_owned();
        app.import_pgn();
        assert!(app.pgn_error.is_none(), "{:?}", app.pgn_error);
        assert_eq!(app.game.history().len(), 4);
        assert!(!app.show_import);
    }

    #[test]
    fn book_move_is_played_for_the_engine() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        app.book = OpeningBook::parse("e2e4 e7e5 g1f3");
        app.book_on = true;
        app.play_move(Move::new(12, 28)); // player: e4
        // The engine is Black and the book answers e5 immediately.
        assert_eq!(app.game.history().len(), 2);
        assert_eq!(app.game.history()[1].1, Move::new(52, 36));
    }

    #[test]
    fn illegal_book_move_falls_back_to_searching() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        // d2d4 is not legal for Black after 1.e4.
        app.book = OpeningBook::parse("e2e4 d2d4");
        app.book_on = true;
        app.play_move(Move::new(12, 28));
        assert_eq!(app.game.history().len(), 1, "the book move is rejected");
        assert!(app.engine.is_searching() || app.search_key.is_some());
    }

    #[test]
    fn every_side_tab_renders() {
        let ctx = egui::Context::default();
        let mut app = ChessApp::headless(&ctx);
        let raw_input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 700.0),
            )),
            ..Default::default()
        };
        for tab in [SideTab::Game, SideTab::Analysis, SideTab::Train, SideTab::Games] {
            app.side_tab = tab;
            let mut output = ctx.run_ui(raw_input(), |ui| app.side_panel(ui));
            output.textures_delta.clear();
        }
        // Analysis on renders the MultiPV panel as well.
        app.side_tab = SideTab::Analysis;
        app.analysis_on = true;
        let mut output = ctx.run_ui(raw_input(), |ui| app.side_panel(ui));
        output.textures_delta.clear();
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
    fn board_and_side_panel_do_not_overlap() {
        for (w, h) in [(1100.0, 760.0), (820.0, 560.0), (1400.0, 900.0)] {
            let ctx = egui::Context::default();
            let mut app = ChessApp::headless(&ctx);
            let mut board_rect = Rect::NOTHING;
            let mut panel_rect = Rect::NOTHING;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(w, h))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                let available = ui.available_rect_before_wrap();
                let side_width = 340.0_f32.min(available.width() * 0.42);
                let split_x = available.max.x - side_width;
                let board_region = Rect::from_min_max(available.min, egui::pos2(split_x, available.max.y));
                let side_region = Rect::from_min_max(egui::pos2(split_x, available.min.y), available.max);
                panel_rect = side_region;
                let mut side_ui = ui.new_child(
                    egui::UiBuilder::default().max_rect(side_region)
                        .layout(egui::Layout::top_down(egui::Align::LEFT)),
                );
                side_ui.set_clip_rect(side_region);
                Frame::new().fill(BG_PANEL).inner_margin(Margin::same(14))
                    .show(&mut side_ui, |ui| app.side_panel(ui));
                let mut board_ui = ui.new_child(
                    egui::UiBuilder::default().max_rect(board_region)
                        .layout(egui::Layout::top_down(egui::Align::Center)),
                );
                board_ui.set_clip_rect(board_region);
                Frame::new().fill(BG_WINDOW).inner_margin(Margin::same(14))
                    .show(&mut board_ui, |ui| app.board_area(ui));
                if let Some(resp) = ui.ctx().read_response(egui::Id::unique("pawnstorm_chessboard")) {
                    board_rect = resp.rect;
                }
            });
            output.textures_delta.clear();
            println!("window {w:.0}x{h:.0}: board {board_rect:?}, side {panel_rect:?}");
            assert!(board_rect.width() > 0.0, "board must be laid out");
            assert!(panel_rect.width() > 0.0, "side panel must be laid out");
            assert!(
                board_rect.right() <= panel_rect.left() + 1.0,
                "board {board_rect:?} overlaps side panel {panel_rect:?}"
            );
        }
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
