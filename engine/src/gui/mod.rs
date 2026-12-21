//! Native desktop UI (egui/eframe) for Pawnstorm.
//!
//! `run()` opens the window; the engine search runs on a background thread
//! (see `engine_session`) so the board stays responsive.

pub mod app;
pub mod board_widget;
pub mod engine_session;
pub mod game;
pub mod pieces;
pub mod settings;
pub mod training;

pub use app::ChessApp;

/// Opens the Pawnstorm window (blocks until the window is closed).
pub fn run() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1100.0, 760.0])
            .with_min_inner_size([820.0, 560.0])
            .with_title("Pawnstorm"),
        ..Default::default()
    };
    eframe::run_native(
        "Pawnstorm",
        options,
        Box::new(|cc| Ok(Box::new(ChessApp::new(cc)))),
    )
}
