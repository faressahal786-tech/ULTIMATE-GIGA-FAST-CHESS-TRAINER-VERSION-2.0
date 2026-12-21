mod app;
mod board_widget;
mod engine_session;
mod game;
mod pieces;

fn main() -> eframe::Result {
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
        Box::new(|cc| {
            // Dark theme with the Pawnstorm palette.
            app::ChessApp::install_theme(&cc.egui_ctx);
            Ok(Box::new(app::ChessApp::new(cc)))
        }),
    )
}
