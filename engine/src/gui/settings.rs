//! Persisted GUI settings, stored as a plain `key=value` file.
//!
//! The file lives at `%APPDATA%\Pawnstorm\settings.ini` when `APPDATA` is set
//! (the usual case on Windows) and falls back to `settings.ini` in the current
//! directory. The format is deliberately dependency-free so it can be
//! inspected and edited by hand; unknown keys and malformed values are simply
//! ignored on load.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::gui::game::PlayerSide;

/// Strength presets offered by the difficulty combo box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Difficulty {
    Beginner,
    Easy,
    Normal,
    Strong,
    Expert,
    Custom,
}

impl Difficulty {
    /// Every preset, in display order.
    pub const PRESETS: [Difficulty; 6] = [
        Difficulty::Beginner,
        Difficulty::Easy,
        Difficulty::Normal,
        Difficulty::Strong,
        Difficulty::Expert,
        Difficulty::Custom,
    ];

    /// Human-readable name shown in the UI.
    pub fn label(self) -> &'static str {
        match self {
            Difficulty::Beginner => "Beginner",
            Difficulty::Easy => "Easy",
            Difficulty::Normal => "Normal",
            Difficulty::Strong => "Strong",
            Difficulty::Expert => "Expert",
            Difficulty::Custom => "Custom",
        }
    }

    /// Stable lowercase name used in the settings file.
    pub fn as_str(self) -> &'static str {
        match self {
            Difficulty::Beginner => "beginner",
            Difficulty::Easy => "easy",
            Difficulty::Normal => "normal",
            Difficulty::Strong => "strong",
            Difficulty::Expert => "expert",
            Difficulty::Custom => "custom",
        }
    }

    /// Parses the settings-file name (case-insensitive).
    pub fn parse(text: &str) -> Option<Difficulty> {
        let lowered = text.trim().to_ascii_lowercase();
        Difficulty::PRESETS
            .into_iter()
            .find(|difficulty| difficulty.as_str() == lowered.as_str())
    }

    /// Search depth for this preset. `custom` is clamped to `1..=12`.
    pub fn depth(self, custom: u32) -> u32 {
        match self {
            Difficulty::Beginner => 2,
            Difficulty::Easy => 4,
            Difficulty::Normal => 6,
            Difficulty::Strong => 8,
            Difficulty::Expert => 11,
            Difficulty::Custom => custom.clamp(1, 12),
        }
    }

    /// Fixed depth of a named preset, `None` for [`Difficulty::Custom`].
    pub fn preset_depth(self) -> Option<u32> {
        match self {
            Difficulty::Custom => None,
            other => Some(other.depth(0)),
        }
    }
}

/// Clock presets offered in the GUI.
///
/// The name is `minutes+increment`, e.g. `3+2` = 3 minutes each plus 2
/// seconds per move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeControl {
    Unlimited,
    ThreePlusTwo,
    FivePlusZero,
    TenPlusZero,
}

impl TimeControl {
    /// Every preset, in display order.
    pub const PRESETS: [TimeControl; 4] = [
        TimeControl::Unlimited,
        TimeControl::ThreePlusTwo,
        TimeControl::FivePlusZero,
        TimeControl::TenPlusZero,
    ];

    /// Human-readable name shown in the UI.
    pub fn label(self) -> &'static str {
        match self {
            TimeControl::Unlimited => "Unlimited",
            TimeControl::ThreePlusTwo => "3+2",
            TimeControl::FivePlusZero => "5+0",
            TimeControl::TenPlusZero => "10+0",
        }
    }

    /// Stable lowercase name used in the settings file.
    pub fn as_str(self) -> &'static str {
        match self {
            TimeControl::Unlimited => "unlimited",
            TimeControl::ThreePlusTwo => "3+2",
            TimeControl::FivePlusZero => "5+0",
            TimeControl::TenPlusZero => "10+0",
        }
    }

    /// Parses the settings-file name (case-insensitive, tolerant of spaces).
    pub fn parse(text: &str) -> Option<TimeControl> {
        let lowered = text.trim().to_ascii_lowercase();
        TimeControl::PRESETS
            .into_iter()
            .find(|control| control.as_str() == lowered.as_str() || control.label().to_ascii_lowercase() == lowered)
    }

    /// Starting time in seconds per side, `None` when the clock is off.
    pub fn initial_secs(self) -> Option<f64> {
        match self {
            TimeControl::Unlimited => None,
            TimeControl::ThreePlusTwo => Some(180.0),
            TimeControl::FivePlusZero => Some(300.0),
            TimeControl::TenPlusZero => Some(600.0),
        }
    }

    /// Seconds added to a player's clock after each move.
    pub fn increment_secs(self) -> f64 {
        match self {
            TimeControl::Unlimited => 0.0,
            TimeControl::ThreePlusTwo => 2.0,
            TimeControl::FivePlusZero | TimeControl::TenPlusZero => 0.0,
        }
    }
}

/// Compute device handed to the trainer's `--device` flag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrainingDevice {
    /// Let the trainer use CUDA when it is available.
    #[default]
    Auto,
    /// Force the CPU.
    Cpu,
    /// Force CUDA (fails to start when no GPU is usable).
    Cuda,
}

impl TrainingDevice {
    /// Every choice, in display order.
    pub const PRESETS: [TrainingDevice; 3] =
        [TrainingDevice::Auto, TrainingDevice::Cpu, TrainingDevice::Cuda];

    /// Human-readable name shown in the UI.
    pub fn label(self) -> &'static str {
        match self {
            TrainingDevice::Auto => "Auto (uses CUDA when available)",
            TrainingDevice::Cpu => "CPU",
            TrainingDevice::Cuda => "GPU (CUDA)",
        }
    }

    /// Stable lowercase name: settings-file value and `--device` argument.
    pub fn as_str(self) -> &'static str {
        match self {
            TrainingDevice::Auto => "auto",
            TrainingDevice::Cpu => "cpu",
            TrainingDevice::Cuda => "cuda",
        }
    }

    /// Parses the settings-file name (case-insensitive; `gpu` means CUDA).
    pub fn parse(text: &str) -> Option<TrainingDevice> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(TrainingDevice::Auto),
            "cpu" => Some(TrainingDevice::Cpu),
            "cuda" | "gpu" => Some(TrainingDevice::Cuda),
            _ => None,
        }
    }
}

/// Everything the GUI remembers between runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub difficulty: Difficulty,
    /// Slider value when `difficulty` is [`Difficulty::Custom`].
    pub custom_depth: u32,
    /// Path to the NNUE weights file, if one was loaded.
    pub weights: Option<String>,
    /// Side the player had in the last game.
    pub player_side: PlayerSide,
    /// The welcome window was dismissed.
    pub help_seen: bool,
    /// Board orientation at the end of the last session.
    pub flipped: bool,
    /// Clock preset of the last game.
    pub time_control: TimeControl,
    /// The opening book is switched on.
    pub book: bool,
    /// Compute device used by the embedded trainer.
    pub train_device: TrainingDevice,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            difficulty: Difficulty::Normal,
            custom_depth: 6,
            weights: None,
            player_side: PlayerSide::White,
            help_seen: false,
            flipped: false,
            time_control: TimeControl::Unlimited,
            book: false,
            train_device: TrainingDevice::Auto,
        }
    }
}

impl Settings {
    /// Default location: `%APPDATA%\Pawnstorm\settings.ini`, else `settings.ini`.
    pub fn default_path() -> PathBuf {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            if !appdata.is_empty() {
                return PathBuf::from(appdata).join("Pawnstorm").join("settings.ini");
            }
        }
        PathBuf::from("settings.ini")
    }

    /// Loads the settings from the default location (missing file = defaults).
    pub fn load() -> Settings {
        Settings::load_from(&Settings::default_path())
    }

    /// Loads the settings from `path` (missing file = defaults).
    pub fn load_from(path: &Path) -> Settings {
        let mut settings = Settings::default();
        if let Ok(text) = std::fs::read_to_string(path) {
            settings.apply_text(&text);
        }
        settings
    }

    /// Saves the settings to the default location, creating the directory.
    pub fn save(&self) -> std::io::Result<()> {
        self.save_to(&Settings::default_path())
    }

    /// Saves the settings to `path`, creating missing parent directories.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
            }
        }
        std::fs::write(path, self.to_text())
    }

    /// Serialized `key=value` form (also what [`Settings::save`] writes).
    pub fn to_text(&self) -> String {
        let mut out = String::from("# Pawnstorm settings. Delete this file to reset.\n");
        let _ = writeln!(out, "difficulty={}", self.difficulty.as_str());
        let _ = writeln!(out, "custom_depth={}", self.custom_depth.clamp(1, 12));
        let _ = writeln!(out, "weights={}", self.weights.as_deref().unwrap_or(""));
        let _ = writeln!(
            out,
            "player_side={}",
            match self.player_side {
                PlayerSide::White => "white",
                PlayerSide::Black => "black",
            }
        );
        let _ = writeln!(out, "help_seen={}", self.help_seen);
        let _ = writeln!(out, "flipped={}", self.flipped);
        let _ = writeln!(out, "time_control={}", self.time_control.as_str());
        let _ = writeln!(out, "opening_book={}", self.book);
        let _ = writeln!(out, "train_device={}", self.train_device.as_str());
        out
    }

    /// Applies the `key=value` lines of `text` on top of the current values.
    fn apply_text(&mut self, text: &str) {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let (key, value) = (key.trim(), value.trim());
            match key {
                "difficulty" => {
                    if let Some(difficulty) = Difficulty::parse(value) {
                        self.difficulty = difficulty;
                    }
                }
                "custom_depth" => {
                    if let Ok(depth) = value.parse::<u32>() {
                        self.custom_depth = depth.clamp(1, 12);
                    }
                }
                "weights" => {
                    self.weights = if value.is_empty() {
                        None
                    } else {
                        Some(value.to_owned())
                    };
                }
                "player_side" => match value.to_ascii_lowercase().as_str() {
                    "white" => self.player_side = PlayerSide::White,
                    "black" => self.player_side = PlayerSide::Black,
                    _ => {}
                },
                "help_seen" => {
                    if let Ok(seen) = value.parse::<bool>() {
                        self.help_seen = seen;
                    }
                }
                "flipped" => {
                    if let Ok(flipped) = value.parse::<bool>() {
                        self.flipped = flipped;
                    }
                }
                "time_control" => {
                    if let Some(control) = TimeControl::parse(value) {
                        self.time_control = control;
                    }
                }
                "opening_book" => {
                    if let Ok(book) = value.parse::<bool>() {
                        self.book = book;
                    }
                }
                "train_device" => {
                    if let Some(device) = TrainingDevice::parse(value) {
                        self.train_device = device;
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A unique temp path per test so the tests can run in parallel.
    fn temp_path(name: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("pawnstorm-settings-{}-{name}-{n}.ini", std::process::id()))
    }

    #[test]
    fn defaults_are_sane() {
        let settings = Settings::default();
        assert_eq!(settings.difficulty, Difficulty::Normal);
        assert_eq!(settings.custom_depth, 6);
        assert_eq!(settings.weights, None);
        assert_eq!(settings.player_side, PlayerSide::White);
        assert!(!settings.help_seen);
        assert!(!settings.flipped);
        assert_eq!(settings.time_control, TimeControl::Unlimited);
        assert!(!settings.book);
        assert_eq!(settings.train_device, TrainingDevice::Auto);
    }

    #[test]
    fn settings_roundtrip_through_a_file() {
        let path = temp_path("roundtrip");
        let original = Settings {
            difficulty: Difficulty::Expert,
            custom_depth: 11,
            weights: Some(r"C:\models\pawnstorm big.psw".to_owned()),
            player_side: PlayerSide::Black,
            help_seen: true,
            flipped: true,
            time_control: TimeControl::ThreePlusTwo,
            book: true,
            train_device: TrainingDevice::Cuda,
        };
        original.save_to(&path).expect("save");
        let loaded = Settings::load_from(&path);
        assert_eq!(loaded, original);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_creates_missing_directories() {
        let path = temp_path("nested").join("sub").join("settings.ini");
        Settings::default().save_to(&path).expect("save");
        assert!(path.exists());
        let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn missing_file_loads_defaults() {
        let path = temp_path("missing");
        assert_eq!(Settings::load_from(&path), Settings::default());
    }

    #[test]
    fn unknown_keys_and_bad_values_are_ignored() {
        let path = temp_path("ignored");
        std::fs::write(
            &path,
            "# a comment\n; another\nbogus=1\ndifficulty=impossible\nhelp_seen=maybe\nflipped=perhaps\ncustom_depth=99\n",
        )
        .unwrap();
        let settings = Settings::load_from(&path);
        // Invalid values keep the defaults; the out-of-range depth is clamped.
        assert_eq!(settings.difficulty, Difficulty::Normal);
        assert!(!settings.help_seen);
        assert!(!settings.flipped);
        assert_eq!(settings.custom_depth, 12);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn values_may_contain_equals_signs() {
        let path = temp_path("equals");
        std::fs::write(&path, "weights=C:\\models\\w=1\\net.psw\n").unwrap();
        let settings = Settings::load_from(&path);
        assert_eq!(settings.weights.as_deref(), Some(r"C:\models\w=1\net.psw"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn empty_weights_means_classical() {
        let path = temp_path("empty-weights");
        std::fs::write(&path, "weights=\n").unwrap();
        assert_eq!(Settings::load_from(&path).weights, None);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn difficulty_depths() {
        assert_eq!(Difficulty::Beginner.depth(9), 2);
        assert_eq!(Difficulty::Easy.depth(9), 4);
        assert_eq!(Difficulty::Normal.depth(9), 6);
        assert_eq!(Difficulty::Strong.depth(9), 8);
        assert_eq!(Difficulty::Expert.depth(9), 11);
        assert_eq!(Difficulty::Custom.depth(7), 7);
        // The custom slider is clamped to the documented range.
        assert_eq!(Difficulty::Custom.depth(0), 1);
        assert_eq!(Difficulty::Custom.depth(13), 12);
    }

    #[test]
    fn difficulty_names_roundtrip() {
        for difficulty in Difficulty::PRESETS {
            assert_eq!(Difficulty::parse(difficulty.as_str()), Some(difficulty));
            assert_eq!(Difficulty::parse(difficulty.label()), Some(difficulty));
            assert_eq!(difficulty.label(), format!("{:?}", difficulty));
        }
        assert_eq!(Difficulty::parse("  EXPERT "), Some(Difficulty::Expert));
        assert_eq!(Difficulty::parse("grandmaster"), None);
    }

    #[test]
    fn time_control_names_roundtrip() {
        for control in TimeControl::PRESETS {
            assert_eq!(TimeControl::parse(control.as_str()), Some(control));
            assert_eq!(TimeControl::parse(control.label()), Some(control));
            assert!(!control.label().is_empty());
        }
        assert_eq!(TimeControl::parse(" 5+0 "), Some(TimeControl::FivePlusZero));
        assert_eq!(TimeControl::parse("bullet"), None);
    }

    #[test]
    fn time_control_clocks() {
        assert_eq!(TimeControl::Unlimited.initial_secs(), None);
        assert_eq!(TimeControl::Unlimited.increment_secs(), 0.0);
        assert_eq!(TimeControl::ThreePlusTwo.initial_secs(), Some(180.0));
        assert_eq!(TimeControl::ThreePlusTwo.increment_secs(), 2.0);
        assert_eq!(TimeControl::FivePlusZero.initial_secs(), Some(300.0));
        assert_eq!(TimeControl::FivePlusZero.increment_secs(), 0.0);
        assert_eq!(TimeControl::TenPlusZero.initial_secs(), Some(600.0));
    }

    #[test]
    fn new_settings_keys_are_parsed_and_written() {
        let path = temp_path("new-keys");
        std::fs::write(&path, "time_control=10+0\nopening_book=true\n").unwrap();
        let loaded = Settings::load_from(&path);
        assert_eq!(loaded.time_control, TimeControl::TenPlusZero);
        assert!(loaded.book);
        let text = loaded.to_text();
        assert!(text.contains("time_control=10+0"), "{text}");
        assert!(text.contains("opening_book=true"), "{text}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn training_device_names_roundtrip() {
        for device in TrainingDevice::PRESETS {
            assert_eq!(TrainingDevice::parse(device.as_str()), Some(device));
            assert!(!device.label().is_empty());
        }
        assert_eq!(
            TrainingDevice::parse("  CUDA "),
            Some(TrainingDevice::Cuda)
        );
        // "gpu" in a hand-edited file means CUDA.
        assert_eq!(TrainingDevice::parse("gpu"), Some(TrainingDevice::Cuda));
        assert_eq!(TrainingDevice::parse("tpu"), None);
        assert_eq!(TrainingDevice::default(), TrainingDevice::Auto);
    }

    #[test]
    fn train_device_roundtrips_through_the_settings_file() {
        let path = temp_path("train-device");
        let original = Settings {
            train_device: TrainingDevice::Cpu,
            ..Settings::default()
        };
        original.save_to(&path).expect("save");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("train_device=cpu"), "{text}");
        assert_eq!(Settings::load_from(&path), original);

        // A bad value keeps the default instead of failing the load.
        std::fs::write(&path, "train_device=tpu\n").unwrap();
        assert_eq!(
            Settings::load_from(&path).train_device,
            TrainingDevice::Auto
        );
        let _ = std::fs::remove_file(&path);
    }
}
