//! Embedded training controls: runs the native C++ trainer as a child process
//! and exposes its live metrics to the app. No web dashboard needed.
//!
//! The controller spawns `ps-trainer.exe loop` from
//! `<project_root>/trainer-cpp/build` with the project root as working
//! directory, redirects its output to `<run_dir>/logs/app-trainer.log` and
//! surfaces the dashboard files (`state.json`, `metrics.jsonl`) described in
//! `docs/DATA_FORMAT.md`. Everything is std-only: the small JSON helpers below
//! read single flat values from one line/object without pulling in serde.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Dashboard files are re-read at most this often (the process is polled on
/// every call; only the file reads are throttled).
const REFRESH_INTERVAL: Duration = Duration::from_millis(500);
/// How long [`TrainingController::stop`] waits for the orchestrator before
/// killing it. Kept short: the GUI thread should not block for long.
const STOP_GRACE: Duration = Duration::from_secs(2);
/// Lines of trainer output kept for the UI.
const LOG_TAIL_LINES: usize = 40;
/// Bytes read from the end of the trainer log.
const LOG_READ_BYTES: u64 = 32 * 1024;
/// Bytes read from the end of `metrics.jsonl` (one line is a few hundred).
const METRICS_READ_BYTES: u64 = 64 * 1024;
/// Control actions understood by the trainer's orchestrator.
const CONTROL_ACTIONS: [&str; 4] = ["pause", "resume", "save", "stop"];
/// Compute devices accepted by the trainer's `--device` flag.
pub const TRAINING_DEVICES: [&str; 3] = ["auto", "cpu", "cuda"];
/// File name of the native trainer executable (built by `trainer-cpp/build.ps1`).
const TRAINER_EXE: &str = "ps-trainer.exe";

/// Canonical `--device` value for the trainer.
///
/// Known device names are matched case-insensitively and surrounding
/// whitespace is ignored; anything else (including an empty string) falls back
/// to `auto`, the trainer's default.
pub fn device_arg(device: &str) -> &'static str {
    let device = device.trim();
    TRAINING_DEVICES
        .into_iter()
        .find(|known| known.eq_ignore_ascii_case(device))
        .unwrap_or("auto")
}

/// Path of the native trainer executable for a project root:
/// `<project_root>/trainer-cpp/build/ps-trainer.exe`.
pub fn trainer_program(project_root: &Path) -> PathBuf {
    project_root
        .join("trainer-cpp")
        .join("build")
        .join(TRAINER_EXE)
}

/// Full argv (program first) of the trainer's loop command:
/// `ps-trainer loop --run-dir DIR --generations N [--games G] [--steps S] --device D`.
///
/// `device` is normalized by [`device_arg`]. Pure, so the exact command line
/// can be unit-tested without building or starting the trainer.
fn trainer_command(
    program: &Path,
    run_dir: &Path,
    generations: u32,
    games: Option<u32>,
    steps: Option<u32>,
    device: &str,
) -> Vec<String> {
    let mut argv = vec![
        program.to_string_lossy().into_owned(),
        "loop".to_owned(),
        "--run-dir".to_owned(),
        run_dir.to_string_lossy().into_owned(),
        "--generations".to_owned(),
        generations.to_string(),
    ];
    if let Some(games) = games {
        argv.push("--games".to_owned());
        argv.push(games.to_string());
    }
    if let Some(steps) = steps {
        argv.push("--steps".to_owned());
        argv.push(steps.to_string());
    }
    argv.push("--device".to_owned());
    argv.push(device_arg(device).to_owned());
    argv
}

/// A snapshot of the trainer's state and latest metrics.
#[derive(Clone, Debug, Default)]
pub struct TrainingStatus {
    pub running: bool,
    pub status: String,
    pub iteration: Option<u64>,
    pub games_total: Option<u64>,
    pub games_per_sec: Option<f64>,
    pub positions_per_sec: Option<f64>,
    pub loss: Option<f64>,
    pub value_loss: Option<f64>,
    pub policy_loss: Option<f64>,
    pub elo: Option<f64>,
    pub best_elo: Option<f64>,
    pub log_tail: Vec<String>,
}

/// The child process plus a note about how the last one ended.
struct ChildSlot {
    child: Option<Child>,
    exit: Option<String>,
}

/// Owns the trainer child process and reads its metrics files.
pub struct TrainingController {
    run_dir: Option<PathBuf>,
    child: Mutex<ChildSlot>,
    last_read: Option<Instant>,
    cached: TrainingStatus,
}

impl TrainingController {
    pub fn new() -> TrainingController {
        TrainingController {
            run_dir: None,
            child: Mutex::new(ChildSlot {
                child: None,
                exit: None,
            }),
            last_read: None,
            cached: TrainingStatus::default(),
        }
    }

    /// Starts `ps-trainer.exe loop` for `run_dir`.
    ///
    /// `device` selects where the trainer computes: `"auto"` (best available
    /// device), `"cpu"` or `"cuda"`. It is passed on as `--device` after
    /// normalization by [`device_arg`]; the C++ trainer is CPU-only and
    /// rejects `cuda` itself.
    pub fn start(
        &mut self,
        project_root: &Path,
        run_dir: &Path,
        generations: u32,
        games: Option<u32>,
        steps: Option<u32>,
        device: &str,
    ) -> Result<(), String> {
        if self.is_running() {
            return Err("training is already running".to_owned());
        }

        let program = trainer_program(project_root);
        if !program.is_file() {
            return Err(format!(
                "trainer not found at {}; build it with \
                 `powershell -File trainer-cpp\\build.ps1`",
                program.display()
            ));
        }

        // A relative run dir is anchored at the project root so the GUI and
        // the trainer talk about the same directory.
        let run_dir = if run_dir.is_absolute() {
            run_dir.to_path_buf()
        } else {
            project_root.join(run_dir)
        };
        self.run_dir = Some(run_dir.clone());

        let device = device_arg(device);
        let logs = run_dir.join("logs");
        std::fs::create_dir_all(&logs)
            .map_err(|error| format!("cannot create {}: {error}", logs.display()))?;
        let log_path = logs.join("app-trainer.log");
        let mut log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|error| format!("cannot open {}: {error}", log_path.display()))?;
        let log_err = log
            .try_clone()
            .map_err(|error| format!("cannot open {}: {error}", log_path.display()))?;
        let _ = writeln!(
            log,
            "=== starting trainer for {} ({} generation(s), device {}) ===",
            run_dir.display(),
            generations,
            device
        );

        let argv = trainer_command(&program, &run_dir, generations, games, steps, device);
        let mut command = Command::new(&argv[0]);
        command.args(&argv[1..]);
        command.current_dir(project_root);
        command.stdin(Stdio::null());
        command.stdout(Stdio::from(log));
        command.stderr(Stdio::from(log_err));

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            /// Do not pop up a console window for the child.
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }

        let child = command
            .spawn()
            .map_err(|error| format!("cannot start {} ({error})", program.display()))?;

        *self.lock_child() = ChildSlot {
            child: Some(child),
            exit: None,
        };
        self.last_read = None;
        self.cached = TrainingStatus {
            running: true,
            status: "running".to_owned(),
            ..TrainingStatus::default()
        };
        Ok(())
    }

    /// Stops the trainer, if running.
    pub fn stop(&mut self) {
        let has_child = self.lock_child().child.is_some();
        if has_child {
            // Ask nicely first: the orchestrator checks control.json between
            // stages and finishes the current stage before exiting.
            let _ = self.control("stop");
            let deadline = Instant::now() + STOP_GRACE;
            while Instant::now() < deadline {
                if !self.poll_child() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }

        // Whatever is left gets killed (with its children on Windows) and
        // always reaped.
        let mut slot = self.lock_child();
        if let Some(mut child) = slot.child.take() {
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                // /T kills the whole tree: the orchestrator may have
                // self-play engine processes of its own.
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &child.id().to_string(), "/T", "/F"])
                    .creation_flags(CREATE_NO_WINDOW)
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
            slot.exit = Some("stopped by user".to_owned());
        }
        drop(slot);

        self.cached.running = false;
        if !self.cached.status.is_empty() {
            self.cached.status = "stopped".to_owned();
        }
        self.last_read = None;
    }

    pub fn is_running(&self) -> bool {
        self.poll_child()
    }

    /// Polls the process and reloads metrics.jsonl / state.json (throttled).
    pub fn refresh(&mut self) -> TrainingStatus {
        if let Some(last) = self.last_read {
            if last.elapsed() < REFRESH_INTERVAL {
                // Keep the process state exact, reuse the rest of the snapshot.
                self.cached.running = self.poll_child();
                return self.cached.clone();
            }
        }
        self.last_read = Some(Instant::now());

        let running = self.poll_child();
        let exit_note = self.lock_child().exit.clone();

        let Some(run_dir) = self.run_dir.clone() else {
            self.cached = TrainingStatus {
                status: "idle".to_owned(),
                ..TrainingStatus::default()
            };
            return self.cached.clone();
        };

        let state = std::fs::read_to_string(run_dir.join("state.json")).unwrap_or_default();
        let metrics = last_metrics_line(&run_dir).unwrap_or_default();

        let state_status = json_string(&state, "status");
        let status = if running {
            state_status.unwrap_or_else(|| "running".to_owned())
        } else if state_status.as_deref() == Some("error") {
            "error".to_owned()
        } else if exit_note.is_some() {
            "stopped".to_owned()
        } else {
            state_status.unwrap_or_else(|| "idle".to_owned())
        };

        self.cached = TrainingStatus {
            running,
            status,
            iteration: json_count(&state, "iteration")
                .or_else(|| json_count(&metrics, "iteration")),
            games_total: json_count(&state, "games_total")
                .or_else(|| json_count(&metrics, "games_total")),
            games_per_sec: json_number(&metrics, "games_per_sec"),
            positions_per_sec: json_number(&metrics, "positions_per_sec"),
            loss: json_number(&metrics, "loss"),
            value_loss: json_number(&metrics, "value_loss"),
            policy_loss: json_number(&metrics, "policy_loss"),
            elo: json_number(&metrics, "elo"),
            best_elo: json_number(&metrics, "best_elo")
                .or_else(|| json_number(&state, "best_elo")),
            log_tail: log_tail(&run_dir.join("logs").join("app-trainer.log")),
        };
        self.cached.clone()
    }

    /// Writes a control action (`pause`, `resume`, `save`, `stop`) for the trainer.
    pub fn control(&mut self, action: &str) -> Result<(), String> {
        if !CONTROL_ACTIONS.contains(&action) {
            return Err(format!(
                "unknown control action {action:?}; expected one of {}",
                CONTROL_ACTIONS.join(", ")
            ));
        }
        let run_dir = self
            .run_dir
            .clone()
            .ok_or_else(|| "no training run selected".to_owned())?;

        let requested_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs_f64())
            .unwrap_or(0.0);
        // Same shape the trainer's dashboard writes: every flag present,
        // exactly one true, then the timestamp.
        let mut document = String::from("{");
        for name in CONTROL_ACTIONS {
            document.push_str(&format!("\"{name}\":{},", name == action));
        }
        document.push_str(&format!("\"requested_at\":{requested_at}"));
        document.push_str("}\n");

        write_atomic(&run_dir.join("control.json"), &document)
    }

    fn lock_child(&self) -> MutexGuard<'_, ChildSlot> {
        self.child
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Reaps an exited child and returns whether one is still running.
    fn poll_child(&self) -> bool {
        let mut slot = self.lock_child();
        let outcome = slot.child.as_mut().map(|child| child.try_wait());
        match outcome {
            None => false,
            Some(Ok(None)) => true,
            Some(Ok(Some(status))) => {
                slot.exit = Some(format!("trainer exited ({status})"));
                slot.child = None;
                false
            }
            Some(Err(error)) => {
                slot.exit = Some(format!("trainer process error: {error}"));
                // Keep the handle so `stop` can still kill and reap it.
                true
            }
        }
    }
}

impl Default for TrainingController {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TrainingController {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// Dashboard file helpers
// ---------------------------------------------------------------------------

/// Last complete JSON object line of `metrics.jsonl` (missing/partial lines
/// are skipped).
fn last_metrics_line(run_dir: &Path) -> Option<String> {
    read_tail_lines(&run_dir.join("metrics.jsonl"), METRICS_READ_BYTES)
        .into_iter()
        .rev()
        .find(|line| {
            let line = line.trim();
            line.starts_with('{') && line.ends_with('}')
        })
}

/// Last [`LOG_TAIL_LINES`] lines of the trainer log.
fn log_tail(path: &Path) -> Vec<String> {
    let mut lines = read_tail_lines(path, LOG_READ_BYTES);
    if lines.len() > LOG_TAIL_LINES {
        lines.drain(..lines.len() - LOG_TAIL_LINES);
    }
    lines
}

/// Read at most `max_bytes` from the end of `path` and split them into lines.
/// A first line cut in half by the seek is dropped; a missing file is empty.
fn read_tail_lines(path: &Path, max_bytes: u64) -> Vec<String> {
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let Ok(len) = file.metadata().map(|meta| meta.len()) else {
        return Vec::new();
    };
    let start = len.saturating_sub(max_bytes);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if file.take(max_bytes).read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    if start > 0 && !lines.is_empty() {
        lines.remove(0);
    }
    lines
}

/// Write `text` to `path` through a temp file in the same directory + rename,
/// mirroring the trainer's atomic JSON writes.
fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = path
        .parent()
        .ok_or_else(|| format!("invalid path {}", path.display()))?;
    std::fs::create_dir_all(dir)
        .map_err(|error| format!("cannot create {}: {error}", dir.display()))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    let tmp = dir.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));

    let result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write {}: {error}", path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tiny JSON readers (flat objects, std only)
// ---------------------------------------------------------------------------

/// The raw text after `"key" :` in a flat JSON document, if present.
fn json_value_span<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut from = 0;
    while from < line.len() {
        let offset = line[from..].find(needle.as_str())?;
        let start = from + offset + needle.len();
        let rest = line[start..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        from = start;
    }
    None
}

/// Reads a numeric value, e.g. `json_number(line, "loss")`.
fn json_number(line: &str, key: &str) -> Option<f64> {
    let rest = json_value_span(line, key)?;
    let token: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))
        .collect();
    if token.is_empty() {
        return None;
    }
    token.parse().ok()
}

/// Reads a string value (with the usual JSON escapes), e.g.
/// `json_string(line, "status")`.
fn json_string(line: &str, key: &str) -> Option<String> {
    let rest = json_value_span(line, key)?;
    let mut chars = rest.strip_prefix('"')?.chars();
    let mut out = String::new();
    loop {
        match chars.next()? {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000c}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let high = hex4(&mut chars)?;
                    if (0xD800..0xDC00).contains(&high) {
                        if chars.next()? != '\\' || chars.next()? != 'u' {
                            return None;
                        }
                        let low = hex4(&mut chars)?;
                        let code = 0x1_0000
                            + ((high - 0xD800) << 10)
                            + (low.checked_sub(0xDC00)? & 0x3FF);
                        out.push(char::from_u32(code)?);
                    } else {
                        out.push(char::from_u32(high)?);
                    }
                }
                _ => return None,
            },
            other => out.push(other),
        }
    }
}

fn hex4(chars: &mut std::str::Chars<'_>) -> Option<u32> {
    let mut value = 0;
    for _ in 0..4 {
        value = value * 16 + chars.next()?.to_digit(16)?;
    }
    Some(value)
}

/// Non-negative integer view of a numeric field.
fn json_count(line: &str, key: &str) -> Option<u64> {
    json_number(line, key).map(|value| value.max(0.0) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// A unique temp directory per test so the tests can run in parallel.
    fn temp_dir(name: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "pawnstorm-training-{}-{name}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn never_started_controller_is_not_running() {
        let controller = TrainingController::new();
        assert!(!controller.is_running());
    }

    #[test]
    fn device_arg_normalizes_the_trainer_flag() {
        // Every supported device keeps its canonical spelling.
        for device in TRAINING_DEVICES {
            assert_eq!(device_arg(device), device);
        }
        // Case and surrounding whitespace do not matter.
        assert_eq!(device_arg(" CUDA "), "cuda");
        assert_eq!(device_arg("Cpu"), "cpu");
        // Unknown or empty values fall back to the safe default.
        assert_eq!(device_arg(""), "auto");
        assert_eq!(device_arg("gpu"), "auto");
        assert_eq!(device_arg("tpu"), "auto");
    }

    #[test]
    fn trainer_program_is_the_cpp_binary() {
        let root = Path::new("C:/pawnstorm");
        assert_eq!(
            trainer_program(root),
            root.join("trainer-cpp")
                .join("build")
                .join("ps-trainer.exe")
        );
    }

    #[test]
    fn trainer_command_builds_the_loop_argv() {
        let program = Path::new("C:/pawnstorm/trainer-cpp/build/ps-trainer.exe");
        let run = Path::new("C:/pawnstorm/runs/demo");
        let argv = trainer_command(program, run, 5, None, None, "cpu");
        assert_eq!(
            argv,
            [
                "C:/pawnstorm/trainer-cpp/build/ps-trainer.exe",
                "loop",
                "--run-dir",
                "C:/pawnstorm/runs/demo",
                "--generations",
                "5",
                "--device",
                "cpu",
            ]
            .map(str::to_owned)
        );
        // Optional limits are only passed when set.
        assert!(!argv.contains(&"--games".to_owned()));
        assert!(!argv.contains(&"--steps".to_owned()));
    }

    #[test]
    fn trainer_command_passes_games_steps_and_normalizes_device() {
        let program = Path::new("ps-trainer.exe");
        let run = Path::new("run");
        let argv = trainer_command(program, run, 3, Some(12), Some(40), " CUDA ");
        for expected in ["--games", "12", "--steps", "40", "--device", "cuda"] {
            assert!(
                argv.contains(&expected.to_owned()),
                "missing {expected:?} in {argv:?}"
            );
        }
        // Unknown devices fall back to auto, exactly like device_arg.
        let argv = trainer_command(program, run, 1, None, None, "tpu");
        assert!(argv
            .windows(2)
            .any(|pair| pair[0] == "--device" && pair[1] == "auto"));
    }

    #[test]
    fn refresh_without_a_run_is_idle() {
        let mut controller = TrainingController::new();
        let status = controller.refresh();
        assert!(!status.running);
        assert_eq!(status.status, "idle");
        assert_eq!(status.iteration, None);
        assert!(status.log_tail.is_empty());
    }

    #[test]
    fn json_helpers_parse_a_real_metrics_line() {
        // The example from docs/DATA_FORMAT.md section 3.
        let line = r#"{"ts": 1766000000.0, "iteration": 3, "games_total": 12000, "games_per_sec": 5.2,
 "positions_total": 850000, "positions_per_sec": 3800.0, "samples_per_sec": 12000,
 "loss": 0.42, "value_loss": 0.30, "policy_loss": 1.10, "win_rate": 0.55,
 "elo": 132.0, "best_elo": 150.0, "gpu_util": 0, "cpu_util": 62.0,
 "ram_mb": 3200, "vram_mb": 0, "gen": 3, "model": "gen003",
 "eval_games": 200, "eval_score": 0.55}"#;
        assert_eq!(json_number(line, "ts"), Some(1766000000.0));
        assert_eq!(json_number(line, "games_per_sec"), Some(5.2));
        assert_eq!(json_number(line, "loss"), Some(0.42));
        assert_eq!(json_number(line, "value_loss"), Some(0.30));
        assert_eq!(json_number(line, "policy_loss"), Some(1.10));
        assert_eq!(json_number(line, "elo"), Some(132.0));
        assert_eq!(json_number(line, "best_elo"), Some(150.0));
        assert_eq!(json_number(line, "gpu_util"), Some(0.0));
        assert_eq!(json_count(line, "games_total"), Some(12000));
        assert_eq!(json_string(line, "model").as_deref(), Some("gen003"));
        assert_eq!(json_number(line, "missing"), None);
        assert_eq!(json_string(line, "loss"), None);
    }

    #[test]
    fn json_helpers_pick_exact_keys() {
        let line = r#"{"value_loss":0.3,"loss":0.4,"best_elo":10.0,"elo":5.0,"games_total":7}"#;
        assert_eq!(json_number(line, "loss"), Some(0.4));
        assert_eq!(json_number(line, "value_loss"), Some(0.3));
        assert_eq!(json_number(line, "elo"), Some(5.0));
        assert_eq!(json_number(line, "best_elo"), Some(10.0));
        assert_eq!(json_number(line, "games"), None);
    }

    #[test]
    fn json_helpers_handle_spacing_signs_and_non_numbers() {
        let line = r#"{"a": -1.5e3, "b" : "two words", "c": true, "d": null}"#;
        assert_eq!(json_number(line, "a"), Some(-1500.0));
        assert_eq!(json_string(line, "b").as_deref(), Some("two words"));
        assert_eq!(json_number(line, "c"), None);
        assert_eq!(json_number(line, "d"), None);
        assert_eq!(json_string(line, "missing"), None);
    }

    #[test]
    fn json_helpers_tolerate_partial_lines() {
        assert_eq!(json_number(r#"{"loss":"#, "loss"), None);
        assert_eq!(json_string(r#"{"status":"run"#, "status"), None);
        assert_eq!(json_number("", "loss"), None);
        assert_eq!(json_string("{}", "status"), None);
    }

    #[test]
    fn json_string_decodes_escapes() {
        let line = r#"{"s":"a \"quoted\" line\nsecond","u":"\u00e9\u0041"}"#;
        assert_eq!(
            json_string(line, "s").as_deref(),
            Some("a \"quoted\" line\nsecond")
        );
        assert_eq!(json_string(line, "u").as_deref(), Some("éA"));
    }

    #[test]
    fn control_writes_all_flags_and_roundtrips() {
        let dir = temp_dir("control");
        let mut controller = TrainingController::new();
        controller.run_dir = Some(dir.clone());

        controller.control("pause").expect("pause");
        let text = std::fs::read_to_string(dir.join("control.json")).expect("control file");
        assert!(text.contains("\"pause\":true"));
        assert!(text.contains("\"resume\":false"));
        assert!(text.contains("\"save\":false"));
        assert!(text.contains("\"stop\":false"));
        assert!(json_number(&text, "requested_at").is_some());
        assert!(json_string(&text, "requested_at").is_none());

        controller.control("save").expect("save");
        let text = std::fs::read_to_string(dir.join("control.json")).expect("control file");
        assert!(text.contains("\"pause\":false"));
        assert!(text.contains("\"save\":true"));

        // Unknown actions are rejected and leave the last request untouched.
        assert!(controller.control("bogus").is_err());
        let after = std::fs::read_to_string(dir.join("control.json")).unwrap();
        assert_eq!(text, after);

        // Without a run dir there is nowhere to write the request.
        assert!(TrainingController::new().control("stop").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refresh_reads_state_and_metrics() {
        let dir = temp_dir("refresh");
        std::fs::create_dir_all(dir.join("logs")).unwrap();
        std::fs::write(
            dir.join("state.json"),
            r#"{"status":"paused","iteration":7,"gen":7,"best_gen":6,"best_elo":160.5,"games_total":900,"updated_at":123.0}"#,
        )
        .unwrap();
        // Two complete metric lines plus a partially written trailing one.
        let metrics = concat!(
            "{\"ts\":1.0,\"iteration\":6,\"loss\":0.9}\n",
            "{\"ts\":1766000000.0,\"iteration\":7,\"games_total\":900,\"games_per_sec\":4.5,",
            "\"positions_per_sec\":3100.0,\"loss\":0.5,\"value_loss\":0.2,",
            "\"policy_loss\":0.9,\"elo\":120.0,\"best_elo\":160.5,\"gen\":7}\n",
            "{\"ts\":1766000001.0,\"loss\":"
        );
        std::fs::write(dir.join("metrics.jsonl"), metrics).unwrap();
        let log: String = (1..=50).map(|i| format!("line {i}\n")).collect();
        std::fs::write(dir.join("logs").join("app-trainer.log"), log).unwrap();

        let mut controller = TrainingController::new();
        controller.run_dir = Some(dir.clone());
        let status = controller.refresh();
        assert!(!status.running);
        assert_eq!(status.status, "paused");
        assert_eq!(status.iteration, Some(7));
        assert_eq!(status.games_total, Some(900));
        assert_eq!(status.games_per_sec, Some(4.5));
        assert_eq!(status.positions_per_sec, Some(3100.0));
        assert_eq!(status.loss, Some(0.5));
        assert_eq!(status.value_loss, Some(0.2));
        assert_eq!(status.policy_loss, Some(0.9));
        assert_eq!(status.elo, Some(120.0));
        assert_eq!(status.best_elo, Some(160.5));
        assert_eq!(status.log_tail.len(), LOG_TAIL_LINES);
        assert_eq!(status.log_tail.last().map(String::as_str), Some("line 50"));

        // Within the throttle window the cached snapshot is returned...
        std::fs::write(dir.join("metrics.jsonl"), "{\"loss\":0.1}\n").unwrap();
        let throttled = controller.refresh();
        assert_eq!(throttled.loss, Some(0.5));
        // ...and a later refresh picks the new line up.
        controller.last_read = None;
        let fresh = controller.refresh();
        assert_eq!(fresh.loss, Some(0.1));
        assert_eq!(fresh.best_elo, Some(160.5)); // still from state.json

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refresh_tolerates_missing_files() {
        let dir = temp_dir("missing");
        let mut controller = TrainingController::new();
        controller.run_dir = Some(dir.clone());
        let status = controller.refresh();
        assert!(!status.running);
        assert_eq!(status.status, "idle");
        assert_eq!(status.iteration, None);
        assert_eq!(status.games_total, None);
        assert_eq!(status.loss, None);
        assert!(status.log_tail.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
