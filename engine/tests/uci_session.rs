//! Scripted UCI sessions against the real engine binary.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Session {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Session {
    fn start() -> Session {
        let exe = env!("CARGO_BIN_EXE_pawnstorm");
        let mut child = Command::new(exe)
            .arg("uci")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the engine");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        Session {
            child,
            stdin,
            stdout,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").expect("write to engine");
        self.stdin.flush().expect("flush");
    }

    /// Reads lines until one satisfies `done` and returns everything read.
    fn read_until(&mut self, done: impl Fn(&str) -> bool) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            let n = self.stdout.read_line(&mut line).expect("read engine output");
            assert!(
                n > 0,
                "engine closed stdout before the expected reply; got {lines:?}"
            );
            let line = line.trim_end().to_string();
            let finished = done(&line);
            lines.push(line);
            if finished {
                return lines;
            }
        }
    }

    fn quit(mut self) {
        self.send("quit");
        let _ = self.child.wait();
    }
}

#[test]
fn scripted_uci_session() {
    let mut s = Session::start();

    s.send("uci");
    let lines = s.read_until(|l| l == "uciok");
    assert!(lines.iter().any(|l| l.starts_with("id name")));
    assert!(lines.iter().any(|l| l.contains("option name MultiPV")));
    assert!(lines.iter().any(|l| l.contains("option name Threads")));

    s.send("isready");
    s.read_until(|l| l == "readyok");

    // MultiPV: two full searches, both reported as info lines.
    s.send("position startpos moves e2e4 e7e5");
    s.send("setoption name MultiPV value 2");
    s.send("go depth 5");
    let lines = s.read_until(|l| l.starts_with("bestmove"));
    assert!(
        lines.iter().any(|l| l.starts_with("info multipv 1 ")),
        "missing multipv 1: {lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.starts_with("info multipv 2 ")),
        "missing multipv 2: {lines:?}"
    );
    let best = lines.last().unwrap().split_whitespace().nth(1);
    assert!(best.is_some_and(|m| m != "0000"), "bad bestmove: {lines:?}");

    // Ponder: the search starts early but bestmove is held back until
    // ponderhit applies the real time allocation.
    s.send("setoption name MultiPV value 1");
    s.send("position startpos");
    s.send("go ponder movetime 200");
    std::thread::sleep(std::time::Duration::from_millis(100));
    s.send("ponderhit");
    let lines = s.read_until(|l| l.starts_with("bestmove"));
    let best = lines.last().unwrap().split_whitespace().nth(1);
    assert!(
        best.is_some_and(|m| m != "0000"),
        "bad ponder bestmove: {lines:?}"
    );

    // Stop during ponder also releases bestmove.
    s.send("position startpos");
    s.send("go ponder movetime 200");
    std::thread::sleep(std::time::Duration::from_millis(100));
    s.send("stop");
    s.read_until(|l| l.starts_with("bestmove"));

    // Stop during an infinite search still yields a bestmove.
    s.send("position startpos");
    s.send("go infinite");
    std::thread::sleep(std::time::Duration::from_millis(50));
    s.send("stop");
    s.read_until(|l| l.starts_with("bestmove"));

    s.quit();
}

#[test]
fn own_book_plays_a_known_opening_move() {
    let book = concat!(env!("CARGO_MANIFEST_DIR"), "/../openings.txt");
    let mut s = Session::start();
    s.send(&format!("setoption name BookFile value {book}"));
    s.send("setoption name OwnBook value true");
    s.send("position startpos");
    s.send("go movetime 1000");
    let lines = s.read_until(|l| l.starts_with("bestmove"));
    // The book answers immediately: no search info lines.
    assert!(
        !lines.iter().any(|l| l.starts_with("info depth")),
        "expected a book move, got a search: {lines:?}"
    );
    let best = lines.last().unwrap().split_whitespace().nth(1);
    assert!(
        best.is_some_and(|m| m != "0000"),
        "bad book bestmove: {lines:?}"
    );
    // And the book keeps answering after the first move.
    let first = lines
        .last()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .to_string();
    s.send(&format!("position startpos moves {first}"));
    s.send("go movetime 1000");
    let lines = s.read_until(|l| l.starts_with("bestmove"));
    assert!(
        !lines.iter().any(|l| l.starts_with("info depth")),
        "expected a book continuation, got a search: {lines:?}"
    );
    s.quit();
}
