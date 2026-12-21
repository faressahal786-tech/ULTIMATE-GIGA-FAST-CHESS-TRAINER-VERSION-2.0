//! Background engine session: the search runs on its own thread so the UI
//! stays responsive; results arrive through a channel polled every frame.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::board::{Move, Position};
use crate::eval::{ClassicalEval, Evaluator, NnueEvaluator};
use crate::search::{Limits, Searcher};

pub enum EngineEvent {
    Info {
        depth: u32,
        score: i32,
        nodes: u64,
        pv: Vec<Move>,
    },
    BestMove(Move),
    Error(String),
}

enum EngineCommand {
    Search {
        pos: Position,
        depth: u32,
        /// Restricts the root moves (MultiPV / analysis); `None` = all.
        root_moves: Option<Vec<Move>>,
    },
    SetWeights(Option<String>),
}

pub struct EngineSession {
    /// `None` only after `Drop` has closed the channel.
    cmd_tx: Option<Sender<EngineCommand>>,
    evt_rx: Receiver<EngineEvent>,
    /// Shared with the worker's `Searcher`; set to abort the running search.
    stop: Arc<AtomicBool>,
    /// Set only on drop so the worker discards searches still queued.
    shutdown: Arc<AtomicBool>,
    /// Searches sent but whose `BestMove` has not been polled yet.
    pending: usize,
    handle: Option<JoinHandle<()>>,
}

impl EngineSession {
    pub fn new(weights: Option<String>, hash_mb: usize) -> Self {
        let searcher = Searcher::new(hash_mb);
        let stop = searcher.stop.clone();
        let shutdown = Arc::new(AtomicBool::new(false));
        let (cmd_tx, cmd_rx) = channel();
        let (evt_tx, evt_rx) = channel();

        let worker_shutdown = shutdown.clone();
        let handle = std::thread::Builder::new()
            .name("pawnstorm-search".to_string())
            .spawn(move || run_worker(weights, searcher, cmd_rx, evt_tx, worker_shutdown))
            .ok();

        EngineSession {
            cmd_tx: Some(cmd_tx),
            evt_rx,
            stop,
            shutdown,
            pending: 0,
            handle,
        }
    }

    pub fn search(&mut self, pos: Position, depth: u32) {
        self.search_with_root(pos, depth, None);
    }

    /// Searches `pos`, but only considers `root_moves` at the root (used to
    /// exclude the lines already reported by MultiPV analysis). `None` searches
    /// every legal move.
    pub fn search_with_root(&mut self, pos: Position, depth: u32, root_moves: Option<Vec<Move>>) {
        let sent = self.cmd_tx.as_ref().is_some_and(|tx| {
            tx.send(EngineCommand::Search {
                pos,
                depth,
                root_moves,
            })
            .is_ok()
        });
        if sent {
            self.pending += 1;
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    pub fn set_weights(&mut self, weights: Option<String>) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(EngineCommand::SetWeights(weights));
        }
    }

    pub fn is_searching(&self) -> bool {
        self.pending > 0
    }

    pub fn poll(&mut self) -> Vec<EngineEvent> {
        let mut events = Vec::new();
        while let Ok(evt) = self.evt_rx.try_recv() {
            if matches!(evt, EngineEvent::BestMove(_)) {
                self.pending = self.pending.saturating_sub(1);
            }
            events.push(evt);
        }
        events
    }
}

impl Drop for EngineSession {
    fn drop(&mut self) {
        // Abort the running search and make the worker drop queued ones, then
        // close the command channel and wait for the thread to finish.
        self.stop.store(true, Ordering::Relaxed);
        self.shutdown.store(true, Ordering::Relaxed);
        drop(self.cmd_tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Builds the evaluator for `weights` on the worker thread. `Box<dyn
/// Evaluator>` is not `Send`, so the evaluator is never created on (or moved
/// from) the UI thread: the thread gets the weights path and constructs it.
fn build_evaluator(weights: &Option<String>) -> Result<Box<dyn Evaluator>, String> {
    match weights {
        None => Ok(Box::new(ClassicalEval)),
        Some(path) => NnueEvaluator::from_file(path)
            .map(|eval| Box::new(eval) as Box<dyn Evaluator>)
            .map_err(|err| format!("failed to load weights from {path}: {err}")),
    }
}

fn run_worker(
    weights: Option<String>,
    mut searcher: Searcher,
    cmd_rx: Receiver<EngineCommand>,
    evt_tx: Sender<EngineEvent>,
    shutdown: Arc<AtomicBool>,
) {
    let mut eval: Box<dyn Evaluator> = match build_evaluator(&weights) {
        Ok(eval) => eval,
        Err(err) => {
            let _ = evt_tx.send(EngineEvent::Error(err));
            Box::new(ClassicalEval)
        }
    };

    while let Ok(cmd) = cmd_rx.recv() {
        if shutdown.load(Ordering::Relaxed) {
            break;
        }
        match cmd {
            EngineCommand::Search {
                mut pos,
                depth,
                root_moves,
            } => {
                let limits = Limits {
                    depth: Some(depth),
                    ..Limits::default()
                };
                searcher.set_root_moves(root_moves);
                // An unbounded mpsc send never blocks, so reporting from the
                // search callback cannot stall the search.
                let result = searcher.search(&mut pos, &limits, &mut *eval, &mut |info| {
                    let _ = evt_tx.send(EngineEvent::Info {
                        depth: info.depth,
                        score: info.score,
                        nodes: info.nodes,
                        pv: info.pv.clone(),
                    });
                });
                searcher.set_root_moves(None);
                let _ = evt_tx.send(EngineEvent::BestMove(result.best_move));
            }
            EngineCommand::SetWeights(weights) => match build_evaluator(&weights) {
                Ok(new_eval) => eval = new_eval,
                // Keep the previous evaluator so the session stays usable.
                Err(err) => {
                    let _ = evt_tx.send(EngineEvent::Error(err));
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{generate_legal, MoveList};
    use std::thread;
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(5);

    fn wait_for_bestmove(session: &mut EngineSession) -> Move {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            for evt in session.poll() {
                if let EngineEvent::BestMove(mv) = evt {
                    return mv;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for BestMove");
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn assert_legal(pos: &Position, mv: Move) {
        let mut list = MoveList::new();
        generate_legal(pos, &mut list);
        assert!(list.contains(mv), "engine returned illegal move {mv:?}");
    }

    #[test]
    fn search_reports_info_and_a_legal_bestmove() {
        let mut session = EngineSession::new(None, 16);
        session.search(Position::startpos(), 4);
        assert!(session.is_searching());

        let deadline = Instant::now() + TIMEOUT;
        let mut saw_info = false;
        let mut best = None;
        while best.is_none() {
            for evt in session.poll() {
                match evt {
                    EngineEvent::Info { depth, .. } => {
                        assert!(depth >= 1);
                        saw_info = true;
                    }
                    EngineEvent::BestMove(mv) => best = Some(mv),
                    EngineEvent::Error(err) => panic!("unexpected engine error: {err}"),
                }
            }
            assert!(Instant::now() < deadline, "search timed out");
            thread::sleep(Duration::from_millis(5));
        }
        assert!(saw_info, "expected at least one Info event");
        assert!(!session.is_searching(), "BestMove should end the search");
        assert_legal(&Position::startpos(), best.expect("BestMove"));
    }

    #[test]
    fn stop_ends_a_deep_search_quickly() {
        let mut session = EngineSession::new(None, 16);
        // Depth 64 would otherwise take practically forever.
        session.search(Position::startpos(), 64);

        // Wait for the first info line so the search is definitely running:
        // Searcher::search resets the stop flag when it starts.
        let deadline = Instant::now() + TIMEOUT;
        'wait: loop {
            for evt in session.poll() {
                match evt {
                    EngineEvent::Info { .. } => break 'wait,
                    EngineEvent::BestMove(_) => {
                        panic!("depth-64 search finished before it could be stopped")
                    }
                    EngineEvent::Error(err) => panic!("unexpected engine error: {err}"),
                }
            }
            assert!(Instant::now() < deadline, "search never started");
            thread::sleep(Duration::from_millis(2));
        }

        let started = Instant::now();
        session.stop();
        let _ = wait_for_bestmove(&mut session);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "stop took {:?}",
            started.elapsed()
        );
        assert!(!session.is_searching());
    }

    #[test]
    fn root_moves_restrict_the_search() {
        let mut session = EngineSession::new(None, 16);
        let pos = Position::startpos();
        let only = vec![Move::new(12, 28)]; // e2e4
        session.search_with_root(pos, 3, Some(only.clone()));
        let best = wait_for_bestmove(&mut session);
        assert_eq!(best, only[0], "the only root move must be returned");
    }

    #[test]
    fn set_weights_none_keeps_the_session_working() {
        let mut session = EngineSession::new(None, 16);
        session.set_weights(None);
        session.search(Position::startpos(), 2);
        let best = wait_for_bestmove(&mut session);
        assert_legal(&Position::startpos(), best);
    }

    #[test]
    fn invalid_weights_report_an_error_and_keep_the_old_evaluator() {
        let mut session = EngineSession::new(None, 16);
        session.set_weights(Some("no-such-weights-file.psw".to_string()));
        session.search(Position::startpos(), 2);

        let deadline = Instant::now() + TIMEOUT;
        let (mut saw_error, mut saw_best) = (false, false);
        while !(saw_error && saw_best) {
            for evt in session.poll() {
                match evt {
                    EngineEvent::Error(_) => saw_error = true,
                    EngineEvent::BestMove(_) => saw_best = true,
                    EngineEvent::Info { .. } => {}
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for Error and BestMove"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
}
