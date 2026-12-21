//! Pawnstorm engine binary: UCI front end, perft, bench and self-play.

use pawnstorm_engine::{arena, bench, board::perft, gui, play, selfplay, uci, Position};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        // Double-clicked or run bare: open the chess UI.
        None => launch_ui(),
        Some("ui") | Some("gui") => launch_ui(),
        Some("uci") => {
            uci::uci_loop();
            Ok(())
        }
        Some("perft") => {
            let depth = args
                .get(1)
                .and_then(|d| d.parse::<u32>().ok())
                .unwrap_or(4);
            let fen = if args.len() > 2 {
                args[2..].join(" ")
            } else {
                pawnstorm_engine::board::STARTPOS_FEN.to_string()
            };
            let mut pos = Position::from_fen(&fen).expect("valid fen");
            let start = std::time::Instant::now();
            let nodes = perft(&mut pos, depth);
            let secs = start.elapsed().as_secs_f64();
            println!(
                "perft({depth}) = {nodes} nodes in {secs:.3}s = {:.0} knps",
                nodes as f64 / secs.max(1e-9) / 1000.0
            );
            Ok(())
        }
        Some("bench") => {
            match args.get(1).map(String::as_str) {
                Some("search") => {
                    bench::run_search_bench();
                }
                _ => {
                    bench::run_perft_suite();
                }
            }
            Ok(())
        }
        Some("selfplay") => match selfplay::config_from_args(&args[1..]) {
            Ok(cfg) => selfplay::run(&cfg).map(|stats| {
                println!("{stats:?}");
            }),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        },
        Some("arena") => match arena::config_from_args(&args[1..]) {
            Ok(cfg) => arena::run(&cfg).map(|_| ()),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        },
        Some("play") => {
            let mut cfg = play::PlayConfig::default();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--depth" => {
                        cfg.depth = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(cfg.depth);
                        i += 2;
                    }
                    "--time" => {
                        cfg.movetime_ms = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(cfg.movetime_ms);
                        i += 2;
                    }
                    "--weights" => {
                        cfg.weights = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--black" => {
                        cfg.player_white = false;
                        i += 1;
                    }
                    "--hash" => {
                        cfg.hash_mb = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(cfg.hash_mb);
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown play flag {other}");
                        std::process::exit(2);
                    }
                }
            }
            play::run(&cfg)
        }
        Some("evalnnue") => match args.get(1) {
            Some(path) => evalnnue(path),
            None => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "usage: pawnstorm evalnnue <weights.psw>  (FENs on stdin)",
            )),
        },
        Some("help") | Some("--help") | Some("-h") => {
            print_usage();
            Ok(())
        }
        _ => {
            print_usage();
            Ok(())
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn print_usage() {
    eprintln!(
        "Pawnstorm engine\n\n\
         usage:\n  \
         pawnstorm                  native chess UI (same as 'pawnstorm ui')\n  \
         pawnstorm ui               native chess UI\n  \
         pawnstorm play [--depth N] [--time MS] [--weights F] [--black]   terminal chess UI\n  \
         pawnstorm uci              UCI front end\n  \
         pawnstorm perft [depth] [fen]   movegen perft\n  \
         pawnstorm bench [search]        benchmark suite\n  \
         pawnstorm selfplay [options]    generate self-play training data\n  \
         pawnstorm arena [options]       head-to-head match between two evaluators"
    );
}

/// Opens the native UI, converting eframe's error into the CLI's io error.
fn launch_ui() -> std::io::Result<()> {
    gui::run().map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
}

/// Prints the NNUE integer evaluation of every FEN read from stdin.
fn evalnnue(path: &str) -> std::io::Result<()> {
    use std::io::BufRead;
    let eval = pawnstorm_engine::eval::NnueEvaluator::from_file(path)?;
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        let fen = line.trim();
        if fen.is_empty() {
            continue;
        }
        let pos = Position::from_fen(fen)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        println!("{}", pawnstorm_engine::eval::Evaluator::evaluate(&eval, &pos));
    }
    Ok(())
}
