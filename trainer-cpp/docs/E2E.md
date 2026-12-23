# End-to-end check of the C++ trainer

`scripts/cpp_e2e.ps1` proves that the C++ trainer works end to end on this
machine: it builds `trainer-cpp`, runs one deliberately tiny training
generation against the real Rust engine, validates every run artifact, asks the
engine to load the exported network, serves the C++ dashboard and checks its
HTTP API, then prints a PASS/FAIL summary with the measured numbers.

## Running it

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cpp_e2e.ps1
```

Options: `-SkipBuild` (reuse the current `build\ps-trainer.exe`), `-KeepRunDir`
(keep the temporary run directory), `-Port` (dashboard port, default 8011),
`-TimeoutSec` (training loop timeout, default 600).

Requirements: the Rust engine built at `target\release\pawnstorm.exe`, MSYS2
UCRT GCC at `C:\msys64\ucrt64\bin\g++.exe` (for the build), and nothing else -
the script creates its own temporary run directory and cleans it up.

## What it checks

1. **Build** - `trainer-cpp\build.ps1` succeeds and produces
   `trainer-cpp\build\ps-trainer.exe`.
2. **Tiny training loop** - one generation with 2 self-play games at depth 2,
   4 training steps (batch 8) and 2 evaluation games, driven through the CLI:

   ```
   ps-trainer.exe loop --run-dir <tmp> --generations 1 --config <tiny json>
   ```

   The tiny config only overrides counts (games, workers, depth, steps, eval
   games, ...); the run dir is the temporary directory.
3. **Run artifacts** - `state.json` (status `stopped`, reason `completed`,
   `gen` 1), `metrics.jsonl` with the `selfplay`, `train` and `eval` phases,
   `matches.jsonl` with an arena record, and `models\gen000.psw` /
   `models\gen001.psw` (non-empty).
4. **Engine compatibility** - the Rust engine loads the exported network:

   ```
   <startpos FEN> | pawnstorm.exe evalnnue <run>\models\gen001.psw
   ```

   must exit 0 and print an integer evaluation.
5. **Dashboard** - `ps-trainer.exe dashboard --run-dir <tmp> --port 8011` is
   started in the background; `GET /api/state`, `GET /api/metrics` and `GET /`
   must answer over a real socket (`Invoke-WebRequest`); the process is then
   stopped.

If the CLI ever lacks the `loop` / `dashboard` subcommands, the script falls
back to compiling a small temporary harness that drives the same
`ps::Orchestrator` / `ps::HttpServer` APIs as `tests/test_orchestrator.cpp`
`end_to_end_tiny_run` and `tests/test_http.cpp` `end_to_end_socket_roundtrip`,
and the output says so. On the recorded run below the CLI path was used.

## Recorded run

2026-12-23, Windows, CPU only, MSYS2 UCRT GCC 16.2, Windows PowerShell 5.1
(`powershell.exe`; the script also runs under pwsh 7). The run directory is
temporary and was removed afterwards.

```
Pawnstorm C++ trainer end-to-end check
  project: C:\Users\hello\OneDrive\Documents\Default Project\pawnstorm
  run dir: C:\Users\hello\AppData\Local\Temp\ps-cpp-e2e-20261223-153329-13716\run

== build ==
Pawnstorm C++ trainer build (debug)
  compiler: C:\msys64\ucrt64\bin\g++.exe
  flags:    -std=c++20 -O2 -g -Wall -Wextra -Wno-unused-parameter -march=native
up to date: ps-trainer.exe

done: 0 compiled, 15 up to date, 0.08s total
output: C:\Users\hello\OneDrive\Documents\Default Project\pawnstorm\trainer-cpp\build\ps-trainer.exe
  [PASS] trainer-cpp build - build.ps1 -> C:\Users\hello\OneDrive\Documents\Default Project\pawnstorm\trainer-cpp\build\ps-trainer.exe
  [PASS] Rust engine present - C:\Users\hello\OneDrive\Documents\Default Project\pawnstorm\target\release\pawnstorm.exe

== tiny training loop (1 generation, 2 self-play games depth 2, 4 steps, 2 eval games) ==
  > C:\Users\hello\OneDrive\Documents\Default Project\pawnstorm\trainer-cpp\build\ps-trainer.exe loop --run-dir "C:\Users\hello\AppData\Local\Temp\ps-cpp-e2e-20261223-153329-13716\run" --generations 1 --config "C:\Users\hello\AppData\Local\Temp\ps-cpp-e2e-20261223-153329-13716\tiny-config.json"
  | initialized C:\Users\hello\AppData\Local\Temp\ps-cpp-e2e-20261223-153329-13716\run
  | gen 1: eval 2 games score 0.500 Elo -0.0 +/- 245.7 -> reject (2 games: lower bound -245.7 Elo <= +0.0)
  [PASS] loop exit code 0 - exit 0

== run artifacts ==
  [PASS] state.json exists and parses - ...\run\state.json
  [PASS] state.json status stopped - status=stopped reason=completed
  [PASS] state.json gen 1 - gen=1 best_gen=0
  [PASS] metrics.jsonl exists - 7 records
  [PASS] metrics.jsonl has phase 'selfplay'
  [PASS] metrics.jsonl has phase 'train'
  [PASS] metrics.jsonl has phase 'eval'
  [PASS] matches.jsonl has an arena record - 1 record(s)
  [PASS] models/gen000.psw exists - ...\run\models\gen000.psw
  [PASS] models/gen001.psw exists - ...\run\models\gen001.psw
  [PASS] gen001.psw is non-empty - 23397348 bytes

== Rust engine loads the exported network ==
  [PASS] pawnstorm.exe evalnnue gen001.psw - startpos evaluation = '0' (exit 0)

== dashboard HTTP check on port 8011 ==
  [PASS] GET /api/state responds
  [PASS] GET /api/state is JSON - {"best_elo":0,"best_gen":0,"device":"cpu","elo":0,"elo_err":245.7,"eval_games":2,"eval_score":0.5,"games_total":2,"gate_accept":false,"gate_reason":"2 games: lower bound -245.7 Elo <= +0.0","gen":1,"hash_mb":8,"iteration":1,"model":"gen001","opponent":0,"phase":"eval","positions_total":56,"reason":"completed","selfplay_workers":1,"started_at":1798029210.1104581,"status":"stopped","ts":1798029211.5605974,"updated_at":1798029211.5656366}
  [PASS] GET /api/metrics is a JSON array - 7 record(s)
  [PASS] GET / serves the dashboard page - HTTP 200, 7541 chars
  dashboard: dashboard: http://127.0.0.1:8011/ (Ctrl+C to stop)

== measured numbers ==
  self-play : 2 games in 0.1s = 33.33 games/s, 933 positions/s
  training  : 4 steps, last loss 8.3247 (value 0.0000, policy 8.3247), avg 125 samples/s
  eval      : 2 games, score 0.500, Elo 0 +/- 245.7, gate False (2 games: lower bound -245.7 Elo <= +0.0)

== summary ==
  PASS trainer-cpp build
  PASS Rust engine present
  PASS loop exit code 0
  PASS state.json exists and parses
  PASS state.json status stopped
  PASS state.json gen 1
  PASS metrics.jsonl exists
  PASS metrics.jsonl has phase 'selfplay'
  PASS metrics.jsonl has phase 'train'
  PASS metrics.jsonl has phase 'eval'
  PASS matches.jsonl has an arena record
  PASS models/gen000.psw exists
  PASS models/gen001.psw exists
  PASS gen001.psw is non-empty
  PASS pawnstorm.exe evalnnue gen001.psw
  PASS GET /api/state responds
  PASS GET /api/state is JSON
  PASS GET /api/metrics is a JSON array
  PASS GET / serves the dashboard page

RESULT: PASS (19 check(s))
```

(Paths in the artifact lines are shortened here; the script prints them in
full.)

## Artifacts verified

From the recorded run's directory:

| Artifact | Content |
| --- | --- |
| `state.json` | `{"status":"stopped","reason":"completed","gen":1,"iteration":1,"best_gen":0,"games_total":2,"positions_total":56,"device":"cpu",...}` |
| `metrics.jsonl` | 7 records: `selfplay`, `replay`, 4x `train`, `eval` |
| `matches.jsonl` | `{"gen_a":1,"gen_b":0,"games":2,"wins":0,"losses":0,"draws":2,"score":0.5,"elo_diff":-0,"elo_err":245.7,"time_control":"depth2"}` |
| `models\gen000.*`, `models\gen001.*` | checkpoint (47,400,564 B), sidecar JSON and `.psw` (23,397,348 B each) per generation |
| `models\gen001.json` | quantization sidecar: `shift1:18, shift2:0, shift3:18, shift4:10`, `value_scale:0.7183`, `policy_scale:0.8134`, `train_steps:4`, `train_loss:8.3247` |
| `replay\gen001-games-w0.bin` | 3,592 B - the self-play shard hard-linked into the replay buffer |
| engine `evalnnue` | loads `gen001.psw`, evaluates the start position, exit 0 |

## Honest limitations

- **Plumbing, not strength.** 2 depth-2 games, 4 training steps and 2 evaluation
  games only prove the pipeline runs; the reported Elo (+/- 245.7 from 2 games)
  is statistically meaningless and the gate correctly rejected `gen001`
  (`best_gen` stayed 0).
- **Value head barely exercised.** Both self-play games were draws, so every
  value target was 0 and `value_loss` was 0.0000 - only the policy head showed
  a real loss (8.32, close to ln(4096) for an untrained net).
- **Simplified quantization.** `orchestrator.cpp` exports `.psw` with the
  simplified C++ quantization (FT values scaled by 127, per-matrix i8 scaling,
  power-of-two shifts) rather than the `fit_scales` calibration the former
  Python exporter used. The result is a valid, engine-loadable network, but it
  is not numerically equivalent to that pipeline.
- **`evalnnue` is a load check.** The start position evaluated to 0; that shows
  the engine parsed and ran the network, not that its evaluations are accurate.
- **Dashboard scope.** The live check covers `GET /api/state`, `GET /api/metrics`
  and `GET /`. `POST /api/control`, error responses and path-traversal
  rejection are covered by `trainer-cpp\tests\test_http.cpp`.
- **Machine-specific numbers.** Throughput figures come from this CPU-only
  machine and vary run to run; they are not benchmarks of training speed.
