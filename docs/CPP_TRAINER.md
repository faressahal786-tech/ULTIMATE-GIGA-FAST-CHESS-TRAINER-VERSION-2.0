# Pawnstorm C++ trainer (0.30 rewrite)

Native C++20 rewrite of `trainer/` (Python + PyTorch): the NNUE training
system - data pipeline, float model, autograd, optimizer, `.psw` export,
gating, orchestration loop and dashboard server - is C++ running on the CPU
next to the Rust engine.

The Python trainer in `trainer/` stays as the **reference oracle** for parity,
not as the thing that trains.

## Constraints

- **No external dependencies** (no LibTorch, no CMake): tensor math, autograd
  for our exact architecture, the checkpoint format and the HTTP server are
  hand-written. Only the C++ standard library, plus Winsock2 for the
  dashboard (confined to `http.cpp` / `util.cpp`).
- **Windows + MSYS2 UCRT GCC**: `C:\msys64\ucrt64\bin\g++.exe`.
  `build.ps1` is used instead of a Makefile because the project path contains
  spaces, which breaks GNU make.
- **CPU only**: there is no CUDA or GPU code path.
- The **Rust engine** stays the chess player: self-play, arena matches and
  NNUE inference are `target\release\pawnstorm.exe`.
- The **Python trainer** in `trainer/` stays as the parity oracle.

## CPU or GPU?

| Component | Compute |
|-----------|---------|
| Python trainer (`trainer/`) | **CUDA supported** - GPU training with PyTorch (cu128 on the RTX 3060) |
| C++ trainer (`trainer-cpp/`) | **CPU only** - built without CUDA |
| Rust engine | **CPU only** |

The C++ trainer is built without CUDA, so it always runs on the CPU.
`train` and `loop` accept `--device auto|cpu|cuda|gpu`: `auto` and `cpu` run
on the CPU (`auto` also prints a note that there is no CUDA build), while
`cuda` and `gpu` print an actionable error and exit 2 - a CUDA build would
require the CUDA toolkit. Use the Python trainer for GPU training:

```powershell
cd trainer
python -m pawnstorm_trainer.train --device cuda
```

## Layout

```
trainer-cpp/
├── build.ps1          PowerShell build driver (incremental; -Release/-Test/-Clean)
├── include/ps/        headers = the module contract
├── src/               one .cpp per module + main.cpp (CLI dispatch)
└── tests/             test_*.cpp -> one ps-tests.exe (test_main.cpp runs them)
```

## Modules

Every module is covered by the test suite (most have a dedicated
`tests/test_*.cpp` file). All of them are **implemented and tested**
(`build.ps1 -Test` runs the complete suite).

| Module            | Implementation         | Tests                | Scope |
|-------------------|------------------------|----------------------|-------|
| `tensor.hpp`      | `src/tensor.cpp`       | `test_tensor.cpp`    | dense float tensor, matmul, dot, add-scaled, row softmax |
| `autograd.hpp`    | `src/autograd.cpp`     | `test_autograd.cpp`  | `Dense`, `EmbeddingSum` (shared FT), ReLU forward/backward |
| `data.hpp`        | `src/data.cpp`         | `test_data.cpp`      | PSR1 decoding, HalfKA2 features, replay buffer, targets |
| `psw.hpp`         | `src/psw.cpp`          | `test_psw.cpp`       | `.psw` v2 weights struct, read/write, validation |
| `model.hpp`       | `src/model.cpp`        | `test_model.cpp`     | float NNUE, forward/backward, PSCK checkpoint |
| `loss.hpp`        | `src/loss.cpp`         | `test_loss.cpp`      | smooth-L1 value loss, masked cross-entropy policy loss |
| `optim.hpp`       | `src/optim.cpp`        | `test_optim.cpp`     | AdamW, global gradient-norm clipping |
| `train.hpp`       | `src/train.cpp`        | `test_train.cpp`     | one training step, step loop, JSONL metrics |
| `json.hpp`        | `src/json.cpp`         | `test_json.cpp`      | flat-object JSON parse/serialize, accessors |
| `metrics.hpp`     | `src/metrics.cpp`      | `test_metrics.cpp`   | `metrics.jsonl`, `state.json`, `control.json` |
| `gating.hpp`      | `src/gating.cpp`       | `test_gating.cpp`    | Elo helpers, gate decision, `matches.jsonl` |
| `orchestrator.hpp`| `src/orchestrator.cpp` | `test_orchestrator.cpp` | the generation loop, run files, control |
| `http.hpp`        | `src/http.cpp`         | `test_http.cpp`      | dashboard HTTP server (static + JSON API) |
| `util.hpp`        | `src/util.cpp`         | `test_util.cpp`      | paths, files, processes, time, environment |
| `cli.hpp`         | header only            | `test_cli.cpp`       | subcommand parsing, config-file mapping |
| `spec.hpp`        | header only            | -                    | shared architecture / file-format constants |

`include/ps/check.hpp` is the test harness (`CHECK`, `CHECK_EQ`, `CHECK_NEAR`,
`CHECK_THROW`, `RUN_TEST`); its runner lives in `tests/test_main.cpp`.

## Build and test

Requires MSYS2 UCRT64 GCC at `C:\msys64\ucrt64\bin\g++.exe`.

```powershell
# debug build (-O2 -g), incremental
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1

# optimized build (-O3 -flto -DNDEBUG)
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Release

# build and run the test suite (ps-tests.exe)
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Test

# discard build/ and rebuild everything
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Clean
```

Outputs: `trainer-cpp\build\ps-trainer.exe` and, with `-Test`,
`trainer-cpp\build\ps-tests.exe`. Objects live in `build\obj\`; a source is
recompiled only when it, any header, or the compiler flags changed. The
executable is linked `-static` (GCC runtime) with `-lws2_32`, so it runs
without MSYS2 on `PATH`.

The suite covers every module: tensor kernels, autograd against hand
computation and finite differences, PSR1/HalfKA2 data, `.psw` roundtrip and
corruption handling, the model checkpoint, both losses, AdamW, the training
step, JSON, dashboard files, gating, the HTTP server (including one real
socket roundtrip), CLI parsing, the cross-language parity check when its
fixture is present (below), OS helpers and the orchestrator - including a
tiny end-to-end run against the real Rust engine when
`target\release\pawnstorm.exe` has been built.

## Running the CLI

`src/main.cpp` is the front end; the argument parsing is header-only in
`include/ps/cli.hpp` (pure, unit-tested by `tests/test_cli.cpp`). Running
`ps-trainer` with no arguments or with `--help` prints the command list
(exit 0), `--version` prints `ps-trainer 0.30.0`, and an unknown command
prints the usage on stderr and exits 2. Every command has its own `--help`.

```
init       bootstrap a run directory (generation-0 model)
loop       self-play -> train -> export -> evaluate -> gate
train      train the network on PSR1 self-play shards
selfplay   generate self-play data with the Rust engine
eval       play a match between two .psw networks
gate       decide whether a match result should be accepted
dashboard  serve the web dashboard
psw        inspect a .psw weight file
```

| Command | Usage | What it does |
|---------|-------|--------------|
| `init` | `init --run-dir DIR [--config FILE]` | bootstrap a run directory: gen-0 checkpoint, `.psw`, `state.json`, `control.json` (no self-play or training) |
| `loop` | `loop --run-dir DIR --generations N [--config FILE] [--dashboard] [--port P] [--device auto\|cpu\|cuda\|gpu]` | the full orchestrator loop below; Ctrl+C stops at the next stage boundary |
| `train` | `train --data DIR --out-dir DIR --steps N [--batch N] [--lr X] [--device auto\|cpu\|cuda\|gpu] [--seed N] [--config FILE]` | train on the PSR1 shards under `--data`, write `metrics.jsonl` and `checkpoint.psm` |
| `selfplay` | `selfplay --out FILE --games N --depth D [--workers W] [--hash MB] [--max-ply N] [--weights F] [--openings F] [--engine F] [--seed N]` | drive the Rust engine's self-play generator |
| `eval` | `eval --a FILE.psw --b FILE.psw --games N [--depth D] [--workers W] [--hash MB] [--openings F] [--engine F] [--seed N]` | arena match between two networks |
| `gate` | `gate --elo E --err R --games G [--threshold T] [--min-games N]` | print the `GateDecision` as JSON (`accept`, `elo_lower`, `reason`) |
| `dashboard` | `dashboard --run-dir DIR [--port P] [--host H]` | serve the dashboard for one run until Ctrl+C |
| `psw` | `psw --info FILE` | print the header fields and section sizes of a `.psw` file |

`--config FILE` is a flat JSON document on the model of the Python
`TrainerConfig`: known keys override the defaults and unknown keys are
ignored, so one config file works for both trainers (`RunConfig` keys for
`init`/`loop`, `TrainConfig` keys for `train`).

Typical session from the project root (with the engine built):

```powershell
# 1. bootstrap runs\cpp (gen000.ckpt + gen000.psw + state/control files),
#    without playing any games
trainer-cpp\build\ps-trainer.exe init --run-dir runs\cpp

# 2. or run the loop on a fresh directory, dashboard on http://127.0.0.1:8000/
trainer-cpp\build\ps-trainer.exe loop --run-dir runs\loop --generations 2 --dashboard

# 3. serve the dashboard for an existing run
trainer-cpp\build\ps-trainer.exe dashboard --run-dir runs\cpp --port 8000

# 4. inspect an exported network
trainer-cpp\build\ps-trainer.exe psw --info runs\cpp\models\gen000.psw
```

`loop` needs the Rust engine (`target\release\pawnstorm.exe`, or the
`engine_path` in the config); `selfplay` and `eval` do too.

## The orchestrator loop

`ps::Orchestrator` (`include/ps/orchestrator.hpp`) mirrors
`trainer/pawnstorm_trainer/orchestrator.py`: the Rust engine plays the games,
the C++ process drives it and owns the run files. `RunConfig` is the C++
subset of the Python `TrainerConfig` (same defaults for the shared fields).

**Bootstrap** (`gen 0`): refuse to reuse a `run_dir` that already has a
`state.json` (a run directory is single-use - there is no resume yet); create
`models/ selfplay/ replay/ logs/ cache/ train/`; seed a `PawnstormNet` from
`RunConfig::seed`; save `models/gen000.ckpt`; write `state.json` and a
cleared `control.json`; quantize and export `models/gen000.psw` plus its
`gen000.json` sidecar.

**Every generation `g`:**

1. **Self-play** with the best weights so far:
   `pawnstorm selfplay --games --workers --hash --max-ply --seed --out
   [--depth | --nodes] [--weights best.psw] [--openings]`, spawned with
   redirected output. The engine's summary line is parsed into games,
   positions, W/B/D and throughput; a `selfplay` metric is appended.
2. **Aggregate replay**: the generation's shards are hard-linked (copied as a
   fallback) into `replay/` with a `genNNN-` prefix, so the replay keeps the
   whole history instead of colliding with older shards.
3. **Train**: warm start from the best checkpoint, `steps` x `epochs_per_gen`
   steps of `train_step` (sample batch -> forward -> value + policy loss ->
   backward -> clip -> AdamW) over the replay buffer, logging a `train`
   metric per step. Then save `models/genNNN.ckpt` and export
   `models/genNNN.psw` + sidecar.
4. **Evaluate**: `pawnstorm arena --games --depth --workers --hash --seed
   --a genNNN.psw --b best.psw [--openings]`; the `arena_json` line is parsed
   and a record appended to `matches.jsonl`.
5. **Gate**: `decide(elo, elo_err, games, min(gate_min_games, eval_games),
   gate_threshold)`; on acceptance `best_gen`/`best_elo` are promoted. An
   `eval` metric records score, Elo, decision and reason.

`control.json` is honoured between stages: `stop` ends the run, `save` copies
the best checkpoint to `models/checkpoint.ckpt`, `pause` waits (polling every
2 s) for an explicit `resume` or `stop`. `request_stop()` is the in-process
equivalent. With `dashboard = true` an `HttpServer` runs on a background
thread, serving the static `trainer/dashboard/` files plus `/api/state`,
`/api/metrics` and `/api/control` from the run directory.

Exit codes: 0 when the run completes or is stopped, 1 on bootstrap/loop
errors (the error is stored in `state.json`).

Run layout (`RunFiles` in `orchestrator.hpp`, schemas in `docs/DATA_FORMAT.md`
§3): `state.json`, `control.json`, `metrics.jsonl`, `matches.jsonl`,
`models/genNNN.{ckpt,psw,json}`, `selfplay/genNNN/*.bin`, `replay/*.bin`,
`train/genNNN/`, `cache/` and `logs/`.

## `.psw` export and quantization

`psw.hpp` / `psw.cpp` own the `.psw` v2 container (`docs/NNUE_SPEC.md` §4):
64-byte header, sections in file order, i16 feature transformer, i8 dense
weights, four shifts and two output scales. `read_psw` validates magic,
version, dimensions and exact size, and leaves the weights untouched on
failure; `write_psw` rejects malformed weights. The roundtrip is bit-exact and
tested against the real `data/random.psw` fixture. `ps-trainer psw --info
<file>` prints the header fields and section sizes of a file.

The **quantizer** currently lives in `orchestrator.cpp` (`quantize_net`),
because `psw.hpp` only covers file I/O:

- FT weights/bias: float `1.0` maps to `ACT_MAX` (127), clipped to i16.
- Dense weights: each matrix is peak-scaled into the i8 range (`-127..127`).
- Dense biases: scaled by the product of the input and weight scales.
- Shifts: the power-of-two shift closest to each scale product; the output
  scales undo the remainder so the value stays in centipawns.

This follows the Python `export.quantize()` (same FT scale, peak scaling and
`_shift_for`), but it does **not** run the Python `fit_scales()` refinement
(least squares over sampled positions using the integer emulation). The
`.psw` *format* is parity-tested; the C++ quantizer's output quality is not
claimed to match the Python `quantize + fit_scales` pipeline yet.

`models/genNNN.json` is the flat sidecar: dimensions, shifts, scales, file
size, training stats and (after evaluation) Elo and gate fields. The Rust
engine consumes the `.psw`; the float checkpoint (`genNNN.ckpt`, PSCK format
documented in `model.hpp`) is internal to the C++ trainer and is not
interchangeable with the Python `.pt` checkpoints.

## Parity with the Python trainer

Parity is verified at two levels.

**Cross-language fixture** (`tests/test_parity.cpp`): the Python reference
exports a deterministic fixture, driven by `trainer-cpp\parity.ps1` (which
regenerates it with `dump_for_cpp.py` and runs the parity test), or manually
with
`python trainer\pawnstorm_trainer\dump_for_cpp.py --out trainer-cpp\parity`
and `PS_PARITY_DIR` pointing at the directory (default `parity`). It contains
16 PSR1 records, the Python HalfKA2 features, the float weights of a seeded
`PawnstormNet`, Python forward value/logits, losses, AdamW hyperparameters
and one AdamW parameter delta. The C++ side checks feature indices exactly,
forward outputs at `1e-4` relative, both losses at `1e-5` and the AdamW
delta at `1e-5`. Without the fixture the test skips.

**Unit references**: the C++ tests also pin values generated from the
Python/PyTorch trainer.

- **Data**: PSR1 decoding, HalfKA2 features (also cross-checked against a
  naive reference and for mirror consistency), value target and policy index
  mirror `trainer/tests/test_data.py`.
- **Losses**: smooth-L1 value loss and masked policy cross-entropy match
  PyTorch within `1e-5`.
- **Optimizer**: AdamW matches `torch.optim.AdamW` (single step, weight
  decay, multiple steps, custom betas); clipping matches
  `clip_grad_norm_`.
- **Gating**: `elo_from_score`, `elo_error`, `decide` and the `matches.jsonl`
  fields match `gating.py` (absolute `1e-9` / relative `1e-12`).
- **`.psw`**: roundtrip, exact spec size, byte-identical rewrite of
  `data/random.psw`, and rejection of corrupted files.
- **Orchestrator**: run-file layout, control handling, engine output
  parsing, bootstrap, stop request and a tiny end-to-end generation with the
  real engine (skipped when it is not built).

Not covered yet: quantizer parity (the C++ `quantize_net` vs Python
`quantize + fit_scales`) and orchestrator run-file parity. The Python side
already has Rust-vs-Python integer inference parity
(`trainer/tests/test_nnue_parity.py`).

## Known gaps

- Export uses the simplified quantizer described above (no `fit_scales`).
- The Python replay feature cache (`cache/` + `.npz`) is not ported; the C++
  `ReplayBuffer` caches decoded shards in memory and `cache/` is only part of
  the run layout.
- Training is single-threaded (`TrainConfig::threads` is carried but the step
  loop runs on one thread); self-play parallelism comes from the engine's
  `--workers`.
- The parity fixture is generated on demand by `trainer-cpp\parity.ps1`;
  `ps-trainer` itself has no `parity` subcommand.
