# Pawnstorm C++ trainer

C++20 rewrite of `trainer/` (Python + PyTorch). Self-contained: only the C++
standard library, plus Winsock2 for the dashboard. **CPU only** - no CUDA, no
GPU. The Rust engine still plays chess (`selfplay`, `arena`, NNUE inference);
this trainer drives it and owns the training loop.

The Python trainer in `trainer/` remains the parity oracle - the C++ tests
pin its numbers - and is only needed to regenerate the parity fixture.

Reference documents: `docs/CPP_TRAINER.md` (modules, loop, parity),
`docs/NNUE_SPEC.md` (network and `.psw` format), `docs/DATA_FORMAT.md` (PSR1
records and dashboard files).

## CPU or GPU?

| Component | Compute |
|-----------|---------|
| Python trainer (`trainer/`) | **CUDA supported** - GPU training with PyTorch (cu128 on the RTX 3060) |
| C++ trainer (`trainer-cpp/`) | **CPU only** - built without CUDA |
| Rust engine | **CPU only** |

`ps-trainer train` and `ps-trainer loop` accept `--device auto|cpu|cuda|gpu`.
`auto` and `cpu` run on the CPU (`auto` prints a note: there is no CUDA
build); `cuda` and `gpu` exit 2 with an actionable error, because a CUDA
build of the C++ trainer would require the CUDA toolkit. For GPU training
use the Python trainer from `trainer/`:

```powershell
python -m pawnstorm_trainer.train --device cuda
```

## Quick start

Requires MSYS2 UCRT64 GCC at `C:\msys64\ucrt64\bin\g++.exe`.

```powershell
# from the project root: build + run the full test suite
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Test

# optimized build (-O3 -flto -DNDEBUG)
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Release

# clean rebuild
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Clean

# run the CLI
trainer-cpp\build\ps-trainer.exe --help
trainer-cpp\build\ps-trainer.exe --version

# run the test executable on its own (after building it)
trainer-cpp\build\ps-tests.exe
```

Outputs: `trainer-cpp\build\ps-trainer.exe` and
`trainer-cpp\build\ps-tests.exe`. Objects live in `build\obj\`; a source is
only recompiled when it, any header, or the compiler flags changed.

## Usage

`src/main.cpp` dispatches on the first argument; the parsing lives in
`include/ps/cli.hpp` (unit-tested by `tests/test_cli.cpp`). `--help` prints
the command list, `--version` prints `ps-trainer 0.30.0`, an unknown command
exits 2. Each command has its own `--help`.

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

From the project root (with the engine built):

```powershell
# bootstrap runs\cpp (gen000 checkpoint + .psw + state/control files)
trainer-cpp\build\ps-trainer.exe init --run-dir runs\cpp

# run the loop on a fresh directory, dashboard on http://127.0.0.1:8000/
trainer-cpp\build\ps-trainer.exe loop --run-dir runs\loop --generations 2 --dashboard

# or serve the dashboard for an existing run
trainer-cpp\build\ps-trainer.exe dashboard --run-dir runs\cpp --port 8000

# train from PSR1 shards without the loop
trainer-cpp\build\ps-trainer.exe train --data data --out-dir runs\train --steps 100

# inspect an exported network
trainer-cpp\build\ps-trainer.exe psw --info runs\cpp\models\gen000.psw
```

`loop`, `selfplay` and `eval` need `target\release\pawnstorm.exe` (or
`--engine`/`engine_path`). `--config FILE` takes a flat JSON document on the
model of the Python `TrainerConfig`; unknown keys are ignored. `loop`
bootstraps its own generation 0 and refuses a run directory that already has
a `state.json` (no resume yet), so `init` and `loop` are alternatives for a
fresh directory.


## Layout

```
trainer-cpp/
├── build.ps1          PowerShell build (not make: the path contains spaces)
├── include/ps/        headers = the module contract
├── src/               one .cpp per module + main.cpp (CLI dispatch)
└── tests/             test_*.cpp -> one ps-tests.exe (test_main.cpp runs them)
```

| Module | Implementation | Tests | Scope |
|--------|----------------|-------|-------|
| `tensor.hpp` | `src/tensor.cpp` | `test_tensor.cpp` | dense float tensor + kernels |
| `autograd.hpp` | `src/autograd.cpp` | `test_autograd.cpp` | `Dense`, `EmbeddingSum`, ReLU |
| `data.hpp` | `src/data.cpp` | `test_data.cpp` | PSR1 decoding, HalfKA2, replay buffer |
| `psw.hpp` | `src/psw.cpp` | `test_psw.cpp` | `.psw` v2 read/write |
| `model.hpp` | `src/model.cpp` | `test_model.cpp` | float NNUE + PSCK checkpoint |
| `loss.hpp` | `src/loss.cpp` | `test_loss.cpp` | value/policy losses |
| `optim.hpp` | `src/optim.cpp` | `test_optim.cpp` | AdamW, gradient clipping |
| `train.hpp` | `src/train.cpp` | `test_train.cpp` | one training step + step loop |
| `json.hpp` | `src/json.cpp` | `test_json.cpp` | flat-object JSON |
| `metrics.hpp` | `src/metrics.cpp` | `test_metrics.cpp` | metrics/state/control files |
| `gating.hpp` | `src/gating.cpp` | `test_gating.cpp` | Elo helpers + gate decision |
| `orchestrator.hpp` | `src/orchestrator.cpp` | `test_orchestrator.cpp` | the generation loop |
| `http.hpp` | `src/http.cpp` | `test_http.cpp` | Winsock dashboard server |
| `util.hpp` | `src/util.cpp` | `test_util.cpp` | paths, files, processes, time |
| `cli.hpp` | header only | `test_cli.cpp` | subcommand parsing |
| `spec.hpp` | header only | - | shared constants |

`include/ps/check.hpp` is the test harness; its runner is
`tests/test_main.cpp`.

## Writing a test

```cpp
#include "ps/check.hpp"

void my_module_test() {
    CHECK(1 + 1 == 2);
    CHECK_EQ(std::string("a"), std::string("a"));
    CHECK_NEAR(0.25, 0.2500001, 1e-6);
    CHECK_THROW(throw std::runtime_error("x"), std::runtime_error);
}

RUN_TEST(my_module_test)
```

`CHECK_EQ` is sign-safe for mixed integer types; `CHECK_NEAR` passes when
`|a - b| <= eps`; `CHECK_THROW` needs an alias for exception types containing
commas. Every `tests/test_*.cpp` file is linked into the same `ps-tests.exe`.

## Conventions

- `namespace ps`, `#pragma once`, standard headers only. Headers never include
  `windows.h` or `winsock2.h`; those stay in `util.cpp` / `http.cpp`.
- `include/ps/spec.hpp` holds the shared constants (mirror of Python
  `spec.py`): architecture sizes, `.psw` and PSR1 format constants, target
  blending.
- The headers are the contract; each module is implemented in its own
  `src/<module>.cpp`. Private state of `ReplayBuffer`, `Orchestrator` and
  `HttpServer` is not part of the contract.
- `Sample::features` is `[0:32)` side-to-move perspective, `[32:64)`
  opponent, zero padded - the same order as Python `data.extract_features`.
- `JsonObject` is flat (`std::map<std::string, JsonValue>`): every dashboard
  document is a flat object, so the parser rejects arrays/nested objects.
- Metric/state/control file schemas and the gating rules follow
  `docs/DATA_FORMAT.md` §3 and `trainer/pawnstorm_trainer/gating.py`.

## Parity

The tests pin values generated from the Python/PyTorch trainer - losses
(`1e-5`), AdamW (`torch.optim.AdamW`), gating (`1e-9`), PSR1/HalfKA2 data and
the `.psw` roundtrip - and `tests/test_parity.cpp` compares against a full
Python fixture (forward outputs, losses, one AdamW step). Regenerate the
fixture and run that test with:

```powershell
powershell -ExecutionPolicy Bypass -File trainer-cpp\parity.ps1
```

It writes the fixtures to `%TEMP%\pawnstorm-parity` with
`trainer/pawnstorm_trainer/dump_for_cpp.py` and filters the test output down
to `parity_with_python_trainer`. To run the test manually, pass
`--out <dir>` to the dump script and set `PS_PARITY_DIR` to `<dir>`.

The export quantizer is currently a simplified port of `export.quantize()`
without the `fit_scales()` least-squares refinement. See
`docs/CPP_TRAINER.md` for the exact parity status.
