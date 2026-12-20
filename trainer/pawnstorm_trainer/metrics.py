"""Read/write helpers for the Pawnstorm dashboard files.

There is a single writer per file - the orchestrator owns ``metrics.jsonl``
and ``state.json``, the dashboard owns ``control.json`` - so no file locking
is needed. JSON documents are written atomically (temp file in the same
directory + :func:`os.replace`), so readers never observe a half-written
document.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

METRICS_FILE = "metrics.jsonl"
STATE_FILE = "state.json"
CONTROL_FILE = "control.json"

CONTROL_ACTIONS = ("pause", "resume", "save", "stop")


def _path(run_dir: str | os.PathLike[str], name: str) -> Path:
    return Path(run_dir) / name


def _read_json(path: Path) -> dict[str, Any]:
    """Return a JSON object from *path*, or ``{}`` when missing/invalid."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    """Write *obj* as JSON to *path* atomically (temp file + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(obj, fh, separators=(",", ":"), ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------
# metrics.jsonl
# --------------------------------------------------------------------------

def append_metric(
    run_dir: str | os.PathLike[str], metric: dict[str, Any]
) -> dict[str, Any]:
    """Append one metric object as a JSON line and return what was written.

    A ``ts`` timestamp is added when the caller did not provide one.
    """
    record = dict(metric)
    record.setdefault("ts", time.time())
    path = _path(run_dir, METRICS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, separators=(",", ":"), ensure_ascii=False)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")
        fh.flush()
    return record


def read_metrics_tail(
    run_dir: str | os.PathLike[str], limit: int | None = None
) -> list[dict[str, Any]]:
    """Return the last *limit* well-formed metric objects (all when ``None``).

    Blank, malformed and non-object lines - for example a partially written
    trailing line - are skipped instead of failing the whole read.
    """
    path = _path(run_dir, METRICS_FILE)
    tail: deque[dict[str, Any]] = deque(
        maxlen=limit if limit is not None and limit > 0 else None
    )
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    tail.append(obj)
    except OSError:
        return []
    return list(tail)


def latest_metric(run_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Return the newest well-formed metric object, or ``{}``."""
    tail = read_metrics_tail(run_dir, 1)
    return tail[-1] if tail else {}


# --------------------------------------------------------------------------
# state.json
# --------------------------------------------------------------------------

def read_state(run_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Read ``state.json``; ``{}`` when missing or malformed."""
    return _read_json(_path(run_dir, STATE_FILE))


def write_state(
    run_dir: str | os.PathLike[str], state: dict[str, Any]
) -> dict[str, Any]:
    """Atomically write ``state.json`` and return the written object."""
    record = dict(state)
    _write_json_atomic(_path(run_dir, STATE_FILE), record)
    return record


# --------------------------------------------------------------------------
# control.json
# --------------------------------------------------------------------------

def read_control(run_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Read ``control.json``; ``{}`` when missing or malformed."""
    return _read_json(_path(run_dir, CONTROL_FILE))


def make_control(action: str, requested_at: float | None = None) -> dict[str, Any]:
    """Build a control object for *action*.

    All flags are present; exactly the requested one is ``True``. Raises
    :class:`ValueError` for an unknown action.
    """
    if action not in CONTROL_ACTIONS:
        raise ValueError(
            f"unknown control action {action!r}; expected one of "
            + ", ".join(CONTROL_ACTIONS)
        )
    control: dict[str, Any] = {name: name == action for name in CONTROL_ACTIONS}
    control["requested_at"] = time.time() if requested_at is None else float(requested_at)
    return control


def write_control(
    run_dir: str | os.PathLike[str], control: dict[str, Any]
) -> dict[str, Any]:
    """Atomically write ``control.json`` and return the written object."""
    record = dict(control)
    _write_json_atomic(_path(run_dir, CONTROL_FILE), record)
    return record
