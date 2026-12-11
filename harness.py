"""The fixed point (do not modify).

Everything in `train.py` is fair game. Everything here is not, and neither are
`contract.py` and `validator/`. Together they are the experimental control:

- **The time budget.** Every training run gets the same wall clock, and
  `run_with_budget` enforces it by killing the run rather than by asking.
- **The datasets.** Which datasets a session trains and is scored on comes
  from `session.toml`, not from `train.py`.
- **The hand-off.** `train.py` does not score itself. It writes one ONNX file
  per dataset and `run()` passes each to the validator. If the thing being
  optimized could compute its own score, a session would be free to improve
  the score by redefining it.
- **The report format.** `report()` is the only thing that prints the
  `metrics:`, `meta:` and `by_dataset:` lines, so what lands in the results
  files cannot drift no matter what `train.py` becomes.

`train.py` owns the model: what it is, which inputs it uses, how it is fit. It
runs by calling `run()`.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import multiprocessing
import os
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Time budget (fixed, do not modify)
# ---------------------------------------------------------------------------

# Wall clock allowed for training on one dataset. Lives here rather than in
# `train.py` so an experiment cannot buy an improvement by giving itself more
# time. A session with several datasets gets this much for each.
TIME_BUDGET_SECONDS = 10 * 60

# How long a timed-out run gets to shut down cleanly before it is killed.
_TERMINATE_GRACE_SECONDS = 5

# How often a waiting or training run says it is still alive (see `_beat`).
_HEARTBEAT_SECONDS = 15

# ---------------------------------------------------------------------------
# Session (fixed, do not modify)
# ---------------------------------------------------------------------------

SESSION_FILE = Path("session.toml")
MODELS_DIR = Path("models")

# The dataset a tree without a `session.toml` trains on.
REFERENCE_DATASET = "2017_Chevy_Bolt"

# Set by whatever launched the session, never by `train.py`.
GPU_LOCK_ENV = "AUTORESEARCH_GPU_LOCK"
VALIDATOR_ENV = "AUTORESEARCH_VALIDATOR"

# Written while a run waits or trains, so a supervisor can tell a long run
# from a hung agent. Only exists in supervised sessions.
_HEARTBEAT_FILE = Path(".session") / "heartbeat"


def session() -> dict[str, Any]:
    """The session's configuration, or `{}` in a tree that has none."""
    if not SESSION_FILE.exists():
        return {}
    with SESSION_FILE.open("rb") as handle:
        return tomllib.load(handle)


def datasets() -> list[str]:
    """The dataset ids this session trains and is scored on, in order."""
    configured = session().get("datasets")
    return list(configured) if configured else [REFERENCE_DATASET]


def model_path(dataset_id: str) -> Path:
    """Where `train.py` must leave the trained model for a dataset."""
    return MODELS_DIR / f"{dataset_id}.onnx"


# ---------------------------------------------------------------------------
# Validation (fixed, do not modify)
# ---------------------------------------------------------------------------


class ValidationError(Exception):
    """The validator could not score the model."""


def validate(dataset_id: str, path: Path) -> dict[str, float]:
    """Hand a model file to the validator and return its metrics.

    The validator is chosen by `AUTORESEARCH_VALIDATOR`:

    - unset or `local`: `python -m validator` as a separate process.
    - an `http(s)://` URL: reserved for a remote validator that receives the
      model bytes and returns the same JSON. Its request is
      `POST <url>/score?dataset=<id>` with the ONNX bytes as the body, and its
      response is `{"metrics": {...}, "detail": "..."}` or `{"error": "..."}`.
      Not implemented yet.

    Any free-text detail the validator returns goes to stderr, so `report()`
    stays the only writer of the parse-target lines while the detail still
    lands in `run.log`.
    """
    target = os.environ.get(VALIDATOR_ENV, "local")
    if target.startswith(("http://", "https://")):
        raise NotImplementedError(
            f"{VALIDATOR_ENV}={target}: the remote validator is not implemented"
        )
    if target != "local":
        raise ValidationError(f"{VALIDATOR_ENV} must be 'local' or a URL: {target}")

    completed = subprocess.run(
        [sys.executable, "-m", "validator", "--dataset", dataset_id, "--model", path],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = completed.stdout.strip().splitlines()
    try:
        result = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        raise ValidationError(
            f"validator gave no result for {dataset_id} "
            f"(exit {completed.returncode}): {completed.stderr.strip()[-2000:]}"
        ) from None
    if "error" in result:
        raise ValidationError(f"{dataset_id}: {result['error']}")
    if result.get("detail"):
        print(f"[{dataset_id}] {result['detail']}", file=sys.stderr)
    return {name: float(value) for name, value in result["metrics"].items()}


# ---------------------------------------------------------------------------
# Reporting (fixed, do not modify)
# ---------------------------------------------------------------------------


def _rounded(metrics: Mapping[str, float]) -> dict[str, float]:
    return {name: round(value, 6) for name, value in metrics.items()}


def aggregate(by_dataset: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """One value per metric: its mean across datasets, in the first one's order."""
    first = next(iter(by_dataset.values()))
    return {
        name: sum(metrics[name] for metrics in by_dataset.values()) / len(by_dataset)
        for name in first
    }


def report(
    metrics: Mapping[str, float],
    *,
    model_family: str,
    features: Sequence[str],
    total_seconds: float,
    by_dataset: Mapping[str, Mapping[str, float]] | None = None,
) -> None:
    """Print a run's result in the format `program.md` parses.

    Each line is a single JSON object, and each fact appears once:

    - `metrics:` — what the validator returned. With several datasets, the
      mean of each metric across them. Metric names are never hardcoded here;
      whatever keys are handed in are what gets reported.
    - `meta:` — everything about the run that is not a metric. `model_family`
      is a coarse label for the kind of model ("RandomForest", "MLP", "CNN",
      "GRU", "Linear"); it is free text, and it exists so results can be
      grouped afterwards rather than to gate anything.
    - `by_dataset:` — each dataset's own metrics. Printed only when there is
      more than one dataset, because with one it would repeat `metrics:`.

    Nothing is restated in a second, human-friendlier form: a value printed
    twice is two places for it to be read from and two places for it to
    disagree. Anything derivable is left out for the same reason — the
    feature count is `len(features)`.
    """
    print(f"metrics: {json.dumps(_rounded(metrics))}")
    meta = {
        "model_family": model_family,
        "features": list(features),
        "total_seconds": round(total_seconds, 1),
    }
    print(f"meta: {json.dumps(meta)}")
    if by_dataset is not None and len(by_dataset) > 1:
        detail = {name: _rounded(values) for name, values in by_dataset.items()}
        print(f"by_dataset: {json.dumps(detail)}")


# ---------------------------------------------------------------------------
# Running (fixed, do not modify)
# ---------------------------------------------------------------------------


def _beat() -> None:
    if _HEARTBEAT_FILE.parent.is_dir():
        _HEARTBEAT_FILE.touch()


@contextlib.contextmanager
def _training_slot() -> Iterator[float]:
    """Hold the machine's training slot, if the session shares one. Yields the wait.

    Several sessions on one GPU would otherwise train at the same time, and a
    wall-clock budget means nothing when the hardware under it is being
    shared: the same change would score differently depending on what the
    neighbours were doing. When the launcher sets `AUTORESEARCH_GPU_LOCK`,
    trainings take turns, and the budget clock starts once the turn begins.
    """
    lock_path = os.environ.get(GPU_LOCK_ENV)
    if not lock_path:
        yield 0.0
        return
    started = time.monotonic()
    with open(lock_path, "a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                _beat()
                time.sleep(1.0)
        try:
            yield time.monotonic() - started
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_with_budget(
    fn: Callable[..., Any],
    seconds: float = TIME_BUDGET_SECONDS,
    args: tuple[Any, ...] = (),
) -> bool:
    """Run `fn(*args)` in a worker process, killing it if it outlasts the budget.

    Returns whether it finished in time and without error.

    A separate process, not a thread: a training loop holding the GIL cannot
    be interrupted, and `program.md` counts an over-budget run as a crash — so
    the budget has to actually bound the wall clock rather than just print a
    line about it while the run continues to completion.

    `seconds` defaults to `TIME_BUDGET_SECONDS` and `train.py` never passes
    it; the argument exists so the tests can exercise a timeout in under a
    second.

    `fn` runs in a child process, so it must be importable — a module-level
    function, not a closure or a lambda — and its return value is discarded.
    """
    process = multiprocessing.Process(target=fn, args=args)
    process.start()
    deadline = time.monotonic() + seconds
    while process.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        _beat()
        process.join(min(remaining, _HEARTBEAT_SECONDS))
    if not process.is_alive():
        return process.exitcode == 0
    print(f"\ntimed out after {seconds}s, skipping")
    # SIGTERM first so the child can unwind, then SIGKILL if it will not go.
    process.terminate()
    process.join(_TERMINATE_GRACE_SECONDS)
    if process.is_alive():
        process.kill()
        process.join()
    return False


def run(
    train_one: Callable[[str], Any],
    *,
    model_family: str,
    features: Sequence[str],
) -> None:
    """Train on every dataset of the session, validate each model, and report.

    For each dataset id, `train_one(dataset_id)` runs under the time budget
    and must leave an ONNX model at `model_path(dataset_id)` (see
    `contract.py` for what the model takes and returns). The validator then
    scores that file. `train_one` computes no metrics of its own.

    If any dataset fails — over budget, an exception, no model file, or a
    model the validator rejects — nothing is reported, and the missing
    `metrics:` line is what marks the run as a crash.

    `train_one` must be a module-level function: it runs in a child process.
    """
    by_dataset: dict[str, dict[str, float]] = {}
    total_seconds = 0.0
    MODELS_DIR.mkdir(exist_ok=True)

    for dataset_id in datasets():
        path = model_path(dataset_id)
        # A model left by an earlier run must not be scored as this one's.
        path.unlink(missing_ok=True)

        with _training_slot() as waited:
            if waited >= 1.0:
                print(f"[{dataset_id}] waited {waited:.0f}s to train", file=sys.stderr)
            started = time.monotonic()
            finished = run_with_budget(train_one, args=(dataset_id,))
            total_seconds += time.monotonic() - started

        if not finished:
            print(f"[{dataset_id}] training did not finish; no result", file=sys.stderr)
            return
        if not path.exists():
            print(f"[{dataset_id}] no model at {path}; no result", file=sys.stderr)
            return

        started = time.monotonic()
        try:
            by_dataset[dataset_id] = validate(dataset_id, path)
        except ValidationError as error:
            print(f"validation failed: {error}", file=sys.stderr)
            return
        total_seconds += time.monotonic() - started

    report(
        aggregate(by_dataset),
        model_family=model_family,
        features=features,
        total_seconds=total_seconds,
        by_dataset=by_dataset,
    )
