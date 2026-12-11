"""Tests for harness.py.

`harness.py` is the fixed point: the time budget, the datasets, the hand-off
to the validator, and the report format. `report` is what puts a run's result
into the results files, and `run` is what guarantees every result came from
the validator — a session's record is only as trustworthy as these.
"""

import inspect
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import contract
import harness
from harness import aggregate, report, run_with_budget


def _capture(
    model_family: str = "RandomForest",
    features: list[str] | None = None,
    total_seconds: float = 9.44,
) -> dict[str, str]:
    """Run `report` and return its output as {line-prefix: rest-of-line}."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        report(
            {"rmse": 0.0395901, "trip_rmse": 0.421},
            model_family=model_family,
            features=["a", "b"] if features is None else features,
            total_seconds=total_seconds,
        )
    lines = buffer.getvalue().strip().splitlines()
    return dict(line.split(": ", 1) for line in lines)


class ReportTests(unittest.TestCase):
    def test_metrics_line_is_valid_json_with_the_given_keys(self) -> None:
        out = _capture()
        self.assertEqual(
            json.loads(out["metrics"]), {"rmse": 0.03959, "trip_rmse": 0.421}
        )

    def test_meta_line_carries_family_features_and_duration(self) -> None:
        meta = json.loads(_capture()["meta"])
        self.assertEqual(
            meta,
            {
                "model_family": "RandomForest",
                "features": ["a", "b"],
                "total_seconds": 9.4,
            },
        )

    def test_nothing_is_reported_twice(self) -> None:
        # Two lines, no restatement: a value printed in both a human-readable
        # line and a JSON line is two places for it to be read from and two
        # places for it to disagree.
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            report(
                {"rmse": 0.0395901},
                model_family="RandomForest",
                features=["a", "b"],
                total_seconds=9.44,
            )
        lines = buffer.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("metrics: "))
        self.assertTrue(lines[1].startswith("meta: "))

    def test_family_is_whatever_train_py_says(self) -> None:
        # Free text, not a checked enum — a new family needs no change here.
        meta = json.loads(_capture(model_family="LookbackGRU")["meta"])
        self.assertEqual(meta["model_family"], "LookbackGRU")

    def test_metric_names_are_never_hardcoded(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            report(
                {"mape": 1.5, "bias": -0.25},
                model_family="MLP",
                features=["a"],
                total_seconds=1.0,
            )
        self.assertEqual(
            json.loads(buffer.getvalue().splitlines()[0].removeprefix("metrics: ")),
            {"mape": 1.5, "bias": -0.25},
        )

    def test_features_are_snapshotted_not_aliased(self) -> None:
        # Reporting must not be able to observe a later mutation of the list
        # `train.py` passed in.
        declared = ["a", "b"]
        out = _capture(features=declared)
        declared.append("junk")
        self.assertEqual(json.loads(out["meta"])["features"], ["a", "b"])


def _instant() -> None:
    """Returns immediately. Module-level so a spawned child can import it."""


def _raises() -> None:
    os._exit(3)


def _writes_model(dataset_id: str) -> None:
    harness.model_path(dataset_id).write_bytes(b"model for " + dataset_id.encode())


def _writes_nothing(dataset_id: str) -> None:
    del dataset_id


def _far_over_budget() -> None:
    import time

    time.sleep(120)


class RunWithBudgetTests(unittest.TestCase):
    def test_completes_within_budget(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            finished = run_with_budget(_instant, 60)
        self.assertTrue(finished)
        self.assertNotIn("timed out", buffer.getvalue())

    def test_a_run_that_raises_did_not_finish(self) -> None:
        with redirect_stderr(io.StringIO()):
            self.assertFalse(run_with_budget(_raises, 60))

    def test_over_budget_run_is_killed_not_merely_reported(self) -> None:
        # The budget has to bound the wall clock: `program.md` counts an
        # over-budget run as a crash, which it is not if the run keeps going
        # after the log says it was skipped. 120s of work, 0.5s of budget —
        # if this returns promptly, the child was actually killed.
        buffer = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(buffer):
            finished = run_with_budget(_far_over_budget, 0.5)
        self.assertFalse(finished)
        elapsed = time.monotonic() - started
        self.assertIn("timed out after 0.5s", buffer.getvalue())
        self.assertLess(elapsed, 30)

    def test_budget_defaults_to_the_fixed_one(self) -> None:
        # `run()` calls `run_with_budget` with no number, so the budget cannot
        # be changed from the file the agent edits.
        default = inspect.signature(harness.run_with_budget).parameters["seconds"]
        self.assertEqual(default.default, harness.TIME_BUDGET_SECONDS)


class ReportByDatasetTests(unittest.TestCase):
    def _lines(self, by_dataset: dict[str, dict[str, float]]) -> list[str]:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            report(
                aggregate(by_dataset),
                model_family="MLP",
                features=["a"],
                total_seconds=1.0,
                by_dataset=by_dataset,
            )
        return buffer.getvalue().strip().splitlines()

    def test_one_dataset_is_not_restated(self) -> None:
        lines = self._lines({"site_a": {"rmse": 0.5}})
        self.assertEqual([line.split(": ")[0] for line in lines], ["metrics", "meta"])

    def test_several_datasets_report_the_mean_and_each_one(self) -> None:
        lines = self._lines({"site_a": {"rmse": 0.2}, "site_b": {"rmse": 0.4}})
        parsed = {k: json.loads(v) for k, v in (line.split(": ", 1) for line in lines)}
        self.assertAlmostEqual(parsed["metrics"]["rmse"], 0.3)
        self.assertEqual(
            parsed["by_dataset"], {"site_a": {"rmse": 0.2}, "site_b": {"rmse": 0.4}}
        )


class InTree(unittest.TestCase):
    """Runs each test in an empty directory standing in for a tree."""

    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        previous = Path.cwd()
        os.chdir(scratch.name)
        self.addCleanup(os.chdir, previous)


class DatasetsTests(InTree):
    def test_a_tree_without_a_session_file_uses_the_reference_dataset(self) -> None:
        self.assertEqual(harness.datasets(), [contract.REFERENCE_DATASET])

    def test_datasets_come_from_the_session_file(self) -> None:
        Path("session.toml").write_text('tag = "t"\ndatasets = ["a", "b"]\n')
        self.assertEqual(harness.datasets(), ["a", "b"])


class RunTests(InTree):
    """`run` is the only path from a trained model to a reported result."""

    def _run(self, train_one, validate) -> tuple[str, str]:  # type: ignore[no-untyped-def]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(harness, "validate", validate),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            harness.run(train_one, model_family="MLP", features=["a"])
        return out.getvalue(), err.getvalue()

    def test_every_dataset_is_trained_validated_and_reported(self) -> None:
        Path("session.toml").write_text('tag = "t"\ndatasets = ["a", "b"]\n')
        seen = []

        def validate(dataset_id: str, path: Path) -> dict[str, float]:
            seen.append((dataset_id, path.read_bytes()))
            return {"rmse": 1.0 if dataset_id == "a" else 3.0}

        out, _ = self._run(_writes_model, validate)
        self.assertEqual(seen, [("a", b"model for a"), ("b", b"model for b")])
        lines = dict(line.split(": ", 1) for line in out.strip().splitlines())
        self.assertEqual(json.loads(lines["metrics"]), {"rmse": 2.0})
        self.assertEqual(set(json.loads(lines["by_dataset"])), {"a", "b"})

    def test_no_model_means_no_result(self) -> None:
        out, err = self._run(_writes_nothing, lambda *_: {"rmse": 0.0})
        self.assertEqual(out, "")
        self.assertIn("no model", err)

    def test_a_stale_model_is_never_scored(self) -> None:
        # A model left by an earlier run must not stand in for a run that
        # produced none.
        harness.MODELS_DIR.mkdir()
        harness.model_path(contract.REFERENCE_DATASET).write_bytes(b"old")
        out, _ = self._run(_writes_nothing, lambda *_: {"rmse": 0.0})
        self.assertEqual(out, "")

    def test_a_rejected_model_means_no_result(self) -> None:
        def validate(dataset_id: str, path: Path) -> dict[str, float]:
            raise harness.ValidationError("bad model")

        out, err = self._run(_writes_model, validate)
        self.assertEqual(out, "")
        self.assertIn("bad model", err)

    def test_trainings_take_turns_on_a_shared_lock(self) -> None:
        # With the lock held elsewhere, the run waits rather than training
        # alongside whatever holds it.
        import fcntl

        lock = Path("train.lock")
        with lock.open("a") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX)
            with mock.patch.dict(os.environ, {harness.GPU_LOCK_ENV: str(lock)}):
                slot = harness._training_slot()
                import threading

                entered = threading.Event()

                def enter() -> None:
                    with slot:
                        entered.set()

                thread = threading.Thread(target=enter)
                thread.start()
                self.assertFalse(entered.wait(1.5))
                fcntl.flock(holder, fcntl.LOCK_UN)
                self.assertTrue(entered.wait(5))
                thread.join()

    def test_an_unknown_validator_is_refused(self) -> None:
        with mock.patch.dict(os.environ, {harness.VALIDATOR_ENV: "somewhere"}):
            with self.assertRaises(harness.ValidationError):
                harness.validate("a", Path("a.onnx"))


if __name__ == "__main__":
    unittest.main()
