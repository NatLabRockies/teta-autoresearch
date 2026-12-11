"""Tests for the validator's handling of model files.

The validator turns a model file into metrics through `contract.build_inputs`
and `validator.metrics`. These tests stand in for both, so they hold for any
contract: a study that replaces `contract.py` keeps them as they are. The
example problem's contract and metrics are tested in `test_contract.py`.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

import contract
import validator


class _FirstColumn(torch.nn.Module):
    """Predicts its first input, so the expected output is known exactly."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0]


class _Constant(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0] * 0.0 + self.value


def _onnx(module: torch.nn.Module, width: int) -> bytes:
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "model.onnx"
        torch.onnx.export(
            module,
            (torch.zeros(1, width),),
            path,
            input_names=["rows"],
            dynamic_axes={"rows": {0: "n"}},
            dynamo=False,
        )
        return path.read_bytes()


WIDTH = len(contract.INPUT_COLUMNS)


def _inputs(rows: int) -> np.ndarray:
    return np.arange(rows * WIDTH, dtype=np.float32).reshape(rows, WIDTH)


class LoadPredictTests(unittest.TestCase):
    def test_a_model_is_run_on_the_contract_inputs(self) -> None:
        frame = pd.DataFrame(index=range(4))
        with mock.patch.object(contract, "build_inputs", return_value=_inputs(4)):
            predict = validator.load_predict(_onnx(_FirstColumn(), WIDTH))
            np.testing.assert_allclose(predict(frame), _inputs(4)[:, 0])

    def test_a_model_with_the_wrong_input_width_is_rejected(self) -> None:
        with self.assertRaises(validator.ModelError):
            validator.load_predict(_onnx(_FirstColumn(), WIDTH + 1))

    def test_bytes_that_are_not_a_model_are_rejected(self) -> None:
        with self.assertRaises(validator.ModelError):
            validator.load_predict(b"not onnx")

    def test_a_prediction_per_row_is_required(self) -> None:
        frame = pd.DataFrame(index=range(5))
        with mock.patch.object(contract, "build_inputs", return_value=_inputs(4)):
            predict = validator.load_predict(_onnx(_FirstColumn(), WIDTH))
            with self.assertRaises(validator.ModelError):
                predict(frame)

    def test_non_finite_predictions_are_rejected(self) -> None:
        frame = pd.DataFrame(index=range(3))
        with mock.patch.object(contract, "build_inputs", return_value=_inputs(3)):
            predict = validator.load_predict(_onnx(_Constant(float("nan")), WIDTH))
            with self.assertRaises(validator.ModelError):
                predict(frame)


class ScoreTests(unittest.TestCase):
    def test_score_merges_metrics_and_checks(self) -> None:
        held_out = pd.DataFrame(index=range(3))
        with (
            mock.patch.object(contract, "load_test", return_value=held_out),
            mock.patch.object(contract, "build_inputs", return_value=_inputs(3)),
            mock.patch.object(
                validator.metrics, "score_predictions", return_value={"err": 0.5}
            ) as score_predictions,
            mock.patch.object(
                validator.metrics, "checks", return_value=({"bound": 1.0}, "ok")
            ),
        ):
            result = validator.score("any", _onnx(_FirstColumn(), WIDTH))

        self.assertEqual(
            result, {"metrics": {"err": 0.5, "bound": 1.0}, "detail": "ok"}
        )
        frame, predicted = score_predictions.call_args.args
        self.assertIs(frame, held_out)
        np.testing.assert_allclose(predicted, _inputs(3)[:, 0])


if __name__ == "__main__":
    unittest.main()
