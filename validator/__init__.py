"""The validator (fixed, do not modify).

Scores a model it did not train. The whole interface is `score()`: a dataset
id and the bytes of an ONNX file in, a JSON-able result out.

    {"metrics": {"rmse": 0.0396, "trip_rmse": 0.421}, "detail": "..."}

Nothing here imports `train.py`, and nothing in `train.py` computes a metric.
That boundary is what lets the validator move: today `harness.validate()` runs
it as a separate local process (`python -m validator`), and a remote validator
would take the same bytes over HTTP and return the same JSON, holding the
held-out rows where a session cannot read them.

The model must follow `contract.py`: one float32 input of shape
`[N, len(contract.INPUT_COLUMNS)]`, and a first output with one value per row.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd

import contract
from validator import metrics


class ModelError(Exception):
    """The model does not follow the contract."""


def load_predict(model_bytes: bytes) -> metrics.Predict:
    """Wrap ONNX bytes as a function from a frame of links to predictions."""
    try:
        session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    except Exception as error:  # onnxruntime raises several unrelated types
        raise ModelError(f"not a loadable ONNX model: {error}") from error

    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ModelError(f"expected exactly one input, found {len(inputs)}")
    width = inputs[0].shape[-1] if inputs[0].shape else None
    if isinstance(width, int) and width != len(contract.INPUT_COLUMNS):
        raise ModelError(
            f"input has {width} columns; the contract has "
            f"{len(contract.INPUT_COLUMNS)}: {list(contract.INPUT_COLUMNS)}"
        )
    input_name = inputs[0].name

    def predict(df: pd.DataFrame) -> np.ndarray:
        matrix = contract.build_inputs(df)
        try:
            output = session.run(None, {input_name: matrix})[0]
        except Exception as error:
            raise ModelError(f"inference failed: {error}") from error
        predicted = np.asarray(output, dtype=np.float64).reshape(-1)
        if predicted.shape[0] != len(df):
            raise ModelError(
                f"{predicted.shape[0]} predictions for {len(df)} rows; "
                "the first output must hold one value per row"
            )
        if not np.all(np.isfinite(predicted)):
            raise ModelError("predictions contain NaN or infinity")
        return predicted

    return predict


def score(dataset_id: str, model_bytes: bytes) -> dict[str, Any]:
    """Score one model on one dataset's held-out rows."""
    predict = load_predict(model_bytes)
    test_df = contract.load_test(dataset_id)
    result = metrics.score_predictions(test_df, predict(test_df))
    check_metrics, detail = metrics.checks(predict, dataset_id)
    result.update(check_metrics)
    return {"metrics": result, "detail": detail}
