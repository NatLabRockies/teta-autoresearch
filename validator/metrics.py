"""What "better" means (fixed, do not modify).

**This file is the example problem's metrics.** A study replaces it, in its
overlay, alongside `contract.py` and `domain.md`. The validator reads only
`score_predictions()` and `checks()`.

`score_predictions()` returns a dict of named metrics, and that dict is the
single source of truth for what the metrics are: whatever keys it returns are
what every result reports. `checks()` is the place for tests that need the
model itself rather than its predictions on held-out rows, such as physical
plausibility over a synthetic sweep.

A study whose sessions span several datasets should report at least one
scale-free metric (an error relative to the size of the target): the
`metrics:` line of such a session is a plain mean across datasets, and in
absolute units the dataset with the largest values outweighs the rest.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

import contract

# Scores a frame of rows (with whatever columns `contract.build_inputs` reads)
# and returns one prediction of the target per row, in row order.
Predict = Callable[[pd.DataFrame], np.ndarray]


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error, in the target's units."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error, in the target's units."""
    return float(np.mean(np.abs(actual - predicted)))


def evaluate(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Accuracy on held-out rows."""
    return {"rmse": rmse(actual, predicted), "mae": mae(actual, predicted)}


def checks(predict: Predict, dataset_id: str) -> tuple[dict[str, float], str]:
    """Model-level checks beyond held-out accuracy. Returns (metrics, detail).

    The metrics are merged into the result next to `score_predictions()`'s;
    the detail is free text for the run log. The example problem has none.
    """
    del predict, dataset_id
    return {}, ""


def score_predictions(test_df: pd.DataFrame, predicted: np.ndarray) -> dict[str, float]:
    """The metrics for one dataset's held-out rows and the model's predictions.

    `test_df` is the whole held-out frame, so a study's metrics may use any of
    its columns (a group id for group-level totals, a weight), not only the
    target.
    """
    return evaluate(
        test_df[contract.TARGET].to_numpy(dtype=np.float64),
        np.asarray(predicted, dtype=np.float64),
    )
