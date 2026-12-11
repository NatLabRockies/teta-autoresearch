"""What "better" means (fixed, do not modify).

`evaluate()` returns a dict of named metrics, and that dict is the single
source of truth for what the metrics are. `checks()` is the place for tests
that need the model itself rather than its predictions on held-out rows, such
as physical plausibility over a synthetic sweep.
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
    """Link-level root mean squared error on energy_rate_gge (GGE/mile)."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def trip_rmse(
    actual: np.ndarray,
    predicted: np.ndarray,
    journey_id: np.ndarray,
    miles: np.ndarray,
) -> float:
    """Trip total-energy RMSE in GGE.

    For each trip j: trip_gge = sum_i(rate_i * miles_i) over the links of j.
    Returns sqrt(mean((actual_trip_gge - pred_trip_gge)^2)) across trips.
    """
    df = pd.DataFrame(
        {
            "journey_id": journey_id,
            "actual_gge": np.asarray(actual) * np.asarray(miles),
            "pred_gge": np.asarray(predicted) * np.asarray(miles),
        }
    )
    trip = df.groupby("journey_id", sort=False)[["actual_gge", "pred_gge"]].sum()
    diff = trip["actual_gge"].to_numpy() - trip["pred_gge"].to_numpy()
    return float(np.sqrt(np.mean(diff**2)))


def evaluate(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    journey_id: np.ndarray,
    miles: np.ndarray,
) -> dict[str, float]:
    """Accuracy on held-out rows: link-level and trip-level RMSE.

    `journey_id` and `miles` must align 1:1 with `actual` / `predicted`.
    """
    return {
        "rmse": rmse(actual, predicted),
        "trip_rmse": trip_rmse(actual, predicted, journey_id, miles),
    }


def checks(predict: Predict, dataset_id: str) -> tuple[dict[str, float], str]:
    """Model-level checks beyond held-out accuracy. Returns (metrics, detail).

    The metrics are merged into the result next to `evaluate()`'s; the detail
    is free text for the run log. The reference problem has none. A study that
    needs them (e.g. physics bounds built from `data/vehicles/<id>.toml`)
    replaces this function in its overlay.
    """
    del predict, dataset_id
    return {}, ""


def score_predictions(test_df: pd.DataFrame, predicted: np.ndarray) -> dict[str, float]:
    return evaluate(
        test_df[contract.TARGET].to_numpy(dtype=np.float64),
        np.asarray(predicted, dtype=np.float64),
        journey_id=test_df[contract.JOURNEY].to_numpy(),
        miles=test_df["miles"].to_numpy(dtype=np.float64),
    )
