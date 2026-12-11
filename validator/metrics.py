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
    """Root mean squared error, in the units of its inputs.

    On links that is energy_rate_gge (GGE/mile); on `trip_totals`, GGE.
    """
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def trip_totals(
    actual: np.ndarray,
    predicted: np.ndarray,
    journey_id: np.ndarray,
    miles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Each trip's (actual, predicted) total energy in GGE.

    For each trip j: trip_gge = sum_i(rate_i * miles_i) over the links of j.
    """
    df = pd.DataFrame(
        {
            "journey_id": journey_id,
            "actual_gge": np.asarray(actual) * np.asarray(miles),
            "pred_gge": np.asarray(predicted) * np.asarray(miles),
        }
    )
    trip = df.groupby("journey_id", sort=False)[["actual_gge", "pred_gge"]].sum()
    return trip["actual_gge"].to_numpy(), trip["pred_gge"].to_numpy()


def trip_rmse(
    actual: np.ndarray,
    predicted: np.ndarray,
    journey_id: np.ndarray,
    miles: np.ndarray,
) -> float:
    """Trip total-energy RMSE in GGE: `rmse` over `trip_totals`."""
    return rmse(*trip_totals(actual, predicted, journey_id, miles))


def rmse_pct(actual: np.ndarray, predicted: np.ndarray) -> float:
    """RMSE as a percentage of the mean absolute actual value.

    Scale-free, so it can be averaged across datasets whose energy use differs:
    a pickup and a compact, or a BEV in kWh-equivalent and an ICE in fuel. On
    one dataset it ranks models exactly as `rmse` does, because the
    denominator depends only on the held-out rows.
    """
    scale = float(np.mean(np.abs(actual)))
    if scale == 0.0:
        raise ValueError("every actual value is zero; a relative error is undefined")
    return 100.0 * rmse(actual, predicted) / scale


def evaluate(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    journey_id: np.ndarray,
    miles: np.ndarray,
) -> dict[str, float]:
    """Accuracy on held-out rows, at the link and at the trip level.

    `rmse` (GGE/mile) and `trip_rmse` (GGE) keep their physical units.
    `rmse_pct` and `trip_rmse_pct` are the same errors as a percentage of the
    mean absolute actual value, so a mean across datasets weighs each dataset
    equally rather than by how much energy it uses.

    `journey_id` and `miles` must align 1:1 with `actual` / `predicted`.
    """
    actual_trip, predicted_trip = trip_totals(actual, predicted, journey_id, miles)
    return {
        "rmse": rmse(actual, predicted),
        "trip_rmse": rmse(actual_trip, predicted_trip),
        "rmse_pct": rmse_pct(actual, predicted),
        "trip_rmse_pct": rmse_pct(actual_trip, predicted_trip),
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
