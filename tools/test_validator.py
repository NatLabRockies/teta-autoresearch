"""Tests for contract.py and the validator.

The contract decides what a model may see and which rows it is scored on; the
validator turns a model file into metrics. Every result in every session goes
through both, so they must not drift.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contract
import validator
from validator.metrics import evaluate, rmse, rmse_pct, trip_rmse


class RmseTests(unittest.TestCase):
    def test_zero_when_exact(self) -> None:
        actual = np.array([1.0, 2.0, 3.0])
        self.assertEqual(rmse(actual, actual.copy()), 0.0)

    def test_known_value(self) -> None:
        # errors of +1, -1, +1, -1 -> sqrt(mean(1,1,1,1)) == 1.0
        actual = np.array([1.0, 2.0, 3.0, 4.0])
        predicted = np.array([2.0, 1.0, 4.0, 3.0])
        self.assertAlmostEqual(rmse(actual, predicted), 1.0)


class TripRmseTests(unittest.TestCase):
    """Trip energy is sum(rate * miles) over the links of a journey."""

    def test_hand_computed_two_journeys(self) -> None:
        journey_id = np.array(["A", "A", "B", "B"])
        miles = np.array([2.0, 3.0, 1.0, 4.0])
        actual = np.array([0.10, 0.20, 0.50, 0.25])
        predicted = np.array([0.15, 0.20, 0.50, 0.20])

        # A actual = 0.10*2 + 0.20*3 = 0.80 ; A pred = 0.15*2 + 0.20*3 = 0.90
        # B actual = 0.50*1 + 0.25*4 = 1.50 ; B pred = 0.50*1 + 0.20*4 = 1.30
        # diffs = -0.10, +0.20 -> sqrt(mean(0.01, 0.04)) = sqrt(0.025)
        expected = float(np.sqrt(0.025))
        self.assertAlmostEqual(
            trip_rmse(actual, predicted, journey_id, miles), expected
        )

    def test_offsetting_link_errors_cancel_within_a_trip(self) -> None:
        """The bias/variance split that motivates tracking both metrics."""
        journey_id = np.array(["A", "A"])
        miles = np.array([1.0, 1.0])
        actual = np.array([0.10, 0.20])
        predicted = np.array([0.15, 0.15])

        self.assertAlmostEqual(trip_rmse(actual, predicted, journey_id, miles), 0.0)
        self.assertGreater(rmse(actual, predicted), 0.0)

    def test_journey_order_does_not_matter(self) -> None:
        """Grouping is by id, not by adjacency — interleaved rows are fine."""
        journey_id = np.array(["A", "B", "A", "B"])
        miles = np.array([2.0, 1.0, 3.0, 4.0])
        actual = np.array([0.10, 0.50, 0.20, 0.25])
        predicted = np.array([0.15, 0.50, 0.20, 0.20])
        self.assertAlmostEqual(
            trip_rmse(actual, predicted, journey_id, miles), float(np.sqrt(0.025))
        )


class EvaluateTests(unittest.TestCase):
    def test_returns_both_metrics(self) -> None:
        journey_id = np.array(["A", "A", "B", "B"])
        miles = np.array([2.0, 3.0, 1.0, 4.0])
        actual = np.array([0.10, 0.20, 0.50, 0.25])
        predicted = np.array([0.15, 0.20, 0.50, 0.20])
        result = evaluate(actual, predicted, journey_id=journey_id, miles=miles)
        self.assertEqual(
            list(result), ["rmse", "trip_rmse", "rmse_pct", "trip_rmse_pct"]
        )

    def test_percentages_are_relative_to_the_mean_absolute_actual(self) -> None:
        journey_id = np.array(["A", "A", "B", "B"])
        miles = np.array([2.0, 3.0, 1.0, 4.0])
        actual = np.array([0.10, 0.20, 0.50, 0.25])
        predicted = np.array([0.15, 0.20, 0.50, 0.20])
        result = evaluate(actual, predicted, journey_id=journey_id, miles=miles)
        # mean |link rate| = 1.05 / 4; trips are 0.80 and 1.50 GGE, mean 1.15.
        self.assertAlmostEqual(result["rmse_pct"], 100 * result["rmse"] / (1.05 / 4))
        self.assertAlmostEqual(
            result["trip_rmse_pct"], 100 * result["trip_rmse"] / 1.15
        )

    def test_percentages_do_not_depend_on_scale(self) -> None:
        """A vehicle using ten times the energy, predicted ten times as badly,
        scores the same: the mean across vehicles weighs them equally."""
        journey_id = np.array(["A", "A", "B", "B"])
        miles = np.array([2.0, 3.0, 1.0, 4.0])
        actual = np.array([0.10, -0.20, 0.50, 0.25])
        predicted = np.array([0.15, -0.10, 0.40, 0.20])
        small = evaluate(actual, predicted, journey_id=journey_id, miles=miles)
        large = evaluate(
            10 * actual, 10 * predicted, journey_id=journey_id, miles=miles
        )
        self.assertAlmostEqual(large["rmse"], 10 * small["rmse"])
        self.assertAlmostEqual(large["rmse_pct"], small["rmse_pct"])
        self.assertAlmostEqual(large["trip_rmse_pct"], small["trip_rmse_pct"])

    def test_percentage_of_all_zero_actuals_is_an_error(self) -> None:
        zeros = np.zeros(2)
        with self.assertRaises(ValueError):
            rmse_pct(zeros, np.ones(2))

    def test_journey_id_and_miles_are_keyword_only(self) -> None:
        """Positional misuse must fail loudly rather than silently mis-score."""
        arr = np.array([1.0, 2.0])
        with self.assertRaises(TypeError):
            evaluate(arr, arr, arr, arr)  # type: ignore[misc]


def _links(journeys: int = 50, links: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    count = journeys * links
    return pd.DataFrame(
        {
            "journey_id": np.repeat([f"j{i:03d}" for i in range(journeys)], links),
            "link_start_time": np.tile(np.arange(links, dtype=float), journeys),
            "speed_mph": rng.uniform(5, 70, count),
            "grade_percent": rng.uniform(-5, 5, count),
            "miles": rng.uniform(0.01, 0.5, count),
            "energy_rate_gge": rng.uniform(-0.01, 0.05, count),
        }
    )


class SplitTests(unittest.TestCase):
    def test_no_journey_is_on_both_sides(self) -> None:
        train, test = contract.split(_links())
        self.assertEqual(set(train["journey_id"]) & set(test["journey_id"]), set())
        self.assertEqual(len(train) + len(test), 200)
        self.assertGreater(len(test), 0)

    def test_the_split_does_not_depend_on_row_order(self) -> None:
        df = _links()
        shuffled = df.sample(frac=1.0, random_state=1)
        self.assertEqual(
            set(contract.split(df)[1]["journey_id"]),
            set(contract.split(shuffled)[1]["journey_id"]),
        )


class BuildInputsTests(unittest.TestCase):
    def test_shape_dtype_and_column_order(self) -> None:
        df = _links(journeys=2, links=3)
        matrix = contract.build_inputs(df)
        self.assertEqual(matrix.shape, (6, len(contract.INPUT_COLUMNS)))
        self.assertEqual(matrix.dtype, np.float32)
        speed = contract.INPUT_COLUMNS.index("speed_mph")
        np.testing.assert_allclose(matrix[:, speed], df["speed_mph"], rtol=1e-6)

    def test_previous_link_is_the_one_before_it_in_the_same_journey(self) -> None:
        df = _links(journeys=2, links=3)
        matrix = contract.build_inputs(df)
        prev_speed = contract.INPUT_COLUMNS.index("prev_speed_mph")
        has_prev = contract.INPUT_COLUMNS.index(contract.HAS_PREV)
        speeds = df["speed_mph"].to_numpy(dtype=np.float32)
        # Rows 0 and 3 open their journeys: nothing before them.
        np.testing.assert_array_equal(matrix[:, has_prev], [0, 1, 1, 0, 1, 1])
        np.testing.assert_allclose(
            matrix[:, prev_speed], [0, speeds[0], speeds[1], 0, speeds[3], speeds[4]]
        )

    def test_row_order_of_the_frame_is_kept(self) -> None:
        df = _links(journeys=3, links=4)
        shuffled = df.sample(frac=1.0, random_state=2)
        expected = pd.DataFrame(contract.build_inputs(df), index=df.index)
        np.testing.assert_array_equal(
            contract.build_inputs(shuffled), expected.loc[shuffled.index].to_numpy()
        )

    def test_links_without_a_journey_have_no_previous_link(self) -> None:
        sweep = pd.DataFrame(
            {"speed_mph": [30.0], "grade_percent": [0.0], "miles": [1.0]}
        )
        matrix = contract.build_inputs(sweep)
        np.testing.assert_array_equal(matrix[0, 3:], [0, 0, 0, 0])


class _Speed(torch.nn.Module):
    """Predicts the link's speed, so the expected output is known exactly."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0]


def _onnx(module: torch.nn.Module, width: int) -> bytes:
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "model.onnx"
        torch.onnx.export(
            module,
            (torch.zeros(1, width),),
            path,
            input_names=["links"],
            dynamic_axes={"links": {0: "n"}},
            dynamo=False,
        )
        return path.read_bytes()


class LoadPredictTests(unittest.TestCase):
    def test_a_model_is_scored_through_the_contract_inputs(self) -> None:
        df = _links(journeys=2, links=3)
        predict = validator.load_predict(_onnx(_Speed(), len(contract.INPUT_COLUMNS)))
        np.testing.assert_allclose(predict(df), df["speed_mph"], rtol=1e-6)

    def test_a_model_with_the_wrong_input_width_is_rejected(self) -> None:
        with self.assertRaises(validator.ModelError):
            validator.load_predict(_onnx(_Speed(), 3))

    def test_bytes_that_are_not_a_model_are_rejected(self) -> None:
        with self.assertRaises(validator.ModelError):
            validator.load_predict(b"not onnx")


if __name__ == "__main__":
    unittest.main()
