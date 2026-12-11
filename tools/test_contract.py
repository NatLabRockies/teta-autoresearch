"""Tests for the example problem's contract.py and validator/metrics.py.

These test the problem, not the template: a study that replaces `contract.py`
and `validator/metrics.py` in its overlay replaces this file with tests of its
own. `test_validator.py` tests the validator's handling of model files, which
holds for any contract.
"""

import unittest

import numpy as np
import pandas as pd

import contract
from tools import make_example_data
from validator.metrics import evaluate, mae, rmse, score_predictions


class MetricTests(unittest.TestCase):
    def test_zero_when_exact(self) -> None:
        actual = np.array([1.0, 2.0, 3.0])
        self.assertEqual(rmse(actual, actual.copy()), 0.0)
        self.assertEqual(mae(actual, actual.copy()), 0.0)

    def test_known_values(self) -> None:
        actual = np.array([1.0, 2.0, 3.0, 4.0])
        predicted = np.array([2.0, 1.0, 4.0, 1.0])
        # errors 1, 1, 1, 3 -> rmse sqrt(12 / 4), mae 6 / 4
        self.assertAlmostEqual(rmse(actual, predicted), float(np.sqrt(3.0)))
        self.assertAlmostEqual(mae(actual, predicted), 1.5)

    def test_evaluate_names_the_metrics(self) -> None:
        arr = np.array([1.0, 2.0])
        self.assertEqual(list(evaluate(arr, arr)), ["rmse", "mae"])

    def test_scores_the_target_column(self) -> None:
        df = pd.DataFrame({contract.TARGET: [1.0, 3.0]})
        self.assertEqual(score_predictions(df, np.array([1.0, 1.0]))["mae"], 1.0)


class SplitTests(unittest.TestCase):
    def test_no_group_is_on_both_sides(self) -> None:
        df = make_example_data.make(groups=50, rows_per_group=4, seed=0)
        train, test = contract.split(df)
        self.assertEqual(set(train[contract.GROUP]) & set(test[contract.GROUP]), set())
        self.assertEqual(len(train) + len(test), 200)
        self.assertGreater(len(test), 0)

    def test_the_split_does_not_depend_on_row_order(self) -> None:
        df = make_example_data.make(groups=50, rows_per_group=4, seed=0)
        shuffled = df.sample(frac=1.0, random_state=1)
        self.assertEqual(
            set(contract.split(df)[1][contract.GROUP]),
            set(contract.split(shuffled)[1][contract.GROUP]),
        )


class BuildInputsTests(unittest.TestCase):
    def test_shape_dtype_and_column_order(self) -> None:
        df = make_example_data.make(groups=2, rows_per_group=3, seed=0)
        matrix = contract.build_inputs(df)
        self.assertEqual(matrix.shape, (6, len(contract.INPUT_COLUMNS)))
        self.assertEqual(matrix.dtype, np.float32)
        for position, column in enumerate(contract.INPUT_COLUMNS):
            np.testing.assert_allclose(matrix[:, position], df[column], rtol=1e-6)


class ExampleDataTests(unittest.TestCase):
    def test_has_the_contract_columns(self) -> None:
        df = make_example_data.make(groups=3, rows_per_group=2, seed=0)
        for column in (contract.GROUP, contract.TARGET, *contract.INPUT_COLUMNS):
            self.assertIn(column, df.columns)
        self.assertEqual(df[contract.GROUP].nunique(), 3)

    def test_is_deterministic(self) -> None:
        pd.testing.assert_frame_equal(
            make_example_data.make(5, 4, seed=7), make_example_data.make(5, 4, seed=7)
        )


if __name__ == "__main__":
    unittest.main()
