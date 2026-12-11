"""The model contract (fixed, do not modify).

What a model is allowed to see, and which rows it is scored on. `train.py`
and the validator both import this module, so the inputs a model is trained
on are built by the same code as the inputs it is scored on.

**This file is the example problem's contract.** A study replaces it, in its
overlay, with one for its own problem; the harness, the validator's loader and
the session machinery read only the names defined here (`TARGET`,
`INPUT_COLUMNS`, `REFERENCE_DATASET`, `data_path`, `load`, `split`,
`load_train`, `load_test`, `build_inputs`), so nothing else in the template
needs to change. `validator/metrics.py` and `domain.md` are replaced with it.

**The hand-off is an ONNX file.** A model is one graph with

- one input: a float32 tensor of shape `[N, len(INPUT_COLUMNS)]`, the columns
  in `INPUT_COLUMNS` order, exactly as `build_inputs()` returns them;
- a first output holding one prediction of `TARGET` per row, shape `[N]` or
  `[N, 1]`.

A model may ignore columns, but it cannot ask for more: anything derived from
these inputs (a ratio, a clipped value, an interaction) has to be computed
inside the graph. That is what makes the file the whole model. The validator
needs nothing from `train.py` to score it, so the same bytes can be sent to a
validator running somewhere else.

**The split is by group.** Rows that belong together (the rows of one trip,
one site, one patient) are held out together. A row-level split leaves most of
every "held-out" group in the training set and flatters the score; keep a
grouped split in your own contract whenever rows are not independent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------

TARGET = "y"

# Identifies the group a row belongs to; a group is wholly in train or in test.
GROUP = "group_id"

# What is known about a row at inference time (see domain.md).
INPUT_COLUMNS: tuple[str, ...] = ("x1", "x2", "x3")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")

# The dataset a tree without a `session.toml` trains on. `pixi run example-data`
# writes it (see data/README.md).
REFERENCE_DATASET = "example"
TEST_SIZE = 0.2
SPLIT_SEED = 42


def data_path(dataset_id: str) -> Path:
    return DATA_DIR / "processed" / f"{dataset_id}.parquet"


def load(dataset_id: str) -> pd.DataFrame:
    """Every row of a dataset, ordered by group (row order kept within one)."""
    df = pd.read_parquet(data_path(dataset_id))
    return df.sort_values(GROUP, kind="stable").reset_index(drop=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (train, test) by group: a group is wholly in one or the other.

    The draw is made over the sorted unique group ids, so it depends only on
    which groups exist, not on row order.
    """
    groups = np.sort(df[GROUP].unique())
    rng = np.random.default_rng(SPLIT_SEED)
    held_out = groups[rng.random(len(groups)) < TEST_SIZE]
    mask = df[GROUP].isin(held_out).to_numpy()
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def load_train(dataset_id: str) -> pd.DataFrame:
    return split(load(dataset_id))[0]


def load_test(dataset_id: str) -> pd.DataFrame:
    return split(load(dataset_id))[1]


def build_inputs(df: pd.DataFrame) -> np.ndarray:
    """The model's input matrix for `df`, one row per row of `df`, in its order."""
    return df[list(INPUT_COLUMNS)].to_numpy(dtype=np.float32)


def column_indices(names: list[str] | tuple[str, ...]) -> list[int]:
    """Positions of `names` in the input matrix, for models that use a subset."""
    return [INPUT_COLUMNS.index(name) for name in names]
