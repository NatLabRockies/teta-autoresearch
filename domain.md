# Domain

This is the template's **example problem**: a synthetic regression that exists so a fresh tree
runs end to end. A study replaces this file, in its overlay, with a description of its own
problem, keeping the four sections below: they are what the agent needs to know and cannot read
from the code.

## Context

Each dataset is a table of rows with three numeric inputs, `x1`, `x2` and `x3`, and a numeric
target `y`. Rows come in groups (`group_id`) whose rows share an unobserved offset, so rows of one
group are not independent. `tools/make_example_data.py` says how the data is generated; treat it
as you would a real dataset's documentation, not as a formula to copy into the model.

## Model inference environment

At inference time a model sees one row's `x1`, `x2` and `x3`, and nothing about the other rows of
its group. `contract.py` is the binding version of this: its `INPUT_COLUMNS` are exactly what a
model receives at validation, and nothing else can reach it.

Prediction must be cheap: prefer the smaller model when two are close.

## What counts as better

The validator returns `rmse` and `mae`. A change is a keep only if it Pareto-dominates the
current best on both.

In a session with several datasets, the `metrics:` line is the mean across them, and that mean
is what must Pareto-dominate. In addition, no single dataset's `rmse` or `mae` may rise by more
than 2% of its value at the current best (see the `by_dataset:` line): a recipe that helps on
average by sacrificing one dataset is a discard. These means are in the target's units, so a
dataset with larger values carries more weight; read the per-dataset numbers before drawing a
conclusion about any one dataset.

## Constraints

Do not filter or remove rows to reduce error. The model must predict every row of the dataset,
including the extremes.
