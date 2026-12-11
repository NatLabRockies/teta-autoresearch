"""Write the example problem's dataset: data/processed/example.parquet.

    pixi run example-data [--groups 2000] [--rows-per-group 25] [--seed 0]

A synthetic regression, so a fresh tree runs end to end before a study has put
any real data in place. Rows come in groups that share a random offset, which
is why `contract.split()` holds out whole groups: a row-level split would let
a model learn each group's offset from its other rows and flatter the score.

    y = sin(2 x1) * x2 + 0.5 x3^2 + group offset + noise

The target is non-linear in x1 and x3 and has an interaction, so a model with
some capacity beats a linear one, but the example is not meant to be hard.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import contract  # noqa: E402


def make(groups: int, rows_per_group: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    count = groups * rows_per_group
    x1 = rng.uniform(-3.0, 3.0, count)
    x2 = rng.uniform(0.0, 2.0, count)
    x3 = rng.normal(0.0, 1.0, count)
    offset = np.repeat(rng.normal(0.0, 0.3, groups), rows_per_group)
    y = np.sin(2.0 * x1) * x2 + 0.5 * x3**2 + offset + rng.normal(0.0, 0.1, count)
    return pd.DataFrame(
        {
            "group_id": np.repeat([f"g{i:05d}" for i in range(groups)], rows_per_group),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "y": y,
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", type=int, default=2000)
    parser.add_argument("--rows-per-group", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    path = contract.data_path(contract.REFERENCE_DATASET)
    path.parent.mkdir(parents=True, exist_ok=True)
    make(args.groups, args.rows_per_group, args.seed).to_parquet(path, index=False)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
