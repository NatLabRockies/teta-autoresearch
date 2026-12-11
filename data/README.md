# Data

The datasets are **not committed** to this repository — `data/raw/` and `data/processed/` are
gitignored. A dataset is one file, named by its id:

```
data/processed/<dataset>.parquet        e.g. data/processed/example.parquet
```

A tree without a `session.toml` trains on `contract.REFERENCE_DATASET`; otherwise the session's
`datasets` list names the files it uses. They must be in place before a session can run.

What the columns are is up to `contract.py`: it reads the file (`load`), says which rows are held
out (`split`) and which columns a model receives (`build_inputs`). Nothing else in the template
names a column. A study may keep other per-dataset files under `data/` (constants its checks or
models need, keyed by dataset id); the template reads none of them.

## The example dataset

```bash
pixi run example-data
```

writes `data/processed/example.parquet`: a synthetic regression from
[`tools/make_example_data.py`](../tools/make_example_data.py), so the template and a fresh tree
run end to end before a study supplies real data.

| column     | meaning                                                  |
| ---------- | -------------------------------------------------------- |
| `group_id` | the group a row belongs to; groups are held out together |
| `x1`       | input                                                    |
| `x2`       | input                                                    |
| `x3`       | input                                                    |
| `y`        | **target**                                               |

## A study's data

A study links its own directory in as every tree's `data/` (`[study] data` in the manifest, or
`tools/new_tree.sh --data DIR`), with its datasets under `processed/`, and replaces
`contract.py`, `validator/metrics.py` and `domain.md` in its overlay to describe them. Keep that
directory outside any git repository: a tree that can reach a repo through `data/` can read the
repo's history.
