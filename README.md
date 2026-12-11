# autoresearch

A template for running **autonomous research sessions** that iteratively improve an ML model.
An agent (e.g. Claude Code) edits a single scaffold, `train.py`, one atomic change at a time —
proposing a hypothesis, training, evaluating against held-out data, keeping what helps and
reverting what doesn't — committing every experiment and logging its reasoning as it goes.

A session can be run by hand, or many can run at once, unattended, on a shared machine or a
Slurm cluster (see [Studies](#studies-many-sessions-at-once)).

The template holds what any such study shares: the experiment protocol, the time budget, the
hand-off of a trained model to a separate validator, the session supervisor, and the tools to run
many sessions. It carries no real problem. It ships a small synthetic **example problem** so that
it runs end to end, and a study brings its own problem by replacing four files in an overlay (see
[Adapting it](#adapting-it)).

## Repo layout

```
program.md       the experiment protocol the agent follows
domain.md        the problem: context, constraints, etc. 
learnings.md     findings accumulated across sessions
train.py         the scaffold under optimization — the only file the agent edits
harness.py       the fixed point: time budget, datasets, hand-off to the validator, reporting
contract.py      what a model may take in and must return, and the train/test split
validator/       scores a trained model file: the metrics and any model-level checks
data/            datasets (not committed — see data/README.md)
plans/           one session plan per session, updated live as a progress log
results/         per-experiment TSV + JSONL, token usage, session transcripts
tools/           tree creation, the unattended-session supervisor, token accounting, transcripts
study/           create, launch and watch many sessions (stays in the template, not in trees)
```

The line between `train.py` and everything else is the whole experimental control.

`train.py` owns the model, and all of it is fair game. The agent can rewrite it entirely. Its
obligations are to run through `harness.run()` and to leave one ONNX model per dataset that
follows `contract.py`.

`harness.py`, `contract.py` and `validator/` are fixed. `train.py` never computes its own score:
the harness hands each model file to the validator, which builds the inputs itself, runs the
model on held-out rows, and returns the metrics. The validator runs as a separate process whose
whole interface is "dataset id and model bytes in, JSON out", so it can later move to a server
that holds the held-out data where a session cannot read it (`AUTORESEARCH_VALIDATOR` is
reserved for its URL; only the local validator exists today).

## Quickstart

### 0. Make the example dataset

```bash
pixi run example-data      # writes data/processed/example.parquet
```

A study links its own data directory in instead (see [data/README.md](data/README.md)).

### 1. Create an isolated tree

Every run happens in a fresh git repo (a "tree") with exactly one commit, so the agent cannot see
prior sessions through `git log --all` or an inherited `learnings.md`.

```bash
tools/new_tree.sh ../example-run-01
```

The tree symlinks `data/` back to this template's copy, so a checkout of any historical
experiment commit resolves its data paths unchanged.

The tree records which template made it: `TEMPLATE_COMMIT` holds the full commit hash and
`TEMPLATE_VERSION` the `git describe --tags` output, e.g. `v0.2.0`, or `v0.2.0-3-gabc1234` when
HEAD is past the last tag. For a run you will publish, scaffold from a release tag
(`git switch --detach v0.2.0`). The script refuses to run if tracked template files have
uncommitted changes, because the tree copies the working-tree content and would then not match
`TEMPLATE_COMMIT`. `--allow-dirty` overrides this and marks the version `-dirty`.

Releases are git tags (`vMAJOR.MINOR.PATCH`). Cut one whenever the template changes in a way that
could change what a session does, so trees from before and after can be told apart:

```bash
tools/release.sh 0.4.0         # sets version in pyproject.toml and pixi.toml, commits, tags v0.4.0
git push origin main v0.4.0
```

The tag is the version of record; the two files follow it. `new_tree.sh` refuses to scaffold from
a release tag whose files say otherwise. `v0.1.0` and `v0.2.0` were tagged after the fact, and
their files still read `0.1.0`.

### 2. Run a session

```bash
cd ../example-run-01
claude
# then: "Have a look at program.md and let's kick off a new experiment session"
```

The agent runs until a session limit is hit (50 experiments or 8 hours), then writes its findings
to `learnings.md`, records token usage, and commits the session transcript.

To run the same tree with nobody attending, give it a session file and start the supervisor
instead (this is what a study does for every session):

```bash
tools/new_tree.sh ../example-run-01 --session-file my-session.toml
cd ../example-run-01 && pixi run python tools/run_session.py
```

### 3. Read the results

A session is a straight line of commits on `main`. The experiment number
and the commit hash are recorded with every result:

```bash
git log --oneline                          # every experiment, in order
git show <hash>                            # the change itself
cat results/results-example-may8.tsv           # the metrics, one row per experiment
cat results/experiments-example-may8.jsonl     # hypothesis, observation, reasoning
cat results/usage-by-exp-example-may8.jsonl    # what each experiment cost, per model
cat results/transcript-audit-example-may8.md   # how the session actually ran
```

## Studies: many sessions at once

A study is a manifest listing sessions, the agent that runs them, and where they run. Start from
[`study/example-study.toml`](study/example-study.toml).

```bash
pixi run study create ~/studies/my-study/study.toml    # one tree per session, under runs_dir
pixi run study launch ~/studies/my-study/study.toml    # preflight, then start them
pixi run study status ~/studies/my-study/study.toml    # state, experiments, current best
pixi run study stop   ~/studies/my-study/study.toml    # each session closes and commits first
```

`launch --dry-run` shows what would start. `--only NAME ...` limits any command to some sessions.
Launching again starts whatever is not running or done, so it also resumes a study after a
reboot. A resumed session keeps its original deadline.

### What a session trains on

```toml
[[sessions]] # one session per dataset: each finds its own model
name = "site"
fanout = true
datasets = ["site_a", "site_b"]

[[sessions]] # one session over both: every experiment is trained and
name = "shared" # scored on each, looking for a recipe that holds across them
datasets = ["site_a", "site_b"]
```

In a multi-dataset session the `metrics:` line is the mean across datasets and `by_dataset:`
carries each one; `domain.md` says how a keep is judged. `train_one(dataset_id)` is told which
dataset it is fitting, so one `train.py` can still build different models for different datasets.
Each dataset gets its own time budget, so an experiment costs (datasets × budget). The mean is a
plain mean: if the datasets' targets differ in scale, give the study a scale-free metric (an
error relative to the size of the target) and judge keeps on it, or the dataset with the largest
values decides every keep.

`overlay = "dir"` in the manifest lays study-specific files over the scaffold in every tree: its
`contract.py`, `validator/metrics.py`, `domain.md`, a starting `train.py`, and tests of its own
(see [Adapting it](#adapting-it)). It is committed as a second commit, so `git show scaffold` in a
tree is exactly what the study added. The fixed-file check at the end of a session compares
against the `scaffold` tag, so the overlay's versions are the ones a session may not change.

### The agent, and never waiting for a login

Each session runs its own agent, headless. `[agent]` picks the runner (`claude-code` is the only
real one; add others in [`tools/runners.py`](tools/runners.py)) and how it authenticates:

| `auth`                             | credentials                                                   | notes                                                                      |
| ---------------------------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `litellm`                          | `base_url`, and the key in the env var named by `api_key_env` | `model` must be a name the proxy serves                                    |
| `subscription`                     | the login stored by `claude auth login`                       | fine on one machine                                                        |
| `subscription` + `oauth_token_env` | a `claude setup-token` token in that env var                  | use this on a cluster or for many sessions: no browser, nothing to refresh |

Secrets are read from the environment and never written to a tree; `session.toml` records only
the variable's name. All sessions on a subscription share its usage limits, so a wide study can
stall on them where a proxy would not.

Nothing waits for a person:

- `launch` first proves each agent configuration can answer, with the credentials in your shell,
  and starts nothing if one cannot. Each session repeats the check on the machine it runs on, so
  a batch job with a missing token fails in seconds.
- The agent runs with stdin closed and permission prompts denied rather than asked. It runs with
  `--dangerously-skip-permissions` by default (override with `permission_args`); the transcript
  audit lists every path it touched outside its tree.
- If the agent exits early it is resumed. If it fails to authenticate or hits a usage limit, the
  session waits with growing pauses and retries (`blocked: auth` / `blocked: rate-limit` in
  `status`). If neither the agent nor a training run shows life for `stall_minutes`, the agent is
  restarted.
- At the deadline plus a short grace the session is stopped regardless. The supervisor then
  records token usage, captures the transcript, checks the fixed files against the `scaffold`
  tag, and commits. `status` flags a session whose fixed files changed.

### Where sessions run

**`backend = "local"`**: a shared machine. `max_concurrent` sessions run at a time. The time
budget is wall clock, so two trainings sharing one GPU would not be comparable; with
`gpu = "exclusive"` (the default) training runs take turns on a lock while the agents think in
parallel, and the budget clock starts when a run's turn does. `gpu = "shared"` lets them overlap.
`cpus_per_session` pins each session to its own cores.

**`backend = "slurm"`**: one `sbatch` job per session, options from `[compute.slurm]`. Run
`create` and `launch` on a login node, with the key or token exported in that shell (jobs inherit
the environment).

`pixi.toml` declares a CUDA 12 driver so that linux-64 gets the GPU build of PyTorch, and pixi
refuses to run at all on a machine without one, such as a CPU-only login node:
`unsupported-platform ... Unsatisfied requirements: __cuda`. There, export
`CONDA_OVERRIDE_CUDA=12.0` before `pixi run study ...`. The variable is inherited by the batch
jobs, where it is harmless on GPU nodes. Before a first real run, check with a short session that compute nodes can see
`claude`, `pixi`, `git-lfs` and the proxy.

## How scoring works

The validator returns a dict of named metrics for each model file, and that dict is the single
source of truth for what the metrics are. Which rows are held out is `contract.split()`; the
example holds out whole groups, so no row of a test group is seen in training, and a study's
contract should do the same whenever its rows are not independent.

## Token cost and transcripts

Two things are recorded about the session itself, both committed into the tree:

- `results/usage-<tag>.jsonl` — appended cumulative per-model token totals for the session (take
  the latest snapshot per model; do not sum). `results/usage-by-exp-<tag>.jsonl` — rewritten each
  run, one line per experiment per model, covering only that experiment's window, so these lines
  _do_ sum. Attribution is retrospective, from the `ended_at` stamps the agent already logs, so
  nothing has to happen during the experiment loop. Both files also carry
  `context_tokens_last` / `context_tokens_max` — how full the context window was when each
  experiment finished, and its peak during that experiment. These are occupancy readings rather
  than costs, so they are neither summed nor accumulated, and a sharp drop between consecutive
  experiments is auto-compaction resetting the window. Subagents are counted in the token totals
  but excluded from the context figures: each runs in a window of its own, so folding them in
  would report a peak that never happened.
- `results/transcript-<tag>/` — the raw Claude Code transcripts, verbatim, plus
  `results/transcript-audit-<tag>.md` summarizing tool calls, every operator prompt, and every
  path touched outside the tree.

Transcripts are stored through **git-LFS** (`.gitattributes` declares the filter;
`tools/new_tree.sh` runs `git lfs install --local` in every tree it creates.
Three consequences worth knowing up front:

- The checked-out file is the real transcript, but `git show <rev>:results/transcript-…` prints
  the LFS pointer instead. Use `git cat-file --filters <rev>:<path>` to read a historical version,
  or just read the working-tree copy.
- A tree with no remote keeps its LFS objects in its own `.git/lfs/objects` — fully local and
  fully committed. Pushing such a tree later needs an LFS-capable remote.
- A committed transcript is readable by a _later_ session in the same tree, the same way
  `learnings.md` already carries across sessions there.

## Adapting it

Everything specific to a problem lives in four files. A study replaces them in its overlay rather
than forking the template, so it can move to a new template release by changing a tag:

1. **`contract.py`** — the target, the inputs a model receives (`INPUT_COLUMNS`,
   `build_inputs()`), how a dataset is read (`load()`), which rows are held out (`split()`), and
   `REFERENCE_DATASET` (what a tree with no `session.toml` trains on). The harness, the
   validator's loader and the session machinery read only these names.
2. **`validator/metrics.py`** — `score_predictions(test_df, predicted)` returns the metrics, and
   `checks()` any that need the model itself. Everything downstream follows from the keys they
   return.
3. **`domain.md`** — describe the problem; the constraints (what the model will and won't have
   available in deployment, and what it must not do to the data); and what counts as better.
4. **`train.py`** — a working baseline for your problem. Keep it simple; it is a starting point
   the agent will replace, not a finished model. Fit something in `train_one(dataset_id)` and
   save it as ONNX. The agent is free to restructure the whole file.

Replace `tools/test_contract.py` with tests of the new contract and metrics; the template's
other tests, `tools/test_validator.py` included, do not depend on the problem.

The time budget is in `harness.py`. `program.md` is domain-agnostic and should not need editing.

## Development

```bash
pixi run check    # mypy, ruff, dprint, unit tests
pixi run test     # unit tests only
pixi run fix      # apply formatting
```

# Acknowledgments

This software is built on the "autoresearch" software by github user karpathy available here [link](https://github.com/karpathy/autoresearch) and distributed under the MIT license.

# Metadata

NLR Software Record # SWR 26-089.
