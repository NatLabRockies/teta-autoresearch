"""A scripted agent, for testing the machinery without a model (`runner = "fake"`).

It walks the loop in `program.md` mechanically: a baseline, then experiments
that each nudge one hyperparameter in `train.py`, with the commits and results
rows the protocol asks for. Each invocation picks up where the results files
say the last one stopped, so it also exercises the supervisor's relaunch path:
set `FAKE_AGENT_PER_RUN=1` and it exits after every experiment.

It proposes nothing worth reading. What it shows is that a tree, the harness,
the validator and the supervisor fit together.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_line(log: str, prefix: str) -> dict | None:
    for line in log.splitlines():
        if line.startswith(prefix):
            return json.loads(line.removeprefix(prefix))
    return None


def main() -> int:
    with open("session.toml", "rb") as handle:
        session = tomllib.load(handle)
    tag = session["tag"]
    limit = int(session.get("max_experiments", 2))
    per_run = int(os.environ.get("FAKE_AGENT_PER_RUN", "1000"))

    tsv = Path(f"results/results-{tag}.tsv")
    jsonl = Path(f"results/experiments-{tag}.jsonl")
    records = (
        [json.loads(x) for x in jsonl.read_text().splitlines()]
        if jsonl.exists()
        else []
    )
    train = Path("train.py")

    for _ in range(per_run):
        exp = len(records)
        if exp > limit:
            break
        keeps = [r for r in records if r["status"] == "keep"]
        best = keeps[-1] if keeps else None

        if exp == 0:
            description = "baseline"
            git("commit", "--allow-empty", "-q", "-m", "exp0: baseline")
        else:
            description = f"n_estimators -> {20 + exp}"
            source = train.read_text()
            train.write_text(
                re.sub(r'"n_estimators": \d+', f'"n_estimators": {20 + exp}', source)
            )
            git("commit", "-q", "-am", f"exp{exp}: {description}")
        commit = git("rev-parse", "--short=7", "HEAD")

        started = now()
        with open("run.log", "w") as log_file:
            subprocess.run(
                [sys.executable, "train.py"],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        ended = now()
        log = Path("run.log").read_text()
        metrics = parse_line(log, "metrics: ")
        meta = parse_line(log, "meta: ") or {}

        if metrics is None:
            status = "crash"
        elif best is None or all(metrics[k] < best["metrics"][k] for k in metrics):
            status = "keep"
        else:
            status = "discard"

        record = {
            "exp": exp,
            "commit": commit,
            "parent_best": best["commit"] if best else commit,
            "status": status,
            "started_at": started,
            "ended_at": ended,
            "model_family": meta.get("model_family"),
            "features": meta.get("features"),
            "metrics": metrics or {},
            "by_dataset": parse_line(log, "by_dataset: "),
            "description": description,
            "hypothesis": "scripted",
            "observation": "scripted",
            "reasoning": "scripted",
            "tags": ["fake"],
        }
        records.append(record)

        if not tsv.exists():
            names = list(metrics or {})
            header = [
                "commit",
                "model_family",
                *names,
                "status",
                "features",
                "description",
            ]
            tsv.write_text("\t".join(header) + "\n")
        names = tsv.read_text().splitlines()[0].split("\t")[2:-3]
        row = [
            commit,
            meta.get("model_family", "-"),
            *(f"{(metrics or {}).get(name, 0.0):.6f}" for name in names),
            status,
            ",".join(meta.get("features", [])) or "-",
            description,
        ]
        with tsv.open("a") as handle:
            handle.write("\t".join(row) + "\n")
        with jsonl.open("a") as handle:
            handle.write(json.dumps(record) + "\n")

        if status == "keep":
            git("add", "results")
            git("commit", "-q", "-m", f"log exp{exp}: {status}")
        else:
            assert best is not None
            git("checkout", best["commit"], "--", "train.py")
            git("add", "results", "train.py")
            git("commit", "-q", "-m", f"revert exp{exp}: {status}")

    if len(records) > limit:
        Path(".session").mkdir(exist_ok=True)
        Path(".session/done").touch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
