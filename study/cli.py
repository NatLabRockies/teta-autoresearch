"""Create, launch and watch the sessions of a study.

    pixi run study create  <study.toml>     make one tree per session
    pixi run study launch  <study.toml>     start them on the configured backend
    pixi run study status  <study.toml>     where each one is
    pixi run study stop    <study.toml>     stop them, letting each close cleanly

Run from the template. `launch` checks that each agent can answer with the
credentials in the current environment before anything starts, and starts
nothing if one cannot.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TEMPLATE_DIR / "tools"))

import runners  # noqa: E402

from study import backends  # noqa: E402
from study.manifest import ManifestError, SessionSpec, Study, load  # noqa: E402


def selected(study: Study, only: Sequence[str]) -> list[SessionSpec]:
    return [study.session(name) for name in only] if only else list(study.sessions)


def backend_of(study: Study) -> str:
    backend = study.compute.get("backend", "local")
    if backend not in ("local", "slurm"):
        raise ManifestError(
            f"[compute] backend must be 'local' or 'slurm': {backend!r}"
        )
    return backend


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------


def create(study: Study, args: argparse.Namespace) -> int:
    study.runs_dir.mkdir(parents=True, exist_ok=True)
    study.state_dir.mkdir(exist_ok=True)
    for spec in selected(study, args.only):
        if spec.tree.exists():
            print(f"{spec.name}: exists, left alone ({spec.tree})")
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".toml") as session_file:
            session_file.write(spec.session_toml())
            session_file.flush()
            command = [
                str(TEMPLATE_DIR / "tools" / "new_tree.sh"),
                str(spec.tree),
                "--data",
                str(study.data),
                "--session-file",
                session_file.name,
            ]
            if study.overlay:
                command += ["--overlay", str(study.overlay)]
            if args.allow_dirty:
                command.append("--allow-dirty")
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        print(f"{spec.name}: created ({', '.join(spec.datasets)})")
        missing = [
            d
            for d in spec.datasets
            if not (study.data / "processed" / f"{d}.parquet").exists()
        ]
        if missing:
            print(
                f"  WARNING: no data for {', '.join(missing)} under {study.data}/processed"
            )
        if not args.no_install:
            # Solve the environment now, one tree at a time, rather than in
            # every session at once when they launch.
            subprocess.run(["pixi", "install", "--quiet"], cwd=spec.tree, check=True)

    # What the study resolved to, for whoever imports the finished trees.
    resolved = [
        {
            "name": s.name,
            "dir": str(s.tree),
            "session": s.tag,
            "datasets": list(s.datasets),
        }
        for s in study.sessions
    ]
    (study.state_dir / "sessions.json").write_text(
        json.dumps(resolved, indent=2) + "\n"
    )
    return 0


# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------


def preflight(specs: Sequence[SessionSpec]) -> list[str]:
    """Check every distinct agent configuration once. Returns the problems."""
    problems = []
    checked: dict[str, str | None] = {}
    for spec in specs:
        key = json.dumps(spec.agent, sort_keys=True)
        if key not in checked:
            try:
                checked[key] = runners.preflight(runners.Agent.from_table(spec.agent))
            except runners.RunnerError as error:
                checked[key] = str(error)
        if checked[key]:
            problems.append(f"{spec.name}: {checked[key]}")
    return problems


def launch(study: Study, args: argparse.Namespace) -> int:
    backend = backend_of(study)
    specs = []
    for spec in selected(study, args.only):
        reason = backends.launchable(spec)
        if reason:
            print(f"{spec.name}: not launched, {reason}")
        else:
            specs.append(spec)
    if not specs:
        print("nothing to launch")
        return 1

    if args.dry_run:
        for slot, spec in enumerate(specs):
            print(f"# {spec.name} -> {spec.tree}")
            if backend == "slurm":
                print(backends.slurm_script(study, spec))
            else:
                env = backends.local_env(
                    study, slot % int(study.compute.get("max_concurrent", 1))
                )
                extra = {k: v for k, v in env.items() if k.startswith("AUTORESEARCH_")}
                print(
                    f"cd {spec.tree} && {' '.join(backends.RUN_SESSION)}  # env: {extra}"
                )
        return 0

    if not args.skip_preflight:
        problems = preflight(specs)
        if problems:
            print("preflight failed; nothing was launched:", file=sys.stderr)
            for problem in problems:
                print(f"  {problem}", file=sys.stderr)
            return 2
        print(f"preflight ok ({len(specs)} sessions)")

    if backend == "slurm":
        for spec in specs:
            print(f"{spec.name}: submitted as job {backends.slurm_launch(study, spec)}")
    else:
        pid = backends.local_launch(study, [s.name for s in specs])
        limit = study.compute.get("max_concurrent", 1)
        print(
            f"supervisor started (pid {pid}): {len(specs)} sessions, {limit} at a time"
        )
        print(f"  log: {study.state_dir / 'supervisor.log'}")
    return 0


# ---------------------------------------------------------------------------
# status / stop
# ---------------------------------------------------------------------------


def best_metrics(spec: SessionSpec) -> str:
    """The metrics of the latest `keep` row, which is the current best."""
    table = spec.tree / "results" / f"results-{spec.tag}.tsv"
    if not table.exists():
        return ""
    rows = [line.split("\t") for line in table.read_text().splitlines() if line.strip()]
    if len(rows) < 2:
        return ""
    header = rows[0]
    try:
        status_at = header.index("status")
    except ValueError:
        return ""
    keeps = [
        row for row in rows[1:] if len(row) > status_at and row[status_at] == "keep"
    ]
    if not keeps:
        return ""
    return " ".join(
        f"{name}={value}"
        for name, value in zip(header[2:status_at], keeps[-1][2:status_at])
    )


def describe(spec: SessionSpec) -> tuple[str, str, str, str]:
    if not spec.tree.is_dir():
        return (spec.name, "not created", "", "")
    state = backends.read_state(spec)
    label = state.get("state", "created")
    if label == "blocked":
        label = f"blocked: {state.get('blocked')}"
    elif label == "failed":
        label = f"failed: {state.get('reason', '')}"[:60]
    elif label not in (*backends.FINISHED, "created", "queued") and not state.get(
        "slurm_job"
    ):
        if not backends.pid_alive(state.get("pid")):
            label = f"dead (was {label})"
    integrity = state.get("integrity")
    if integrity and not integrity.get("ok"):
        label += " [fixed files changed]"
    limit = spec.limits.get("max_experiments", 50)
    return (
        spec.name,
        label,
        f"{state.get('experiments', 0)}/{limit}",
        best_metrics(spec),
    )


def status(study: Study, args: argparse.Namespace) -> int:
    rows = [("session", "state", "exps", "best")]
    rows += [describe(spec) for spec in selected(study, args.only)]
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)), row[3])
    return 0


def stop(study: Study, args: argparse.Namespace) -> int:
    del args
    print(
        backends.slurm_stop(study)
        if backend_of(study) == "slurm"
        else backends.local_stop(study)
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="study", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, summary: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=summary)
        sub.add_argument("manifest", type=Path, help="the study.toml")
        sub.add_argument(
            "--only", nargs="+", default=[], metavar="NAME", help="just these sessions"
        )
        return sub

    sub = command("create", "make one tree per session")
    sub.add_argument(
        "--no-install", action="store_true", help="skip `pixi install` in each tree"
    )
    sub.add_argument("--allow-dirty", action="store_true", help="passed to new_tree.sh")
    sub = command("launch", "start sessions on the configured backend")
    sub.add_argument("--dry-run", action="store_true", help="show what would start")
    sub.add_argument(
        "--skip-preflight", action="store_true", help="do not test the agent first"
    )
    command("status", "show where each session is")
    command("stop", "stop running sessions")
    # Internal: the detached process `launch` starts for the local backend.
    sub = commands.add_parser("supervise")
    sub.add_argument("manifest", type=Path)
    sub.add_argument("names", nargs="+")

    args = parser.parse_args(argv)
    try:
        study = load(args.manifest)
        if args.command == "supervise":
            return backends.local_supervise(study, args.names)
        handlers = {"create": create, "launch": launch, "status": status, "stop": stop}
        return handlers[args.command](study, args)
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
