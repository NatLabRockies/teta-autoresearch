"""Where sessions run: this machine, or a Slurm cluster.

Both backends start the same thing in each tree, `tools/run_session.py`, which
does everything else. What differs is who decides when it starts.

**local** — a shared machine. A detached supervisor process runs at most
`max_concurrent` sessions at a time and starts the next as one ends. With
`gpu = "exclusive"` (the default) the sessions share a lock file, and the
harness makes training runs take turns on it, so each still gets the whole
machine for its time budget while the agents think in parallel. `gpu =
"shared"` lets trainings overlap; results are then only comparable if the
models are small enough not to contend. `cpus_per_session` pins each session
to its own block of cores.

**slurm** — one batch job per session, each on its own allocation, so there
is nothing to share and no lock. Job options come from `[compute.slurm]`. The
job inherits the submitting shell's environment, which is how the API key or
token reaches it.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from study.manifest import ManifestError, SessionSpec, Study

RUN_SESSION = ("pixi", "run", "python", "tools/run_session.py")

# States run_session.py leaves a session in once it is over.
FINISHED = ("done", "failed", "stopped")


def read_state(spec: SessionSpec) -> dict[str, Any]:
    state_file = spec.tree / ".session" / "state.json"
    try:
        return json.loads(state_file.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def launchable(spec: SessionSpec) -> str | None:
    """Why a session should not be started now, or None if it should."""
    if not spec.tree.is_dir():
        return "no tree; run `create` first"
    state = read_state(spec)
    if state.get("state") == "done":
        return "already done"
    if state.get("slurm_job") and state.get("state") not in FINISHED:
        return f"already submitted as job {state['slurm_job']}"
    if state.get("state") not in (None, *FINISHED) and pid_alive(state.get("pid")):
        return f"already running (pid {state['pid']})"
    return None


# ---------------------------------------------------------------------------
# local
# ---------------------------------------------------------------------------


def local_env(study: Study, slot: int) -> dict[str, str]:
    """The environment for the session in a given concurrency slot."""
    # `pixi run study` exports this template's project; a session must
    # resolve its own tree's instead.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PIXI_PROJECT_", "PIXI_ENVIRONMENT_"))
    }
    compute = study.compute
    gpu = compute.get("gpu", "exclusive")
    if gpu == "exclusive":
        env["AUTORESEARCH_GPU_LOCK"] = str(study.state_dir / "train.lock")
    elif gpu != "shared":
        raise ManifestError(f"[compute] gpu must be 'exclusive' or 'shared': {gpu!r}")
    cpus = compute.get("cpus_per_session")
    if cpus:
        first = slot * int(cpus)
        env["AUTORESEARCH_CPUS"] = f"{first}-{first + int(cpus) - 1}"
    return env


def local_launch(study: Study, names: Sequence[str]) -> int:
    """Start the detached supervisor for these sessions. Returns its pid."""
    study.state_dir.mkdir(parents=True, exist_ok=True)
    pid_file = study.state_dir / "supervisor.pid"
    if pid_file.exists() and pid_alive(int(pid_file.read_text().strip() or 0)):
        raise ManifestError(
            f"a supervisor is already running for this study (pid "
            f"{pid_file.read_text().strip()}); `stop` it first"
        )
    log = (study.state_dir / "supervisor.log").open("ab")
    process = subprocess.Popen(
        [sys.executable, "-m", "study.cli", "supervise", str(study.path), *names],
        cwd=Path(__file__).resolve().parent.parent,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pid_file.write_text(f"{process.pid}\n")
    return process.pid


def local_supervise(study: Study, names: Sequence[str]) -> int:
    """Run sessions `max_concurrent` at a time until all have ended."""
    limit = int(study.compute.get("max_concurrent", 1))
    queue = [study.session(name) for name in names]
    running: dict[int, tuple[SessionSpec, subprocess.Popen[bytes]]] = {}
    stopping = False
    signalled = False

    def stop(*_: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def say(text: str) -> None:
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}", flush=True)

    while queue or running:
        if stopping and not signalled:
            signalled = True
            queue.clear()
            for spec, process in running.values():
                say(f"stopping {spec.name}")
                # Signal the session itself, not only the `pixi run` around
                # it: the session is what knows how to close cleanly.
                session_pid = read_state(spec).get("pid")
                if isinstance(session_pid, int) and pid_alive(session_pid):
                    os.kill(session_pid, signal.SIGTERM)
                else:
                    process.terminate()
        for slot in [s for s, (_, p) in running.items() if p.poll() is not None]:
            spec, process = running.pop(slot)
            say(f"{spec.name} ended (exit {process.returncode})")
        while queue and len(running) < limit and not stopping:
            spec = queue.pop(0)
            reason = launchable(spec)
            if reason:
                say(f"skipping {spec.name}: {reason}")
                continue
            slot = next(i for i in range(limit) if i not in running)
            (spec.tree / ".session").mkdir(exist_ok=True)
            # Not the agent's output (that is session.log): the supervisor's
            # own, which is where a failed preflight explains itself.
            out = (spec.tree / ".session" / "supervisor.log").open("ab")
            process = subprocess.Popen(
                RUN_SESSION,
                cwd=spec.tree,
                env=local_env(study, slot),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
            running[slot] = (spec, process)
            say(f"started {spec.name} in slot {slot} (pid {process.pid})")
        time.sleep(2)

    say("all sessions ended")
    (study.state_dir / "supervisor.pid").unlink(missing_ok=True)
    return 0


def local_stop(study: Study) -> str:
    pid_file = study.state_dir / "supervisor.pid"
    if not pid_file.exists():
        return "no supervisor is running"
    pid = int(pid_file.read_text().strip())
    if not pid_alive(pid):
        pid_file.unlink()
        return "the supervisor had already exited"
    # The supervisor passes this on to each session, which stops its agent,
    # records usage and transcripts, and commits before exiting.
    os.kill(pid, signal.SIGTERM)
    return f"asked supervisor {pid} to stop; sessions are closing"


# ---------------------------------------------------------------------------
# slurm
# ---------------------------------------------------------------------------


def slurm_script(study: Study, spec: SessionSpec) -> str:
    options = study.compute.get("slurm", {})
    if not options.get("account"):
        raise ManifestError("[compute.slurm] needs account")
    hours = float(spec.limits.get("max_hours", 8.0))
    # The session's own deadline, its grace period, and room to close.
    default_time = f"{math.ceil(hours + 1.0):02d}:00:00"
    directives = [
        f"--job-name=ar-{spec.name}",
        f"--account={options['account']}",
        f"--time={options.get('time', default_time)}",
        f"--output={spec.tree}/.session/slurm-%j.out",
    ]
    for key in ("partition", "gres", "cpus_per_task", "mem", "qos"):
        if key in options:
            directives.append(f"--{key.replace('_', '-')}={options[key]}")
    directives += list(options.get("extra", []))

    lines = [
        "#!/bin/bash",
        *(f"#SBATCH {d}" for d in directives),
        "",
        "set -euo pipefail",
    ]
    lines += list(options.get("setup", []))
    lines += [f"cd {shlex.quote(str(spec.tree))}", f"exec {' '.join(RUN_SESSION)}", ""]
    return "\n".join(lines)


def slurm_launch(study: Study, spec: SessionSpec) -> str:
    """Submit one session. Returns the job id."""
    if shutil.which("sbatch") is None:
        raise ManifestError("`sbatch` is not on PATH; is this a Slurm login node?")
    state_dir = spec.tree / ".session"
    state_dir.mkdir(exist_ok=True)
    script = state_dir / "job.sh"
    script.write_text(slurm_script(study, spec))
    done = subprocess.run(
        ["sbatch", "--parsable", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise ManifestError(f"sbatch failed for {spec.name}: {done.stderr.strip()}")
    job = done.stdout.strip().split(";")[0]
    state = read_state(spec)
    state.update(state="queued", slurm_job=job)
    (state_dir / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    return job


def slurm_stop(study: Study) -> str:
    jobs = []
    for spec in study.sessions:
        state = read_state(spec)
        if not state.get("slurm_job") or state.get("state") in FINISHED:
            continue
        jobs.append(str(state["slurm_job"]))
        if state.get("state") == "queued":
            # Never started, so no session is there to record that it stopped.
            state["state"] = "stopped"
            (spec.tree / ".session" / "state.json").write_text(
                json.dumps(state, indent=2) + "\n"
            )
    if not jobs:
        return "no jobs to cancel"
    # SIGTERM first, so each session can close and commit before it is killed.
    subprocess.run(["scancel", "--signal=TERM", "--full", *jobs], check=False)
    return f"sent TERM to jobs {', '.join(jobs)}; use `scancel` to force"
