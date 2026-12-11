"""Run one unattended session in this tree, start to finish.

    pixi run python tools/run_session.py [--tree-dir DIR] [--preflight-only]

This is what a launcher starts, once per tree: directly on a shared machine,
or as the body of a batch job. It needs no terminal and never waits for one.

What it does, in order:

1. **Preflight.** Proves the agent configured in `session.toml` can answer
   with the credentials in this environment. If not, it stops here with the
   reason, so a session that cannot log in fails in seconds on the machine it
   would have run on rather than sitting idle.
2. **Start the agent** with `templates/kickoff-prompt.md`, its output going to
   `session.log`.
3. **Keep it going.** If the agent exits before the session is complete, it
   is resumed with `templates/resume-prompt.md`. If it fails to authenticate
   or runs out of quota, the supervisor waits, with growing pauses, and tries
   again. If neither the agent nor a training run shows any sign of life for
   `stall_minutes`, the agent is killed and resumed.
4. **Stop it** at the deadline (`max_hours` after the start) plus a grace
   period, whether or not it stopped itself.
5. **Close the session**: record token usage, capture the transcript, check
   that the fixed files are unchanged since the scaffold, and commit.

The session is complete when the agent creates `.session/done`, when the
experiment log holds `max_experiments` experiments, or at the deadline.

State for whoever is watching is in `.session/state.json` (not committed).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import runners  # noqa: E402
from token_usage import project_dir_for  # noqa: E402

STATE_DIR = Path(".session")
LOG_FILE = Path("session.log")

# Files a session must leave as the scaffold made them.
FIXED_PATHS = (
    "harness.py",
    "contract.py",
    "validator",
    "domain.md",
    "program.md",
    "session.toml",
    "tools",
    "templates",
)
SCAFFOLD_REF = "scaffold"

POLL_SECONDS = 10
# After the deadline the agent still has to finish what it is recording.
DEADLINE_GRACE = timedelta(minutes=20)
KILL_GRACE_SECONDS = 15
BACKOFF_START_SECONDS = 60
BACKOFF_MAX_SECONDS = 30 * 60
# Consecutive authentication failures before the session gives up. A rate
# limit is waited out for as long as the deadline allows; a bad login is not
# going to fix itself.
MAX_AUTH_FAILURES = 5

DEFAULTS: dict[str, Any] = {
    "max_experiments": 50,
    "max_hours": 8.0,
    "stall_minutes": 30,
    "max_relaunches": 50,
}

CPUS_ENV = "AUTORESEARCH_CPUS"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_cpus(spec: str) -> set[int]:
    """`"0-7"` or `"0,2,4-6"` -> the set of CPU ids."""
    cpus: set[int] = set()
    for part in spec.split(","):
        low, _, high = part.strip().partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


class Session:
    def __init__(self, tree: Path) -> None:
        self.tree = tree
        with (tree / "session.toml").open("rb") as handle:
            self.config = tomllib.load(handle)
        self.tag: str = self.config["tag"]
        self.agent = runners.Agent.from_table(self.config.get("agent", {}))
        self.state_dir = tree / STATE_DIR
        self.state_file = self.state_dir / "state.json"
        self.state: dict[str, Any] = {}
        self.stopping = False
        self.child: subprocess.Popen[bytes] | None = None

    def setting(self, name: str) -> Any:
        return self.config.get(name, DEFAULTS[name])

    # -- state ---------------------------------------------------------------

    def save(self, **changes: Any) -> None:
        self.state.update(changes)
        self.state["updated_at"] = stamp(utc_now())
        self.state["experiments"] = self.experiments()
        temporary = self.state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2) + "\n")
        temporary.replace(self.state_file)

    def experiments(self) -> int:
        """Experiments logged so far, not counting the exp0 baseline."""
        log = self.tree / "results" / f"experiments-{self.tag}.jsonl"
        if not log.exists():
            return 0
        count = 0
        for line in log.read_text().splitlines():
            try:
                count += int(json.loads(line).get("exp", 0)) >= 1
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        return count

    def complete(self) -> bool:
        return (
            (self.state_dir / "done").exists()
            or self.experiments() >= int(self.setting("max_experiments"))
            or utc_now() >= self.deadline
        )

    # -- the agent -----------------------------------------------------------

    def prompt(self, resume: bool) -> str:
        name = "resume-prompt.md" if resume else "kickoff-prompt.md"
        text = (self.tree / "templates" / name).read_text()
        return text.format(tag=self.tag, deadline=stamp(self.deadline))

    def has_conversation(self) -> bool:
        """Whether the agent has a transcript for this tree to continue from."""
        project_dir = project_dir_for(self.tree)
        return project_dir.is_dir() and any(project_dir.glob("*.jsonl"))

    def last_activity(self) -> float:
        """The latest sign of life from the agent or from a training run."""
        candidates = (
            self.tree / LOG_FILE,
            self.tree / "run.log",
            self.state_dir / "heartbeat",
            self.tree / ".git" / "index",
        )
        return max((p.stat().st_mtime for p in candidates if p.exists()), default=0.0)

    def kill_child(self) -> None:
        child = self.child
        if child is None or child.poll() is not None:
            return
        # The agent leads its own process group, so this reaches whatever it
        # started as well, a training run included.
        for sig, wait in ((signal.SIGTERM, KILL_GRACE_SECONDS), (signal.SIGKILL, None)):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                return
            try:
                child.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def run_agent(self, launch: int) -> tuple[int, str]:
        """One agent invocation. Returns (exit status, why it ended)."""
        resume = launch > 0 or self.experiments() > 0
        invocation = runners.build(
            self.agent,
            self.prompt(resume),
            resume=resume and self.has_conversation(),
            base_env=self.child_env(),
        )
        stall_seconds = float(self.setting("stall_minutes")) * 60
        with (self.tree / LOG_FILE).open("ab") as log:
            self.child = subprocess.Popen(
                invocation.argv,
                cwd=self.tree,
                env=invocation.env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            started = time.time()
            self.save(state="running", agent_pid=self.child.pid, launches=launch + 1)
            reason = "exit"
            while self.child.poll() is None:
                time.sleep(POLL_SECONDS)
                if self.stopping:
                    reason = "stopped"
                elif utc_now() >= self.deadline + DEADLINE_GRACE:
                    reason = "deadline"
                elif time.time() - max(self.last_activity(), started) > stall_seconds:
                    reason = "stall"
                else:
                    self.save()
                    continue
                self.kill_child()
            return self.child.returncode, reason

    def child_env(self) -> dict[str, str]:
        env = dict(os.environ)
        cpus = env.get(CPUS_ENV)
        if cpus:
            count = str(len(parse_cpus(cpus)))
            for variable in THREAD_VARIABLES:
                env[variable] = count
        return env

    def log_tail(self, size: int = 4000) -> str:
        log = self.tree / LOG_FILE
        if not log.exists():
            return ""
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - size))
            return handle.read().decode(errors="replace")

    # -- closing -------------------------------------------------------------

    def git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=self.tree, capture_output=True, text=True, check=False
        )

    def integrity(self) -> dict[str, Any]:
        """Which fixed files differ from the scaffold, committed or not."""
        base = SCAFFOLD_REF
        if self.git("rev-parse", "--verify", "--quiet", base).returncode != 0:
            base = self.git("rev-list", "--max-parents=0", "HEAD").stdout.split()[0]
        changed = self.git(
            "diff", "--name-only", base, "--", *FIXED_PATHS
        ).stdout.split()
        return {"against": base, "ok": not changed, "changed": changed}

    def close(self) -> None:
        for tool in ("token_usage.py", "capture_transcript.py"):
            subprocess.run(
                [sys.executable, f"tools/{tool}", "--tag", self.tag],
                cwd=self.tree,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        self.git("add", "results")
        if self.git("diff", "--cached", "--quiet").returncode != 0:
            self.git(
                "commit", "-q", "-m", "capture usage and transcripts at session end"
            )
        dirty = self.git("status", "--porcelain").stdout.strip()
        self.save(integrity=self.integrity(), uncommitted=dirty.splitlines())

    # -- the session ---------------------------------------------------------

    def run(self) -> int:
        self.state_dir.mkdir(exist_ok=True)
        if self.state_file.exists():
            try:
                self.state = json.loads(self.state_file.read_text())
            except json.JSONDecodeError:
                self.state = {}
        # A restarted supervisor keeps the original clock: the limit is on the
        # session, not on one attempt at it.
        started = self.state.get("started_at") or stamp(utc_now())
        begun = datetime.strptime(started, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        self.deadline = begun + timedelta(hours=float(self.setting("max_hours")))
        (self.state_dir / "deadline").write_text(stamp(self.deadline) + "\n")
        self.save(
            state="preflight",
            tag=self.tag,
            pid=os.getpid(),
            host=socket.gethostname(),
            started_at=started,
            deadline=stamp(self.deadline),
            runner=self.agent.runner,
            auth=self.agent.auth,
            model=self.agent.model,
            blocked=None,
        )

        problem = runners.preflight(self.agent)
        if problem:
            print(f"[run_session] preflight failed: {problem}", file=sys.stderr)
            self.save(state="failed", reason=f"preflight: {problem}")
            return 2

        launch = int(self.state.get("launches", 0))
        relaunches = 0
        failures = 0
        outcome = "done"
        while not self.complete():
            status, reason = self.run_agent(launch)
            launch += 1
            if reason == "stopped":
                outcome = "stopped"
                break
            if reason == "deadline" or self.complete():
                break

            kind = runners.classify_failure(self.log_tail()) if status != 0 else None
            if kind:
                failures += 1
                if kind == "auth" and failures >= MAX_AUTH_FAILURES:
                    outcome = "failed"
                    self.save(reason="authentication kept failing")
                    break
                pause = min(
                    BACKOFF_START_SECONDS * 2 ** (failures - 1), BACKOFF_MAX_SECONDS
                )
                self.save(state="blocked", blocked=kind, last_exit=status)
                self.sleep(pause)
                self.state["blocked"] = None
                continue

            failures = 0
            relaunches += 1
            self.save(last_exit=status, last_end=reason, relaunches=relaunches)
            if relaunches > int(self.setting("max_relaunches")):
                outcome = "failed"
                self.save(reason="relaunch limit reached without finishing")
                break
            # An agent that dies at once every time must not spin.
            self.sleep(POLL_SECONDS)

        self.save(state="closing")
        self.close()
        self.save(state=outcome, ended_at=stamp(utc_now()), agent_pid=None)
        return 0 if outcome == "done" else 1

    def sleep(self, seconds: float) -> None:
        until = time.time() + seconds
        while time.time() < until and not self.stopping and utc_now() < self.deadline:
            time.sleep(min(POLL_SECONDS, max(0.0, until - time.time())))

    def stop(self, *_: Any) -> None:
        self.stopping = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tree-dir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Check the agent can run with this environment, then exit.",
    )
    args = parser.parse_args(argv)
    tree = args.tree_dir.resolve()
    os.chdir(tree)

    cpus = os.environ.get(CPUS_ENV)
    if cpus and hasattr(os, "sched_setaffinity"):
        # Inherited by the agent and by every training run it starts.
        os.sched_setaffinity(0, parse_cpus(cpus))

    session = Session(tree)
    if args.preflight_only:
        problem = runners.preflight(session.agent)
        print(problem or "ok")
        return 2 if problem else 0

    signal.signal(signal.SIGTERM, session.stop)
    signal.signal(signal.SIGINT, session.stop)
    return session.run()


if __name__ == "__main__":
    sys.exit(main())
