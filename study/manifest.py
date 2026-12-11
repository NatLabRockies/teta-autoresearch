"""Read a study manifest and expand it into sessions.

A study is one question and the sessions run to answer it. The manifest
(`study.toml`, see `study/example-study.toml`) says which sessions exist, what
each trains on, which agent runs them, and where they run.

    [[sessions]]
    name = "all-bev"
    datasets = ["2017_Chevy_Bolt", "2016_Nissan_Leaf"]

is one session whose every experiment is trained and scored on both datasets:
it looks for one recipe that works across them. Adding `fanout = true` makes
it one session per dataset instead, each free to find its own model. A study
can hold both kinds side by side.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

LIMIT_KEYS = ("max_experiments", "max_hours", "stall_minutes", "max_relaunches")


class ManifestError(Exception):
    """The manifest cannot be used as written."""


@dataclass(frozen=True)
class SessionSpec:
    name: str
    tag: str
    tree: Path
    datasets: tuple[str, ...]
    brief: str
    agent: dict[str, Any]
    limits: dict[str, Any]

    def session_toml(self) -> str:
        """The `session.toml` written into this session's tree."""
        lines = [
            f"tag = {_toml(self.tag)}",
            f"datasets = {_toml(list(self.datasets))}",
            "unattended = true",
        ]
        lines += [f"{key} = {_toml(value)}" for key, value in self.limits.items()]
        if self.brief:
            lines.append(f"brief = {_toml(self.brief)}")
        lines += ["", "[agent]"]
        lines += [f"{key} = {_toml(value)}" for key, value in self.agent.items()]
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Study:
    path: Path
    name: str
    runs_dir: Path
    data: Path
    overlay: Path | None
    compute: dict[str, Any]
    sessions: tuple[SessionSpec, ...] = field(default_factory=tuple)

    @property
    def state_dir(self) -> Path:
        return self.runs_dir / ".study"

    def session(self, name: str) -> SessionSpec:
        for spec in self.sessions:
            if spec.name == name:
                return spec
        known = ", ".join(s.name for s in self.sessions)
        raise ManifestError(f"no session named {name!r}; the study has: {known}")


def _toml(value: Any) -> str:
    """A TOML literal for the few value types a session file holds."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    raise ManifestError(f"cannot write {value!r} to a session file")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def default_suffix(today: date | None = None) -> str:
    """`dec11`: the dated half of a session tag such as `bolt-dec11`."""
    today = today or date.today()
    return today.strftime("%b").lower() + str(today.day)


def load(path: Path, today: date | None = None) -> Study:
    path = path.resolve()
    with path.open("rb") as handle:
        raw = tomllib.load(handle)

    study = raw.get("study", {})
    for key in ("name", "runs_dir", "data"):
        if not study.get(key):
            raise ManifestError(f"[study] needs {key}")

    def resolve(value: str) -> Path:
        candidate = Path(value).expanduser()
        return (
            candidate
            if candidate.is_absolute()
            else (path.parent / candidate).resolve()
        )

    runs_dir = resolve(study["runs_dir"])
    overlay = resolve(study["overlay"]) if study.get("overlay") else None
    suffix = study.get("tag_suffix") or default_suffix(today)

    base_agent = raw.get("agent", {})
    base_limits = raw.get("limits", {})
    unknown = sorted(set(base_limits) - set(LIMIT_KEYS))
    if unknown:
        raise ManifestError(f"unknown [limits] keys: {', '.join(unknown)}")

    sessions: list[SessionSpec] = []
    for entry in raw.get("sessions", []):
        if not entry.get("name") or not entry.get("datasets"):
            raise ManifestError("every [[sessions]] entry needs name and datasets")
        agent = {**base_agent, **entry.get("agent", {})}
        limits = {**base_limits, **{k: entry[k] for k in LIMIT_KEYS if k in entry}}
        groups = (
            [(f"{entry['name']}-{slug(d)}", (d,)) for d in entry["datasets"]]
            if entry.get("fanout")
            else [(entry["name"], tuple(entry["datasets"]))]
        )
        for name, datasets in groups:
            sessions.append(
                SessionSpec(
                    name=name,
                    tag=f"{name}-{suffix}",
                    tree=runs_dir / name,
                    datasets=datasets,
                    brief=entry.get("brief", ""),
                    agent=agent,
                    limits=limits,
                )
            )

    if not sessions:
        raise ManifestError("the manifest has no [[sessions]]")
    names = [s.name for s in sessions]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ManifestError(f"duplicate session names: {', '.join(duplicates)}")

    return Study(
        path=path,
        name=study["name"],
        runs_dir=runs_dir,
        data=resolve(study["data"]),
        overlay=overlay,
        compute=raw.get("compute", {}),
        sessions=tuple(sessions),
    )
