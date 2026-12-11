"""Agent runners: how an unattended session starts its agent.

A runner turns a session's `[agent]` table into a command line and an
environment. `run_session.py` owns everything around that: the working
directory, the log, relaunching, the deadline. Adding another agent CLI means
adding one function to `RUNNERS` here.

`claude-code` runs Claude Code headless (`claude -p`) and can authenticate in
two ways, chosen by `auth`:

- `litellm` — an Anthropic-compatible proxy. `base_url` is the proxy, and the
  key is read from the environment variable named by `api_key_env`.
- `subscription` — a Claude subscription. Uses the login stored on the
  machine, or, when `oauth_token_env` names an environment variable, the
  long-lived token from `claude setup-token` held in it. The token is the
  better choice on a cluster and for many sessions at once: it needs no
  browser, and no stored login is being refreshed by several processes.

Secrets are only ever read from the environment. The session file records the
*name* of the variable, never its value.

Nothing a runner starts may wait for a person: stdin is closed by the caller,
permission prompts are denied rather than asked, and `preflight()` proves the
credentials work before a session is started.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

PREFLIGHT_TIMEOUT_SECONDS = 120

# Anything that would redirect or re-authenticate the CLI. Each mode starts
# from an environment with all of them removed and adds back only its own, so
# a stray variable in the operator's shell cannot change who pays for a
# session or which model answers it.
_AUTH_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "CLAUDE_CODE_OAUTH_TOKEN",
)

# One experiment can run for (datasets x time budget) plus time spent waiting
# for a shared GPU, far past the CLI's default limit on a shell command.
_BASH_TIMEOUT_MS = str(6 * 60 * 60 * 1000)

# Unattended flags for `claude -p`:
#   --permission-prompts none   anything that would ask is denied, not awaited
#   --strict-mcp-config         no MCP servers from the operator's own setup
#   --setting-sources ...       no user-level settings, hooks or plugins, so a
#                               session does not depend on who launched it
_CLAUDE_UNATTENDED = (
    "--permission-prompts",
    "none",
    "--strict-mcp-config",
    "--setting-sources",
    "project,local",
)

DEFAULT_PERMISSION_ARGS = ("--dangerously-skip-permissions",)


class RunnerError(Exception):
    """The agent cannot be started as configured."""


@dataclass(frozen=True)
class Agent:
    """A session's `[agent]` table."""

    runner: str = "claude-code"
    auth: str = "subscription"
    model: str = ""
    small_model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    oauth_token_env: str = ""
    permission_args: tuple[str, ...] = DEFAULT_PERMISSION_ARGS
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_table(cls, table: Mapping[str, Any]) -> Agent:
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(table) - known)
        if unknown:
            raise RunnerError(f"unknown [agent] keys: {', '.join(unknown)}")
        values = dict(table)
        for key in ("permission_args", "extra_args"):
            if key in values:
                values[key] = tuple(values[key])
        agent = cls(**values)
        if agent.runner not in RUNNERS:
            raise RunnerError(
                f"unknown runner {agent.runner!r}; known: {', '.join(sorted(RUNNERS))}"
            )
        return agent


class Invocation(NamedTuple):
    argv: list[str]
    env: dict[str, str]


# ---------------------------------------------------------------------------
# claude-code
# ---------------------------------------------------------------------------


def claude_env(agent: Agent, base_env: Mapping[str, str]) -> dict[str, str]:
    """The environment for `claude`, with exactly one way to authenticate."""
    env = {k: v for k, v in base_env.items() if k not in _AUTH_VARIABLES}
    env["DISABLE_AUTOUPDATER"] = "1"
    env["BASH_DEFAULT_TIMEOUT_MS"] = _BASH_TIMEOUT_MS
    env["BASH_MAX_TIMEOUT_MS"] = _BASH_TIMEOUT_MS

    if agent.auth == "litellm":
        if not agent.base_url or not agent.api_key_env:
            raise RunnerError("auth = 'litellm' needs base_url and api_key_env")
        key = base_env.get(agent.api_key_env)
        if not key:
            raise RunnerError(f"${agent.api_key_env} is not set (the proxy API key)")
        if not agent.model:
            raise RunnerError("auth = 'litellm' needs model: a name the proxy serves")
        env["ANTHROPIC_BASE_URL"] = agent.base_url
        env["ANTHROPIC_AUTH_TOKEN"] = key
        # Only the proxy should be contacted.
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        # The CLI makes small background calls on a second model. Through a
        # proxy that name has to be one the proxy serves.
        small = agent.small_model or agent.model
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = small
        env["ANTHROPIC_SMALL_FAST_MODEL"] = small
    elif agent.auth == "subscription":
        if agent.oauth_token_env:
            token = base_env.get(agent.oauth_token_env)
            if not token:
                raise RunnerError(
                    f"${agent.oauth_token_env} is not set "
                    "(the token printed by `claude setup-token`)"
                )
            env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    else:
        raise RunnerError(f"auth must be 'litellm' or 'subscription': {agent.auth!r}")
    return env


def _claude_code(
    agent: Agent, prompt: str, resume: bool, base_env: Mapping[str, str]
) -> Invocation:
    argv = [
        "claude",
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",
        *_CLAUDE_UNATTENDED,
        *agent.permission_args,
        *agent.extra_args,
    ]
    if agent.model:
        argv += ["--model", agent.model]
    if resume:
        argv.append("--continue")
    return Invocation(argv, claude_env(agent, base_env))


def _proxy_probe(agent: Agent, key: str) -> str | None:
    """Ask the proxy for one token, directly. Returns the problem, if any.

    The CLI retries a rejected key about ten times with growing pauses before
    it gives up, which from outside looks like a hang. One plain request says
    in under a second whether the key and the model name are accepted.
    """
    request = urllib.request.Request(
        agent.base_url.rstrip("/") + "/v1/messages",
        data=json.dumps(
            {
                "model": agent.model,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "ok"}],
            }
        ).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "content-type": "application/json",
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60):
            return None
    except urllib.error.HTTPError as error:
        body = error.read().decode(errors="replace")[:400]
        if error.code in (401, 403):
            return f"{agent.base_url} rejected the key in ${agent.api_key_env}: {body}"
        return f"{agent.base_url} refused model {agent.model!r} ({error.code}): {body}"
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return f"cannot reach {agent.base_url}: {error}"


def _claude_preflight(agent: Agent, base_env: Mapping[str, str]) -> str | None:
    """Prove `claude` can answer with this configuration. Returns the problem."""
    if shutil.which("claude", path=base_env.get("PATH")) is None:
        return "`claude` is not on PATH"
    try:
        env = claude_env(agent, base_env)
    except RunnerError as error:
        return str(error)

    if agent.auth == "litellm":
        problem = _proxy_probe(agent, env["ANTHROPIC_AUTH_TOKEN"])
        if problem:
            return problem

    if agent.auth == "subscription":
        try:
            status = subprocess.run(
                ["claude", "auth", "status", "--json"],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=PREFLIGHT_TIMEOUT_SECONDS,
                check=False,
            )
            logged_in = bool(json.loads(status.stdout).get("loggedIn"))
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
            logged_in = False
        if not logged_in:
            how = (
                f"check the token in ${agent.oauth_token_env}"
                if agent.oauth_token_env
                else "run `claude auth login`, or set oauth_token_env to a "
                "variable holding a `claude setup-token` token"
            )
            return f"not logged in to a Claude subscription: {how}"

    argv = [
        "claude",
        "-p",
        "Reply with the single word: ok",
        "--output-format",
        "json",
        "--no-session-persistence",
        *_CLAUDE_UNATTENDED,
    ]
    if agent.model:
        argv += ["--model", agent.model]
    # A scratch directory: the probe must not show up in a tree's transcripts.
    with tempfile.TemporaryDirectory(prefix="autoresearch-preflight-") as scratch:
        try:
            probe = subprocess.run(
                argv,
                cwd=scratch,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=PREFLIGHT_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"no answer from the agent within {PREFLIGHT_TIMEOUT_SECONDS}s"
    output = (probe.stdout + probe.stderr).strip()
    is_error = False
    try:
        is_error = bool(json.loads(probe.stdout).get("is_error"))
    except (json.JSONDecodeError, AttributeError):
        pass
    if probe.returncode != 0 or is_error:
        kind = classify_failure(output) or "error"
        return f"test request failed ({kind}, exit {probe.returncode}): {output[-600:]}"
    return None


# ---------------------------------------------------------------------------
# fake
# ---------------------------------------------------------------------------


def _fake(
    agent: Agent, prompt: str, resume: bool, base_env: Mapping[str, str]
) -> Invocation:
    """A scripted stand-in that follows the protocol without a model.

    For testing the launcher, the supervisor and the harness end to end.
    """
    del agent, prompt, resume
    return Invocation([sys.executable, "tools/fake_agent.py"], dict(base_env))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

Runner = Callable[[Agent, str, bool, Mapping[str, str]], Invocation]
Preflight = Callable[[Agent, Mapping[str, str]], "str | None"]

RUNNERS: dict[str, Runner] = {"claude-code": _claude_code, "fake": _fake}
PREFLIGHTS: dict[str, Preflight] = {"claude-code": _claude_preflight}


def build(
    agent: Agent,
    prompt: str,
    *,
    resume: bool,
    base_env: Mapping[str, str] | None = None,
) -> Invocation:
    """The command and environment that start (or resume) the agent."""
    env = os.environ if base_env is None else base_env
    return RUNNERS[agent.runner](agent, prompt, resume, env)


def preflight(agent: Agent, base_env: Mapping[str, str] | None = None) -> str | None:
    """Check the agent can run unattended. Returns None, or what is wrong."""
    check = PREFLIGHTS.get(agent.runner)
    if check is None:
        return None
    return check(agent, os.environ if base_env is None else base_env)


_AUTH_MARKERS = (
    "invalid api key",
    "authentication",
    "unauthorized",
    "/login",
    "not logged in",
    "oauth token",
    "401",
    "403",
)
_RATE_MARKERS = (
    "rate limit",
    "rate_limit",
    "usage limit",
    "limit reached",
    "overloaded",
    "too many requests",
    "429",
    "529",
    "budget",
    "quota",
)


def classify_failure(text: str) -> str | None:
    """Name why an agent exit was not a normal stop: 'auth', 'rate-limit' or None.

    A session that cannot authenticate or has run out of quota must wait, not
    be restarted in a tight loop. This reads the end of the agent's output for
    the usual wording; anything unrecognized is treated as an ordinary exit.
    """
    lowered = text.lower()
    if any(marker in lowered for marker in _RATE_MARKERS):
        return "rate-limit"
    if any(marker in lowered for marker in _AUTH_MARKERS):
        return "auth"
    return None
