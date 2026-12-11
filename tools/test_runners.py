"""Tests for runners.py.

A runner decides which credentials an unattended agent uses and guarantees it
cannot wait for a person. Both are easy to get subtly wrong in a way that only
shows up as a session billed to the wrong place or one that never starts.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import runners  # noqa: E402
from runners import (  # noqa: E402
    Agent,
    RunnerError,
    build,
    classify_failure,
    claude_env,
)

LITELLM = Agent(
    auth="litellm",
    base_url="https://proxy.example",
    api_key_env="PROXY_KEY",
    model="big",
)


class ClaudeEnvTests(unittest.TestCase):
    def test_litellm_points_the_cli_at_the_proxy_with_the_named_key(self) -> None:
        env = claude_env(LITELLM, {"PROXY_KEY": "sk-1", "PATH": "/bin"})
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "https://proxy.example")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "sk-1")
        self.assertEqual(env["PATH"], "/bin")

    def test_litellm_background_model_is_one_the_proxy_serves(self) -> None:
        env = claude_env(LITELLM, {"PROXY_KEY": "sk-1"})
        self.assertEqual(env["ANTHROPIC_DEFAULT_HAIKU_MODEL"], "big")
        small = Agent(**{**LITELLM.__dict__, "small_model": "small"})
        self.assertEqual(
            claude_env(small, {"PROXY_KEY": "sk-1"})["ANTHROPIC_DEFAULT_HAIKU_MODEL"],
            "small",
        )

    def test_litellm_does_not_fall_back_to_other_credentials(self) -> None:
        env = claude_env(
            LITELLM,
            {
                "PROXY_KEY": "sk-1",
                "ANTHROPIC_API_KEY": "x",
                "CLAUDE_CODE_OAUTH_TOKEN": "y",
            },
        )
        self.assertNotIn("ANTHROPIC_API_KEY", env)
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", env)

    def test_litellm_without_its_key_is_refused(self) -> None:
        with self.assertRaisesRegex(RunnerError, "PROXY_KEY"):
            claude_env(LITELLM, {})

    def test_subscription_ignores_api_credentials_in_the_shell(self) -> None:
        # Any of these would silently take precedence over the subscription.
        env = claude_env(
            Agent(auth="subscription"),
            {
                "ANTHROPIC_API_KEY": "x",
                "ANTHROPIC_AUTH_TOKEN": "y",
                "ANTHROPIC_BASE_URL": "https://elsewhere",
            },
        )
        for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
            self.assertNotIn(name, env)

    def test_subscription_token_comes_from_the_named_variable(self) -> None:
        agent = Agent(auth="subscription", oauth_token_env="MY_TOKEN")
        env = claude_env(agent, {"MY_TOKEN": "tok"})
        self.assertEqual(env["CLAUDE_CODE_OAUTH_TOKEN"], "tok")
        with self.assertRaisesRegex(RunnerError, "MY_TOKEN"):
            claude_env(agent, {})

    def test_unknown_auth_is_refused(self) -> None:
        with self.assertRaises(RunnerError):
            claude_env(Agent(auth="magic"), {})


class BuildTests(unittest.TestCase):
    def test_the_agent_can_never_wait_for_a_prompt(self) -> None:
        argv = build(Agent(), "go", resume=False, base_env={}).argv
        self.assertEqual(argv[:3], ["claude", "-p", "go"])
        at = argv.index("--permission-prompts")
        self.assertEqual(argv[at + 1], "none")
        self.assertIn("--strict-mcp-config", argv)

    def test_resume_continues_the_conversation(self) -> None:
        self.assertNotIn(
            "--continue", build(Agent(), "go", resume=False, base_env={}).argv
        )
        self.assertIn("--continue", build(Agent(), "go", resume=True, base_env={}).argv)

    def test_model_and_permission_args_are_passed_through(self) -> None:
        agent = Agent(model="m", permission_args=("--permission-mode", "acceptEdits"))
        argv = build(agent, "go", resume=False, base_env={}).argv
        self.assertEqual(argv[argv.index("--model") + 1], "m")
        self.assertIn("acceptEdits", argv)
        self.assertNotIn("--dangerously-skip-permissions", argv)


class AgentTableTests(unittest.TestCase):
    def test_a_misspelled_key_is_an_error_not_a_default(self) -> None:
        with self.assertRaisesRegex(RunnerError, "modle"):
            Agent.from_table({"modle": "x"})

    def test_unknown_runner_is_refused(self) -> None:
        with self.assertRaisesRegex(RunnerError, "codex"):
            Agent.from_table({"runner": "codex"})

    def test_fake_runner_needs_no_preflight(self) -> None:
        self.assertIsNone(runners.preflight(Agent.from_table({"runner": "fake"}), {}))


class ClassifyFailureTests(unittest.TestCase):
    def test_wording_the_cli_and_proxy_actually_use(self) -> None:
        self.assertEqual(
            classify_failure("Invalid API key · Please run /login"), "auth"
        )
        self.assertEqual(
            classify_failure(
                '{"error":{"message":"Authentication Error","code":"401"}}'
            ),
            "auth",
        )
        self.assertEqual(classify_failure("Claude usage limit reached"), "rate-limit")
        self.assertEqual(classify_failure("429 Too Many Requests"), "rate-limit")

    def test_an_ordinary_exit_is_not_a_failure_kind(self) -> None:
        self.assertIsNone(
            classify_failure("Session complete. Final learnings committed.")
        )


if __name__ == "__main__":
    unittest.main()
