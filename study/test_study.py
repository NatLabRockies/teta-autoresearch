"""Tests for the study manifest and backends."""

import os
import tempfile
import tomllib
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from study import backends
from study.manifest import ManifestError, default_suffix, load

MANIFEST = """
[study]
name = "fleet"
runs_dir = "runs"
data = "data"
overlay = "overlay"

[agent]
runner = "claude-code"
auth = "litellm"
base_url = "https://proxy.example"
api_key_env = "PROXY_KEY"
model = "big"

[limits]
max_experiments = 10
max_hours = 4

[compute]
backend = "slurm"
max_concurrent = 2
cpus_per_session = 8

[compute.slurm]
account = "acct"
partition = "gpu"
gres = "gpu:1"
setup = ["module load git-lfs"]

[[sessions]]
name = "bev"
fanout = true
datasets = ["2017_Chevy_Bolt", "2016_Nissan_Leaf"]

[[sessions]]
name = "shared"
datasets = ["2017_Chevy_Bolt", "2016_Nissan_Leaf"]
brief = 'one "recipe"'
max_hours = 12

[sessions.agent]
model = "bigger"
"""


class ManifestCase(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()

    def study(self, text: str = MANIFEST):  # type: ignore[no-untyped-def]
        path = self.root / "study.toml"
        path.write_text(text)
        return load(path, today=date(2026, 12, 11))


class ExpansionTests(ManifestCase):
    def test_fanout_is_one_session_per_dataset_and_plain_is_one_for_all(self) -> None:
        study = self.study()
        self.assertEqual(
            [(s.name, s.datasets) for s in study.sessions],
            [
                ("bev-2017-chevy-bolt", ("2017_Chevy_Bolt",)),
                ("bev-2016-nissan-leaf", ("2016_Nissan_Leaf",)),
                ("shared", ("2017_Chevy_Bolt", "2016_Nissan_Leaf")),
            ],
        )

    def test_tags_are_dated_and_trees_sit_under_runs_dir(self) -> None:
        shared = self.study().session("shared")
        self.assertEqual(shared.tag, "shared-dec11")
        self.assertEqual(shared.tree, self.root / "runs" / "shared")
        self.assertEqual(default_suffix(date(2026, 5, 8)), "may8")

    def test_a_session_overrides_the_study_defaults(self) -> None:
        study = self.study()
        self.assertEqual(study.session("shared").agent["model"], "bigger")
        self.assertEqual(study.session("shared").limits["max_hours"], 12)
        self.assertEqual(study.session("bev-2017-chevy-bolt").agent["model"], "big")
        self.assertEqual(study.session("bev-2017-chevy-bolt").limits["max_hours"], 4)

    def test_relative_paths_resolve_against_the_manifest(self) -> None:
        study = self.study()
        self.assertEqual(study.data, self.root / "data")
        self.assertEqual(study.overlay, self.root / "overlay")

    def test_duplicate_session_names_are_refused(self) -> None:
        clash = MANIFEST + '\n[[sessions]]\nname = "shared"\ndatasets = ["x"]\n'
        with self.assertRaisesRegex(ManifestError, "duplicate"):
            self.study(clash)

    def test_a_misspelled_limit_is_refused(self) -> None:
        with self.assertRaisesRegex(ManifestError, "max_hour"):
            self.study(MANIFEST.replace("max_hours = 4", "max_hour = 4"))


class SessionFileTests(ManifestCase):
    def test_the_session_file_round_trips_through_toml(self) -> None:
        spec = self.study().session("shared")
        parsed = tomllib.loads(spec.session_toml())
        self.assertEqual(parsed["tag"], "shared-dec11")
        self.assertEqual(parsed["datasets"], ["2017_Chevy_Bolt", "2016_Nissan_Leaf"])
        self.assertIs(parsed["unattended"], True)
        self.assertEqual(parsed["max_hours"], 12)
        self.assertEqual(parsed["brief"], 'one "recipe"')
        self.assertEqual(parsed["agent"]["model"], "bigger")

    def test_it_names_the_key_variable_but_never_holds_a_secret(self) -> None:
        with mock.patch.dict(os.environ, {"PROXY_KEY": "sk-secret"}):
            text = self.study().session("shared").session_toml()
        self.assertIn("PROXY_KEY", text)
        self.assertNotIn("sk-secret", text)


class BackendTests(ManifestCase):
    def test_slurm_script_runs_the_session_in_its_tree(self) -> None:
        study = self.study()
        script = backends.slurm_script(study, study.session("shared"))
        self.assertIn("#SBATCH --account=acct", script)
        self.assertIn("#SBATCH --partition=gpu", script)
        self.assertIn("#SBATCH --gres=gpu:1", script)
        # max_hours 12, plus room for the grace period and closing.
        self.assertIn("#SBATCH --time=13:00:00", script)
        self.assertIn("module load git-lfs", script)
        self.assertIn(f"cd {study.session('shared').tree}", script)
        self.assertTrue(
            script.rstrip().endswith("exec pixi run python tools/run_session.py")
        )

    def test_slurm_needs_an_account(self) -> None:
        study = self.study(MANIFEST.replace('account = "acct"\n', ""))
        with self.assertRaisesRegex(ManifestError, "account"):
            backends.slurm_script(study, study.session("shared"))

    def test_local_sessions_share_a_lock_and_get_their_own_cores(self) -> None:
        study = self.study()
        first, second = backends.local_env(study, 0), backends.local_env(study, 1)
        self.assertEqual(
            first["AUTORESEARCH_GPU_LOCK"], second["AUTORESEARCH_GPU_LOCK"]
        )
        self.assertEqual(first["AUTORESEARCH_CPUS"], "0-7")
        self.assertEqual(second["AUTORESEARCH_CPUS"], "8-15")

    def test_shared_gpu_sets_no_lock(self) -> None:
        study = self.study(
            MANIFEST.replace("max_concurrent = 2", 'max_concurrent = 2\ngpu = "shared"')
        )
        self.assertNotIn("AUTORESEARCH_GPU_LOCK", backends.local_env(study, 0))

    def test_a_session_without_a_tree_is_not_launchable(self) -> None:
        self.assertIn(
            "create", backends.launchable(self.study().session("shared")) or ""
        )


if __name__ == "__main__":
    unittest.main()
