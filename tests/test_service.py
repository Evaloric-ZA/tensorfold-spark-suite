import json
import tempfile
import unittest
from pathlib import Path

from tfspark_suite.catalog import load_catalog
from tfspark_suite.service import ServiceError, ServiceManager


class FakeRunner:
    def __init__(self, exit_code=0):
        self.exit_code = exit_code
        self.calls = []

    def __call__(self, argv, cwd=None, env=None, **kwargs):
        self.calls.append({"argv": list(argv), "cwd": cwd, "env": dict(env or {})})
        return self.exit_code


def make_project():
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    source = root / "sources" / "model-recipe"
    source.mkdir(parents=True)
    for name in ("start.sh", "start-tp2.sh", "stop.sh", "stop-tp2.sh"):
        script = source / name
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        script.chmod(0o755)
    catalog_data = {
        "schema_version": 1,
        "recipes": {
            "single": {
                "title": "Single",
                "source_id": "model-recipe",
                "ranks": 1,
                "topology": "single",
                "launch": {"start": "start.sh", "stop": "stop.sh"},
                "default_env": {"HOST": "127.0.0.1", "PORT": "8888", "MODEL_ID": "example/model"},
                "container": "example-single",
            },
            "tp2": {
                "title": "Two Sparks",
                "source_id": "model-recipe",
                "ranks": 2,
                "topology": "fabric-tp2",
                "launch": {"start": "start-tp2.sh", "stop": "stop-tp2.sh"},
                "required_env": ["WORKER"],
                "default_env": {"HOST": "127.0.0.1", "PORT": "8888", "TP": "2"},
            },
        },
    }
    (root / "recipes.json").write_text(json.dumps(catalog_data), encoding="utf-8")
    lock = {
        "schema_version": 1,
        "upstream": {"repo": "https://example/upstream.git", "ref": "a" * 40, "tag": "v1.0.0"},
        "sources": {
            "model-recipe": {"repo": "https://example/model.git", "ref": "b" * 40},
        },
    }
    (root / "source-lock.json").write_text(json.dumps(lock), encoding="utf-8")
    return tmp, root, load_catalog(root / "recipes.json", root=root)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self._tmp, self.root, self.catalog = make_project()
        self.addCleanup(self._tmp.cleanup)
        self.runner = FakeRunner()
        self.manager = ServiceManager(self.root, self.catalog, runner=self.runner)

    def test_start_uses_recipe_script_and_safe_defaults(self):
        self.manager.start("single")
        call = self.runner.calls[0]
        self.assertEqual(call["argv"], [str((self.root / "sources/model-recipe/start.sh").resolve())])
        self.assertEqual(call["cwd"], str((self.root / "sources/model-recipe").resolve()))
        self.assertEqual(call["env"]["HOST"], "127.0.0.1")
        self.assertEqual(call["env"]["MODEL_ID"], "example/model")
        self.assertEqual(call["env"]["TFSPARK_PROFILE"], "single")
        state = json.loads((self.root / "state" / "active.json").read_text())
        self.assertEqual(state["profile"], "single")

    def test_start_override_wins_and_is_not_logged_with_secrets(self):
        env = self.manager.child_environment(
            "single",
            overrides={"PORT": "9999", "API_TOKEN": "do-not-print"},
        )
        plan = self.manager.start(
            "single",
            overrides={"PORT": "9999", "API_TOKEN": "do-not-print"},
            print_command=True,
        )
        self.assertEqual(env["PORT"], "9999")
        self.assertEqual(plan["safe_env"]["PORT"], "9999")
        self.assertNotIn("API_TOKEN", plan["safe_env"])
        self.assertEqual(self.runner.calls, [])

    def test_tp2_requires_worker(self):
        with self.assertRaisesRegex(ServiceError, "WORKER"):
            self.manager.start("tp2")

    def test_tp2_accepts_worker(self):
        self.manager.start("tp2", overrides={"WORKER": "ops@spark2"})
        self.assertEqual(self.runner.calls[0]["env"]["WORKER"], "ops@spark2")

    def test_start_refuses_to_swap_without_force(self):
        self.manager.start("single")
        with self.assertRaisesRegex(ServiceError, "already active"):
            self.manager.start("tp2", overrides={"WORKER": "ops@spark2"})

    def test_stop_print_command_accepts_worker_override(self):
        plan = self.manager.stop(
            "tp2",
            overrides={"WORKER": "ops@spark2"},
            print_command=True,
        )
        self.assertEqual(plan["safe_env"]["WORKER"], "ops@spark2")
        self.assertEqual(self.runner.calls, [])

    def test_stop_clears_state(self):
        self.manager.start("single")
        self.manager.stop("single")
        self.assertFalse((self.root / "state" / "active.json").exists())

    def test_stop_does_not_clear_a_profile_that_took_over_midflight(self):
        self.manager.start("single")

        def swapping_runner(argv, cwd=None, env=None, **kwargs):
            self.runner.calls.append({"argv": list(argv)})
            # Another operator activates tp2 while our stop script runs.
            (self.root / "state" / "active.json").write_text(
                json.dumps({"schema_version": 1, "profile": "tp2", "env": {}}),
                encoding="utf-8",
            )
            return 0

        manager = ServiceManager(self.root, self.catalog, runner=swapping_runner)
        manager.stop("single")
        state = json.loads((self.root / "state" / "active.json").read_text())
        self.assertEqual(state["profile"], "tp2")

    def test_stop_refuses_script_escaping_its_source_directory(self):
        evil = self.root / "evil.sh"
        evil.write_text("#!/bin/sh\n", encoding="utf-8")
        evil.chmod(0o755)
        catalog_data = json.loads((self.root / "recipes.json").read_text())
        catalog_data["recipes"]["single"]["launch"]["stop"] = "../../evil.sh"

        class DirectCatalog:
            def recipe(self, profile_id):
                return catalog_data["recipes"][profile_id]

        manager = ServiceManager(self.root, DirectCatalog(), runner=self.runner)
        with self.assertRaisesRegex(ServiceError, "escapes its source directory"):
            manager.stop("single")

    def test_stop_wrong_profile_is_rejected(self):
        self.manager.start("single")
        with self.assertRaisesRegex(ServiceError, "not tp2"):
            self.manager.stop("tp2")


if __name__ == "__main__":
    unittest.main()
