import json
import tempfile
import unittest
from pathlib import Path

from tfspark_suite.model import ModelError, ModelManager, load_models


class FakeProcess:
    def __init__(self, pid=1234):
        self.pid = pid


class ModelTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.tensorfold = self.root / "tensorfold"
        self.tensorfold.write_text("#!/bin/sh\n", encoding="utf-8")
        self.models = {
            "schema_version": 1,
            "models": {
                "example-model": {
                    "title": "Example model",
                    "kind": "direct",
                    "qualification": "experimental",
                    "pull": [["pull", "example/repo"]],
                    "command": [
                        "serve", "example/repo",
                        "--name", "example-model",
                        "--host", "127.0.0.1",
                        "--port", "8888",
                        "--parallel", "1",
                    ],
                }
            },
        }
        (self.root / "models.json").write_text(json.dumps(self.models), encoding="utf-8")
        self.runner_calls = []
        self.stop_calls = []

    def manager(self, spawn=None):
        return ModelManager(
            self.root,
            tensorfold=self.tensorfold,
            spawn=spawn or (lambda *args, **kwargs: FakeProcess()),
            stop_process=self.stop_calls.append,
            runner=lambda argv, cwd=None: self.runner_calls.append(list(argv)) or "ok",
        )

    def test_load_models_accepts_valid_registry(self):
        data = load_models(self.root / "models.json")
        self.assertEqual(set(data["models"]), {"example-model"})

    def test_plan_resolves_tensorfold_and_command(self):
        manager = self.manager()
        plan = manager.plan("example-model", overrides={"PORT": "9999"})
        self.assertEqual(plan["argv"][0], str(self.tensorfold))
        self.assertIn("9999", plan["argv"])
        self.assertEqual(plan["pull"][0][:2], [str(self.tensorfold), "pull"])

    def test_pull_uses_registry_commands(self):
        manager = self.manager()
        outputs = manager.pull("example-model")
        self.assertEqual(outputs, ["ok"])
        self.assertEqual(self.runner_calls[0][0:2], [str(self.tensorfold), "pull"])

    def test_start_records_pid_and_state(self):
        manager = self.manager()
        plan = manager.start("example-model")
        self.assertEqual(plan["pid"], 1234)
        state = json.loads((self.root / "state/direct-models.json").read_text())
        self.assertEqual(state["models"]["example-model"]["pid"], 1234)

    def test_start_uses_supplied_environment(self):
        captured = {}

        def spawn(*args, **kwargs):
            captured.update(kwargs)
            return FakeProcess()

        manager = ModelManager(
            self.root,
            tensorfold=self.tensorfold,
            spawn=spawn,
            base_env={"HF_HOME": "/canonical/library/hf"},
        )
        manager.start("example-model")
        self.assertEqual(captured["env"]["HF_HOME"], "/canonical/library/hf")

    def test_start_refuses_duplicate_model(self):
        manager = self.manager()
        manager.start("example-model")
        with self.assertRaisesRegex(ModelError, "already running"):
            manager.start("example-model")

    def test_stop_kills_recorded_process_and_clears_state(self):
        manager = self.manager()
        manager.start("example-model")
        result = manager.stop("example-model")
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(self.stop_calls, [1234])
        state = json.loads((self.root / "state/direct-models.json").read_text())
        self.assertEqual(state["models"], {})

    def test_stop_skips_signalling_a_recycled_pid(self):
        from tfspark_suite import model as model_mod

        manager = self.manager()
        manager.start("example-model")
        original = model_mod._pid_cmdline
        model_mod._pid_cmdline = lambda pid: ["/usr/sbin/nginx"]
        try:
            result = manager.stop("example-model")
        finally:
            model_mod._pid_cmdline = original
        self.assertEqual(result["status"], "stale-pid")
        self.assertEqual(self.stop_calls, [])
        state = json.loads((self.root / "state/direct-models.json").read_text())
        self.assertEqual(state["models"], {})

    def test_stop_signals_when_cmdline_matches_record(self):
        from tfspark_suite import model as model_mod

        manager = self.manager()
        manager.start("example-model")
        recorded = json.loads((self.root / "state/direct-models.json").read_text())
        command = recorded["models"]["example-model"]["command"]
        original = model_mod._pid_cmdline
        model_mod._pid_cmdline = lambda pid: list(command)
        try:
            result = manager.stop("example-model")
        finally:
            model_mod._pid_cmdline = original
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(self.stop_calls, [1234])

    def test_rejects_unsupported_override(self):
        manager = self.manager()
        with self.assertRaisesRegex(ModelError, "unsupported direct model override"):
            manager.plan("example-model", overrides={"BOGUS": "1"})

    def test_rejects_non_serve_command(self):
        self.models["models"]["example-model"]["command"] = ["chat", "example/repo"]
        (self.root / "models.json").write_text(json.dumps(self.models), encoding="utf-8")
        with self.assertRaisesRegex(ModelError, "serve"):
            load_models(self.root / "models.json")


if __name__ == "__main__":
    unittest.main()
