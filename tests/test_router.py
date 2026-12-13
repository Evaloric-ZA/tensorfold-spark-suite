import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from tfspark_suite.modelctl import ModelCtl
from tfspark_suite.router import RouterError, RouterManager, load_router_config


def deployment(deployment_id, *, kind="command", memory=8, large=True, accepted=True):
    result = {
        "kind": kind,
        "base_url": f"http://127.0.0.1:{10000 + len(deployment_id)}/v1",
        "served_name": deployment_id,
        "memory_gib": memory,
        "large": large,
        "accepted": accepted,
        "engine": {"name": "test-engine", "revision": "test-revision"},
    }
    if kind == "command":
        result.update({"start": ["start-command"], "stop": ["stop-command"]})
    return result


def registry(root):
    deployments = {
        "small": deployment("small", memory=2, large=False),
        "large-a": deployment("large-a", memory=8),
        "large-b": deployment("large-b", memory=8),
        "peer": deployment("peer", kind="external", memory=20),
    }
    return {
        "schema_version": 1,
        "node": {
            "id": "test-gb10",
            "host": "127.0.0.1",
            "port": 9000,
            "library_root": str(root / "library"),
            "memory_total_gib": 32,
            "memory_reserved_gib": 4,
            "max_large_models": 1,
            "activate_on_demand": False,
            "startup_timeout_s": 1,
        },
        "deployments": deployments,
        "logical_models": {
            "small": {"backends": ["small"]},
            "a": {"backends": ["large-a"]},
            "b": {"backends": ["large-b"]},
            "peer": {"backends": ["peer"]},
        },
    }


def modelctl_recipe():
    return {
        "schema_version": 1,
        "recipe_id": "qwen38-flash-next/tensorfold-current",
        "model_id": "qwen38-flash-next",
        "deployment_id": "tensorfold-current",
        "deployment": {
            "engine": "tensorfold",
            "engine_repository": "https://github.com/ashhart/TensorFold.git",
            "engine_revision": "93a2e93ecebff8aa52b88e58c5dd222516e69c5f",
            "container_image": "tensorfold-qwen38:v1.2.7-93a2e93",
            "container_digest": "sha256:" + "a" * 64,
            "recipe_repository": "https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git",
            "recipe_revision": "4238157bcddc62d38cdab876be2eea94c8cca8aa",
            "source_id": "Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold",
            "profile": "qwen3.8-flash-next-single",
        },
        "checkpoint": {
            "repository": "nvidia/Qwen3.8-Flash-Next-FP4-Local",
            "revision": "b9ce18a6887e18c089fdea8509a33e63429a3300",
            "quantization": "NVIDIA FP4 QAD with MTP",
        },
        "runtime": {
            "kernel_configuration": {"TF_FLASHNEXT_CHUNK": "3072"},
            "kv_cache": "fp8",
            "cuda_version": "13.0.2",
            "base_image": "nvcr.io/nvidia/pytorch:26.07-py3",
            "startup_parameters": {"CONTEXT": "262144", "PARALLEL": "5"},
        },
        "qualification": {
            "status": "baseline",
            "hardware": "GB10",
            "load_test": "baseline",
            "stability_test": "baseline",
            "benchmark": "baseline",
            "end_to_end": "baseline",
            "tool_calling": "baseline",
            "output_quality": "baseline",
            "long_context": "baseline",
            "evidence": [],
        },
    }


class RouterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.config = registry(self.root)
        self.config_path = self.root / "router.json"
        self.write_config()
        self.started = []
        self.stopped = []
        self.healthy = {}
        self.fail_start = set()
        self.fail_stop = set()

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def manager(self):
        def start(deployment_config):
            deployment_id = deployment_config["id"]
            self.started.append(deployment_id)
            if deployment_id in self.fail_start:
                raise RouterError("injected start failure", code="start_failed")
            self.healthy[deployment_id] = True
            return {"pid": 1000 + len(self.started), "started_at": "now"}

        def stop(deployment_config, record):
            deployment_id = deployment_config["id"]
            if deployment_id in self.fail_stop:
                raise RouterError("injected stop failure", code="stop_failed")
            self.stopped.append(deployment_id)
            self.healthy[deployment_id] = False

        return RouterManager(
            self.root,
            self.config_path,
            starter=start,
            stopper=stop,
            preflight=lambda deployment_config: None,
            health_checker=lambda deployment_config: self.healthy.get(deployment_config["id"], False),
            clock=lambda: "now",
        )

    def test_loads_three_logical_models(self):
        manager = self.manager()
        self.assertEqual(set(manager.logical_models), {"small", "a", "b", "peer"})

    def test_switch_is_deterministic_and_keeps_small_model(self):
        manager = self.manager()
        manager.activate("small")
        manager.activate("a")
        result = manager.activate("b")
        self.assertEqual(result["deployment"], "large-b")
        self.assertEqual(self.stopped, ["large-a"])
        self.assertEqual(self.started, ["small", "large-a", "large-b"])
        active = manager.status()["active"]
        self.assertEqual(set(active), {"small", "large-b"})

    def test_unaccepted_replacement_cannot_displace_active_model(self):
        self.config["deployments"]["large-b"]["accepted"] = False
        self.write_config()
        manager = self.manager()
        manager.activate("a")
        with self.assertRaisesRegex(RouterError, "not accepted"):
            manager.activate("b")
        self.assertNotIn("large-a", self.stopped)
        self.assertIn("large-a", manager.status()["active"])

    def test_failed_switch_rolls_back_previous_model(self):
        manager = self.manager()
        manager.activate("a")
        self.fail_start.add("large-b")
        with self.assertRaisesRegex(RouterError, "injected start failure"):
            manager.activate("b")
        self.assertEqual(self.started, ["large-a", "large-b", "large-a"])
        self.assertIn("large-a", manager.status()["active"])
        self.assertNotIn("large-b", manager.status()["active"])

    def test_healthy_peer_is_used_and_local_large_model_is_stopped(self):
        manager = self.manager()
        manager.activate("small")
        manager.activate("a")
        self.healthy["peer"] = True
        result = manager.activate("peer")
        self.assertEqual(result["deployment"], "peer")
        self.assertIn("large-a", self.stopped)
        self.assertNotIn("peer", self.started)
        self.assertIn("small", manager.status()["active"])

    def test_external_switch_rolls_back_earlier_stop_when_later_stop_fails(self):
        self.config["deployments"]["peer"]["memory_gib"] = 28
        self.write_config()
        manager = self.manager()
        manager.activate("small")
        manager.activate("a")
        self.healthy["peer"] = True
        self.fail_stop.add("small")
        with self.assertRaisesRegex(RouterError, "injected stop failure"):
            manager.activate("peer")
        self.assertIn("large-a", self.stopped)
        self.assertEqual(self.started[-1], "large-a")
        self.assertIn("large-a", manager.status()["active"])
        self.assertIn("small", manager.status()["active"])

    def test_unmanaged_peer_is_never_stopped(self):
        self.healthy["peer"] = True
        manager = self.manager()
        with self.assertRaisesRegex(RouterError, "unmanaged deployment peer"):
            manager.activate("a")
        self.assertNotIn("peer", self.stopped)
        self.assertNotIn("large-a", self.started)

    def test_resolve_requires_activation_unless_enabled(self):
        manager = self.manager()
        with self.assertRaisesRegex(RouterError, "not active"):
            manager.resolve("a")
        result = manager.resolve("a", auto_activate=True)
        self.assertEqual(result["id"], "large-a")

    def test_qualified_modelctl_preference_switches_backends(self):
        ctl = ModelCtl(self.root)
        baseline_path = self.root / "deployments/qwen38-flash-next/tensorfold-current/recipe.json"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(modelctl_recipe()), encoding="utf-8")
        candidate = ctl.create_candidate(
            "qwen38-flash-next/tensorfold-current",
            "tensorfold-candidate",
            engine_revision="1" * 40,
            container_digest="sha256:" + "b" * 64,
        )
        candidate_path = ctl.recipe_path(candidate["recipe_id"])
        candidate["qualification"]["status"] = "passed"
        candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
        channels_path = self.root / "deployment-channels.json"
        channels_path.write_text(
            json.dumps({
                "schema_version": 1,
                "channels": {
                    "qwen38-flash-next": {
                        "preferred": "tensorfold-current",
                        "previous": None,
                    }
                },
            }),
            encoding="utf-8",
        )
        self.config["logical_models"]["a"] = {
            "backends": ["large-a", "large-b"],
            "channel": "qwen38-flash-next",
        }
        self.config["deployments"]["large-a"]["recipe_id"] = "qwen38-flash-next/tensorfold-current"
        self.config["deployments"]["large-b"]["recipe_id"] = "qwen38-flash-next/tensorfold-candidate"
        self.write_config()
        manager = self.manager()
        manager.activate("a")
        channels_path.write_text(
            json.dumps({
                "schema_version": 1,
                "channels": {
                    "qwen38-flash-next": {
                        "preferred": "tensorfold-candidate",
                        "previous": "tensorfold-current",
                    }
                },
            }),
            encoding="utf-8",
        )
        self.assertEqual(manager.activation_plan("a")["deployment"], "large-b")
        result = manager.activate("a")
        self.assertEqual(result["deployment"], "large-b")
        self.assertIn("large-a", self.stopped)
        self.assertIn("large-b", self.started)

    def test_unqualified_modelctl_preference_is_refused(self):
        ctl = ModelCtl(self.root)
        baseline_path = self.root / "deployments/qwen38-flash-next/tensorfold-current/recipe.json"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(modelctl_recipe()), encoding="utf-8")
        candidate = ctl.create_candidate(
            "qwen38-flash-next/tensorfold-current",
            "tensorfold-candidate",
            engine_revision="1" * 40,
            container_digest="sha256:" + "b" * 64,
        )
        (self.root / "deployment-channels.json").write_text(
            json.dumps({
                "schema_version": 1,
                "channels": {
                    "qwen38-flash-next": {
                        "preferred": "tensorfold-current",
                        "previous": None,
                    }
                },
            }),
            encoding="utf-8",
        )
        self.config["logical_models"]["a"] = {
            "backends": ["large-a", "large-b"],
            "channel": "qwen38-flash-next",
        }
        self.config["deployments"]["large-a"]["recipe_id"] = "qwen38-flash-next/tensorfold-current"
        self.config["deployments"]["large-b"]["recipe_id"] = "qwen38-flash-next/tensorfold-candidate"
        self.write_config()
        manager = self.manager()
        manager.activate("a")
        (self.root / "deployment-channels.json").write_text(
            json.dumps({
                "schema_version": 1,
                "channels": {
                    "qwen38-flash-next": {
                        "preferred": "tensorfold-candidate",
                        "previous": "tensorfold-current",
                    }
                },
            }),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RouterError, "not qualified"):
            manager.activate("a")
        self.assertIn("large-a", manager.status()["active"])
        self.assertNotIn("large-b", manager.status()["active"])

    def test_config_rejects_unknown_backend_and_secret_env(self):
        self.config["logical_models"]["a"]["backends"] = ["missing"]
        self.write_config()
        with self.assertRaisesRegex(RouterError, "unknown deployment"):
            load_router_config(self.config_path)
        self.config = registry(self.root)
        self.config["deployments"]["large-a"]["env"] = {"API_KEY": "do-not-store"}
        self.write_config()
        with self.assertRaisesRegex(RouterError, "secret-like"):
            load_router_config(self.config_path)

    def test_library_root_can_be_overridden(self):
        manager = self.manager()
        self.assertEqual(manager.node["library_root"], str(self.root / "library"))
        override = self.root / "models"
        manager = RouterManager(self.root, self.config_path, library_root=override)
        self.assertEqual(manager.node["library_root"], str(override.resolve()))
        relative = RouterManager(self.root, self.config_path, library_root="models")
        self.assertEqual(relative.node["library_root"], str((self.root / "models").resolve()))

    def test_library_root_env_override_requires_absolute_path(self):
        self.config["node"]["library_root"] = "/opt/tfspark/model-library"
        self.write_config()
        with unittest.mock.patch.dict(os.environ, {"TFSPARK_LIBRARY_ROOT": str(self.root / "models")}):
            config = load_router_config(self.config_path)
        self.assertEqual(config["node"]["library_root"], str(self.root / "models"))
        with unittest.mock.patch.dict(os.environ, {"TFSPARK_LIBRARY_ROOT": "relative"}):
            with self.assertRaisesRegex(RouterError, "absolute"):
                load_router_config(self.config_path)

    def test_docker_images_must_be_digest_pinned(self):
        self.config["deployments"]["large-a"]["engine"]["image"] = "example/image:latest"
        self.write_config()
        with self.assertRaisesRegex(RouterError, "sha256"):
            load_router_config(self.config_path)


if __name__ == "__main__":
    unittest.main()
