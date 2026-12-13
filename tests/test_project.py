import json
import os
import stat
import unittest
from pathlib import Path

from tfspark_suite.catalog import load_catalog, load_source_lock
from tfspark_suite.router import load_router_config


ROOT = Path(__file__).resolve().parents[1]


class ProjectInventoryTests(unittest.TestCase):
    def setUp(self):
        # Launch-script verification needs the pinned recipe sources
        # materialized; a fresh clone has not run `tfspark sync` yet, so
        # degrade gracefully until `sources/` is fully populated.
        preloaded = load_catalog(ROOT / "recipes.json", root=ROOT, verify_scripts=False)
        sources_ready = all(
            (ROOT / "sources" / recipe["source_id"]).is_dir()
            for recipe in preloaded.recipes.values()
        )
        self.catalog = load_catalog(
            ROOT / "recipes.json", root=ROOT, verify_scripts=sources_ready
        )
        self.lock = load_source_lock(ROOT / "source-lock.json")

    def test_catalog_and_lock_agree(self):
        for profile_id, recipe in self.catalog.recipes.items():
            source_id = recipe["source_id"]
            self.assertIn(source_id, self.lock["sources"], profile_id)
            source = self.lock["sources"][source_id]
            self.assertTrue(source["repo"].startswith("https://"))
            self.assertRegex(source["ref"], r"^[0-9a-f]{40}$")

    def test_selected_sources_are_synced_at_pins(self):
        from tfspark_suite.sync import _default_ref_reader

        checked = 0
        for source_id, source in self.lock["sources"].items():
            if source_id == "ashhart-tensorfold-v1.4.2":
                continue
            path = ROOT / "sources" / source_id
            if not path.is_dir():
                continue
            self.assertEqual(_default_ref_reader(path), source["ref"], source_id)
            checked += 1
        if checked == 0:
            self.skipTest("no pinned sources materialized (run `tfspark sync`)")

    def test_wrappers_are_executable_and_match_profiles(self):
        expected = {
            f"{action}-{profile_id}.sh"
            for profile_id in self.catalog.recipes
            for action in ("start", "stop")
        }
        actual = {path.name for path in (ROOT / "bin").glob("*.sh")}
        self.assertEqual(actual, expected)
        for path in (ROOT / "bin").glob("*.sh"):
            mode = path.stat().st_mode
            self.assertTrue(mode & stat.S_IXUSR, path.name)

    def test_direct_model_pulls_are_pinned(self):
        models = json.loads((ROOT / "models.json").read_text())["models"]
        for model_id, model in models.items():
            for pull in model["pull"]:
                self.assertEqual(pull[0], "pull", model_id)
                self.assertRegex(pull[1], r"^[^@]+@[0-9a-f]{40}$", model_id)

    def test_requested_mlx_nvfp4_variants_and_drafters_are_present(self):
        models = json.loads((ROOT / "models.json").read_text())["models"]
        expected_models = {
            "qwen3.8-27b-mlx4",
            "qwen3.8-27b-nvfp4",
            "nemotron-3.5-lightning-30b-a3b-mlx4",
            "nemotron-3.5-lightning-30b-a3b-nvfp4",
            "qwen3.6-35b-a3b-mlx4-mtp",
            "qwen3.6-35b-a3b-nvfp4-mtp",
            "qwen3.8-flash-next-mlx4-mtp",
        }
        self.assertTrue(expected_models.issubset(models))
        self.assertIn("z-lab/Qwen3.8-27B-DFlash2", models["qwen3.8-27b-mlx4"]["command"])
        for model_id in (
            "qwen3.8-27b-nvfp4",
            "qwen3.6-35b-a3b-mlx4-mtp",
            "qwen3.6-35b-a3b-nvfp4-mtp",
        ):
            command = models[model_id]["command"]
            self.assertIn("--drafter", command, model_id)
            self.assertEqual(command[command.index("--drafter") + 1], command[1], model_id)
        for model_id in (
            "nemotron-3.5-lightning-30b-a3b-mlx4",
            "nemotron-3.5-lightning-30b-a3b-nvfp4",
        ):
            self.assertIn("--mtp-drafts", models[model_id]["command"], model_id)
        self.assertIn("MTP", models["qwen3.8-flash-next-mlx4-mtp"]["command"][1])
        nvfp4_tp2 = self.catalog.recipes["qwen3.8-flash-next-nvfp4-tp2"]
        self.assertEqual(nvfp4_tp2["ranks"], 2)
        self.assertEqual(nvfp4_tp2["default_env"]["QUANT"], "nvfp4")

    def test_router_config_matches_hermes_contract(self):
        config = load_router_config(ROOT / "router.json")
        self.assertEqual(config["node"]["port"], 9000)
        self.assertEqual(config["node"]["max_large_models"], 1)
        self.assertEqual(
            set(config["logical_models"]),
            {"local-fast", "local-model", "glm-5.3-flash", "billion-context"},
        )
        existing = config["deployments"]["billion-context-existing"]
        self.assertEqual(existing["kind"], "external")
        self.assertEqual(existing["base_url"], "http://127.0.0.1:8787/v1")
        for deployment in config["deployments"].values():
            if deployment["kind"] == "direct":
                self.assertRegex(deployment["engine"]["revision"], r"^[0-9a-f]{40}$")

    def test_no_secret_like_keys_are_committed_to_catalog_lock_or_models(self):
        from tfspark_suite.router import _SECRET_PARTS

        def walk(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    for part in _SECRET_PARTS:
                        self.assertNotIn(part, str(key).lower(), f"secret-like key {key!r}")
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        walk(self.catalog.data)
        walk(self.lock)
        walk(json.loads((ROOT / "models.json").read_text()))
        walk(json.loads((ROOT / "router.json").read_text()))


if __name__ == "__main__":
    unittest.main()
