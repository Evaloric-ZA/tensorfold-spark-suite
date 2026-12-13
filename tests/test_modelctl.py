import json
import tempfile
import unittest
from pathlib import Path

from tfspark_suite.modelctl import ModelCtl, ModelCtlError, load_deployment_recipe


def recipe(model_id="qwen38-flash-next", deployment_id="tensorfold-current"):
    return {
        "schema_version": 1,
        "recipe_id": f"{model_id}/{deployment_id}",
        "model_id": model_id,
        "deployment_id": deployment_id,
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
            "kernel_configuration": {"TF_FLASHNEXT_CHUNK": "3072", "TF_FLASHNEXT_DRAFTS": "6"},
            "kv_cache": "fp8",
            "cuda_version": "13.0.2",
            "base_image": "nvcr.io/nvidia/pytorch:26.07-py3",
            "startup_parameters": {"CONTEXT": "262144", "PARALLEL": "5", "MAX_TOKENS": "32768"},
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


def report(recipe_id, *, e2e=10.0, ttft=1.0, output_tps=50.0, prompt_tps=100.0, memory=80.0):
    return {
        "schema_version": 1,
        "recipe_id": recipe_id,
        "suite": "qualification-v1",
        "summary": {
            "passed": True,
            "load_test": "passed",
            "stability_test": "passed",
            "stability_seconds": 3600,
            "benchmark": "passed",
            "end_to_end": "passed",
            "tool_calling": "passed",
            "output_quality": "passed",
            "long_context": "passed",
            "median_ttft_s": ttft,
            "median_end_to_end_s": e2e,
            "median_output_tokens_per_second": output_tps,
            "median_prompt_tokens_per_second": prompt_tps,
            "memory_gib": memory,
            "cold_start_s": 30.0,
            "switch_time_s": 45.0,
        },
        "tasks": [],
    }


class ModelCtlTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.ctl = ModelCtl(self.root, clock=lambda: "2026-12-12T00:00:00Z")
        self.baseline = recipe()
        self.write_recipe(self.baseline)
        (self.root / "deployment-channels.json").write_text(
            json.dumps({
                "schema_version": 1,
                "channels": {
                    "qwen38-flash-next": {"preferred": "tensorfold-current", "previous": None}
                },
            }),
            encoding="utf-8",
        )

    def write_recipe(self, value):
        path = self.root / "deployments" / value["model_id"] / value["deployment_id"] / "recipe.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        return path

    def test_candidate_preserves_checkpoint_and_does_not_change_preference(self):
        candidate = self.ctl.create_candidate(
            "qwen38-flash-next/tensorfold-current",
            "tensorfold-candidate",
            engine_revision="1" * 40,
            container_digest="sha256:" + "b" * 64,
        )
        self.assertEqual(candidate["checkpoint"], self.baseline["checkpoint"])
        self.assertEqual(candidate["deployment"]["engine_revision"], "1" * 40)
        self.assertEqual(candidate["qualification"]["status"], "pending")
        self.assertEqual(candidate["derived_from"], "qwen38-flash-next/tensorfold-current")
        self.assertEqual(self.ctl.preferred("qwen38-flash-next"), "tensorfold-current")

    def test_comparison_rejects_quality_regression_even_when_faster(self):
        baseline = report("qwen38-flash-next/tensorfold-current")
        candidate = report("qwen38-flash-next/tensorfold-candidate", e2e=5.0, ttft=0.5, output_tps=80.0)
        candidate["summary"]["tool_calling"] = "failed"
        candidate["summary"]["passed"] = False
        result = self.ctl.compare_reports(baseline, candidate)
        self.assertFalse(result["qualified"])
        self.assertTrue(any("tool_calling" in failure for failure in result["failures"]))

    def test_comparison_requires_measurable_improvement(self):
        baseline = report("qwen38-flash-next/tensorfold-current")
        candidate = report("qwen38-flash-next/tensorfold-candidate")
        result = self.ctl.compare_reports(baseline, candidate)
        self.assertFalse(result["qualified"])
        self.assertIn("no measured improvement", result["failures"])

    def test_accept_is_explicit_and_rollback_restores_baseline(self):
        candidate = self.ctl.create_candidate(
            "qwen38-flash-next/tensorfold-current",
            "tensorfold-candidate",
            engine_revision="1" * 40,
            container_digest="sha256:" + "b" * 64,
        )
        baseline_report = report("qwen38-flash-next/tensorfold-current")
        candidate_report = report(
            "qwen38-flash-next/tensorfold-candidate",
            e2e=7.0,
            ttft=0.7,
            output_tps=65.0,
            prompt_tps=120.0,
            memory=76.0,
        )
        comparison = self.ctl.compare_reports(baseline_report, candidate_report)
        self.assertTrue(comparison["qualified"], comparison["failures"])
        comparison_path = self.root / "comparison.json"
        comparison_path.write_text(json.dumps(comparison), encoding="utf-8")
        result = self.ctl.accept("qwen38-flash-next/tensorfold-candidate", comparison_path)
        self.assertEqual(result["preferred"], "tensorfold-candidate")
        self.assertEqual(self.ctl.preferred("qwen38-flash-next"), "tensorfold-candidate")
        qualified = load_deployment_recipe(self.ctl.recipe_path(candidate["recipe_id"]))
        self.assertEqual(qualified["qualification"]["status"], "passed")
        self.assertEqual(qualified["qualification"]["cold_start_s"], 30.0)
        rollback = self.ctl.rollback("qwen38-flash-next")
        self.assertEqual(rollback["preferred"], "tensorfold-current")
        self.assertEqual(self.ctl.preferred("qwen38-flash-next"), "tensorfold-current")

    def test_accept_refuses_missing_container_digest(self):
        candidate = self.ctl.create_candidate(
            "qwen38-flash-next/tensorfold-current", "tensorfold-candidate"
        )
        candidate["deployment"]["container_digest"] = None
        self.write_recipe(candidate)
        baseline_report = report("qwen38-flash-next/tensorfold-current")
        candidate_report = report("qwen38-flash-next/tensorfold-candidate", e2e=5.0)
        comparison = self.ctl.compare_reports(baseline_report, candidate_report)
        comparison_path = self.root / "comparison.json"
        comparison_path.write_text(json.dumps(comparison), encoding="utf-8")
        with self.assertRaisesRegex(ModelCtlError, "container_digest"):
            self.ctl.accept("qwen38-flash-next/tensorfold-candidate", comparison_path)

    def test_launch_environment_uses_frozen_recipe_values(self):
        env = self.ctl.launch_environment("qwen38-flash-next/tensorfold-current")
        self.assertEqual(env["TF_REF"], "93a2e93ecebff8aa52b88e58c5dd222516e69c5f")
        self.assertEqual(env["RECIPE_REVISION"], "4238157bcddc62d38cdab876be2eea94c8cca8aa")
        self.assertEqual(env["MODEL_REVISION"], "b9ce18a6887e18c089fdea8509a33e63429a3300")
        self.assertEqual(env["TF_FLASHNEXT_CHUNK"], "3072")
        self.assertEqual(env["KV_DTYPE"], "fp8")


if __name__ == "__main__":
    unittest.main()
