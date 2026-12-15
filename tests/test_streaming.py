import json
import tempfile
import unittest
from pathlib import Path
from tfspark_suite.streaming import StreamingError, StreamingManager


ROOT = Path(__file__).resolve().parents[1]
QWEN = "qwen3.8-flash-next-nvfp4-stream"
DEEPSEEK = "deepseek-v4.1-flash-1214-nvfp4-stream"
MLX = "deepseek-v4.1-flash-1214-mlx-stream"
PIN = "4781e2836f6fe6b01ac423480585fc4cad151317"


class FakeProcess:
    def __init__(self, command, **kwargs):
        self.pid = 4321
        self.command = command
        self.kwargs = kwargs


class NativeStreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "sources" / "ashhart-tensorfold-v1.4.2"
        self.source.mkdir(parents=True)
        (self.source / "build.zig").write_text("// fixture\n")
        self.calls = []

        def runner(command, **kwargs):
            self.calls.append((list(command), kwargs))
            return 0

        # Lifecycle behaviour is tested against an enabled fixture built from
        # the committed config; the committed quarantine itself is asserted
        # by RealStreamingConfigTests, so the two cannot drift apart.
        data = json.loads((ROOT / "streaming.json").read_text(encoding="utf-8"))
        data["addon"]["patch"] = str(ROOT / data["addon"]["patch"])
        data["models"][QWEN]["enabled"] = True
        fixture = self.root / "streaming.json"
        fixture.write_text(json.dumps(data), encoding="utf-8")

        self.manager = StreamingManager(
            root=self.root,
            config_path=fixture,
            lock_path=ROOT / "source-lock.json",
            state_root=self.root / "state",
            runner=runner,
            ref_reader=lambda path: PIN,
            source_sync=lambda: self.source,
            host_probe=lambda: {"system": "Linux", "machine": "aarch64", "nvidia_smi": True},
            command_checker=lambda name: True,
            file_checker=lambda path: True,
            dir_checker=lambda path: True,
            process_factory=FakeProcess,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_native_plan_uses_existing_qwen_checkpoint_and_no_external_engine(self):
        plan = self.manager.plan(QWEN)
        self.assertEqual(plan["status"], "native-addon-ready")
        self.assertEqual(plan["engine"]["external_runtime"], "none; TensorFold native")
        self.assertEqual(plan["checkpoint"]["repository"], "nvidia/Qwen3.8-Flash-Next-FP4-Local")
        self.assertEqual(plan["checkpoint"]["revision"], "b9ce18a6887e18c089fdea8509a33e63429a3300")
        self.assertEqual(plan["serve"]["environment"]["TF_FLASHNEXT_STREAM_EXPERTS"], "1")
        self.assertEqual(plan["build"]["command"][:2], ["zig", "build"])
        self.assertEqual(plan["required_storage_gb"], 138)
        self.assertNotIn("STBLarge", json.dumps(plan))

    def test_deepseek_nvfp4_recipe_preserves_w4a16_and_engram_rules(self):
        plan = self.manager.plan(DEEPSEEK)
        self.assertEqual(plan["status"], "blocked")
        self.assertIsNone(plan["serve"])
        self.assertEqual(plan["layout"]["activation_mode"], "W4A16; every routed-expert input_scale is the 1.0 sentinel, not calibration")
        self.assertEqual(plan["layout"]["required_moe_backend"], "marlin")
        self.assertIn("flashinfer_trtllm", plan["layout"]["forbidden_moe_backends"])
        self.assertIn("MXFP4", plan["layout"]["engram"])
        self.assertEqual(plan["required_storage_gb"], 529)

    def test_mlx_recipe_does_not_invent_a_group_size(self):
        plan = self.manager.plan(MLX)
        self.assertEqual(plan["status"], "blocked")
        self.assertIn("must select the admitted group size", plan["layout"]["conversion_candidate"])
        self.assertNotIn("group_size", json.dumps(plan["layout"]))

    def test_apply_checks_then_applies_native_patch(self):
        result = self.manager.apply()
        self.assertEqual(result["status"], "applied")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0][0][:3], ["git", "apply", "--check"])
        self.assertEqual(self.calls[1][0][:2], ["git", "apply"])
        self.assertEqual(json.loads((self.root / "state" / "addon-receipt.json").read_text())["engine_revision"], PIN)

    def test_reverse_uses_reverse_patch(self):
        result = self.manager.apply(reverse=True)
        self.assertEqual(result["status"], "reversed")
        self.assertIn("-R", self.calls[0][0])

    def test_source_pin_mismatch_is_refused(self):
        self.manager.ref_reader = lambda path: "0" * 40
        with self.assertRaisesRegex(StreamingError, "source revision"):
            self.manager.apply()

    def test_build_preflight_refuses_non_dgx_host(self):
        self.manager.host_probe = lambda: {"system": "Darwin", "machine": "arm64", "nvidia_smi": False}
        with self.assertRaisesRegex(StreamingError, "platform"):
            self.manager.preflight(QWEN, "build")
        self.assertEqual(self.calls, [])

    def test_host_tests_run_with_addon_off_and_on(self):
        result = self.manager.test(QWEN)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn("TF_FLASHNEXT_STREAM_EXPERTS", self.calls[0][1]["env"])
        self.assertEqual(self.calls[1][1]["env"]["TF_FLASHNEXT_STREAM_EXPERTS"], "1")

    def test_build_runs_tests_before_compile(self):
        result = self.manager.build(QWEN)
        self.assertEqual(result["status"], "built")
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.calls[-1][0], ["zig", "build", "-Dgpu=spark", "-Dnvcc=/usr/local/cuda/bin/nvcc"])

    def test_start_uses_native_binary_and_writes_server_state(self):
        result = self.manager.start(QWEN)
        self.assertEqual(result["pid"], 4321)
        self.assertEqual(result["environment"]["TF_FLASHNEXT_STREAM_EXPERTS"], "1")
        self.assertEqual(result["command"][1], "serve")
        self.assertIn("--parallel", result["command"])
        self.assertEqual(json.loads((self.root / "state" / QWEN / "server.json").read_text())["engine_revision"], PIN)

    def test_native_patch_is_opt_in_and_has_no_stbl_dependency(self):
        patch = (ROOT / "addons" / "tensorfold-expert-stream" / "tensorfold-expert-stream.patch").read_text()
        self.assertIn("TF_FLASHNEXT_STREAM_EXPERTS", patch)
        self.assertIn("cuda_expert_stream.zig", patch)
        self.assertIn("residentTotal", patch)
        self.assertNotIn("STBLarge", patch)
        self.assertNotIn("stblarge", patch)


class RealStreamingConfigTests(unittest.TestCase):
    """Assertions on the committed streaming.json as shipped."""

    def manager(self):
        return StreamingManager(
            root=ROOT,
            config_path=ROOT / "streaming.json",
            lock_path=ROOT / "source-lock.json",
            state_root=ROOT / "state" / "tfstream-test",
        )

    def test_committed_config_is_fully_quarantined(self):
        manager = self.manager()
        for model_id, model in manager.data["models"].items():
            self.assertFalse(
                model["enabled"],
                f"{model_id} was re-enabled; only a patch that survives "
                "verify_patch (see STREAMING.md) may justify enabling it",
            )

    def test_zero_enabled_profiles_validates_but_serve_refuses(self):
        manager = self.manager()
        with self.assertRaisesRegex(StreamingError, "disabled"):
            manager.serve_command(QWEN)

    def test_two_enabled_profiles_are_rejected(self):
        data = json.loads((ROOT / "streaming.json").read_text(encoding="utf-8"))
        data["addon"]["patch"] = str(ROOT / data["addon"]["patch"])
        # Both enabled rows must be admitted by the family gate, otherwise
        # the qwen4_exp-only admission would mask the enabled-count rule.
        second = dict(data["models"][QWEN])
        second["enabled"] = True
        data["models"][QWEN]["enabled"] = True
        data["models"][QWEN + "-clone"] = second
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp) / "streaming.json"
            fixture.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(StreamingError, "at most one"):
                StreamingManager(
                    root=ROOT,
                    config_path=fixture,
                    lock_path=ROOT / "source-lock.json",
                    state_root=Path(temp) / "state",
                )

    def test_verify_patch_never_reports_a_broken_patch_as_usable(self):
        result = self.manager().verify_patch()
        self.assertTrue(result["checked"] or "not synced" in result["detail"])
        if result["checked"]:
            # Evidence for the STREAMING.md quarantine: the authored patch has
            # no context in the pinned tree. If this ever flips to True, the
            # patch rewrite landed and re-enabling becomes defensible.
            self.assertFalse(result["applies"], result["detail"])


if __name__ == "__main__":
    unittest.main()
