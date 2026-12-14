import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from tfspark_suite.convert import ConversionError, ConversionManager


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.suite = Path(__file__).resolve().parents[1]
        self.manager = ConversionManager(self.suite)

    def tearDown(self):
        self.tempdir.cleanup()

    def checkpoint(self, model_type="qwen3_5", name="source", quantized=False):
        path = self.root / name
        path.mkdir()
        config = {"model_type": model_type, "architectures": ["ExampleForCausalLM"]}
        if quantized:
            config["quantization_config"] = {"quant_method": "fp8"}
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (path / "model.safetensors").write_bytes(b"not-a-real-tensor-file")
        return path

    def gguf(self):
        path = self.root / "model.gguf"
        architecture = b"llama"
        key = b"general.architecture"
        payload = (
            b"GGUF"
            + struct.pack("<IQQ", 3, 7, 1)
            + struct.pack("<Q", len(key))
            + key
            + struct.pack("<I", 8)
            + struct.pack("<Q", len(architecture))
            + architecture
        )
        path.write_bytes(payload)
        return path

    def test_inspect_safetensors_checkpoint(self):
        source = self.checkpoint()
        report = self.manager.inspect(source)
        self.assertEqual(report["format"], "safetensors")
        self.assertEqual(report["model_type"], "qwen3_5")
        self.assertEqual(report["safetensors_files"], 1)
        self.assertGreater(report["size_bytes"], 0)

    def test_gguf_is_inspectable_but_not_silently_dequantized(self):
        source = self.gguf()
        report = self.manager.inspect(source)
        self.assertEqual(report["format"], "gguf")
        self.assertEqual(report["architecture"], "llama")
        self.assertEqual(report["tensor_count"], 7)
        with self.assertRaisesRegex(ConversionError, "original Hugging Face"):
            self.manager.plan(source, self.root / "out", "mlx")

    def test_bad_gguf_magic_is_refused(self):
        source = self.root / "bad.gguf"
        source.write_bytes(b"NOPE")
        with self.assertRaisesRegex(ConversionError, "GGUF magic"):
            self.manager.inspect(source)

    def test_mlx_plan_uses_family_group_size(self):
        source = self.checkpoint("qwen4_exp")
        plan = self.manager.plan(source, self.root / "out", "mlx", python="python3")
        self.assertEqual(plan["parameters"]["group_size"], 32)
        self.assertEqual(plan["parameters"]["mode"], "affine")
        self.assertIn("mlx_lm", plan["command"])
        self.assertIn("convert", plan["command"])
        self.assertEqual(plan["support"]["conversion"], "family-candidate")

    def test_incompatible_mlx_group_size_is_refused(self):
        source = self.checkpoint("qwen4_exp")
        with self.assertRaisesRegex(ConversionError, "group sizes"):
            self.manager.plan(source, self.root / "out", "mlx", group_size=64)

    def test_unknown_family_requires_explicit_unqualified_flag(self):
        source = self.checkpoint("llama")
        with self.assertRaisesRegex(ConversionError, "allow-unqualified"):
            self.manager.plan(source, self.root / "out", "mlx")
        plan = self.manager.plan(source, self.root / "out", "mlx", allow_unqualified=True)
        self.assertEqual(plan["support"]["conversion"], "unqualified")
        self.assertEqual(plan["support"]["gb10_kernels"], "unknown")
        self.assertEqual(plan["parameters"]["group_size"], 64)

    def test_nvfp4_plan_requires_calibration(self):
        source = self.checkpoint()
        with self.assertRaisesRegex(ConversionError, "calibration-text"):
            self.manager.plan(source, self.root / "out", "nvfp4")
        calibration = self.root / "calibration.txt"
        calibration.write_text("A small calibration example.\n", encoding="utf-8")
        plan = self.manager.plan(
            source,
            self.root / "out",
            "nvfp4",
            calibration_text=calibration,
            python="python3",
        )
        self.assertEqual(plan["parameters"]["recipe"], "nvfp4_mlp_only")
        self.assertIn("nvfp4_convert.py", plan["command"][1])
        self.assertIn("--calibration-text", plan["command"])

    def test_already_quantized_source_requires_explicit_flag(self):
        source = self.checkpoint(quantized=True)
        with self.assertRaisesRegex(ConversionError, "allow-requantize"):
            self.manager.plan(source, self.root / "out", "mlx")
        plan = self.manager.plan(source, self.root / "out", "mlx", allow_requantize=True)
        self.assertTrue(plan["parameters"]["allow_requantize"])

    def test_convert_executes_and_writes_receipt(self):
        source = self.checkpoint()
        output = self.root / "out"
        calls = []

        def runner(argv, cwd=None, env=None, capture=False, timeout=None):
            calls.append(list(argv))
            output.mkdir()
            (output / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}),
                encoding="utf-8",
            )
            (output / "model.safetensors").write_bytes(b"converted")
            return 0

        result = self.manager.convert(source, output, "mlx", python="python3", runner=runner)
        self.assertTrue(result["metadata_valid"])
        self.assertEqual(result["kernel_validation"], "not-run")
        self.assertEqual(len(calls), 1)
        receipt = json.loads((output / "conversion-receipt.json").read_text())
        self.assertEqual(receipt["target"], "mlx")
        self.assertEqual(receipt["source"]["model_type"], "qwen3_5")

    def test_failed_conversion_writes_no_success_receipt(self):
        source = self.checkpoint()
        output = self.root / "out"
        with self.assertRaisesRegex(ConversionError, "converter failed"):
            self.manager.convert(source, output, "mlx", runner=lambda *args, **kwargs: 1)
        self.assertFalse((output / "conversion-receipt.json").exists())

    def test_tensorfold_info_is_the_kernel_admission_gate(self):
        output = self.checkpoint(name="output")
        (output / "config.json").write_text(
            json.dumps({"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64}}),
            encoding="utf-8",
        )
        result = self.manager.verify(
            output,
            target="mlx",
            tensorfold="/opt/tensorfold",
            runner=lambda *args, **kwargs: 0,
        )
        self.assertEqual(result["kernel_validation"], "passed")
        with self.assertRaisesRegex(ConversionError, "TensorFold refused"):
            self.manager.verify(
                output,
                target="mlx",
                tensorfold="/opt/tensorfold",
                runner=lambda *args, **kwargs: 1,
            )

    def test_nvfp4_output_metadata_is_verified(self):
        output = self.checkpoint(name="nvfp4-output")
        (output / "config.json").write_text(
            json.dumps({
                "model_type": "qwen3_5",
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            }),
            encoding="utf-8",
        )
        result = self.manager.verify(output, target="nvfp4")
        self.assertTrue(result["metadata_valid"])
        self.assertEqual(result["kernel_validation"], "not-run")

    def test_nonempty_output_is_not_overwritten(self):
        source = self.checkpoint()
        output = self.root / "out"
        output.mkdir()
        (output / "keep").write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ConversionError, "not empty"):
            self.manager.plan(source, output, "mlx")

    def test_relative_output_is_resolved_against_the_callers_cwd(self):
        source = self.checkpoint()
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            plan = self.manager.plan(source, "relative-output", "mlx")
        finally:
            os.chdir(previous)
        self.assertEqual(plan["output"], str((self.root / "relative-output").resolve()))


if __name__ == "__main__":
    unittest.main()
