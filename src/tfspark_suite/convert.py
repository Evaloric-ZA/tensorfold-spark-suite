"""Checkpoint inspection, conversion planning and verification.

The suite wraps NVIDIA Model Optimizer and mlx-lm instead of implementing its
own quantizers. It never claims that a file format conversion proves that an
inference engine has the required model-specific kernels.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from .runner import atomic_write_json, subprocess_runner


Runner = Callable[..., int]
TARGETS = {"mlx", "nvfp4"}
MLX_BITS = {2, 3, 4, 5, 6, 8}
NVFP4_RECIPES = {
    "nvfp4": "NVFP4_DEFAULT_CFG",
    "nvfp4_mlp_only": "NVFP4_MLP_ONLY_CFG",
    "nvfp4_experts_only": "NVFP4_EXPERTS_ONLY_CFG",
    "nvfp4_omlp_only": "NVFP4_OMLP_ONLY_CFG",
}


class ConversionError(RuntimeError):
    pass


def _read_exact(handle, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ConversionError("truncated GGUF file")
    return data


def _gguf_string(handle) -> str:
    size = struct.unpack("<Q", _read_exact(handle, 8))[0]
    if size > 16 * 1024 * 1024:
        raise ConversionError("unreasonable GGUF string length")
    try:
        return _read_exact(handle, size).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConversionError("invalid UTF-8 in GGUF metadata") from exc


def _gguf_value(handle, value_type: int, depth: int = 0) -> Any:
    if depth > 4:
        raise ConversionError("GGUF metadata arrays are nested too deeply")
    formats = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }
    if value_type in formats:
        fmt, size = formats[value_type]
        return struct.unpack(fmt, _read_exact(handle, size))[0]
    if value_type == 7:
        return bool(_read_exact(handle, 1)[0])
    if value_type == 8:
        return _gguf_string(handle)
    if value_type == 9:
        child_type = struct.unpack("<I", _read_exact(handle, 4))[0]
        count = struct.unpack("<Q", _read_exact(handle, 8))[0]
        if count > 1_000_000:
            raise ConversionError("unreasonable GGUF metadata array length")
        return [_gguf_value(handle, child_type, depth + 1) for _ in range(count)]
    raise ConversionError(f"unsupported GGUF metadata value type: {value_type}")


def inspect_gguf(path: Path) -> Dict[str, Any]:
    with path.open("rb") as handle:
        if _read_exact(handle, 4) != b"GGUF":
            raise ConversionError(f"invalid GGUF magic: {path}")
        version, tensor_count, metadata_count = struct.unpack("<IQQ", _read_exact(handle, 20))
        if version not in (1, 2, 3):
            raise ConversionError(f"unsupported GGUF version: {version}")
        if metadata_count > 100_000:
            raise ConversionError("unreasonable GGUF metadata count")
        metadata: Dict[str, Any] = {}
        for _ in range(metadata_count):
            key = _gguf_string(handle)
            value_type = struct.unpack("<I", _read_exact(handle, 4))[0]
            metadata[key] = _gguf_value(handle, value_type)
    return {
        "path": str(path.resolve()),
        "format": "gguf",
        "gguf_version": version,
        "tensor_count": tensor_count,
        "architecture": metadata.get("general.architecture"),
        "name": metadata.get("general.name"),
        "file_type": metadata.get("general.file_type"),
        "size_bytes": path.stat().st_size,
        "metadata": metadata,
    }


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConversionError(f"required file is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConversionError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConversionError(f"expected a JSON object in {path}")
    return data


def inspect_checkpoint(path: os.PathLike[str] | str) -> Dict[str, Any]:
    source = Path(path).expanduser()
    if source.is_file() and source.suffix.lower() == ".gguf":
        return inspect_gguf(source)
    if not source.is_dir():
        raise ConversionError(
            f"input must be a GGUF file or a complete Hugging Face checkpoint directory: {source}"
        )
    config = _load_json(source / "config.json")
    weights = sorted(source.glob("*.safetensors"))
    if not weights:
        raise ConversionError(f"no .safetensors weights found in {source}")
    model_type = config.get("model_type")
    if not model_type and isinstance(config.get("text_config"), dict):
        model_type = config["text_config"].get("model_type")
    quantization = config.get("quantization_config", config.get("quantization"))
    return {
        "path": str(source.resolve()),
        "format": "safetensors",
        "model_type": model_type,
        "architectures": config.get("architectures", []),
        "quantization": quantization,
        "already_quantized": bool(quantization) or (source / "hf_quant_config.json").is_file(),
        "safetensors_files": len(weights),
        "size_bytes": sum(item.stat().st_size for item in weights),
        "config": config,
    }


def _contains_nvfp4(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_contains_nvfp4(child) for child in value.values())
    if isinstance(value, list):
        return any(_contains_nvfp4(child) for child in value)
    return isinstance(value, str) and "nvfp4" in value.lower()


class ConversionManager:
    def __init__(
        self,
        root: os.PathLike[str] | str,
        profiles_path: Optional[os.PathLike[str] | str] = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.profiles_path = Path(profiles_path) if profiles_path else self.root / "conversion-profiles.json"
        self.profiles = _load_json(self.profiles_path)
        if self.profiles.get("schema_version") != 1:
            raise ConversionError("unsupported conversion-profiles schema_version")

    def inspect(self, source: os.PathLike[str] | str) -> Dict[str, Any]:
        return inspect_checkpoint(source)

    def support(self) -> Dict[str, Any]:
        return self.profiles

    def _support(
        self,
        model_type: Optional[str],
        target: str,
        allow_unqualified: bool,
    ) -> Dict[str, str]:
        family = self.profiles["families"].get(model_type or "")
        if family and target in family["targets"]:
            return {
                "conversion": "family-candidate",
                "gb10_kernels": "candidate",
                "family": family["title"],
            }
        reason = (
            f"no TensorFold {target} path is documented for model_type {model_type!r}"
            if family
            else f"model_type {model_type!r} is not in the TensorFold conversion matrix"
        )
        if not allow_unqualified:
            raise ConversionError(reason + "; pass --allow-unqualified to convert without a serving claim")
        return {
            "conversion": "unqualified",
            "gb10_kernels": "unsupported" if family else "unknown",
            "family": family["title"] if family else "unknown",
            "reason": reason,
        }

    def plan(
        self,
        source: os.PathLike[str] | str,
        output: os.PathLike[str] | str,
        target: str,
        *,
        python: Optional[str] = None,
        bits: int = 4,
        group_size: Optional[int] = None,
        recipe: str = "nvfp4_mlp_only",
        calibration_text: Optional[os.PathLike[str] | str] = None,
        calib_size: int = 128,
        calib_seq: int = 512,
        allow_unqualified: bool = False,
        allow_requantize: bool = False,
        trust_remote_code: bool = False,
    ) -> Dict[str, Any]:
        if target not in TARGETS:
            raise ConversionError(f"target must be one of {sorted(TARGETS)}")
        report = self.inspect(source)
        if report["format"] == "gguf":
            raise ConversionError(
                "GGUF inputs require the original Hugging Face safetensors checkpoint; "
                "generic lossless GGUF dequantization is not available"
            )
        if report["already_quantized"] and not allow_requantize:
            raise ConversionError(
                "source is already quantized; use the original BF16/FP16 checkpoint or pass --allow-requantize"
            )
        destination = Path(output).expanduser()
        if not destination.is_absolute():
            destination = Path.cwd() / destination
        destination = destination.resolve()
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise ConversionError(f"output directory is not empty: {destination}")
        support = self._support(report.get("model_type"), target, allow_unqualified)
        interpreter = python or os.environ.get("TFCONVERT_PYTHON") or sys.executable
        parameters: Dict[str, Any] = {
            "allow_requantize": allow_requantize,
            "trust_remote_code": trust_remote_code,
        }

        if target == "mlx":
            if bits not in MLX_BITS:
                raise ConversionError(f"MLX bits must be one of {sorted(MLX_BITS)}")
            family = self.profiles["families"].get(report.get("model_type") or "")
            target_profile = family["targets"].get("mlx", {}) if family else {}
            allowed_groups = target_profile.get("group_sizes", [32, 64, 128])
            default_group = (
                allowed_groups[0]
                if target_profile
                else self.profiles["defaults"]["mlx"]["group_size"]
            )
            selected_group = group_size or default_group
            if selected_group not in allowed_groups:
                raise ConversionError(
                    f"model_type {report.get('model_type')} admits MLX group sizes {allowed_groups}, not {selected_group}"
                )
            parameters.update({"bits": bits, "group_size": selected_group, "mode": "affine"})
            command = [
                interpreter,
                "-m",
                "mlx_lm",
                "convert",
                "--hf-path",
                report["path"],
                "--mlx-path",
                str(destination),
                "-q",
                "--q-bits",
                str(bits),
                "--q-group-size",
                str(selected_group),
                "--q-mode",
                "affine",
            ]
        else:
            if recipe not in NVFP4_RECIPES:
                raise ConversionError(f"NVFP4 recipe must be one of {sorted(NVFP4_RECIPES)}")
            if not calibration_text:
                raise ConversionError("NVFP4 conversion requires --calibration-text")
            calibration = Path(calibration_text).expanduser()
            if not calibration.is_file():
                raise ConversionError(f"calibration text not found: {calibration}")
            if calib_size < 1 or calib_seq < 1:
                raise ConversionError("calib-size and calib-seq must be positive")
            parameters.update(
                {
                    "recipe": recipe,
                    "modelopt_config": NVFP4_RECIPES[recipe],
                    "calibration_text": str(calibration.resolve()),
                    "calib_size": calib_size,
                    "calib_seq": calib_seq,
                }
            )
            command = [
                interpreter,
                str(self.root / "tools" / "nvfp4_convert.py"),
                "--input",
                report["path"],
                "--output",
                str(destination),
                "--recipe",
                recipe,
                "--calibration-text",
                str(calibration.resolve()),
                "--calib-size",
                str(calib_size),
                "--calib-seq",
                str(calib_seq),
            ]
        if trust_remote_code:
            command.append("--trust-remote-code")
        return {
            "schema_version": 1,
            "source": {key: value for key, value in report.items() if key != "config"},
            "output": str(destination),
            "target": target,
            "support": support,
            "parameters": parameters,
            "command": command,
            "kernel_validation": "requires tensorfold info after conversion",
        }

    def convert(
        self,
        source: os.PathLike[str] | str,
        output: os.PathLike[str] | str,
        target: str,
        *,
        runner: Runner = subprocess_runner,
        tensorfold: Optional[str] = None,
        **options: Any,
    ) -> Dict[str, Any]:
        plan = self.plan(source, output, target, **options)
        code = runner(plan["command"], cwd=self.root, env=os.environ.copy())
        if code != 0:
            raise ConversionError(f"converter failed with exit status {code}")
        verification = self.verify(output, target=target, tensorfold=tensorfold, runner=runner)
        receipt = {**plan, "verification": verification}
        atomic_write_json(Path(output) / "conversion-receipt.json", receipt)
        return verification

    def verify(
        self,
        output: os.PathLike[str] | str,
        *,
        target: Optional[str] = None,
        tensorfold: Optional[str] = None,
        runner: Runner = subprocess_runner,
    ) -> Dict[str, Any]:
        destination = Path(output).expanduser()
        receipt_path = destination / "conversion-receipt.json"
        if target is None and receipt_path.is_file():
            target = _load_json(receipt_path).get("target")
        if target not in TARGETS:
            raise ConversionError("verify requires --target mlx or --target nvfp4")
        report = self.inspect(destination)
        if report["format"] != "safetensors":
            raise ConversionError("converted output must be a safetensors checkpoint")
        config = report["config"]
        if target == "mlx":
            quantization = config.get("quantization", config.get("quantization_config"))
            if not isinstance(quantization, dict):
                raise ConversionError("converted MLX checkpoint has no quantization metadata")
            if quantization.get("bits") not in MLX_BITS or not quantization.get("group_size"):
                raise ConversionError("converted MLX checkpoint has invalid quantization metadata")
            if quantization.get("mode", "affine") != "affine":
                raise ConversionError("only MLX affine checkpoints are admitted by this suite")
        else:
            quant_config = config.get("quantization_config")
            if (destination / "hf_quant_config.json").is_file():
                quant_config = _load_json(destination / "hf_quant_config.json")
            if not _contains_nvfp4(quant_config):
                raise ConversionError("converted checkpoint has no NVFP4 quantization metadata")
        result = {
            "output": str(destination.resolve()),
            "target": target,
            "metadata_valid": True,
            "kernel_validation": "not-run",
        }
        if tensorfold:
            code = runner([tensorfold, "info", str(destination.resolve())], capture=True)
            if code != 0:
                raise ConversionError(
                    "checkpoint metadata is valid, but TensorFold refused it; "
                    "the required model-specific kernels are not admitted"
                )
            result["kernel_validation"] = "passed"
        return result
