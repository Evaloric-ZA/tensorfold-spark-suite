#!/usr/bin/env python3
"""Calibrated Hugging Face -> NVFP4 conversion using NVIDIA Model Optimizer.

Heavy dependencies are imported inside main so --help works in the control-plane
Python environment. Run this with the converter environment on a CUDA host.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path


RECIPES = {
    "nvfp4": "NVFP4_DEFAULT_CFG",
    "nvfp4_mlp_only": "NVFP4_MLP_ONLY_CFG",
    "nvfp4_experts_only": "NVFP4_EXPERTS_ONLY_CFG",
    "nvfp4_omlp_only": "NVFP4_OMLP_ONLY_CFG",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="complete Hugging Face checkpoint directory")
    parser.add_argument("--output", required=True, help="new or empty output directory")
    parser.add_argument("--recipe", choices=sorted(RECIPES), default="nvfp4_mlp_only")
    parser.add_argument("--calibration-text", required=True, help="UTF-8 text, one calibration sample per nonempty line")
    parser.add_argument("--calib-size", type=int, default=128)
    parser.add_argument("--calib-seq", type=int, default=512)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def main() -> int:
    args = build_parser().parse_args()
    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    calibration = Path(args.calibration_text).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"output directory is not empty: {output}")
    if args.calib_size < 1 or args.calib_seq < 1:
        raise ValueError("--calib-size and --calib-seq must be positive")
    samples = [line.strip() for line in calibration.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not samples:
        raise ValueError(f"calibration file has no nonempty samples: {calibration}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import modelopt.torch.quantization as mtq
        from modelopt.torch.export import export_hf_checkpoint
    except ImportError as exc:
        raise RuntimeError(
            "NVFP4 converter dependencies are missing. Use a CUDA Python environment with "
            "torch, transformers, accelerate and nvidia-modelopt[hf]."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("NVFP4 calibration requires a CUDA GPU; run this on the GB10 or another supported NVIDIA host")
    if args.trust_remote_code:
        print("trust_remote_code enabled; use only a reviewed Hugging Face repository", file=sys.stderr)

    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype="auto",
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    input_device = model.get_input_embeddings().weight.device

    def forward_loop(current_model):
        with torch.inference_mode():
            for index in range(args.calib_size):
                text = samples[index % len(samples)]
                batch = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.calib_seq,
                )
                batch = {key: value.to(input_device) for key, value in batch.items()}
                current_model(**batch)

    config_name = RECIPES[args.recipe]
    if not hasattr(mtq, config_name):
        raise RuntimeError(
            f"installed Model Optimizer lacks {config_name}; use a release with NVFP4 HF PTQ support"
        )
    quant_config = getattr(mtq, config_name)
    model = mtq.quantize(model, quant_config, forward_loop)
    mtq.print_quant_summary(model)
    with torch.inference_mode():
        export_hf_checkpoint(model, str(output))
    tokenizer.save_pretrained(str(output))

    receipt = {
        "schema_version": 1,
        "source": str(source),
        "output": str(output),
        "recipe": args.recipe,
        "modelopt_config": config_name,
        "calibration_text": str(calibration),
        "calib_size": args.calib_size,
        "calib_seq": args.calib_seq,
        "versions": {
            "torch": _version("torch"),
            "transformers": _version("transformers"),
            "nvidia-modelopt": _version("nvidia-modelopt"),
        },
    }
    (output / "nvfp4-conversion.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
