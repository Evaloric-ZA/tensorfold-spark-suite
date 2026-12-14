"""Command-line interface for checkpoint conversion and kernel admission checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .convert import ConversionError, ConversionManager, NVFP4_RECIPES


ROOT = Path(__file__).resolve().parents[2]


def _emit(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _conversion_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", help="GGUF file or complete Hugging Face safetensors directory")
    parser.add_argument("--target", required=True, choices=("mlx", "nvfp4"))
    parser.add_argument("--output", required=True, help="new or empty output directory")
    parser.add_argument("--python", help="converter Python interpreter (or TFCONVERT_PYTHON)")
    parser.add_argument("--bits", type=int, default=4, help="MLX affine bits (default: 4)")
    parser.add_argument("--group-size", type=int, help="MLX group size; family default when omitted")
    parser.add_argument("--recipe", choices=sorted(NVFP4_RECIPES), default="nvfp4_mlp_only")
    parser.add_argument("--calibration-text", help="local UTF-8 calibration text for NVFP4")
    parser.add_argument("--calib-size", type=int, default=128)
    parser.add_argument("--calib-seq", type=int, default=512)
    parser.add_argument("--allow-unqualified", action="store_true", help="convert without a TensorFold serving claim")
    parser.add_argument("--allow-requantize", action="store_true", help="allow an already quantized source")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="execute reviewed Hugging Face custom code; off by default",
    )


def _options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "python": args.python,
        "bits": args.bits,
        "group_size": args.group_size,
        "recipe": args.recipe,
        "calibration_text": args.calibration_text,
        "calib_size": args.calib_size,
        "calib_seq": args.calib_seq,
        "allow_unqualified": args.allow_unqualified,
        "allow_requantize": args.allow_requantize,
        "trust_remote_code": args.trust_remote_code,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tfconvert",
        description="Convert HF safetensors to MLX or NVFP4 and verify TensorFold admission.",
    )
    parser.add_argument("--root", default=str(ROOT), help="suite root")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="inspect GGUF or a safetensors checkpoint")
    inspect_parser.add_argument("source")
    inspect_parser.set_defaults(handler=lambda ctl, args: (ctl.inspect(args.source), 0))

    support_parser = commands.add_parser("support", help="show the TensorFold conversion support matrix")
    support_parser.set_defaults(handler=lambda ctl, args: (ctl.support(), 0))

    plan_parser = commands.add_parser("plan", help="print a conversion plan without executing it")
    _conversion_options(plan_parser)
    plan_parser.set_defaults(handler=_plan)

    convert_parser = commands.add_parser("convert", help="run ModelOpt or mlx-lm and write a receipt")
    _conversion_options(convert_parser)
    convert_parser.add_argument("--print-command", action="store_true")
    convert_parser.add_argument("--tensorfold", help="TensorFold binary used for the info admission check")
    convert_parser.set_defaults(handler=_convert)

    verify_parser = commands.add_parser("verify", help="verify output metadata and optionally TensorFold admission")
    verify_parser.add_argument("output")
    verify_parser.add_argument("--target", choices=("mlx", "nvfp4"))
    verify_parser.add_argument("--tensorfold", help="TensorFold binary used for the info admission check")
    verify_parser.set_defaults(handler=_verify)
    return parser


def _plan(ctl: ConversionManager, args: argparse.Namespace):
    return ctl.plan(args.source, args.output, args.target, **_options(args)), 0


def _convert(ctl: ConversionManager, args: argparse.Namespace):
    if args.print_command:
        plan = ctl.plan(args.source, args.output, args.target, **_options(args))
        return {**plan, "executed": False}, 0
    result = ctl.convert(
        args.source,
        args.output,
        args.target,
        tensorfold=args.tensorfold,
        **_options(args),
    )
    return {**result, "executed": True}, 0


def _verify(ctl: ConversionManager, args: argparse.Namespace):
    return ctl.verify(args.output, target=args.target, tensorfold=args.tensorfold), 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        ctl = ConversionManager(Path(args.root).resolve())
        result, code = args.handler(ctl, args)
        _emit(result)
        return code
    except (ConversionError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
