"""CLI for the TensorFold-native expert streaming addon."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from .streaming import StreamingError, StreamingManager


ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tfstream",
        description="Opt-in TensorFold-native layer-major expert streaming for DGX Spark.",
    )
    parser.add_argument("--config", default=os.environ.get("TFSTREAM_CONFIG", str(ROOT / "streaming.json")))
    parser.add_argument("--lock", default=str(ROOT / "source-lock.json"))
    parser.add_argument("--state-root", default=os.environ.get("TFSTREAM_STATE_ROOT"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list native streaming and adapter recipes")
    commands.add_parser("sync", help="materialize the pinned TensorFold source")
    apply_parser = commands.add_parser("apply", help="apply the native addon to the pinned source")
    apply_parser.add_argument("--reverse", action="store_true", help="reverse the addon patch")
    commands.add_parser("verify-patch", help="check the addon patch against the pinned source (read-only)")
    for name, help_text in (
        ("plan", "print native patch, test, build, and serve plans without running them"),
        ("preflight", "check native build or serving prerequisites"),
        ("test", "run TensorFold CUDA host tests with the addon off and on"),
        ("build", "run host tests and build the native addon for GB10"),
        ("start", "start the qualified native streaming server in the background"),
        ("stop", "stop the managed native streaming server"),
        ("status", "show managed native streaming server state"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("model_id")
        if name == "preflight":
            sub.add_argument("--phase", choices=("build", "serve"), default="build")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manager = StreamingManager(
            root=ROOT,
            config_path=args.config,
            lock_path=args.lock,
            state_root=args.state_root,
        )
        if args.command == "list":
            result = {
                "addon": manager.addon["id"],
                "engine_revision": manager.addon["engine_revision"],
                "models": {
                    model_id: {
                        "format": model["format"],
                        "status": "enabled" if model["enabled"] else "blocked",
                        "support_status": model["support_status"],
                    }
                    for model_id, model in sorted(manager.data["models"].items())
                },
            }
        elif args.command == "sync":
            result = manager.sync()
        elif args.command == "apply":
            result = manager.apply(reverse=args.reverse)
        elif args.command == "verify-patch":
            result = manager.verify_patch()
        elif args.command == "plan":
            result = manager.plan(args.model_id)
        elif args.command == "preflight":
            result = manager.preflight(args.model_id, args.phase, enforce=False)
        elif args.command == "test":
            result = manager.test(args.model_id)
        elif args.command == "build":
            result = manager.build(args.model_id)
        elif args.command == "start":
            result = manager.start(args.model_id)
        elif args.command == "stop":
            result = manager.stop(args.model_id)
        elif args.command == "status":
            result = manager.status(args.model_id)
        else:
            raise StreamingError(f"unsupported command: {args.command}")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if args.command != "preflight" or result["ok"] else 1
    except (StreamingError, ValueError, OSError) as exc:
        print(f"tfstream: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
