"""CLI for versioned deployment recipes and qualification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .benchmark import BenchmarkError, run_benchmark
from .modelctl import ModelCtl, ModelCtlError
from .service import ServiceError


ROOT = Path(__file__).resolve().parents[2]


def _emit(value: Any, as_json: bool = True) -> None:
    if as_json:
        print(json.dumps(value, indent=2, sort_keys=True))
    elif isinstance(value, dict):
        for key, child in value.items():
            print(f"{key}: {child}")
    elif isinstance(value, list):
        for child in value:
            print(child)
    else:
        print(value)


def _read_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modelctl", description="Manage frozen model deployment recipes and qualification.")
    parser.add_argument("--root", default=str(ROOT), help="suite root")
    commands = parser.add_subparsers(dest="command", required=True)

    list_parser = commands.add_parser("list", help="list versioned deployment recipes")
    list_parser.add_argument("--model")
    list_parser.set_defaults(handler=lambda ctl, args: (ctl.list(args.model), 0))

    show_parser = commands.add_parser("show", help="show a complete frozen recipe")
    show_parser.add_argument("recipe")
    show_parser.set_defaults(handler=lambda ctl, args: (ctl.show(args.recipe), 0))

    verify_parser = commands.add_parser("verify", help="verify recipe structure and source revision")
    verify_parser.add_argument("recipe")
    verify_parser.set_defaults(handler=lambda ctl, args: _verify(ctl, args))

    prepare_parser = commands.add_parser("prepare", help="install/build through the recipe's existing prepare flow")
    prepare_parser.add_argument("recipe")
    prepare_parser.add_argument("--print-command", action="store_true")
    prepare_parser.set_defaults(handler=lambda ctl, args: _prepare(ctl, args))

    candidate_parser = commands.add_parser("candidate", help="clone a baseline into an unqualified candidate")
    candidate_parser.add_argument("baseline")
    candidate_parser.add_argument("deployment")
    candidate_parser.add_argument("--engine-revision")
    candidate_parser.add_argument("--container-digest")
    candidate_parser.add_argument("--recipe-revision")
    candidate_parser.add_argument("--runtime-changes", help="JSON object of runtime overrides")
    candidate_parser.set_defaults(handler=lambda ctl, args: _candidate(ctl, args))

    benchmark_parser = commands.add_parser("benchmark", help="measure a running deployment over OpenAI streaming HTTP")
    benchmark_parser.add_argument("recipe")
    benchmark_parser.add_argument("--url", required=True, help="backend base URL ending in /v1")
    benchmark_parser.add_argument("--served-name", required=True)
    benchmark_parser.add_argument("--suite", help="suite JSON (defaults to benchmarks/qualification-v1.json)")
    benchmark_parser.add_argument("--repeat", type=int, default=1)
    benchmark_parser.add_argument("--stability-seconds", type=float, default=0)
    benchmark_parser.add_argument("--timeout", type=float, default=300)
    benchmark_parser.add_argument("--memory-gib", type=float, help="operator-measured resident memory")
    benchmark_parser.add_argument("--cold-start-s", type=float, help="operator-measured cold start")
    benchmark_parser.add_argument("--switch-time-s", type=float, help="operator-measured model switch time")
    benchmark_parser.add_argument("--output", required=True)
    benchmark_parser.set_defaults(handler=lambda ctl, args: _benchmark(ctl, args))

    compare_parser = commands.add_parser("compare", help="compare baseline and candidate reports without changing preference")
    compare_parser.add_argument("--baseline-report", required=True)
    compare_parser.add_argument("--candidate-report", required=True)
    compare_parser.add_argument("--output", required=True)
    compare_parser.set_defaults(handler=lambda ctl, args: _compare(ctl, args))

    accept_parser = commands.add_parser("accept", help="accept a qualified candidate and make it preferred")
    accept_parser.add_argument("recipe")
    accept_parser.add_argument("--comparison", required=True)
    accept_parser.set_defaults(handler=lambda ctl, args: (ctl.accept(args.recipe, args.comparison), 0))

    preferred_parser = commands.add_parser("preferred", help="show the preferred deployment for a model")
    preferred_parser.add_argument("model")
    preferred_parser.set_defaults(handler=lambda ctl, args: ({"model_id": args.model, "preferred": ctl.preferred(args.model)}, 0))

    rollback_parser = commands.add_parser("rollback", help="restore the previous preferred deployment")
    rollback_parser.add_argument("model")
    rollback_parser.set_defaults(handler=lambda ctl, args: (ctl.rollback(args.model), 0))
    return parser


def _verify(ctl: ModelCtl, args):
    result = ctl.verify(args.recipe)
    return result, 0 if result["ok"] else 1


def _prepare(ctl: ModelCtl, args):
    plan = ctl.prepare(args.recipe, print_command=args.print_command)
    if args.print_command:
        return {"argv": plan["argv"], "cwd": plan["cwd"], "safe_env": plan["safe_env"], "executed": False}, 0
    return {"recipe_id": args.recipe, "status": "prepared", "executed": True}, 0


def _candidate(ctl: ModelCtl, args):
    runtime_changes = _read_json(args.runtime_changes) if args.runtime_changes else None
    value = ctl.create_candidate(
        args.baseline,
        args.deployment,
        engine_revision=args.engine_revision,
        container_digest=args.container_digest,
        recipe_revision=args.recipe_revision,
        runtime_changes=runtime_changes,
    )
    return value, 0


def _benchmark(ctl: ModelCtl, args):
    recipe = ctl.show(args.recipe)
    suite_path = Path(args.suite) if args.suite else ctl.root / "benchmarks" / "qualification-v1.json"
    suite = _read_json(str(suite_path))
    report = run_benchmark(
        recipe,
        args.url,
        args.served_name,
        suite,
        repeats=args.repeat,
        stability_seconds=args.stability_seconds,
        timeout=args.timeout,
        memory_gib=args.memory_gib,
        cold_start_s=args.cold_start_s,
        switch_time_s=args.switch_time_s,
    )
    _write_json(args.output, report)
    return {"output": args.output, "passed": report["summary"]["passed"], "summary": report["summary"]}, 0 if report["summary"]["passed"] else 1


def _compare(ctl: ModelCtl, args):
    comparison = ctl.compare_reports(_read_json(args.baseline_report), _read_json(args.candidate_report))
    _write_json(args.output, comparison)
    return {
        "output": args.output,
        "qualified": comparison["qualified"],
        "failures": comparison["failures"],
        "improvements": comparison["improvements"],
        "preferred_changed": False,
    }, 0 if comparison["qualified"] else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ctl = ModelCtl(Path(args.root).resolve())
    try:
        result, code = args.handler(ctl, args)
        _emit(result)
        return code
    except (ModelCtlError, BenchmarkError, ServiceError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
