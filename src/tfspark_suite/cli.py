"""Command-line interface for the TensorFold Spark recipe suite."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


from . import __version__
from .catalog import Catalog, CatalogError, load_catalog, load_source_lock
from .model import ModelError, ModelManager, describe_command
from .router import RouterManager
from .service import ServiceError, ServiceManager
from .sync import SyncError, ensure_source
from .updates import UpdateError, apply_candidate, build_latest_candidate, check_updates, pin_upstream


ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "recipes.json"
LOCK_PATH = ROOT / "source-lock.json"


def _catalog() -> Catalog:
    return load_catalog(CATALOG_PATH, root=ROOT, verify_scripts=False)


def _selected_profile_ids(catalog: Catalog, selector: str) -> list[str]:
    if selector == "all":
        return sorted(catalog.recipes)
    catalog.recipe(selector)
    return [selector]


def _referenced_source_ids(catalog: Catalog, profile_ids: Iterable[str]) -> list[str]:
    return sorted({catalog.recipe(profile_id)["source_id"] for profile_id in profile_ids})


def _parse_overrides(values: Iterable[str]) -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    for value in values:
        key, separator, env_value = value.partition("=")
        if not separator or not key:
            raise ServiceError(f"--set expects KEY=VALUE, got {value!r}")
        overrides[key] = env_value
    return overrides


def _emit(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict):
                print(f"{key}:")
                for child_key, child_value in value.items():
                    print(f"  {child_key}: {child_value}")
            else:
                print(f"{key}: {value}")
        return
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                print(" - " + ", ".join(f"{key}={value}" for key, value in item.items()))
            else:
                print(f" - {item}")
        return
    print(data)


def cmd_list(args: argparse.Namespace) -> int:
    catalog = _catalog()
    rows = []
    for profile_id, recipe in sorted(catalog.recipes.items()):
        rows.append(
            {
                "profile": profile_id,
                "title": recipe["title"],
                "ranks": recipe["ranks"],
                "source_id": recipe["source_id"],
            }
        )
    _emit(rows, args.json)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    catalog = _catalog()
    recipe = dict(catalog.recipe(args.profile))
    recipe["profile"] = args.profile
    _emit(recipe, args.json)
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    catalog = _catalog()
    lock = load_source_lock(LOCK_PATH)
    profile_ids = _selected_profile_ids(catalog, args.recipe)
    source_ids = _referenced_source_ids(catalog, profile_ids)
    if args.include_upstream:
        source_ids = sorted(set(source_ids) | set(lock["sources"]))

    synced = []
    for source_id in source_ids:
        path = ensure_source(
            ROOT / "sources",
            source_id,
            lock["sources"][source_id],
            refresh=args.refresh,
        )
        synced.append({"source_id": source_id, "path": str(path)})

    # Revalidate launch scripts now that the selected sources are present.
    load_catalog(CATALOG_PATH, root=ROOT, verify_scripts=True)
    _emit({"synced": synced, "refresh": args.refresh}, args.json)
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    catalog = _catalog()
    manager = ServiceManager(ROOT, catalog)
    overrides = _parse_overrides(args.set or [])
    plan = manager.prepare(
        args.profile,
        overrides=overrides,
        print_command=args.print_command,
    )
    if args.print_command:
        print(manager.describe_command(plan))
        for key, value in plan["safe_env"].items():
            print(f"  {key}={value}")
        return 0
    _emit({"profile": args.profile, "status": "prepared"}, args.json)
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    catalog = _catalog()
    manager = ServiceManager(ROOT, catalog)
    overrides = _parse_overrides(args.set or [])
    plan = manager.start(
        args.profile,
        overrides=overrides,
        print_command=args.print_command,
        force=args.force,
    )
    if args.print_command:
        print(manager.describe_command(plan))
        for key, value in plan["safe_env"].items():
            print(f"  {key}={value}")
        return 0
    _emit({"profile": args.profile, "status": "started"}, args.json)
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    catalog = _catalog()
    manager = ServiceManager(ROOT, catalog)
    overrides = _parse_overrides(args.set or [])
    plan = manager.stop(
        args.profile,
        overrides=overrides,
        print_command=args.print_command,
    )
    if args.print_command:
        print(manager.describe_command(plan))
        for key, value in plan["safe_env"].items():
            print(f"  {key}={value}")
        return 0
    _emit({"profile": args.profile, "status": "stopped"}, args.json)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    catalog = _catalog()
    manager = ServiceManager(ROOT, catalog)
    active = manager.read_active()
    _emit(active or {"active": False}, args.json)
    return 0


def _model_manager() -> ModelManager:
    return ModelManager(ROOT)


def cmd_model_list(args: argparse.Namespace) -> int:
    manager = _model_manager()
    rows = []
    for model_id, entry in sorted(manager.models.items()):
        rows.append(
            {
                "model": model_id,
                "title": entry["title"],
                "qualification": entry["qualification"],
            }
        )
    _emit(rows, args.json)
    return 0


def cmd_model_show(args: argparse.Namespace) -> int:
    manager = _model_manager()
    entry = dict(manager.model(args.model))
    entry["model"] = args.model
    _emit(entry, args.json)
    return 0


def cmd_model_prepare(args: argparse.Namespace) -> int:
    manager = _model_manager()
    if args.print_command:
        for command in manager.pull_plan(args.model, resolve_binary=False):
            print(describe_command(command))
        return 0
    outputs = manager.pull(args.model)
    _emit({"model": args.model, "status": "prepared", "outputs": outputs}, args.json)
    return 0


def cmd_model_start(args: argparse.Namespace) -> int:
    manager = _model_manager()
    overrides = _parse_overrides(args.set or [])
    plan = manager.start(
        args.model,
        overrides=overrides,
        print_command=args.print_command,
        foreground=args.foreground,
    )
    if args.print_command:
        print(describe_command(plan["argv"]))
        return 0
    if args.foreground:
        _emit(
            {
                "model": args.model,
                "status": "stopped",
                "exit_code": plan.get("exit_code", 0),
            },
            args.json,
        )
        return int(plan.get("exit_code", 0))
    _emit(
        {
            "model": args.model,
            "status": "started",
            "pid": plan.get("pid"),
            "log": plan.get("log"),
        },
        args.json,
    )
    return 0


def cmd_model_stop(args: argparse.Namespace) -> int:
    manager = _model_manager()
    result = manager.stop(args.model)
    _emit(result, args.json)
    return 0


def cmd_model_status(args: argparse.Namespace) -> int:
    manager = _model_manager()
    _emit(manager.status(), args.json)
    return 0


def _router_manager(args: argparse.Namespace) -> RouterManager:
    config = Path(args.config) if getattr(args, "config", None) else ROOT / "router.json"
    library_root = getattr(args, "library_root", None)
    return RouterManager(ROOT, config, library_root=library_root)


def cmd_router_list(args: argparse.Namespace) -> int:
    _emit(_router_manager(args).list_models(), args.json)
    return 0


def cmd_router_status(args: argparse.Namespace) -> int:
    _emit(_router_manager(args).status(), args.json)
    return 0


def cmd_router_plan(args: argparse.Namespace) -> int:
    _emit(_router_manager(args).activation_plan(args.model, force=args.force), args.json)
    return 0


def cmd_router_activate(args: argparse.Namespace) -> int:
    _emit(_router_manager(args).activate(args.model, force=args.force), args.json)
    return 0


def cmd_router_stop(args: argparse.Namespace) -> int:
    _emit(_router_manager(args).stop(args.model), args.json)
    return 0


def cmd_router_serve(args: argparse.Namespace) -> int:
    from .router_http import create_router_server

    manager = _router_manager(args)
    server = create_router_server(manager, host=args.host, port=args.port)
    host, port = server.server_address[:2]
    print(f"TFSpark router listening on http://{host}:{port}/v1", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


def cmd_check_updates(args: argparse.Namespace) -> int:
    catalog = _catalog()
    lock = load_source_lock(LOCK_PATH)
    if args.all_sources:
        source_ids = sorted(lock["sources"])
    else:
        profile_ids = _selected_profile_ids(catalog, args.recipe)
        source_ids = _referenced_source_ids(catalog, profile_ids)
    selected_lock = dict(lock)
    selected_lock["sources"] = {
        source_id: lock["sources"][source_id] for source_id in source_ids
    }
    result = check_updates(selected_lock)
    _emit(result, args.json)
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    catalog = _catalog()
    lock = load_source_lock(LOCK_PATH)
    if args.all_sources:
        source_ids = sorted(lock["sources"])
    else:
        profile_ids = _selected_profile_ids(catalog, args.recipe)
        source_ids = _referenced_source_ids(catalog, profile_ids)
    output = Path(args.output) if args.output else ROOT / "state" / "source-lock.candidate.json"
    if output.resolve() == LOCK_PATH.resolve():
        raise UpdateError("candidate output must not overwrite source-lock.json")
    path = build_latest_candidate(lock, output, source_ids=source_ids)
    _emit(
        {
            "candidate": str(path),
            "source_ids": source_ids,
            "next": f"tfspark --root {ROOT} apply-candidate {path}",
        },
        args.json,
    )
    return 0


def cmd_apply_candidate(args: argparse.Namespace) -> int:
    # Pass the PATH, not the parsed dict: apply_candidate only writes when given a path
    # (updates.py:158-168); the dict branch is a pure validation — the old call printed
    # "applied" and exited 0 without ever touching source-lock.json (audit H1).
    updated = apply_candidate(args.candidate, LOCK_PATH)
    _emit({"applied": str(args.candidate), "sources": sorted(updated["sources"])}, args.json)
    return 0


def cmd_pin_upstream(args: argparse.Namespace) -> int:
    lock = load_source_lock(LOCK_PATH)
    output = Path(args.output) if args.output else ROOT / "state" / "upstream-lock.candidate.json"
    if output.resolve() == LOCK_PATH.resolve():
        raise UpdateError("candidate output must not overwrite source-lock.json")
    path = pin_upstream(lock, output, args.repo, args.ref, tag=args.tag)
    _emit(
        {
            "candidate": str(path),
            "upstream": {"repo": args.repo, "ref": args.ref, "tag": args.tag or ""},
            "next": f"tfspark --root {ROOT} apply-candidate {path}",
        },
        args.json,
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    catalog = _catalog()
    lock = load_source_lock(LOCK_PATH)
    missing: list[str] = []
    mismatched: list[str] = []
    from .sync import _default_ref_reader

    for profile_id, recipe in sorted(catalog.recipes.items()):
        source_id = recipe["source_id"]
        source_dir = ROOT / "sources" / source_id
        if not source_dir.is_dir():
            missing.append(source_id)
            continue
        actual = _default_ref_reader(source_dir)
        if actual != lock["sources"][source_id]["ref"]:
            mismatched.append(f"{source_id}:{actual}")
    result = {
        "profiles": len(catalog.recipes),
        "missing_sources": missing,
        "mismatched_sources": mismatched,
        "ok": not missing and not mismatched,
    }
    _emit(result, args.json)
    return 0 if result["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tfspark",
        description="Unified launcher for pinned TensorFold DGX Spark recipes.",
    )
    parser.add_argument("--root", default=str(ROOT), help="suite root (defaults to this checkout)")
    parser.add_argument("--version", action="version", version=f"tfspark {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    list_parser = commands.add_parser("list", help="list recipe profiles")
    list_parser.add_argument("--json", action="store_true")
    list_parser.set_defaults(handler=cmd_list)

    show_parser = commands.add_parser("show", help="show one recipe profile")
    show_parser.add_argument("profile")
    show_parser.add_argument("--json", action="store_true")
    show_parser.set_defaults(handler=cmd_show)

    sync_parser = commands.add_parser("sync", help="clone/verify pinned recipe sources")
    sync_parser.add_argument("--recipe", default="all", help="profile id or all")
    sync_parser.add_argument("--refresh", action="store_true", help="replace a changed source checkout")
    sync_parser.add_argument("--include-upstream", action="store_true", help="also sync unreferenced lock sources")
    sync_parser.add_argument("--json", action="store_true")
    sync_parser.set_defaults(handler=cmd_sync)

    prepare_parser = commands.add_parser("prepare", help="run a recipe's prepare flow")
    prepare_parser.add_argument("profile")
    prepare_parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    prepare_parser.add_argument("--print-command", action="store_true")
    prepare_parser.add_argument("--json", action="store_true")
    prepare_parser.set_defaults(handler=cmd_prepare)

    start_parser = commands.add_parser("start", help="start one profile")
    start_parser.add_argument("profile")
    start_parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    start_parser.add_argument("--print-command", action="store_true")
    start_parser.add_argument("--force", action="store_true", help="replace recorded active profile")
    start_parser.add_argument("--json", action="store_true")
    start_parser.set_defaults(handler=cmd_start)

    stop_parser = commands.add_parser("stop", help="stop one profile")
    stop_parser.add_argument("profile")
    stop_parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    stop_parser.add_argument("--print-command", action="store_true")
    stop_parser.add_argument("--json", action="store_true")
    stop_parser.set_defaults(handler=cmd_stop)

    status_parser = commands.add_parser("status", help="show the suite's active profile state")
    status_parser.add_argument("--json", action="store_true")
    status_parser.set_defaults(handler=cmd_status)

    check_parser = commands.add_parser("check-updates", help="compare pinned recipe sources with remote main")
    check_parser.add_argument("--recipe", default="all", help="profile id or all")
    check_parser.add_argument("--all-sources", action="store_true")
    check_parser.add_argument("--json", action="store_true")
    check_parser.set_defaults(handler=cmd_check_updates)

    update_parser = commands.add_parser("update", help="write an explicit source-lock candidate")
    update_parser.add_argument("--recipe", default="all", help="profile id or all")
    update_parser.add_argument(
        "--all-sources",
        action="store_true",
        help="include unreferenced lock sources such as the upstream pin",
    )
    update_parser.add_argument("--output")
    update_parser.add_argument("--json", action="store_true")
    update_parser.set_defaults(handler=cmd_update)

    apply_parser = commands.add_parser("apply-candidate", help="apply an inspected candidate lock")
    apply_parser.add_argument("candidate")
    apply_parser.add_argument("--json", action="store_true")
    apply_parser.set_defaults(handler=cmd_apply_candidate)

    upstream_parser = commands.add_parser("pin-upstream", help="write an explicit upstream-release candidate")
    upstream_parser.add_argument("--repo", required=True)
    upstream_parser.add_argument("--ref", required=True, help="40-character commit SHA")
    upstream_parser.add_argument("--tag")
    upstream_parser.add_argument("--output")
    upstream_parser.add_argument("--json", action="store_true")
    upstream_parser.set_defaults(handler=cmd_pin_upstream)

    verify_parser = commands.add_parser("verify", help="verify synced source pins")
    verify_parser.add_argument("--json", action="store_true")
    verify_parser.set_defaults(handler=cmd_verify)

    model_parser = commands.add_parser("model", help="manage direct TensorFold models")
    model_commands = model_parser.add_subparsers(dest="model_command", required=True)

    model_list_parser = model_commands.add_parser("list", help="list direct models")
    model_list_parser.add_argument("--json", action="store_true")
    model_list_parser.set_defaults(handler=cmd_model_list)

    model_show_parser = model_commands.add_parser("show", help="show one direct model")
    model_show_parser.add_argument("model")
    model_show_parser.add_argument("--json", action="store_true")
    model_show_parser.set_defaults(handler=cmd_model_show)

    model_prepare_parser = model_commands.add_parser("prepare", help="pull a direct model")
    model_prepare_parser.add_argument("model")
    model_prepare_parser.add_argument("--print-command", action="store_true")
    model_prepare_parser.add_argument("--json", action="store_true")
    model_prepare_parser.set_defaults(handler=cmd_model_prepare)

    model_start_parser = model_commands.add_parser("start", help="start a direct model")
    model_start_parser.add_argument("model")
    model_start_parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    model_start_parser.add_argument("--print-command", action="store_true")
    model_start_parser.add_argument(
        "--foreground",
        action="store_true",
        help="run in the foreground instead of background",
    )
    model_start_parser.add_argument("--json", action="store_true")
    model_start_parser.set_defaults(handler=cmd_model_start)

    model_stop_parser = model_commands.add_parser("stop", help="stop a direct model")
    model_stop_parser.add_argument("model")
    model_stop_parser.add_argument("--json", action="store_true")
    model_stop_parser.set_defaults(handler=cmd_model_stop)

    model_status_parser = model_commands.add_parser("status", help="show direct model state")
    model_status_parser.add_argument("--json", action="store_true")
    model_status_parser.set_defaults(handler=cmd_model_status)

    router_parser = commands.add_parser("router", help="route logical models across pinned inference deployments")
    router_parser.add_argument("--config", help="router JSON config (defaults to router.json)")
    router_parser.add_argument(
        "--library-root",
        help="override router.node.library_root; relative paths resolve below the suite root",
    )
    router_commands = router_parser.add_subparsers(dest="router_command", required=True)

    router_list_parser = router_commands.add_parser("list", help="list logical model IDs")
    router_list_parser.add_argument("--json", action="store_true")
    router_list_parser.set_defaults(handler=cmd_router_list)

    router_status_parser = router_commands.add_parser("status", help="show backend health and memory admission state")
    router_status_parser.add_argument("--json", action="store_true")
    router_status_parser.set_defaults(handler=cmd_router_status)

    router_plan_parser = router_commands.add_parser("plan", help="show a deterministic activation plan without executing it")
    router_plan_parser.add_argument("model")
    router_plan_parser.add_argument("--force", action="store_true", help="allow an unaccepted replacement in the plan")
    router_plan_parser.add_argument("--json", action="store_true")
    router_plan_parser.set_defaults(handler=cmd_router_plan)

    router_activate_parser = router_commands.add_parser("activate", help="activate a logical model and admit its backend")
    router_activate_parser.add_argument("model")
    router_activate_parser.add_argument("--force", action="store_true", help="allow an unaccepted replacement")
    router_activate_parser.add_argument("--json", action="store_true")
    router_activate_parser.set_defaults(handler=cmd_router_activate)

    router_stop_parser = router_commands.add_parser("stop", help="stop managed backends for a logical model")
    router_stop_parser.add_argument("model")
    router_stop_parser.add_argument("--json", action="store_true")
    router_stop_parser.set_defaults(handler=cmd_router_stop)

    router_serve_parser = router_commands.add_parser("serve", help="run the OpenAI-compatible router in the foreground")
    router_serve_parser.add_argument("--host", help="listen host (defaults to router.node.host)")
    router_serve_parser.add_argument("--port", type=int, help="listen port (defaults to router.node.port)")
    router_serve_parser.set_defaults(handler=cmd_router_serve)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "root"):
        global ROOT, CATALOG_PATH, LOCK_PATH
        ROOT = Path(args.root).resolve()
        CATALOG_PATH = ROOT / "recipes.json"
        LOCK_PATH = ROOT / "source-lock.json"
    try:
        return int(args.handler(args))
    except (CatalogError, ServiceError, SyncError, UpdateError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
