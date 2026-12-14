"""Logical-model routing, memory admission, and deployment lifecycle."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

from .model import ModelManager
from .service import ServiceManager, operation_lock


_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_SECRET_PARTS = ("api_key", "apikey", "credential", "password", "private_key", "secret", "token")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class RouterError(RuntimeError):
    def __init__(self, message: str, *, code: str = "router_error", http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RouterError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise RouterError(f"{label} must be an object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RouterError(f"{label} must be a non-empty string")
    return value


def _safe_id(value: Any, label: str) -> str:
    value = _string(value, label)
    if not _SAFE_ID.fullmatch(value):
        raise RouterError(f"{label} is not a safe identifier: {value!r}")
    return value


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise RouterError(f"{label} must be boolean")
    return value


def _number(value: Any, label: str, *, minimum: float = 0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouterError(f"{label} must be numeric")
    if value < minimum:
        raise RouterError(f"{label} must be at least {minimum}")
    return value


def _argv(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise RouterError(f"{label} must be a non-empty argument list")
    if not all(isinstance(item, (str, int, float)) and not isinstance(item, bool) for item in value):
        raise RouterError(f"{label} entries must be scalar")
    return [str(item) for item in value]


def _base_url(value: Any, label: str) -> str:
    value = _string(value, label).rstrip("/")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise RouterError(f"{label} must be an HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise RouterError(f"{label} must not contain credentials, a query, or a fragment")
    if not parsed.path.endswith("/v1"):
        raise RouterError(f"{label} must end in /v1")
    return value


def _validate_env(value: Any, label: str) -> Dict[str, str]:
    env = _object(value, label)
    result = {}
    for key, child in env.items():
        if not isinstance(key, str) or not key or key[0].isdigit() or not key.replace("_", "").isalnum():
            raise RouterError(f"{label} contains an invalid environment variable name")
        if any(part in key.lower() for part in _SECRET_PARTS):
            raise RouterError(f"{label} contains secret-like key {key}; use the process environment")
        if not isinstance(child, (str, int, float)) or isinstance(child, bool):
            raise RouterError(f"{label}.{key} must be scalar")
        result[key] = str(child)
    return result


def load_router_config(path: os.PathLike[str] | str) -> Dict[str, Any]:
    config_path = Path(path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)
    except FileNotFoundError as exc:
        raise RouterError(f"router config not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise RouterError(f"invalid router JSON: {exc}") from exc

    data = _object(data, "router config")
    if data.get("schema_version") != 1:
        raise RouterError("unsupported router schema_version (expected 1)")
    node = _object(data.get("node"), "router.node")
    override = os.environ.get("TFSPARK_LIBRARY_ROOT")
    if override:
        if not Path(override).is_absolute():
            raise RouterError("TFSPARK_LIBRARY_ROOT must be an absolute path")
        node["library_root"] = override
    _safe_id(node.get("id"), "router.node.id")
    node["host"] = _string(node.get("host", "127.0.0.1"), "router.node.host")
    port = node.get("port", 9000)
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise RouterError("router.node.port must be an integer from 1 to 65535")
    node["port"] = port
    library_root = Path(_string(node.get("library_root"), "router.node.library_root")).expanduser()
    if not library_root.is_absolute():
        raise RouterError("router.node.library_root must be absolute")
    node["library_root"] = str(library_root)
    node["memory_total_gib"] = _number(node.get("memory_total_gib"), "router.node.memory_total_gib", minimum=0.001)
    node["memory_reserved_gib"] = _number(node.get("memory_reserved_gib", 0), "router.node.memory_reserved_gib")
    if node["memory_reserved_gib"] >= node["memory_total_gib"]:
        raise RouterError("router.node.memory_reserved_gib must be below memory_total_gib")
    max_large = node.get("max_large_models", 1)
    if isinstance(max_large, bool) or not isinstance(max_large, int) or max_large < 1:
        raise RouterError("router.node.max_large_models must be a positive integer")
    node["max_large_models"] = max_large
    node["activate_on_demand"] = _boolean(node.get("activate_on_demand", False), "router.node.activate_on_demand")
    node["allow_remote_access"] = _boolean(node.get("allow_remote_access", False), "router.node.allow_remote_access")
    node["startup_timeout_s"] = _number(node.get("startup_timeout_s", 120), "router.node.startup_timeout_s", minimum=0.001)
    node["proxy_timeout_s"] = _number(node.get("proxy_timeout_s", 3600), "router.node.proxy_timeout_s", minimum=0.001)
    max_bytes = node.get("request_max_bytes", 64 * 1024 * 1024)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise RouterError("router.node.request_max_bytes must be a positive integer")
    node["request_max_bytes"] = max_bytes

    deployments = _object(data.get("deployments"), "router.deployments")
    if not deployments:
        raise RouterError("router.deployments must not be empty")
    for deployment_id, raw in list(deployments.items()):
        _safe_id(deployment_id, "deployment id")
        deployment = _object(raw, f"deployment {deployment_id}")
        deployment["id"] = deployment_id
        kind = deployment.get("kind")
        if kind not in ("external", "direct", "recipe", "command"):
            raise RouterError(f"deployment {deployment_id}.kind must be external, direct, recipe, or command")
        deployment["base_url"] = _base_url(deployment.get("base_url"), f"deployment {deployment_id}.base_url")
        deployment["served_name"] = _string(deployment.get("served_name"), f"deployment {deployment_id}.served_name")
        deployment["memory_gib"] = _number(deployment.get("memory_gib"), f"deployment {deployment_id}.memory_gib")
        deployment["large"] = _boolean(deployment.get("large", True), f"deployment {deployment_id}.large")
        deployment["accepted"] = _boolean(deployment.get("accepted", False), f"deployment {deployment_id}.accepted")
        deployment["active_hint"] = _boolean(deployment.get("active_hint", False), f"deployment {deployment_id}.active_hint")
        deployment["health_path"] = _string(deployment.get("health_path", "/health"), f"deployment {deployment_id}.health_path")
        if not deployment["health_path"].startswith("/"):
            raise RouterError(f"deployment {deployment_id}.health_path must start with /")
        deployment["startup_timeout_s"] = _number(
            deployment.get("startup_timeout_s", node["startup_timeout_s"]),
            f"deployment {deployment_id}.startup_timeout_s",
            minimum=0.001,
        )
        deployment["env"] = _validate_env(deployment.get("env", {}), f"deployment {deployment_id}.env")
        engine = _object(deployment.get("engine"), f"deployment {deployment_id}.engine")
        _string(engine.get("name"), f"deployment {deployment_id}.engine.name")
        _string(engine.get("revision"), f"deployment {deployment_id}.engine.revision")
        if "binary" in engine and engine["binary"] is not None:
            binary = Path(_string(engine["binary"], f"deployment {deployment_id}.engine.binary")).expanduser()
            if not binary.is_absolute():
                raise RouterError(f"deployment {deployment_id}.engine.binary must be absolute")
            engine["binary"] = str(binary)
        if "image" in engine:
            image = _string(engine["image"], f"deployment {deployment_id}.engine.image")
            if not re.search(r"@sha256:[0-9a-f]{64}$", image):
                raise RouterError(f"deployment {deployment_id}.engine.image must be pinned by sha256 digest")
        model_path = deployment.get("model_path")
        if model_path is not None:
            model_path = Path(_string(model_path, f"deployment {deployment_id}.model_path"))
            if model_path.is_absolute() or ".." in model_path.parts:
                raise RouterError(f"deployment {deployment_id}.model_path must stay below library_root")
            deployment["model_path"] = str(model_path)
        if kind == "direct":
            _string(deployment.get("model"), f"deployment {deployment_id}.model")
        elif kind == "recipe":
            _string(deployment.get("profile"), f"deployment {deployment_id}.profile")
        elif kind == "command":
            deployment["start"] = _argv(deployment.get("start"), f"deployment {deployment_id}.start")
            deployment["stop"] = _argv(deployment.get("stop"), f"deployment {deployment_id}.stop")
            if "cwd" in deployment:
                _string(deployment["cwd"], f"deployment {deployment_id}.cwd")
        if deployment.get("recipe_id") is not None:
            recipe_id = _string(deployment["recipe_id"], f"deployment {deployment_id}.recipe_id")
            if len(recipe_id.split("/")) != 2 or not all(_SAFE_ID.fullmatch(part) for part in recipe_id.split("/")):
                raise RouterError(f"deployment {deployment_id}.recipe_id must be model/deployment")

    logical_models = _object(data.get("logical_models"), "router.logical_models")
    if not logical_models:
        raise RouterError("router.logical_models must not be empty")
    for logical_id, raw in logical_models.items():
        _safe_id(logical_id, "logical model id")
        logical = _object(raw, f"logical model {logical_id}")
        backends = logical.get("backends")
        if not isinstance(backends, list) or not backends or not all(isinstance(item, str) for item in backends):
            raise RouterError(f"logical model {logical_id}.backends must be a non-empty string list")
        if len(set(backends)) != len(backends):
            raise RouterError(f"logical model {logical_id}.backends contains duplicates")
        for backend in backends:
            if backend not in deployments:
                raise RouterError(f"logical model {logical_id} references unknown deployment {backend}")
        logical["id"] = logical_id
        logical["title"] = logical.get("title", logical_id)
        if logical.get("channel") is not None:
            _safe_id(logical["channel"], f"logical model {logical_id}.channel")
    return data


class RouterManager:
    def __init__(
        self,
        root: os.PathLike[str] | str,
        config_path: Optional[os.PathLike[str] | str] = None,
        *,
        starter: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        stopper: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], None]] = None,
        preflight: Optional[Callable[[Mapping[str, Any]], None]] = None,
        health_checker: Optional[Callable[[Mapping[str, Any]], bool]] = None,
        clock: Callable[[], str] = _utc_now,
        sleeper: Callable[[float], None] = time.sleep,
        library_root: Optional[os.PathLike[str] | str] = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.config_path = Path(config_path) if config_path else self.root / "router.json"
        self.config = load_router_config(self.config_path)
        self.node = self.config["node"]
        if library_root is not None:
            override = Path(library_root).expanduser()
            if not override.is_absolute():
                override = self.root / override
            self.node["library_root"] = str(override.resolve())
        self.deployments = self.config["deployments"]
        self.logical_models = self.config["logical_models"]
        self.state_root = self.root / "state"
        self.state_path = self.state_root / "router.json"
        self.log_dir = self.state_root / "router-logs"
        self.clock = clock
        self.sleeper = sleeper
        self._starter = starter or self._start_deployment
        self._stopper = stopper or self._stop_deployment
        self._preflight = preflight or self._preflight_deployment
        self._health_checker = health_checker or self._http_health
        self._catalog = None
        self._service_manager = None

    def list_models(self) -> list[Dict[str, Any]]:
        return [
            {"model": logical_id, "title": logical.get("title", logical_id), "backends": list(logical["backends"])}
            for logical_id, logical in sorted(self.logical_models.items())
        ]

    def deployment(self, deployment_id: str) -> Dict[str, Any]:
        try:
            return self.deployments[deployment_id]
        except KeyError as exc:
            raise RouterError(f"unknown deployment: {deployment_id}") from exc

    def logical(self, logical_id: str) -> Dict[str, Any]:
        try:
            return self.logical_models[logical_id]
        except KeyError as exc:
            raise RouterError(f"unknown logical model: {logical_id}", code="model_not_found", http_status=404) from exc

    def _read_state(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"schema_version": 1, "active": {}}
        except json.JSONDecodeError as exc:
            raise RouterError(f"corrupt router state: {self.state_path}: {exc}", http_status=500) from exc
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("active"), dict):
            raise RouterError("unsupported router state schema", http_status=500)
        return data

    def _write_state(self, data: Mapping[str, Any]) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_name(f"{self.state_path.name}.tmp.{os.getpid()}")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.state_path)

    def _healthy(self, deployment_id: str) -> bool:
        try:
            return bool(self._health_checker(self.deployment(deployment_id)))
        except Exception:
            return False

    def _active_records(self) -> Dict[str, Dict[str, Any]]:
        active = dict(self._read_state()["active"])
        result = {}
        for deployment_id, record in active.items():
            if deployment_id not in self.deployments:
                raise RouterError(f"router state references unknown deployment {deployment_id}", http_status=500)
            result[deployment_id] = {**record, "deployment": deployment_id, "managed": True}
        for deployment_id, deployment in self.deployments.items():
            if deployment_id in result:
                continue
            if deployment["active_hint"] or (deployment["kind"] == "external" and self._healthy(deployment_id)):
                result[deployment_id] = {
                    "deployment": deployment_id,
                    "managed": False,
                    "started_at": None,
                }
        return result

    def _recipe(self, recipe_id: str):
        from .modelctl import ModelCtl, ModelCtlError

        try:
            return ModelCtl(self.root).show(recipe_id)
        except ModelCtlError as exc:
            raise RouterError(f"deployment recipe {recipe_id} is unavailable: {exc}", http_status=500) from exc

    def _preferred_backend(self, logical_id: str) -> Optional[str]:
        logical = self.logical(logical_id)
        channel = logical.get("channel")
        if not channel:
            return None
        from .modelctl import ModelCtl, ModelCtlError

        try:
            preferred = ModelCtl(self.root).preferred(channel)
        except ModelCtlError as exc:
            raise RouterError(f"modelctl channel {channel} is unavailable: {exc}", http_status=500) from exc
        backends = logical["backends"]
        matches = [
            backend
            for backend in backends
            if self.deployment(backend).get("recipe_id", "").rsplit("/", 1)[-1] == preferred
        ]
        if not matches:
            raise RouterError(
                f"modelctl preferred deployment {preferred} for channel {channel} is not configured for logical model {logical_id}",
                code="preference_mismatch",
                http_status=500,
            )
        backend = matches[0]
        recipe_id = self.deployment(backend).get("recipe_id")
        if recipe_id and self._recipe(recipe_id)["qualification"]["status"] not in {"baseline", "passed"}:
            raise RouterError(
                f"modelctl preferred recipe {recipe_id} is not qualified for routing",
                code="preference_not_qualified",
                http_status=409,
            )
        return backend

    def _select_backend(self, logical_id: str, active: Mapping[str, Any]) -> str:
        preferred = self._preferred_backend(logical_id)
        if preferred:
            return preferred
        backends = self.logical(logical_id)["backends"]
        for deployment_id in backends:
            if deployment_id in active:
                return deployment_id
        for deployment_id in backends:
            deployment = self.deployment(deployment_id)
            if deployment["kind"] != "external" or self._healthy(deployment_id):
                return deployment_id
        return backends[0]

    def activation_plan(self, logical_id: str, *, force: bool = False) -> Dict[str, Any]:
        self.logical(logical_id)
        active = self._active_records()
        target_id = self._select_backend(logical_id, active)
        target = self.deployment(target_id)
        available = self.node["memory_total_gib"] - self.node["memory_reserved_gib"]
        if target["memory_gib"] > available:
            raise RouterError(
                f"deployment {target_id} needs {target['memory_gib']} GiB but only {available} GiB is available",
                code="insufficient_memory",
                http_status=409,
            )

        working = dict(active)
        if target_id not in working:
            working[target_id] = {"deployment": target_id, "managed": target["kind"] != "external"}
        candidates = [record for deployment_id, record in working.items() if deployment_id != target_id]
        candidates.sort(
            key=lambda record: (
                not record["managed"],
                not self.deployment(record["deployment"])["large"],
                -self.deployment(record["deployment"])["memory_gib"],
                record.get("started_at") or "",
                record["deployment"],
            )
        )
        stop = []

        def usage(records: Iterable[Mapping[str, Any]]) -> tuple[float, int]:
            selected = list(records)
            memory = sum(self.deployment(item["deployment"])["memory_gib"] for item in selected)
            large = sum(bool(self.deployment(item["deployment"])["large"]) for item in selected)
            return memory, large

        while True:
            memory, large = usage(working.values())
            if memory <= available and large <= self.node["max_large_models"]:
                break
            if not candidates:
                raise RouterError("no reversible admission plan fits the memory/large-model budget", code="insufficient_memory", http_status=409)
            candidate = candidates.pop(0)
            deployment_id = candidate["deployment"]
            if not candidate["managed"]:
                raise RouterError(
                    f"unmanaged deployment {deployment_id} blocks admission; stop it explicitly first",
                    code="unmanaged_active",
                    http_status=409,
                )
            stop.append(deployment_id)
            working.pop(deployment_id, None)

        if stop and not target["accepted"] and not force:
            raise RouterError(
                f"replacement {target_id} is not accepted; benchmark and accept it before displacing a working deployment",
                code="replacement_not_accepted",
                http_status=409,
            )
        memory_after, large_after = usage(working.values())
        return {
            "model": logical_id,
            "deployment": target_id,
            "base_url": target["base_url"],
            "served_name": target["served_name"],
            "accepted": target["accepted"],
            "target_active": target_id in active,
            "start": target_id not in active and target["kind"] != "external",
            "stop": stop,
            "memory_before_gib": usage(active.values())[0],
            "memory_after_gib": memory_after,
            "large_after": large_after,
            "memory_available_gib": available,
        }

    def _record(self, deployment_id: str, raw: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        raw = raw or {}
        record = {
            "deployment": deployment_id,
            "started_at": raw.get("started_at") or self.clock(),
            "base_url": self.deployment(deployment_id)["base_url"],
        }
        if isinstance(raw.get("pid"), int):
            record["pid"] = raw["pid"]
        if raw.get("log"):
            record["log"] = str(raw["log"])
        return record

    def _stop_ids(
        self,
        state: Dict[str, Any],
        deployment_ids: Iterable[str],
        stopped: Optional[list[tuple[Dict[str, Any], Dict[str, Any]]]] = None,
    ) -> list[tuple[Dict[str, Any], Dict[str, Any]]]:
        if stopped is None:
            stopped = []
        for deployment_id in deployment_ids:
            record = state["active"].get(deployment_id)
            if record is None:
                continue
            deployment = self.deployment(deployment_id)
            self._stopper(deployment, record)
            stopped.append((deployment, record))
            state["active"].pop(deployment_id, None)
            self._write_state(state)
        return stopped

    def activate(self, logical_id: str, *, force: bool = False) -> Dict[str, Any]:
        with operation_lock(self.state_root / "router.lock"):
            plan = self.activation_plan(logical_id, force=force)
            target = self.deployment(plan["deployment"])
            target_id = target["id"]
            if target["kind"] == "external":
                if not self._healthy(target_id):
                    raise RouterError(f"external backend {target_id} is not healthy", code="backend_unavailable", http_status=503)
                state = self._read_state()
                stopped = []
                try:
                    self._stop_ids(state, plan["stop"], stopped)
                except Exception as exc:
                    rollback_errors = []
                    for deployment, old_record in reversed(stopped):
                        deployment_id = deployment["id"]
                        try:
                            state["active"][deployment_id] = self._record(deployment_id, self._starter(deployment))
                            self._wait_healthy(deployment)
                        except Exception as rollback_exc:
                            rollback_errors.append(f"restore {deployment_id}: {rollback_exc}")
                    self._write_state(state)
                    if rollback_errors:
                        raise RouterError(f"{exc}; rollback failed: {'; '.join(rollback_errors)}", code="rollback_failed", http_status=500) from exc
                    raise
                return {**plan, "status": "active", "healthy": True}

            if not plan["start"] and not plan["stop"]:
                self._wait_healthy(target)
                return {**plan, "status": "active", "healthy": True}
            if plan["start"]:
                self._preflight(target)

            state = self._read_state()
            stopped = []
            target_started = False
            try:
                self._stop_ids(state, plan["stop"], stopped)
                if plan["start"]:
                    state["active"][target_id] = self._record(target_id, self._starter(target))
                    target_started = True
                    self._write_state(state)
                self._wait_healthy(target)
            except Exception as exc:
                rollback_errors = []
                if target_started:
                    try:
                        self._stopper(target, state["active"].get(target_id, {}))
                    except Exception as rollback_exc:
                        rollback_errors.append(f"stop {target_id}: {rollback_exc}")
                    state["active"].pop(target_id, None)
                for deployment, old_record in reversed(stopped):
                    deployment_id = deployment["id"]
                    try:
                        state["active"][deployment_id] = self._record(deployment_id, self._starter(deployment))
                        self._wait_healthy(deployment)
                    except Exception as rollback_exc:
                        rollback_errors.append(f"restore {deployment_id}: {rollback_exc}")
                self._write_state(state)
                if rollback_errors:
                    raise RouterError(f"{exc}; rollback failed: {'; '.join(rollback_errors)}", code="rollback_failed", http_status=500) from exc
                raise
            return {**plan, "status": "active", "healthy": True}

    def resolve(self, logical_id: str, *, auto_activate: Optional[bool] = None) -> Dict[str, Any]:
        auto = self.node["activate_on_demand"] if auto_activate is None else auto_activate
        if auto:
            plan = self.activate(logical_id)
        else:
            plan = self.activation_plan(logical_id)
            if plan["start"] or plan["stop"] or not plan["target_active"]:
                raise RouterError(
                    f"logical model {logical_id} is not active; run: tfspark router activate {logical_id}",
                    code="model_not_active",
                    http_status=409,
                )
        deployment_id = plan["deployment"]
        deployment = self.deployment(deployment_id)
        if not self._healthy(deployment_id):
            raise RouterError(f"backend {deployment_id} is not healthy", code="backend_unavailable", http_status=503)
        return deployment

    def stop(self, logical_id: str) -> Dict[str, Any]:
        logical = self.logical(logical_id)
        with operation_lock(self.state_root / "router.lock"):
            state = self._read_state()
            stopped = []
            unmanaged = []
            for deployment_id in logical["backends"]:
                if deployment_id in state["active"]:
                    deployment = self.deployment(deployment_id)
                    self._stopper(deployment, state["active"][deployment_id])
                    state["active"].pop(deployment_id, None)
                    stopped.append(deployment_id)
                elif self.deployment(deployment_id)["kind"] == "external" and self._healthy(deployment_id):
                    unmanaged.append(deployment_id)
            self._write_state(state)
            return {
                "model": logical_id,
                "stopped": stopped,
                "unmanaged": unmanaged,
                "status": "stopped" if stopped else ("unmanaged" if unmanaged else "not-running"),
            }

    def status(self) -> Dict[str, Any]:
        active = self._active_records()
        rows = {}
        for deployment_id, deployment in sorted(self.deployments.items()):
            rows[deployment_id] = {
                "kind": deployment["kind"],
                "base_url": deployment["base_url"],
                "served_name": deployment["served_name"],
                "memory_gib": deployment["memory_gib"],
                "large": deployment["large"],
                "accepted": deployment["accepted"],
                "active": deployment_id in active,
                "managed": active.get(deployment_id, {}).get("managed", False),
                "healthy": self._healthy(deployment_id),
                "engine": deployment["engine"],
            }
        return {
            "schema_version": 1,
            "node": self.node["id"],
            "active": active,
            "deployments": rows,
            "memory_used_gib": sum(self.deployment(item)["memory_gib"] for item in active),
            "memory_available_gib": self.node["memory_total_gib"] - self.node["memory_reserved_gib"],
            "large_active": sum(bool(self.deployment(item)["large"]) for item in active),
            "logical_models": self.list_models(),
        }

    def _health_url(self, deployment: Mapping[str, Any]) -> str:
        base = deployment["base_url"]
        root = base[: -len("/v1")]
        return root + deployment["health_path"]

    def _http_health(self, deployment: Mapping[str, Any]) -> bool:
        urls = [self._health_url(deployment)]
        if deployment["health_path"] != "/v1/models":
            urls.append(deployment["base_url"] + "/models")
        for url in urls:
            try:
                request = urllib.request.Request(url, method="GET")
                # Never follow redirects: a squatted/compromised loopback backend must not
                # be able to 302 the probe toward an arbitrary host (audit L1). A 3xx
                # surfaces as HTTPError below and reads as unhealthy.
                with _NO_REDIRECT_OPENER.open(request, timeout=2) as response:
                    if response.status == 200:
                        return True
                    if response.status != 404:
                        return False
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    return False
            except (OSError, urllib.error.URLError):
                pass
        return False

    def _wait_healthy(self, deployment: Mapping[str, Any]) -> None:
        timeout = deployment["startup_timeout_s"]
        attempts = max(1, int(math.ceil(timeout)))
        for attempt in range(attempts):
            if self._healthy(deployment["id"]):
                return
            if attempt + 1 < attempts:
                self.sleeper(1)
        raise RouterError(f"backend {deployment['id']} did not become healthy within {timeout:g}s", code="backend_unavailable", http_status=503)

    def _library_env(self) -> Dict[str, str]:
        root = Path(self.node["library_root"])
        return {"HF_HOME": str(root / "hf"), "HF_HUB_CACHE": str(root / "hf" / "hub")}

    def _service(self) -> ServiceManager:
        if self._service_manager is None:
            from .catalog import load_catalog

            self._catalog = load_catalog(self.root / "recipes.json", root=self.root, verify_scripts=False)
            self._service_manager = ServiceManager(self.root, self._catalog)
        return self._service_manager

    def _direct(self, deployment: Mapping[str, Any]) -> ModelManager:
        env = dict(os.environ)
        env.update(self._library_env())
        env.update(deployment["env"])
        return ModelManager(
            self.root,
            tensorfold=deployment["engine"].get("binary"),
            base_env=env,
        )

    def _url_overrides(self, deployment: Mapping[str, Any]) -> Dict[str, str]:
        parsed = urllib.parse.urlsplit(deployment["base_url"])
        return {"HOST": parsed.hostname or "127.0.0.1", "PORT": str(parsed.port or (443 if parsed.scheme == "https" else 80))}

    def _canonical_path(self, deployment: Mapping[str, Any]) -> Path:
        root = Path(self.node["library_root"])
        relative = deployment.get("model_path")
        return root / relative if relative else root

    def _render(self, value: str, deployment: Mapping[str, Any]) -> str:
        replacements = {
            "{library_root}": self.node["library_root"],
            "{model_path}": str(self._canonical_path(deployment)),
            "{deployment_id}": deployment["id"],
            "{served_name}": deployment["served_name"],
            **{"{" + key + "}": child for key, child in self._url_overrides(deployment).items()},
        }
        for key, child in replacements.items():
            value = value.replace(key, child)
        return value

    def _command_plan(self, deployment: Mapping[str, Any], key: str) -> tuple[list[str], str, Dict[str, str]]:
        argv = [self._render(item, deployment) for item in deployment[key]]
        cwd = self._render(deployment.get("cwd", str(self.root)), deployment)
        env = dict(os.environ)
        env.update(self._library_env())
        env.update({key: self._render(value, deployment) for key, value in deployment["env"].items()})
        return argv, cwd, env

    def _preflight_deployment(self, deployment: Mapping[str, Any]) -> None:
        kind = deployment["kind"]
        if kind == "direct":
            self._direct(deployment).resolve_tensorfold()
        elif kind == "recipe":
            manager = self._service()
            active = manager.read_active()
            if active and active.get("profile") != deployment["profile"]:
                raise RouterError(f"recipe profile {active.get('profile')} is active outside the router; stop it first", code="unmanaged_active", http_status=409)
            manager.start(deployment["profile"], overrides=self._url_overrides(deployment), print_command=True)
        elif kind == "command":
            for key in ("start", "stop"):
                argv, cwd, _env = self._command_plan(deployment, key)
                if not Path(cwd).is_dir():
                    raise RouterError(f"deployment {deployment['id']} cwd does not exist: {cwd}")
                if not Path(argv[0]).is_file() and shutil.which(argv[0]) is None:
                    raise RouterError(f"deployment {deployment['id']} command not found: {argv[0]}")
            if deployment.get("model_path") and not self._canonical_path(deployment).is_dir():
                raise RouterError(f"canonical model path is missing: {self._canonical_path(deployment)}")

    def _start_deployment(self, deployment: Mapping[str, Any]) -> Mapping[str, Any]:
        kind = deployment["kind"]
        Path(self.node["library_root"]).mkdir(parents=True, exist_ok=True)
        if kind == "direct":
            plan = self._direct(deployment).start(deployment["model"], overrides=self._url_overrides(deployment))
            return {"pid": plan.get("pid"), "log": plan.get("log"), "started_at": self.clock()}
        if kind == "recipe":
            manager = self._service()
            overrides = {**self._library_env(), "HF_CACHE": self._library_env()["HF_HUB_CACHE"], **deployment["env"], **self._url_overrides(deployment)}
            manager.start(deployment["profile"], overrides=overrides)
            return {"started_at": self.clock()}
        if kind == "command":
            argv, cwd, env = self._command_plan(deployment, "start")
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"{deployment['id']}.log"
            with log_path.open("ab", buffering=0) as log_handle:
                process = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            return {"pid": process.pid, "log": str(log_path), "started_at": self.clock()}
        raise RouterError(f"external deployment {deployment['id']} cannot be started")

    def _stop_deployment(self, deployment: Mapping[str, Any], record: Mapping[str, Any]) -> None:
        kind = deployment["kind"]
        if kind == "direct":
            self._direct(deployment).stop(deployment["model"])
            return
        if kind == "recipe":
            overrides = {**deployment["env"], **self._url_overrides(deployment)}
            self._service().stop(deployment["profile"], overrides=overrides)
            return
        if kind == "command":
            argv, cwd, env = self._command_plan(deployment, "stop")
            completed = subprocess.run(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            if completed.returncode != 0:
                raise RouterError(f"stop command for {deployment['id']} failed: {completed.stdout.strip()}")
            return
        raise RouterError(f"external deployment {deployment['id']} cannot be stopped")
