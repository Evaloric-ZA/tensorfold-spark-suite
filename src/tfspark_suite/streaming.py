"""TensorFold-native, opt-in layer-major expert streaming addon."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .catalog import load_source_lock
from .runner import atomic_write_json, subprocess_runner
from .sync import _default_ref_reader, ensure_source


class StreamingError(RuntimeError):
    pass


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SHA = re.compile(r"^[0-9a-f]{40}$")


def _default_host_probe() -> Dict[str, Any]:
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StreamingManager:
    def __init__(
        self,
        root: os.PathLike[str] | str,
        config_path: Optional[os.PathLike[str] | str] = None,
        lock_path: Optional[os.PathLike[str] | str] = None,
        state_root: Optional[os.PathLike[str] | str] = None,
        runner: Optional[Callable[..., int]] = None,
        ref_reader: Optional[Callable[[Path], str]] = None,
        source_sync: Optional[Callable[[], Path]] = None,
        host_probe: Optional[Callable[[], Dict[str, Any]]] = None,
        command_checker: Optional[Callable[[str], bool]] = None,
        file_checker: Optional[Callable[[Path], bool]] = None,
        dir_checker: Optional[Callable[[Path], bool]] = None,
        process_factory: Optional[Callable[..., Any]] = None,
    ):
        self.root = Path(root).resolve()
        self.config_path = Path(config_path) if config_path else self.root / "streaming.json"
        self.config_root = self.config_path.resolve().parent
        self.lock_path = Path(lock_path) if lock_path else self.root / "source-lock.json"
        try:
            self.data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StreamingError(f"cannot load streaming config: {exc}") from exc
        self.lock = load_source_lock(self.lock_path)
        self.state_root = Path(
            state_root or os.environ.get("TFSTREAM_STATE_ROOT", self.root / "state" / "tfstream")
        ).expanduser().resolve()
        self.runner = runner or subprocess_runner
        self.ref_reader = ref_reader or _default_ref_reader
        self.source_sync = source_sync
        self.host_probe = host_probe or _default_host_probe
        self.command_checker = command_checker or (lambda name: shutil.which(name) is not None)
        self.file_checker = file_checker or (lambda path: path.is_file())
        self.dir_checker = dir_checker or (lambda path: path.is_dir())
        self.process_factory = process_factory or subprocess.Popen
        self._validate()

    def _validate(self) -> None:
        if self.data.get("schema_version") != 1:
            raise StreamingError("streaming schema_version must be 1")
        addon = self.data.get("addon")
        if not isinstance(addon, dict):
            raise StreamingError("streaming.addon must be an object")
        for key in ("id", "source_id", "engine_repository", "engine_revision", "patch", "binary_relative"):
            if not isinstance(addon.get(key), str) or not addon[key]:
                raise StreamingError(f"streaming.addon.{key} must be a non-empty string")
        if addon["id"] != "tensorfold-expert-stream" or not _SAFE_ID.fullmatch(addon["source_id"]):
            raise StreamingError("unsupported native streaming addon")
        if not _SHA.fullmatch(addon["engine_revision"]):
            raise StreamingError("addon engine revision must be a 40-character SHA")
        upstream = self.lock.get("upstream", {})
        locked = self.lock["sources"].get(addon["source_id"])
        if (
            upstream.get("repo") != addon["engine_repository"]
            or upstream.get("ref") != addon["engine_revision"]
            or not locked
            or locked["repo"] != addon["engine_repository"]
            or locked["ref"] != addon["engine_revision"]
        ):
            raise StreamingError("streaming addon and TensorFold source-lock pins disagree")
        if not (self.config_root / addon["patch"]).is_file():
            raise StreamingError(f"addon patch not found: {self.root / addon['patch']}")
        if not isinstance(addon.get("build_command"), list) or not addon["build_command"]:
            raise StreamingError("addon.build_command must be a non-empty argv array")
        env = addon.get("environment")
        if env != {"TF_FLASHNEXT_STREAM_EXPERTS": "1", "TF_LOAD_DIRECT": "1"}:
            raise StreamingError("addon environment must enable only the audited streaming path")
        models = self.data.get("models")
        if not isinstance(models, dict) or not models:
            raise StreamingError("streaming.models must not be empty")
        enabled = 0
        for model_id, model in models.items():
            if not _SAFE_ID.fullmatch(model_id) or not isinstance(model, dict):
                raise StreamingError(f"invalid streaming model: {model_id!r}")
            for key in (
                "title", "support_status", "format", "model_type", "checkpoint_repository",
                "checkpoint_revision", "model_dir", "served_name", "host",
            ):
                if not isinstance(model.get(key), str) or not model[key]:
                    raise StreamingError(f"{model_id}.{key} must be a non-empty string")
            if not isinstance(model.get("enabled"), bool):
                raise StreamingError(f"{model_id}.enabled must be boolean")
            if model["format"] not in ("nvfp4", "mlx"):
                raise StreamingError(f"{model_id}.format must be nvfp4 or mlx")
            if not _SHA.fullmatch(model["checkpoint_revision"]):
                raise StreamingError(f"{model_id}.checkpoint_revision must be a 40-character SHA")
            if model.get("qualification") != "experimental":
                raise StreamingError(f"{model_id} must remain experimental until qualified")
            if model["enabled"]:
                enabled += 1
                if model["model_type"] != "qwen4_exp" or model["format"] != "nvfp4":
                    raise StreamingError(f"{model_id} is not admitted by this native addon revision")
            if model.get("parallel") != 1 or isinstance(model.get("parallel"), bool):
                raise StreamingError(f"{model_id}.parallel must be 1")
            port = model.get("port")
            if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
                raise StreamingError(f"{model_id}.port is invalid")
            if not isinstance(model.get("context_tokens"), int) or model["context_tokens"] < 1:
                raise StreamingError(f"{model_id}.context_tokens must be positive")
            if not isinstance(model.get("layout"), dict):
                raise StreamingError(f"{model_id}.layout must describe its exact quantized format")
            storage = model.get("storage")
            if not isinstance(storage, dict) or not storage:
                raise StreamingError(f"{model_id}.storage must be an object")
            for key, value in storage.items():
                if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                    raise StreamingError(f"{model_id}.storage.{key} must be non-negative")
        if enabled > 1:
            raise StreamingError("this addon revision admits at most one enabled native qualification profile")

    @property
    def addon(self) -> Dict[str, Any]:
        return self.data["addon"]

    @property
    def source_dir(self) -> Path:
        return self.root / "sources" / self.addon["source_id"]

    @property
    def binary(self) -> Path:
        return self.source_dir / self.addon["binary_relative"]

    def model(self, model_id: str) -> Dict[str, Any]:
        try:
            return self.data["models"][model_id]
        except KeyError as exc:
            raise StreamingError(f"unknown streaming model: {model_id}") from exc

    def model_state_dir(self, model_id: str) -> Path:
        self.model(model_id)
        return self.state_root / model_id

    def required_storage_gb(self, model_id: str) -> float:
        return sum(self.model(model_id)["storage"].values())

    def serve_command(self, model_id: str) -> list[str]:
        model = self.model(model_id)
        if not model["enabled"]:
            raise StreamingError(f"{model_id} is disabled: {model['support_status']}")
        return [
            str(self.binary), "serve", model["model_dir"],
            "--host", model["host"], "--port", str(model["port"]),
            "--parallel", "1", "--context", str(model["context_tokens"]),
            "--name", model["served_name"],
        ]

    def plan(self, model_id: str) -> Dict[str, Any]:
        model = self.model(model_id)
        enabled = model["enabled"]
        return {
            "model_id": model_id,
            "title": model["title"],
            "status": "native-addon-ready" if enabled else "blocked",
            "qualification": model["qualification"],
            "support_status": model["support_status"],
            "format": model["format"],
            "layout": model["layout"],
            "engine": {
                "repository": self.addon["engine_repository"],
                "revision": self.addon["engine_revision"],
                "source_dir": str(self.source_dir),
                "binary": str(self.binary),
                "external_runtime": "none; TensorFold native",
            },
            "checkpoint": {
                "repository": model["checkpoint_repository"],
                "revision": model["checkpoint_revision"],
                "model_dir": model["model_dir"],
            },
            "patch": str(self.config_root / self.addon["patch"]),
            "build": {
                "test_commands": [
                    ["zig", "build", "test-cuda-host"],
                    ["zig", "build", "test-cuda-host"],
                ],
                "command": self.addon["build_command"],
                "cwd": str(self.source_dir),
                "test_environments": [{}, self.addon["environment"]],
            } if enabled else None,
            "serve": {
                "command": self.serve_command(model_id),
                "environment": self.addon["environment"],
                "base_url": f"http://{model['host']}:{model['port']}/v1",
            } if enabled else None,
            "required_storage_gb": self.required_storage_gb(model_id),
            "notes": model.get("notes", []),
        }

    def sync(self) -> Dict[str, Any]:
        if self.source_sync:
            path = self.source_sync()
        else:
            source = self.lock["sources"][self.addon["source_id"]]
            path = ensure_source(
                self.root / "sources",
                self.addon["source_id"],
                source,
                runner=self.runner,
                ref_reader=self.ref_reader,
            )
        return {"source_dir": str(path), "revision": self.addon["engine_revision"]}

    def apply(self, reverse: bool = False) -> Dict[str, Any]:
        actual = self.ref_reader(self.source_dir)
        if actual != self.addon["engine_revision"]:
            raise StreamingError(
                f"addon source revision expected {self.addon['engine_revision']}, found {actual}"
            )
        patch = str(self.config_root / self.addon["patch"])
        base = ["git", "apply"]
        if reverse:
            base.append("-R")
        check = base + ["--check", "--whitespace=error", patch]
        apply = base + ["--whitespace=error", patch]
        if self.runner(check, cwd=self.source_dir) != 0:
            raise StreamingError("addon patch preflight failed; source is not the expected clean baseline")
        if self.runner(apply, cwd=self.source_dir) != 0:
            raise StreamingError("addon patch application failed")
        receipt = {
            "addon": self.addon["id"],
            "addon_revision": self.addon["revision"],
            "engine_revision": self.addon["engine_revision"],
            "operation": "reverse" if reverse else "apply",
            "patch": patch,
            "applied_at": _utc_now(),
            "status": "reversed" if reverse else "applied",
        }
        atomic_write_json(self.state_root / "addon-receipt.json", receipt)
        return receipt

    def verify_patch(self) -> Dict[str, Any]:
        """Check the addon patch against the checked-out pinned source.

        This is the gate the original build skipped: the patch must survive
        `git apply --check --whitespace=error` at the pinned revision before
        any profile may be called qualification-ready. Read-only; never
        mutates the tree; works without the DI test seams.
        """
        patch = str(self.config_root / self.addon["patch"])
        result = {
            "addon": self.addon["id"],
            "engine_revision": self.addon["engine_revision"],
            "source": str(self.source_dir),
            "checked": False,
            "applies": False,
        }
        if not self.source_dir.is_dir():
            result["detail"] = "pinned source not synced; run tfstream sync first"
            return result
        head = subprocess.run(
            ["git", "-C", str(self.source_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True,
        )
        revision = head.stdout.strip()
        if head.returncode != 0 or revision != self.addon["engine_revision"]:
            result["detail"] = (
                f"source checkout is {revision or 'unreadable'}, "
                f"expected {self.addon['engine_revision']}"
            )
            return result
        check = subprocess.run(
            ["git", "-C", str(self.source_dir), "apply", "--check",
             "--whitespace=error", patch],
            capture_output=True, text=True,
        )
        result["checked"] = True
        result["applies"] = check.returncode == 0
        result["detail"] = (check.stderr or check.stdout).strip() or "patch applies cleanly"
        return result

    def preflight(self, model_id: str, phase: str = "build", enforce: bool = True) -> Dict[str, Any]:
        model = self.model(model_id)
        checks = []

        def add(name: str, ok: bool, detail: str) -> None:
            checks.append({"name": name, "ok": bool(ok), "detail": detail})

        add("engine_support", model["enabled"], model["support_status"])
        try:
            actual = self.ref_reader(self.source_dir)
            source_ok = actual == self.addon["engine_revision"] and self.file_checker(self.source_dir / "build.zig")
            detail = f"expected {self.addon['engine_revision']}, found {actual}"
        except (OSError, RuntimeError) as exc:
            source_ok, detail = False, str(exc)
        add("source", source_ok, detail)
        if phase == "build":
            add("zig", self.command_checker("zig"), "zig compiler on PATH")
            add("nvcc", self.file_checker(Path("/usr/local/cuda/bin/nvcc")), "/usr/local/cuda/bin/nvcc")
            host = self.host_probe()
            host_ok = (
                host.get("system") == "Linux"
                and host.get("machine") in ("aarch64", "arm64")
                and host.get("nvidia_smi") is True
            )
            add("platform", host_ok, json.dumps(host, sort_keys=True))
        elif phase == "serve":
            add("binary", self.file_checker(self.binary), str(self.binary))
            add("checkpoint", self.dir_checker(Path(model["model_dir"])), model["model_dir"])
        else:
            raise StreamingError(f"unknown preflight phase: {phase}")
        report = {
            "model_id": model_id,
            "phase": phase,
            "ok": all(check["ok"] for check in checks),
            "checks": checks,
            "qualification": model["qualification"],
        }
        if enforce and not report["ok"]:
            failed = "; ".join(f"{c['name']}: {c['detail']}" for c in checks if not c["ok"])
            raise StreamingError(f"streaming preflight failed: {failed}")
        return report

    def test(self, model_id: str) -> Dict[str, Any]:
        self.preflight(model_id, "build")
        results = []
        for stream_enabled in (False, True):
            env = dict(os.environ)
            if stream_enabled:
                env.update(self.addon["environment"])
            else:
                env.pop("TF_FLASHNEXT_STREAM_EXPERTS", None)
            command = ["zig", "build", "test-cuda-host"]
            code = self.runner(command, cwd=self.source_dir, env=env)
            results.append({"command": command, "streaming": stream_enabled, "returncode": code})
            if code != 0:
                raise StreamingError(f"TensorFold host tests failed with streaming={stream_enabled}")
        receipt = {"model_id": model_id, "status": "passed", "tests": results, "tested_at": _utc_now()}
        atomic_write_json(self.model_state_dir(model_id) / "host-test-receipt.json", receipt)
        return receipt

    def build(self, model_id: str) -> Dict[str, Any]:
        self.preflight(model_id, "build")
        self.test(model_id)
        code = self.runner(self.addon["build_command"], cwd=self.source_dir, env=dict(os.environ))
        receipt = {
            "model_id": model_id,
            "status": "built" if code == 0 else "failed",
            "returncode": code,
            "command": self.addon["build_command"],
            "binary": str(self.binary),
            "built_at": _utc_now(),
        }
        atomic_write_json(self.model_state_dir(model_id) / "build-receipt.json", receipt)
        if code != 0:
            raise StreamingError(f"TensorFold streaming build failed with exit {code}")
        return receipt

    def pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def start(self, model_id: str) -> Dict[str, Any]:
        state_path = self.model_state_dir(model_id) / "server.json"
        if state_path.is_file():
            try:
                old = json.loads(state_path.read_text(encoding="utf-8"))
                if self.pid_alive(int(old["pid"])):
                    raise StreamingError(f"streaming server is already running with pid {old['pid']}")
            except (ValueError, KeyError, json.JSONDecodeError):
                pass
        self.preflight(model_id, "serve")
        state_dir = self.model_state_dir(model_id)
        state_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update(self.addon["environment"])
        command = self.serve_command(model_id)
        with (state_dir / "server.log").open("ab") as log:
            process = self.process_factory(
                command,
                cwd=str(self.source_dir),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        state = {
            "model_id": model_id,
            "status": "starting",
            "pid": process.pid,
            "command": command,
            "environment": self.addon["environment"],
            "engine_revision": self.addon["engine_revision"],
            "checkpoint_revision": self.model(model_id)["checkpoint_revision"],
            "started_at": _utc_now(),
            "base_url": f"http://{self.model(model_id)['host']}:{self.model(model_id)['port']}/v1",
        }
        atomic_write_json(state_path, state)
        return state

    def status(self, model_id: str) -> Dict[str, Any]:
        state_path = self.model_state_dir(model_id) / "server.json"
        if not state_path.is_file():
            return {"model_id": model_id, "status": "stopped"}
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            alive = self.pid_alive(int(state["pid"]))
        except (ValueError, KeyError, json.JSONDecodeError):
            return {"model_id": model_id, "status": "invalid-state"}
        state["status"] = "running" if alive else "stale"
        return state

    def stop(self, model_id: str, timeout_s: float = 30.0) -> Dict[str, Any]:
        state_path = self.model_state_dir(model_id) / "server.json"
        status = self.status(model_id)
        if status["status"] == "stopped":
            return status
        if status["status"] == "invalid-state":
            raise StreamingError(f"invalid streaming server state for {model_id}")
        pid = int(status["pid"])
        if status["status"] == "running":
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline and self.pid_alive(pid):
                time.sleep(0.1)
            if self.pid_alive(pid):
                raise StreamingError(f"streaming server pid {pid} did not stop within {timeout_s:g}s")
        state_path.unlink(missing_ok=True)
        return {"model_id": model_id, "status": "stopped", "pid": pid}
