"""Direct TensorFold model launching and registry handling."""

from __future__ import annotations

import datetime as dt
import json
import os
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

from .service import operation_lock


_SAFE_ID = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class ModelError(RuntimeError):
    pass


def _no_duplicate_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ModelError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ModelError(f"{label} must be an object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelError(f"{label} must be a non-empty string")
    return value


def _safe_id(value: str, label: str) -> str:
    if not value or len(value) > 128 or any(ch not in _SAFE_ID for ch in value):
        raise ModelError(f"{label} must be a safe identifier: {value!r}")
    return value


def _argv_list(value: Any, label: str, *, first: Optional[str] = None) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ModelError(f"{label} must be a non-empty list")
    argv: list[str] = []
    for item in value:
        if isinstance(item, (str, int, float)):
            argv.append(str(item))
        else:
            raise ModelError(f"{label} entries must be scalar")
    if first is not None and argv[0] != first:
        raise ModelError(f"{label} must start with {first!r}")
    return argv


def load_models(path: os.PathLike[str] | str) -> Dict[str, Any]:
    models_path = Path(path)
    try:
        data = json.loads(
            models_path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_object,
        )
    except FileNotFoundError as exc:
        raise ModelError(f"model registry not found: {models_path}") from exc
    except json.JSONDecodeError as exc:
        raise ModelError(f"invalid JSON in {models_path}: {exc}") from exc

    data = _object(data, "model registry")
    if data.get("schema_version") != 1:
        raise ModelError("unsupported model registry schema_version (expected 1)")
    models = _object(data.get("models"), "model registry.models")
    if not models:
        raise ModelError("model registry.models must not be empty")

    for model_id, raw in models.items():
        _safe_id(str(model_id), "model id")
        entry = _object(raw, f"model {model_id}")
        _string(entry.get("title"), f"model {model_id}.title")
        if entry.get("kind") != "direct":
            raise ModelError(f"model {model_id}.kind must be 'direct'")
        _argv_list(entry.get("command"), f"model {model_id}.command", first="serve")
        pull = entry.get("pull", [])
        if not isinstance(pull, list):
            raise ModelError(f"model {model_id}.pull must be a list")
        for index, pull_command in enumerate(pull):
            _argv_list(pull_command, f"model {model_id}.pull[{index}]", first="pull")
        qualification = entry.get("qualification")
        if qualification not in ("gb10", "experimental"):
            raise ModelError(f"model {model_id}.qualification must be 'gb10' or 'experimental'")
        notes = entry.get("notes", [])
        if not isinstance(notes, list) or not all(isinstance(note, str) for note in notes):
            raise ModelError(f"model {model_id}.notes must be a list of strings")
    return data


_ARG_FLAGS = {
    "PORT": "--port",
    "HOST": "--host",
    "NAME": "--name",
    "CONTEXT": "--context",
    "PARALLEL": "--parallel",
    "MAX_TOKENS": "--max-tokens",
}


class ModelManager:
    def __init__(
        self,
        root: os.PathLike[str] | str,
        models_path: Optional[os.PathLike[str] | str] = None,
        tensorfold: Optional[os.PathLike[str] | str] = None,
        *,
        spawn: Optional[Callable[..., Any]] = None,
        stop_process: Optional[Callable[[int], None]] = None,
        runner: Optional[Callable[..., int]] = None,
        clock: Callable[[], str] = _utc_now,
        base_env: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.models_path = Path(models_path) if models_path else self.root / "models.json"
        self.state_path = self.root / "state" / "direct-models.json"
        self.log_dir = self.root / "state" / "model-logs"
        self.registry = load_models(self.models_path)
        self.tensorfold_override = str(tensorfold) if tensorfold else None
        self._spawn = spawn or subprocess.Popen
        self._stop_process = stop_process or _stop_process_group
        self._runner = runner or _run_capture
        self.clock = clock
        self.base_env = dict(base_env) if base_env is not None else None

    def _environment(self) -> Dict[str, str]:
        return dict(os.environ if self.base_env is None else self.base_env)

    @property
    def models(self) -> Dict[str, Any]:
        return self.registry["models"]

    def model(self, model_id: str) -> Dict[str, Any]:
        try:
            return self.models[model_id]
        except KeyError as exc:
            raise ModelError(f"unknown direct model: {model_id}") from exc

    def resolve_tensorfold(self) -> str:
        if self.tensorfold_override:
            candidate = Path(self.tensorfold_override).expanduser()
            if not candidate.is_file():
                raise ModelError(f"TensorFold binary not found: {candidate}")
            return str(candidate)
        env_value = os.environ.get("TENSORFOLD")
        if env_value:
            candidate = Path(env_value).expanduser()
            if candidate.is_file():
                return str(candidate)
        found = shutil.which("tensorfold")
        if found:
            return found
        raise ModelError(
            "TensorFold binary not found; set TENSORFOLD or put 'tensorfold' on PATH"
        )

    def _command(
        self,
        model_id: str,
        overrides: Optional[Mapping[str, str]] = None,
        *,
        resolve_binary: bool = True,
    ) -> list[str]:
        entry = self.model(model_id)
        if resolve_binary:
            argv = [self.resolve_tensorfold()]
        else:
            argv = [os.environ.get("TENSORFOLD", "tensorfold")]
        argv.extend(_argv_list(entry["command"], f"model {model_id}.command", first="serve"))
        return _apply_arg_overrides(argv, overrides or {})

    def plan(
        self,
        model_id: str,
        overrides: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        command = self._command(model_id, overrides)
        return {
            "model": model_id,
            "argv": command,
            "cwd": str(self.root),
            "pull": self.pull_plan(model_id),
        }

    def pull_plan(
        self,
        model_id: str,
        *,
        resolve_binary: bool = True,
    ) -> list[list[str]]:
        entry = self.model(model_id)
        if resolve_binary:
            binary = self.resolve_tensorfold()
        else:
            binary = os.environ.get("TENSORFOLD", "tensorfold")
        return [[binary, *command] for command in entry.get("pull", [])]

    def pull(self, model_id: str) -> list[str]:
        outputs: list[str] = []
        for command in self.pull_plan(model_id):
            outputs.append(self._runner(command, cwd=str(self.root)))
        return outputs

    @property
    def lock_path(self) -> Path:
        return self.state_path.parent / "direct-models.lock"

    def _active(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"schema_version": 1, "models": {}}
        except json.JSONDecodeError as exc:
            raise ModelError(f"corrupt direct model state: {self.state_path}: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise ModelError("unsupported direct model state schema")
        models = data.get("models")
        if not isinstance(models, dict):
            raise ModelError("corrupt direct model state: missing models object")
        return data

    def _write_active(self, data: Dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_name(f"{self.state_path.name}.tmp.{os.getpid()}")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.state_path)

    def start(
        self,
        model_id: str,
        overrides: Optional[Mapping[str, str]] = None,
        *,
        print_command: bool = False,
        foreground: bool = False,
    ) -> Dict[str, Any]:
        command = self._command(
            model_id,
            overrides,
            resolve_binary=not print_command,
        )
        plan = {
            "model": model_id,
            "argv": command,
            "cwd": str(self.root),
        }
        if print_command:
            return plan

        binary = command[0]
        if not Path(binary).is_file() and shutil.which(binary) is None:
            raise ModelError(f"TensorFold binary not found: {binary}")

        entry = self.model(model_id)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{model_id}.log"
        if foreground:
            # Foreground runs never mutate state; check duplicates under the
            # lock, then release it before the long-running call.
            with operation_lock(self.lock_path):
                active = self._active()
                existing = active["models"].get(model_id)
                if existing:
                    raise ModelError(
                        f"direct model {model_id} is already running with pid {existing.get('pid')}"
                    )
            process = None
            code = subprocess.call(command, cwd=str(self.root), env=self._environment())
            plan["exit_code"] = code
            return plan

        with log_path.open("ab", buffering=0) as log_handle:
            # Claim, spawn, and record under one lock so concurrent starts
            # cannot interleave the read-modify-write of the state file.
            with operation_lock(self.lock_path):
                active = self._active()
                existing = active["models"].get(model_id)
                if existing:
                    raise ModelError(
                        f"direct model {model_id} is already running with pid {existing.get('pid')}"
                    )
                process = self._spawn(
                    command,
                    cwd=str(self.root),
                    env=self._environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                active["models"][model_id] = {
                    "pid": process.pid,
                    "started_at": self.clock(),
                    "command": command,
                    "log": str(log_path),
                }
                self._write_active(active)
        plan["pid"] = process.pid
        plan["log"] = str(log_path)
        return plan

    def stop(self, model_id: str) -> Dict[str, Any]:
        # Remove the record under the lock, then signal the process outside it
        # so a slow kill does not block concurrent start/stop operations.
        with operation_lock(self.lock_path):
            active = self._active()
            record = active["models"].get(model_id)
            if not record:
                return {"model": model_id, "status": "not-running"}
            pid = record.get("pid")
            active["models"].pop(model_id, None)
            self._write_active(active)
        if isinstance(pid, int):
            if _pid_matches_command(pid, record.get("command")):
                self._stop_process(pid)
            else:
                return {"model": model_id, "status": "stale-pid", "pid": pid}
        return {"model": model_id, "status": "stopped", "pid": pid}

    def status(self) -> Dict[str, Any]:
        return self._active()


def _apply_arg_overrides(argv: list[str], overrides: Mapping[str, str]) -> list[str]:
    result = list(argv)
    for raw_key, raw_value in overrides.items():
        key = raw_key.upper()
        if key not in _ARG_FLAGS:
            raise ModelError(f"unsupported direct model override: {raw_key}")
        flag = _ARG_FLAGS[key]
        value = str(raw_value)
        try:
            index = result.index(flag)
        except ValueError:
            result.extend([flag, value])
            continue
        if index + 1 >= len(result):
            raise ModelError(f"flag {flag} has no value to replace")
        result[index + 1] = value
    return result


def _run_capture(argv: Iterable[str], cwd: Optional[str] = None) -> str:
    command = [str(item) for item in argv]
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ModelError(f"command not found: {command[0]}") from exc
    if completed.returncode != 0:
        detail = completed.stdout.strip() or f"command failed: {command[0]}"
        raise ModelError(detail)
    return completed.stdout.strip()


def _pid_cmdline(pid: int) -> Optional[list[str]]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    parts = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
    return parts or None


def _pid_matches_command(pid: int, command: Any) -> bool:
    # killpg on a recycled pid would signal an innocent process group.
    # Refuse when /proc says the live process is not what we recorded;
    # proceed when there is no evidence either way (no /proc, dead pid).
    if not isinstance(command, (list, tuple)) or not command:
        return True
    argv = _pid_cmdline(pid)
    if argv is None:
        return True
    return argv[0] == str(command[0]) or Path(argv[0]).name == Path(str(command[0])).name


def _stop_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def describe_command(argv: Iterable[str]) -> str:
    return shlex.join(str(item) for item in argv)
