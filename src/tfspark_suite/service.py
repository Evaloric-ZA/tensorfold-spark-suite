"""Start and stop TensorFold recipe profiles safely."""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import shlex
import stat
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional


class ServiceError(RuntimeError):
    pass


Runner = Callable[..., int]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@contextlib.contextmanager
def operation_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ServiceManager:
    def __init__(
        self,
        root: os.PathLike[str] | str,
        catalog: Any,
        runner: Optional[Runner] = None,
        sources_root: Optional[os.PathLike[str] | str] = None,
        state_root: Optional[os.PathLike[str] | str] = None,
        clock: Callable[[], str] = _utc_now,
    ) -> None:
        self.root = Path(root).resolve()
        self.catalog = catalog
        self.runner = runner
        self.sources_root = Path(sources_root).resolve() if sources_root else self.root / "sources"
        self.state_root = Path(state_root).resolve() if state_root else self.root / "state"
        self.clock = clock

    @property
    def active_path(self) -> Path:
        return self.state_root / "active.json"

    def read_active(self) -> Optional[Dict[str, Any]]:
        try:
            data = json.loads(self.active_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except json.JSONDecodeError as exc:
            raise ServiceError(f"corrupt active state: {self.active_path}: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise ServiceError("unsupported active state schema")
        return data

    def _write_active(self, profile_id: str, env: Mapping[str, str]) -> None:
        data = {
            "schema_version": 1,
            "profile": profile_id,
            "started_at": self.clock(),
            "host": env.get("HOST", ""),
            "port": env.get("PORT", ""),
            "model_id": env.get("MODEL_ID", ""),
            "served_name": env.get("SERVED_NAME", ""),
            "ranks": self.catalog.recipe(profile_id)["ranks"],
        }
        self.state_root.mkdir(parents=True, exist_ok=True)
        temporary = self.active_path.with_name(f"{self.active_path.name}.tmp.{os.getpid()}")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.active_path)

    def _clear_active(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self.active_path.unlink()

    def _source_dir(self, recipe: Mapping[str, Any]) -> Path:
        source_id = recipe["source_id"]
        source_dir = self.sources_root / source_id
        if not source_dir.is_dir() or source_dir.is_symlink():
            raise ServiceError(
                f"pinned source {source_id} is not synced; run: tfspark sync"
            )
        return source_dir

    def _script(self, recipe: Mapping[str, Any], key: str) -> Path:
        source_dir = self._source_dir(recipe)
        script = source_dir / recipe["launch"][key]
        if not script.is_file() or script.is_symlink():
            raise ServiceError(f"recipe {key} script is missing or unsafe: {script}")
        mode = script.stat().st_mode
        if not mode & stat.S_IXUSR:
            raise ServiceError(f"recipe {key} script is not executable: {script}")
        if not script.resolve().is_relative_to(source_dir.resolve()):
            raise ServiceError(
                f"recipe {key} script escapes its source directory: {script}"
            )
        return script

    def child_environment(
        self,
        profile_id: str,
        overrides: Optional[Mapping[str, str]] = None,
        base: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, str]:
        recipe = self.catalog.recipe(profile_id)
        env = dict(os.environ if base is None else base)
        env.update({key: str(value) for key, value in recipe.get("default_env", {}).items()})
        for key, value in (overrides or {}).items():
            if not key or not key.replace("_", "").isalnum() or key[0].isdigit():
                raise ServiceError(f"invalid environment variable name: {key!r}")
            env[key] = str(value)

        env["TFSPARK_PROFILE"] = profile_id
        env["TFSPARK_ROOT"] = str(self.root)

        required = list(recipe.get("required_env", []))
        missing = [key for key in required if not env.get(key)]
        if missing:
            raise ServiceError(
                "missing required environment variables for "
                f"{profile_id}: {', '.join(sorted(missing))}"
            )
        return env

    def start(
        self,
        profile_id: str,
        overrides: Optional[Mapping[str, str]] = None,
        print_command: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:
        recipe = self.catalog.recipe(profile_id)
        script = self._script(recipe, "start")
        env = self.child_environment(profile_id, overrides=overrides)
        argv = [str(script)]
        plan = {
            "profile": profile_id,
            "argv": argv,
            "cwd": str(script.parent),
            "safe_env": _safe_summary(env),
            "ranks": recipe["ranks"],
        }
        if print_command:
            return plan

        active = self.read_active()
        if active and active.get("profile") != profile_id and not force:
            raise ServiceError(
                f"profile {active.get('profile')} is already active; stop it first or pass --force"
            )

        run = self.runner or _default_runner
        with operation_lock(self.state_root / "tfspark.lock"):
            code = run(argv, cwd=str(script.parent), env=env)
            if code != 0:
                raise ServiceError(f"start script exited with status {code}")
            self._write_active(profile_id, env)
        return plan

    def stop(
        self,
        profile_id: str,
        overrides: Optional[Mapping[str, str]] = None,
        print_command: bool = False,
    ) -> Dict[str, Any]:
        recipe = self.catalog.recipe(profile_id)
        active = self.read_active()
        if active and active.get("profile") != profile_id:
            raise ServiceError(
                f"active state belongs to {active.get('profile')}, not {profile_id}"
            )
        script = self._script(recipe, "stop")
        env = self.child_environment(profile_id, overrides=overrides)
        argv = [str(script)]
        plan = {
            "profile": profile_id,
            "argv": argv,
            "cwd": str(script.parent),
            "safe_env": _safe_summary(env),
        }
        if print_command:
            return plan


        run = self.runner or _default_runner
        with operation_lock(self.state_root / "tfspark.lock"):
            code = run(argv, cwd=str(script.parent), env=env)
            if code != 0:
                raise ServiceError(f"stop script exited with status {code}")
            # Re-read under the lock: the caller-side read predates the stop
            # script run, and another profile may have taken over meanwhile.
            current = self.read_active()
            if current and current.get("profile") == profile_id:
                self._clear_active()
        return plan

    def describe_safe_env(self, env: Mapping[str, str]) -> Dict[str, str]:
        return _safe_summary(env)

    def run(self, script: Path, env: Mapping[str, str]) -> int:
        run = self.runner or _default_runner
        return run([str(script)], cwd=script.parent, env=env)

    def prepare(
        self,
        profile_id: str,
        overrides: Optional[Mapping[str, str]] = None,
        print_command: bool = False,
    ) -> Dict[str, Any]:
        recipe = self.catalog.recipe(profile_id)
        prepare = recipe.get("launch", {}).get("prepare")
        if not prepare:
            raise ServiceError(f"profile {profile_id} has no separate prepare script")
        env = self.child_environment(profile_id, overrides=overrides)
        script = self._script(recipe, "prepare")
        plan = {
            "profile": profile_id,
            "argv": [str(script)],
            "cwd": str(script.parent),
            "safe_env": _safe_summary(env),
        }
        if print_command:
            return plan
        run = self.runner or _default_runner
        code = run([str(script)], cwd=str(script.parent), env=env)
        if code != 0:
            raise ServiceError(f"prepare script exited with status {code}")
        return plan

    def describe_command(self, plan: Mapping[str, Any]) -> str:
        return " ".join(shlex.quote(str(item)) for item in plan["argv"])


def _safe_summary(env: Mapping[str, str]) -> Dict[str, str]:
    from .runner import safe_env_summary

    return safe_env_summary(env)


def _default_runner(argv: Iterable[str], cwd=None, env=None, **kwargs) -> int:
    from .runner import subprocess_runner

    return subprocess_runner(argv, cwd=cwd, env=env, **kwargs)
