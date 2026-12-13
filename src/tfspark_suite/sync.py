"""Pinned Git source synchronization."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Optional


class SyncError(RuntimeError):
    pass


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
Runner = Callable[..., int]
RefReader = Callable[[Path], str]


def _default_ref_reader(path: Path) -> str:
    from .runner import capture_output

    return capture_output(["git", "-C", str(path), "rev-parse", "HEAD"])


def _default_runner(argv, cwd=None, env=None, **kwargs) -> int:
    from .runner import subprocess_runner

    merged_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if env:
        merged_env.update(env)
    return subprocess_runner(argv, cwd=cwd, env=merged_env, **kwargs)


def validate_source_ref(source: Mapping[str, Any]) -> tuple[str, str]:
    repo = source.get("repo")
    ref = source.get("ref")
    if not isinstance(repo, str) or not repo.startswith("https://"):
        raise SyncError("source repo must be an https URL")
    if not isinstance(ref, str) or not re.fullmatch(r"[0-9a-f]{40}", ref):
        raise SyncError("source ref must be a 40-character SHA")
    return repo, ref


def ensure_source(
    sources_root: os.PathLike[str] | str,
    source_id: str,
    source: Mapping[str, Any],
    runner: Optional[Runner] = None,
    ref_reader: Optional[RefReader] = None,
    refresh: bool = False,
) -> Path:
    if not _SAFE_ID.fullmatch(source_id):
        raise SyncError(f"invalid source id: {source_id!r}")

    repo, ref = validate_source_ref(source)
    run = runner or _default_runner
    head = ref_reader or _default_ref_reader
    sources_dir = Path(sources_root).resolve()
    destination = sources_dir / source_id

    if destination.exists() or destination.is_symlink():
        if not destination.is_dir() or destination.is_symlink():
            raise SyncError(f"source destination is not a directory: {destination}")
        if refresh:
            shutil.rmtree(destination)
        else:
            current = head(destination)
            if current != ref:
                raise SyncError(
                    f"pinned ref changed for {source_id}: locked {ref}, found {current}; "
                    "run `tfspark sync --refresh` deliberately"
                )
            return destination

    sources_dir.mkdir(parents=True, exist_ok=True)
    temporary = sources_dir / f".{source_id}.clone-tmp"
    if temporary.exists():
        shutil.rmtree(temporary)

    clone_result = run(
        ["git", "clone", "--quiet", repo, str(temporary)],
        cwd=sources_dir,
        env={"GIT_TERMINAL_PROMPT": "0"},
    )
    if clone_result != 0:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        raise SyncError(f"git clone failed for {source_id}")

    checkout_result = run(
        ["git", "-C", str(temporary), "checkout", "--quiet", "--detach", ref],
        env={"GIT_TERMINAL_PROMPT": "0"},
    )
    if checkout_result != 0:
        fetch_result = run(
            ["git", "-C", str(temporary), "fetch", "--quiet", "origin", ref],
            env={"GIT_TERMINAL_PROMPT": "0"},
        )
        if fetch_result != 0:
            shutil.rmtree(temporary, ignore_errors=True)
            raise SyncError(f"pinned ref {ref} is unavailable for {source_id}")
        checkout_result = run(
            ["git", "-C", str(temporary), "checkout", "--quiet", "--detach", ref],
            env={"GIT_TERMINAL_PROMPT": "0"},
        )

    actual = head(temporary)
    if actual != ref:
        shutil.rmtree(temporary, ignore_errors=True)
        raise SyncError(f"source ref mismatch for {source_id}: expected {ref}, got {actual}")

    temporary.replace(destination)
    return destination
