"""Subprocess execution helpers.

The suite deliberately does not use shell=True. Every argument is passed as an
argv element, and secret-like environment values are never included in summaries.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional


SECRET_MARKERS = ("token", "secret", "password", "api_key", "apikey", "authorization")
SAFE_SUMMARY_KEYS = {
    "HOST",
    "PORT",
    "TP",
    "MODEL_ID",
    "MODEL_DIR",
    "MODEL_REVISION",
    "QUANT",
    "TF_REPO",
    "TF_REF",
    "RECIPE_REPOSITORY",
    "RECIPE_REVISION",
    "IMAGE",
    "IMAGE_DIGEST",
    "BASE_IMAGE",
    "CUDA_VERSION",
    "KV_DTYPE",
    "DFLASH2_DIR",
    "DFLASH_MODEL",
    "SERVED_NAME",
    "CONTAINER_NAME",
    "WORKER",
    "WORKER1",
    "CONTEXT",
    "PARALLEL",
    "MEMORY_RESERVE_GIB",
    "DRY_RUN",
    "TFSPARK_PROFILE",
}


def subprocess_runner(
    argv: Iterable[str],
    cwd: Optional[os.PathLike[str] | str] = None,
    env: Optional[Mapping[str, str]] = None,
    capture: bool = False,
    timeout: Optional[float] = None,
) -> int:
    """Run argv and return its exit status, streaming output by default."""
    command = [str(item) for item in argv]
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            check=False,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"command not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"command timed out after {timeout}s: {command[0]}") from exc
    return completed.returncode


def capture_output(argv: Iterable[str], cwd: Optional[os.PathLike[str] | str] = None) -> str:
    command = [str(item) for item in argv]
    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(detail or f"command failed: {command[0]}")
    return completed.stdout.strip()


def safe_env_summary(env: Mapping[str, Any]) -> Dict[str, str]:
    """Return only launch facts that are safe to show in command plans."""
    summary: Dict[str, str] = {}
    for key in sorted(env):
        upper = str(key).upper()
        value = env[key]
        if upper in SAFE_SUMMARY_KEYS and not any(marker in upper for marker in SECRET_MARKERS):
            summary[key] = str(value)
    return summary


def atomic_write_json(path: os.PathLike[str] | str, data: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Unique tmp name: two concurrent writers to the same destination must not clobber
    # each other's staging file mid-write (audit M3).
    temporary = destination.with_name(f"{destination.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)

