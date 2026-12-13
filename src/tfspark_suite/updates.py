"""Explicit source update handling.

This module never silently replaces a pinned snapshot. It writes a complete
candidate lock that the operator can inspect and apply deliberately.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional


from .catalog import validate_source_lock
from .runner import atomic_write_json, capture_output


class UpdateError(RuntimeError):
    pass


RemoteHeads = Mapping[str, Mapping[str, str]]
HeadFetcher = Callable[[str], Mapping[str, str]]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def fetch_remote_heads(repo: str) -> Dict[str, str]:
    output = capture_output(["git", "ls-remote", repo, "refs/heads/*"])
    heads: Dict[str, str] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        ref, _, name = line.partition("\t")
        name = name.removeprefix("refs/heads/")
        if name:
            heads[name] = ref.strip()
    if not heads:
        raise UpdateError(f"no remote branches found for {repo}")
    return heads


def check_updates(
    lock: Mapping[str, Any],
    remote_heads: Optional[RemoteHeads] = None,
    fetcher: Optional[HeadFetcher] = None,
) -> Dict[str, Any]:
    validate_source_lock(lock)
    fetch = fetcher or fetch_remote_heads
    remote_map = remote_heads if remote_heads is not None else {}
    result: Dict[str, Any] = {"schema_version": 1, "sources": {}}
    for source_id, source in lock["sources"].items():
        repo = source["repo"]
        try:
            heads = remote_map[repo] if repo in remote_map else fetch(repo)
        except Exception as exc:
            result["sources"][source_id] = {
                "repo": repo,
                "current_ref": source["ref"],
                "status": "error",
                "error": str(exc),
                "update_available": False,
            }
            continue
        remote_ref = heads.get("main")
        if not remote_ref:
            result["sources"][source_id] = {
                "repo": repo,
                "current_ref": source["ref"],
                "status": "error",
                "error": "remote has no main branch",
                "update_available": False,
            }
            continue
        result["sources"][source_id] = {
            "repo": repo,
            "current_ref": source["ref"],
            "remote_ref": remote_ref,
            "status": "ok",
            "update_available": remote_ref != source["ref"],
        }
    return result


def build_latest_candidate(
    lock: Mapping[str, Any],
    output_path: os.PathLike[str] | str,
    source_ids: Optional[list[str]] = None,
    remote_heads: Optional[RemoteHeads] = None,
    fetcher: Optional[HeadFetcher] = None,
) -> Path:
    validate_source_lock(lock)
    selected = set(source_ids) if source_ids is not None else set(lock["sources"])
    unknown = selected - set(lock["sources"])
    if unknown:
        raise UpdateError(f"unknown source ids: {', '.join(sorted(unknown))}")

    status = check_updates(lock, remote_heads=remote_heads, fetcher=fetcher)
    candidate = copy.deepcopy(dict(lock))
    failures = []
    for source_id in sorted(selected):
        info = status["sources"][source_id]
        if info.get("status") != "ok":
            failures.append(f"{source_id}: {info.get('error', 'unknown error')}")
            continue
        candidate["sources"][source_id]["ref"] = info["remote_ref"]
    if failures:
        raise UpdateError("cannot build candidate; " + "; ".join(failures))

    validate_source_lock(candidate)
    candidate["update_basis"] = "remote-main"
    candidate["candidate_created_at"] = _utc_now()
    output = Path(output_path)
    atomic_write_json(output, candidate)
    return output


def pin_upstream(
    lock: Mapping[str, Any],
    output_path: os.PathLike[str] | str,
    repo: str,
    ref: str,
    tag: Optional[str] = None,
) -> Path:
    validate_source_lock(lock)
    if not repo.startswith("https://"):
        raise UpdateError("upstream repo must use https")
    if not re.fullmatch(r"[0-9a-f]{40}", ref):
        raise UpdateError("upstream ref must be a 40-character SHA")
    candidate = copy.deepcopy(dict(lock))
    candidate["upstream"] = {"repo": repo, "ref": ref, "tag": tag or ""}
    candidate["update_basis"] = "explicit-upstream-pin"
    candidate["candidate_created_at"] = _utc_now()
    validate_source_lock(candidate)
    output = Path(output_path)
    atomic_write_json(output, candidate)
    return output


def apply_candidate(
    candidate_path: os.PathLike[str] | str,
    current_lock: os.PathLike[str] | str | Mapping[str, Any],
) -> Dict[str, Any]:
    candidate_file = Path(candidate_path)
    try:
        candidate = json.loads(candidate_file.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise UpdateError(f"candidate not found: {candidate_file}") from exc
    except json.JSONDecodeError as exc:
        raise UpdateError(f"invalid candidate JSON: {exc}") from exc
    validate_source_lock(candidate)

    lock_path: Optional[Path] = None
    if isinstance(current_lock, (str, Path)):
        lock_path = Path(current_lock)
        try:
            current = json.loads(lock_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise UpdateError(f"current lock not found: {lock_path}") from exc
        except json.JSONDecodeError as exc:
            raise UpdateError(f"invalid current lock JSON: {exc}") from exc
    else:
        current = current_lock
    validate_source_lock(current)

    if set(candidate.get("sources", {})) != set(current.get("sources", {})):
        raise UpdateError("candidate source ids do not match current lock")
    for source_id, candidate_source in candidate["sources"].items():
        current_source = current["sources"][source_id]
        if candidate_source.get("repo") != current_source.get("repo"):
            raise UpdateError(f"repo mismatch for {source_id}")
        if not re.fullmatch(r"[0-9a-f]{40}", str(candidate_source.get("ref", ""))):
            raise UpdateError(f"invalid candidate ref for {source_id}")

    if lock_path is not None:
        mutable = copy.deepcopy(dict(candidate))
        mutable.pop("update_basis", None)
        mutable.pop("candidate_created_at", None)
        atomic_write_json(lock_path, mutable)
    return candidate
