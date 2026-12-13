"""Recipe catalog loading and validation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


class CatalogError(ValueError):
    pass


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SAFE_RELATIVE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,255}$")


@dataclass(frozen=True)
class Catalog:
    root: Path
    data: Dict[str, Any]

    @property
    def recipes(self) -> Dict[str, Dict[str, Any]]:
        return self.data["recipes"]

    def recipe(self, profile_id: str) -> Dict[str, Any]:
        try:
            return self.recipes[profile_id]
        except KeyError as exc:
            raise CatalogError(f"unknown recipe profile: {profile_id}") from exc


def _no_duplicate_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CatalogError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise CatalogError(f"{label} must be an object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{label} must be a non-empty string")
    return value


def _relative_script(value: Any, label: str) -> str:
    script = _string(value, label)
    if not _SAFE_RELATIVE.fullmatch(script) or script.startswith("/") or ".." in Path(script).parts:
        raise CatalogError(f"{label} must be a safe relative path: {script}")
    return script


def load_catalog(path: os.PathLike[str] | str, root: os.PathLike[str] | str | None = None, verify_scripts: bool = True) -> Catalog:
    catalog_path = Path(path).resolve()
    try:
        data = json.loads(
            catalog_path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_object,
        )
    except FileNotFoundError as exc:
        raise CatalogError(f"catalog not found: {catalog_path}") from exc
    except json.JSONDecodeError as exc:
        raise CatalogError(f"invalid JSON in {catalog_path}: {exc}") from exc

    data = _object(data, "catalog")
    if data.get("schema_version") != 1:
        raise CatalogError("unsupported catalog schema_version (expected 1)")

    recipes = _object(data.get("recipes"), "catalog.recipes")
    if not recipes:
        raise CatalogError("catalog.recipes must not be empty")

    base_root = Path(root).resolve() if root is not None else catalog_path.parent
    for profile_id, raw in recipes.items():
        if not _SAFE_ID.fullmatch(str(profile_id)):
            raise CatalogError(f"invalid recipe id: {profile_id!r}")
        if profile_id in set():
            # Kept explicit for clarity; JSON objects cannot contain duplicate keys,
            # but aliases created by loaders must never be introduced silently.
            raise CatalogError(f"duplicate recipe profile id: {profile_id}")
        recipe = _object(raw, f"recipe {profile_id}")
        _string(recipe.get("title"), f"recipe {profile_id}.title")

        source_id = _string(recipe.get("source_id"), f"recipe {profile_id}.source_id")
        if not _SAFE_ID.fullmatch(source_id):
            raise CatalogError(f"recipe {profile_id}.source_id must be a safe identifier")

        ranks = recipe.get("ranks")
        if ranks not in (1, 2) or isinstance(ranks, bool):
            raise CatalogError(f"recipe {profile_id}.ranks must be 1 or 2")

        topology = recipe.get("topology")
        expected_topology = "single" if ranks == 1 else "fabric-tp2"
        if topology != expected_topology:
            raise CatalogError(
                f"recipe {profile_id}.topology must be {expected_topology!r} for ranks={ranks}"
            )

        launch = _object(recipe.get("launch"), f"recipe {profile_id}.launch")
        start = _relative_script(launch.get("start"), f"recipe {profile_id}.launch.start")
        stop = _relative_script(launch.get("stop"), f"recipe {profile_id}.launch.stop")

        default_env = recipe.get("default_env", {})
        default_env = _object(default_env, f"recipe {profile_id}.default_env")
        for key, value in default_env.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise CatalogError(f"recipe {profile_id}.default_env has invalid key {key!r}")
            if not isinstance(value, (str, int, float)):
                raise CatalogError(f"recipe {profile_id}.default_env.{key} must be scalar")

        required_env = recipe.get("required_env", [])
        if not isinstance(required_env, list) or not all(
            isinstance(item, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item)
            for item in required_env
        ):
            raise CatalogError(f"recipe {profile_id}.required_env must be a list of variable names")

        if verify_scripts:
            source_dir = base_root / "sources" / source_id
            for label, script in (("start", start), ("stop", stop)):
                candidate = source_dir / script
                if not candidate.is_file():
                    raise CatalogError(
                        f"recipe {profile_id}.launch.{label} not found: {candidate}"
                    )

    return Catalog(root=base_root, data=data)


def load_source_lock(path: os.PathLike[str] | str) -> Dict[str, Any]:
    lock_path = Path(path)
    try:
        data = json.loads(
            lock_path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_object,
        )
    except FileNotFoundError as exc:
        raise CatalogError(f"source lock not found: {lock_path}") from exc
    except json.JSONDecodeError as exc:
        raise CatalogError(f"invalid JSON in {lock_path}: {exc}") from exc
    validate_source_lock(data)
    return data


def validate_source_lock(data: Dict[str, Any]) -> None:
    data = _object(data, "source lock")
    if data.get("schema_version") != 1:
        raise CatalogError("unsupported source lock schema_version (expected 1)")
    upstream = _object(data.get("upstream"), "source lock.upstream")
    _string(upstream.get("repo"), "source lock.upstream.repo")
    _string(upstream.get("ref"), "source lock.upstream.ref")
    sources = _object(data.get("sources"), "source lock.sources")
    if not sources:
        raise CatalogError("source lock.sources must not be empty")
    for source_id, raw in sources.items():
        if not _SAFE_ID.fullmatch(str(source_id)):
            raise CatalogError(f"invalid source lock id: {source_id!r}")
        source = _object(raw, f"source lock.sources.{source_id}")
        repo = _string(source.get("repo"), f"source lock.sources.{source_id}.repo")
        ref = _string(source.get("ref"), f"source lock.sources.{source_id}.ref")
        if not repo.startswith("https://"):
            raise CatalogError(f"source lock.sources.{source_id}.repo must use https")
        if not re.fullmatch(r"[0-9a-f]{40}", ref):
            raise CatalogError(f"source lock.sources.{source_id}.ref must be a 40-character SHA")
