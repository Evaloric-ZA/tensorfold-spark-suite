"""Versioned deployment recipes, qualification, and reversible preferences."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .service import ServiceManager


_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_SHA40 = re.compile(r"^[0-9a-f]{40}$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_STATUSES = {"pending", "running", "passed", "failed", "baseline"}
_QUALIFICATION_FIELDS = (
    "load_test",
    "stability_test",
    "benchmark",
    "end_to_end",
    "tool_calling",
    "output_quality",
    "long_context",
)
_MIN_STABILITY_SECONDS = 3600


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class ModelCtlError(RuntimeError):
    pass


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ModelCtlError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _object(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ModelCtlError(f"{label} must be an object")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelCtlError(f"{label} must be a non-empty string")
    return value


def _safe_id(value: Any, label: str) -> str:
    value = _string(value, label)
    if not _SAFE_ID.fullmatch(value):
        raise ModelCtlError(f"{label} is not a safe identifier: {value!r}")
    return value


def _sha40(value: Any, label: str) -> str:
    value = _string(value, label)
    if not _SHA40.fullmatch(value):
        raise ModelCtlError(f"{label} must be a 40-character commit SHA")
    return value


def _scalar_map(value: Any, label: str) -> Dict[str, str]:
    value = _object(value, label)
    result = {}
    for key, child in value.items():
        if not isinstance(key, str) or not key:
            raise ModelCtlError(f"{label} contains an invalid key")
        if not isinstance(child, (str, int, float)) or isinstance(child, bool):
            raise ModelCtlError(f"{label}.{key} must be scalar")
        result[key] = str(child)
    return result


def _read_json(path: os.PathLike[str] | str) -> Dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)
    except FileNotFoundError as exc:
        raise ModelCtlError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ModelCtlError(f"invalid JSON in {path}: {exc}") from exc
    return _object(data, str(path))


def _write_json(path: Path, data: Mapping[str, Any], *, create_parents: bool = True) -> None:
    if create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _validate_recipe_id(value: Any) -> tuple[str, str]:
    value = _string(value, "recipe_id")
    parts = value.split("/")
    if len(parts) != 2:
        raise ModelCtlError("recipe_id must be model/deployment")
    return _safe_id(parts[0], "model_id"), _safe_id(parts[1], "deployment_id")


def load_deployment_recipe(path: os.PathLike[str] | str) -> Dict[str, Any]:
    data = _read_json(path)
    if data.get("schema_version") != 1:
        raise ModelCtlError("unsupported deployment recipe schema_version")
    model_id, deployment_id = _validate_recipe_id(data.get("recipe_id"))
    if data.get("model_id") != model_id or data.get("deployment_id") != deployment_id:
        raise ModelCtlError("recipe_id, model_id, and deployment_id disagree")

    deployment = _object(data.get("deployment"), "deployment")
    _string(deployment.get("engine"), "deployment.engine")
    if "engine_repository" in deployment:
        _string(deployment["engine_repository"], "deployment.engine_repository")
    _sha40(deployment.get("engine_revision"), "deployment.engine_revision")
    _string(deployment.get("container_image"), "deployment.container_image")
    digest = deployment.get("container_digest")
    if digest is not None and (not isinstance(digest, str) or not _DIGEST.fullmatch(digest)):
        raise ModelCtlError("deployment.container_digest must be null or sha256:<64 hex>")
    _string(deployment.get("recipe_repository"), "deployment.recipe_repository")
    _sha40(deployment.get("recipe_revision"), "deployment.recipe_revision")
    if deployment.get("source_id") is not None:
        _safe_id(deployment["source_id"], "deployment.source_id")
    if deployment.get("profile") is not None:
        _safe_id(deployment["profile"], "deployment.profile")

    checkpoint = _object(data.get("checkpoint"), "checkpoint")
    _string(checkpoint.get("repository"), "checkpoint.repository")
    _sha40(checkpoint.get("revision"), "checkpoint.revision")
    _string(checkpoint.get("quantization"), "checkpoint.quantization")

    runtime = _object(data.get("runtime"), "runtime")
    _scalar_map(runtime.get("kernel_configuration"), "runtime.kernel_configuration")
    _string(runtime.get("kv_cache"), "runtime.kv_cache")
    _string(runtime.get("cuda_version"), "runtime.cuda_version")
    _string(runtime.get("base_image"), "runtime.base_image")
    _scalar_map(runtime.get("startup_parameters"), "runtime.startup_parameters")

    qualification = _object(data.get("qualification"), "qualification")
    if qualification.get("status") not in _STATUSES:
        raise ModelCtlError("qualification.status is invalid")
    if qualification.get("hardware") != "GB10":
        raise ModelCtlError("qualification.hardware must be GB10 for these recipes")
    for field in _QUALIFICATION_FIELDS:
        if qualification.get(field) not in _STATUSES:
            raise ModelCtlError(f"qualification.{field} is invalid")
    if not isinstance(qualification.get("evidence"), list):
        raise ModelCtlError("qualification.evidence must be a list")
    if "derived_from" in data:
        _validate_recipe_id(data["derived_from"])
    return data


class ModelCtl:
    def __init__(
        self,
        root: os.PathLike[str] | str,
        *,
        clock: Any = _utc_now,
    ) -> None:
        self.root = Path(root).resolve()
        self.recipes_root = self.root / "deployments"
        self.channels_path = self.root / "deployment-channels.json"
        self.clock = clock

    def recipe_path(self, recipe_id: str) -> Path:
        model_id, deployment_id = _validate_recipe_id(recipe_id)
        return self.recipes_root / model_id / deployment_id / "recipe.json"

    def show(self, recipe_id: str) -> Dict[str, Any]:
        return load_deployment_recipe(self.recipe_path(recipe_id))

    def list(self, model_id: Optional[str] = None) -> list[Dict[str, Any]]:
        rows = []
        for path in sorted(self.recipes_root.glob("*/*/recipe.json")):
            value = load_deployment_recipe(path)
            if model_id and value["model_id"] != model_id:
                continue
            rows.append(
                {
                    "recipe_id": value["recipe_id"],
                    "engine": value["deployment"]["engine"],
                    "engine_revision": value["deployment"]["engine_revision"],
                    "qualification": value["qualification"]["status"],
                }
            )
        return rows

    def create_candidate(
        self,
        baseline_id: str,
        candidate_deployment: str,
        *,
        engine_revision: Optional[str] = None,
        container_digest: Optional[str] = None,
        recipe_revision: Optional[str] = None,
        runtime_changes: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        baseline = self.show(baseline_id)
        candidate_deployment = _safe_id(candidate_deployment, "candidate deployment")
        candidate_id = f"{baseline['model_id']}/{candidate_deployment}"
        path = self.recipe_path(candidate_id)
        if path.exists():
            raise ModelCtlError(f"candidate already exists: {candidate_id}")
        candidate = copy.deepcopy(baseline)
        candidate["recipe_id"] = candidate_id
        candidate["deployment_id"] = candidate_deployment
        candidate["derived_from"] = baseline_id
        candidate["created_at"] = self.clock()
        if engine_revision is not None:
            candidate["deployment"]["engine_revision"] = _sha40(engine_revision, "engine_revision")
        if container_digest is not None:
            if not _DIGEST.fullmatch(container_digest):
                raise ModelCtlError("container_digest must be sha256:<64 hex>")
            candidate["deployment"]["container_digest"] = container_digest
        if recipe_revision is not None:
            candidate["deployment"]["recipe_revision"] = _sha40(recipe_revision, "recipe_revision")
        if runtime_changes:
            for key, value in runtime_changes.items():
                if key not in candidate["runtime"]:
                    raise ModelCtlError(f"unknown runtime field: {key}")
                if key in ("kernel_configuration", "startup_parameters"):
                    candidate["runtime"][key].update(_scalar_map(value, f"runtime.{key}"))
                else:
                    candidate["runtime"][key] = _string(value, f"runtime.{key}")
        qualification = candidate["qualification"]
        qualification["status"] = "pending"
        for field in _QUALIFICATION_FIELDS:
            qualification[field] = "pending"
        qualification["evidence"] = []
        for field in ("stability_seconds", "cold_start_s", "switch_time_s", "memory_gib", "qualified_at"):
            qualification.pop(field, None)
        load_deployment_recipe_from_data(candidate)
        _write_json(path, candidate)
        return candidate

    def _channels(self) -> Dict[str, Any]:
        try:
            data = _read_json(self.channels_path)
        except ModelCtlError as exc:
            if not self.channels_path.exists():
                return {"schema_version": 1, "channels": {}}
            raise exc
        if data.get("schema_version") != 1 or not isinstance(data.get("channels"), dict):
            raise ModelCtlError("unsupported deployment-channels.json schema")
        return data

    def preferred(self, model_id: str) -> str:
        channel = self._channels()["channels"].get(model_id)
        if not channel or not channel.get("preferred"):
            raise ModelCtlError(f"no preferred deployment for {model_id}")
        return channel["preferred"]

    def compare_reports(self, baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> Dict[str, Any]:
        for label, report in (("baseline", baseline), ("candidate", candidate)):
            if report.get("schema_version") != 1 or not isinstance(report.get("summary"), dict):
                raise ModelCtlError(f"{label} report has an unsupported schema")
            _string(report.get("recipe_id"), f"{label}.recipe_id")
            _string(report.get("suite"), f"{label}.suite")
        if baseline["suite"] != candidate["suite"]:
            raise ModelCtlError("baseline and candidate used different benchmark suites")
        failures = []
        improvements = []
        checks = []
        if not baseline["summary"].get("passed"):
            failures.append("baseline report did not pass")
        if not candidate["summary"].get("passed"):
            failures.append("candidate report did not pass")
        for field in _QUALIFICATION_FIELDS:
            if candidate["summary"].get(field) != "passed":
                failures.append(f"candidate {field} is not passed")
        if candidate["summary"].get("stability_seconds", 0) < _MIN_STABILITY_SECONDS:
            failures.append(f"candidate stability_seconds must be at least {_MIN_STABILITY_SECONDS}")

        metric_rules = {
            "median_ttft_s": ("lower", 1.10),
            "median_end_to_end_s": ("lower", 1.05),
            "median_output_tokens_per_second": ("higher", 0.95),
            "median_prompt_tokens_per_second": ("higher", 0.95),
            "memory_gib": ("lower", 1.05),
            "cold_start_s": ("lower", 1.10),
            "switch_time_s": ("lower", 1.10),
        }
        for metric, (direction, threshold) in metric_rules.items():
            before = baseline["summary"].get(metric)
            after = candidate["summary"].get(metric)
            if isinstance(before, bool) or isinstance(after, bool) or not isinstance(before, (int, float)) or not isinstance(after, (int, float)) or before <= 0 or after < 0:
                failures.append(f"missing numeric evidence for {metric}")
                continue
            ratio = after / before
            passed = ratio <= threshold if direction == "lower" else ratio >= threshold
            improved = ratio <= 0.98 if direction == "lower" else ratio >= 1.02
            checks.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "baseline": before,
                    "candidate": after,
                    "ratio": ratio,
                    "threshold": threshold,
                    "passed": passed,
                    "improvement": improved,
                }
            )
            if not passed:
                failures.append(f"{metric} regressed beyond {threshold}")
            if improved:
                improvements.append(metric)
        if not improvements:
            failures.append("no measured improvement")
        return {
            "schema_version": 1,
            "comparison_version": 1,
            "suite": baseline["suite"],
            "baseline": baseline["recipe_id"],
            "candidate": candidate["recipe_id"],
            "qualified": not failures,
            "failures": failures,
            "improvements": improvements,
            "checks": checks,
            "baseline_report": copy.deepcopy(dict(baseline)),
            "candidate_report": copy.deepcopy(dict(candidate)),
        }

    def accept(self, candidate_id: str, comparison_path: os.PathLike[str] | str) -> Dict[str, Any]:
        candidate = self.show(candidate_id)
        baseline_id = candidate.get("derived_from")
        if not baseline_id:
            raise ModelCtlError("candidate has no derived_from baseline")
        baseline = self.show(baseline_id)
        comparison_path = Path(comparison_path)
        comparison = _read_json(comparison_path)
        if not comparison.get("qualified"):
            raise ModelCtlError("comparison is not qualified")
        if comparison.get("candidate") != candidate_id or comparison.get("baseline") != baseline_id:
            raise ModelCtlError("comparison recipe IDs do not match candidate and baseline")
        if candidate["checkpoint"] != baseline["checkpoint"]:
            raise ModelCtlError("candidate and baseline checkpoints differ; this is not an engine-only comparison")
        if candidate["deployment"].get("container_digest") is None:
            raise ModelCtlError("candidate deployment.container_digest is required before acceptance")
        if "pending" in candidate["runtime"]["cuda_version"].lower():
            raise ModelCtlError("candidate runtime.cuda_version must be measured and pinned before acceptance")
        if comparison["candidate_report"].get("recipe_id") != candidate_id or comparison["baseline_report"].get("recipe_id") != baseline_id:
            raise ModelCtlError("comparison contains mismatched embedded reports")
        channels = self._channels()
        channel = channels["channels"].setdefault(candidate["model_id"], {"preferred": baseline["deployment_id"], "previous": None})
        if channel.get("preferred") != baseline["deployment_id"]:
            raise ModelCtlError("preferred deployment changed after comparison; rerun the baseline comparison")

        original = copy.deepcopy(candidate)
        summary = comparison["candidate_report"]["summary"]
        qualification = candidate["qualification"]
        qualification["status"] = "passed"
        for field in _QUALIFICATION_FIELDS:
            qualification[field] = "passed"
        for field in ("stability_seconds", "cold_start_s", "switch_time_s", "memory_gib"):
            qualification[field] = summary[field]
        qualification["qualified_at"] = self.clock()
        qualification["evidence"] = qualification.get("evidence", []) + [
            {
                "type": "baseline-comparison",
                "baseline": baseline_id,
                "path": str(comparison_path),
                "sha256": hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
            }
        ]
        recipe_path = self.recipe_path(candidate_id)
        _write_json(recipe_path, candidate)
        try:
            channel["previous"] = channel["preferred"]
            channel["preferred"] = candidate["deployment_id"]
            channel["updated_at"] = self.clock()
            _write_json(self.channels_path, channels)
        except Exception:
            _write_json(recipe_path, original)
            raise
        return {
            "model_id": candidate["model_id"],
            "baseline": baseline_id,
            "candidate": candidate_id,
            "preferred": candidate["deployment_id"],
            "previous": channel["previous"],
        }

    def rollback(self, model_id: str) -> Dict[str, Any]:
        channels = self._channels()
        channel = channels["channels"].get(model_id)
        if not channel or not channel.get("previous"):
            raise ModelCtlError(f"no previous deployment recorded for {model_id}")
        current = channel["preferred"]
        previous = channel["previous"]
        self.show(f"{model_id}/{previous}")
        channel["preferred"] = previous
        channel["previous"] = current
        channel["updated_at"] = self.clock()
        _write_json(self.channels_path, channels)
        return {"model_id": model_id, "preferred": previous, "previous": current}

    def launch_environment(self, recipe_id: str) -> Dict[str, str]:
        value = self.show(recipe_id)
        deployment = value["deployment"]
        checkpoint = value["checkpoint"]
        runtime = value["runtime"]
        env = {
            "TF_REPO": deployment.get("engine_repository", ""),
            "TF_REF": deployment["engine_revision"],
            "RECIPE_REPOSITORY": deployment.get("recipe_repository", ""),
            "RECIPE_REVISION": deployment["recipe_revision"],
            "IMAGE": deployment["container_image"],
            "MODEL_ID": checkpoint["repository"],
            "MODEL_REVISION": checkpoint["revision"],
            "KV_DTYPE": runtime["kv_cache"],
            "BASE_IMAGE": runtime["base_image"],
            "CUDA_VERSION": runtime["cuda_version"],
        }
        if deployment.get("container_digest"):
            env["IMAGE_DIGEST"] = deployment["container_digest"]
        env.update(runtime["kernel_configuration"])
        env.update(runtime["startup_parameters"])
        return {key: str(child) for key, child in env.items() if child != ""}

    def prepare(self, recipe_id: str, *, runner=None, print_command: bool = False) -> Dict[str, Any]:
        value = self.show(recipe_id)
        profile = value["deployment"].get("profile")
        if not profile:
            raise ModelCtlError("recipe has no existing prepare profile")
        from .catalog import load_catalog

        catalog = load_catalog(self.root / "recipes.json", root=self.root, verify_scripts=False)
        manager = ServiceManager(self.root, catalog, runner=runner)
        return manager.prepare(profile, overrides=self.launch_environment(recipe_id), print_command=print_command)

    def verify(self, recipe_id: str) -> Dict[str, Any]:
        value = self.show(recipe_id)
        deployment = value["deployment"]
        source_status = "not-declared"
        actual = None
        if deployment.get("source_id"):
            source_dir = self.root / "sources" / deployment["source_id"]
            if not source_dir.is_dir():
                source_status = "missing"
            else:
                from .sync import _default_ref_reader

                actual = _default_ref_reader(source_dir)
                source_status = "verified" if actual == deployment["recipe_revision"] else "mismatched"
        complete = bool(deployment.get("container_digest")) and "pending" not in value["runtime"]["cuda_version"].lower()
        return {
            "recipe_id": recipe_id,
            "ok": source_status not in ("missing", "mismatched"),
            "source_status": source_status,
            "actual_recipe_revision": actual,
            "expected_recipe_revision": deployment["recipe_revision"],
            "deployment_complete": complete,
            "qualification": value["qualification"]["status"],
        }


def load_deployment_recipe_from_data(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate an in-memory recipe without changing its contents."""
    import tempfile

    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "recipe.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return load_deployment_recipe(path)
