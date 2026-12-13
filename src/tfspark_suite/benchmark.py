"""Measured OpenAI-compatible deployment benchmarks."""

from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import json
import statistics
import time
import urllib.parse
from typing import Any, Dict, Mapping, Optional


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class BenchmarkError(RuntimeError):
    pass


def _request(base_url: str, served_name: str, task: Mapping[str, Any], timeout: float) -> Dict[str, Any]:
    parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise BenchmarkError("benchmark base_url must be HTTP(S)")
    connection_class = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    connection = connection_class(parsed.hostname, port, timeout=timeout)
    messages = json.loads(json.dumps(task["messages"]))
    if task.get("content_repeat"):
        repetitions = int(task["content_repeat"])
        if repetitions < 1:
            raise BenchmarkError("content_repeat must be positive")
        for message in messages:
            if isinstance(message.get("content"), str):
                message["content"] = message["content"] * repetitions
    payload = {
        "model": served_name,
        "messages": messages,
        "max_tokens": task.get("max_tokens", 128),
        "temperature": task.get("temperature", 0),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    for key in ("tools", "tool_choice", "response_format", "chat_template_kwargs", "top_p", "top_k"):
        if key in task:
            payload[key] = task[key]
    body = json.dumps(payload).encode("utf-8")
    path = parsed.path + "/chat/completions"
    started = time.perf_counter()
    first_token = None
    content_parts = []
    tool_calls: Dict[int, Dict[str, str]] = {}
    usage = {}
    try:
        connection.request("POST", path, body=body, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            detail = response.read(65536).decode("utf-8", errors="replace")
            raise BenchmarkError(f"backend returned {response.status}: {detail[:500]}")
        content_type = response.getheader("Content-Type", "")
        if "application/json" in content_type:
            value = json.loads(response.read())
            message = value["choices"][0]["message"]
            content_parts.append(message.get("content") or "")
            for index, call in enumerate(message.get("tool_calls") or []):
                function = call.get("function") or {}
                tool_calls[index] = {
                    "id": call.get("id", ""),
                    "name": function.get("name", ""),
                    "arguments": function.get("arguments", ""),
                }
            usage = value.get("usage") or {}
            first_token = time.perf_counter()
        else:
            while True:
                raw = response.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if first_token is None:
                            first_token = time.perf_counter()
                        content_parts.append(content)
                    for call in delta.get("tool_calls") or []:
                        if first_token is None:
                            first_token = time.perf_counter()
                        index = call.get("index", 0)
                        function = call.get("function") or {}
                        accumulated = tool_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                        if call.get("id"):
                            accumulated["id"] = call["id"]
                        if function.get("name"):
                            accumulated["name"] = function["name"]
                        if function.get("arguments"):
                            accumulated["arguments"] += function["arguments"]
        finished = time.perf_counter()
        if first_token is None:
            first_token = finished
        return {
            "content": "".join(content_parts),
            "tool_calls": list(tool_calls.values()),
            "usage": usage,
            "ttft_s": max(0, first_token - started),
            "total_s": max(0, finished - started),
        }
    finally:
        connection.close()


def _task_result(task: Mapping[str, Any], response: Mapping[str, Any], suite: Mapping[str, Any]) -> tuple[bool, str]:
    kind = task.get("kind", "load")
    content = response["content"].strip()
    if kind in ("load", "long_context") and not content:
        return False, "empty response"
    if kind == "exact" and content != task["expected"]:
        return False, f"expected {task['expected']!r}"
    if kind == "contains" and task["expected"] not in content:
        return False, f"missing expected substring {task['expected']!r}"
    if kind == "tool_call":
        expected_tool = task["expected_tool"]
        matching = [call for call in response["tool_calls"] if call["name"] == expected_tool]
        if not matching:
            return False, f"missing tool call {expected_tool}"
        try:
            arguments = json.loads(matching[0]["arguments"] or "{}")
        except json.JSONDecodeError:
            return False, "tool arguments are not valid JSON"
        if not isinstance(arguments, dict):
            return False, "tool arguments are not an object"
        for key, value in (task.get("expected_arguments") or {}).items():
            if arguments.get(key) != value:
                return False, f"tool argument {key} did not match"
    if kind == "long_context":
        prompt_tokens = response["usage"].get("prompt_tokens")
        required = suite.get("min_long_context_tokens", 32768)
        if not isinstance(prompt_tokens, int) or prompt_tokens < required:
            return False, f"prompt token evidence is below {required}"
    return True, ""


def _median(results: list[Mapping[str, Any]], key: str) -> Optional[float]:
    values = [result[key] for result in results if isinstance(result.get(key), (int, float))]
    return statistics.median(values) if values else None


def _status(results: list[Mapping[str, Any]], kinds: set[str]) -> str:
    selected = [result for result in results if result["kind"] in kinds]
    if not selected:
        return "pending"
    return "passed" if all(result["passed"] for result in selected) else "failed"


def run_benchmark(
    recipe: Mapping[str, Any],
    base_url: str,
    served_name: str,
    suite: Mapping[str, Any],
    *,
    repeats: int = 1,
    stability_seconds: float = 0,
    timeout: float = 300,
    memory_gib: Optional[float] = None,
    cold_start_s: Optional[float] = None,
    switch_time_s: Optional[float] = None,
    clock= _utc_now,
) -> Dict[str, Any]:
    if not isinstance(suite.get("tasks"), list) or not suite["tasks"]:
        raise BenchmarkError("benchmark suite must contain tasks")
    if repeats < 1 or stability_seconds < 0:
        raise BenchmarkError("repeats must be positive and stability_seconds non-negative")
    suite_name = str(suite.get("name", "unnamed-suite"))
    results = []
    started = time.perf_counter()
    stop = False
    iteration = 0
    while not stop:
        iteration += 1
        for repeat in range(repeats):
            for task in suite["tasks"]:
                result = {
                    "iteration": iteration,
                    "repeat": repeat + 1,
                    "name": task["name"],
                    "kind": task.get("kind", "load"),
                }
                try:
                    response = _request(base_url, served_name, task, timeout)
                    passed, error = _task_result(task, response, suite)
                    usage = response["usage"]
                    ttft = response["ttft_s"]
                    total = response["total_s"]
                    prompt_tokens = usage.get("prompt_tokens")
                    completion_tokens = usage.get("completion_tokens")
                    result.update(
                        {
                            "passed": passed,
                            "error": error,
                            "ttft_s": ttft,
                            "total_s": total,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "prompt_tokens_per_second": prompt_tokens / ttft if isinstance(prompt_tokens, int) and ttft > 0 else None,
                            "output_tokens_per_second": completion_tokens / (total - ttft) if isinstance(completion_tokens, int) and total > ttft else None,
                            "content_sha256": hashlib.sha256(response["content"].encode("utf-8")).hexdigest(),
                        }
                    )
                except Exception as exc:
                    result.update({"passed": False, "error": str(exc), "ttft_s": None, "total_s": None})
                results.append(result)
                if not result["passed"]:
                    stop = True
                    break
            if stop:
                break
        if stop or stability_seconds <= 0 or time.perf_counter() - started >= stability_seconds:
            break
    elapsed = time.perf_counter() - started
    all_passed = bool(results) and all(result["passed"] for result in results)
    if stability_seconds <= 0:
        stability_status = "pending"
    elif not all_passed:
        stability_status = "failed"
    elif stability_seconds >= suite.get("min_stability_seconds", 3600):
        stability_status = "passed"
    else:
        stability_status = "pending"
    summary = {
        "passed": all_passed,
        "load_test": _status(results, {"load"}),
        "stability_test": stability_status,
        "stability_seconds": elapsed if stability_seconds > 0 else 0,
        "benchmark": "passed" if all_passed else "failed",
        "end_to_end": "passed" if all_passed else "failed",
        "tool_calling": _status(results, {"tool_call"}),
        "output_quality": _status(results, {"exact", "contains"}),
        "long_context": _status(results, {"long_context"}),
        "task_completion_rate": sum(result["passed"] for result in results) / len(results) if results else 0,
        "median_ttft_s": _median(results, "ttft_s"),
        "median_end_to_end_s": _median(results, "total_s"),
        "median_output_tokens_per_second": _median(results, "output_tokens_per_second"),
        "median_prompt_tokens_per_second": _median(results, "prompt_tokens_per_second"),
        "memory_gib": memory_gib,
        "cold_start_s": cold_start_s,
        "switch_time_s": switch_time_s,
        "measurement_provenance": {
            "http": "streaming requests with usage chunks",
            "memory_gib": "operator-supplied" if memory_gib is not None else "missing",
            "cold_start_s": "operator-supplied" if cold_start_s is not None else "missing",
            "switch_time_s": "operator-supplied" if switch_time_s is not None else "missing",
        },
    }
    return {
        "schema_version": 1,
        "recipe_id": recipe["recipe_id"],
        "engine_revision": recipe["deployment"]["engine_revision"],
        "checkpoint_revision": recipe["checkpoint"]["revision"],
        "suite": suite_name,
        "suite_sha256": hashlib.sha256(json.dumps(suite, sort_keys=True).encode("utf-8")).hexdigest(),
        "created_at": clock(),
        "tasks": results,
        "summary": summary,
    }
