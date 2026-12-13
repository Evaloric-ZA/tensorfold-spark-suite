import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tfspark_suite.benchmark import run_benchmark


class StreamingBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = " ".join(message.get("content", "") for message in payload.get("messages", []))
        if payload.get("tools"):
            chunks = [
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":"}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"Paris\"}"}}]}}]},
            ]
            usage = {"prompt_tokens": 100, "completion_tokens": 12}
        elif "391" in text:
            chunks = [{"choices": [{"delta": {"content": "391"}}]}]
            usage = {"prompt_tokens": 20, "completion_tokens": 3}
        elif "LONG_CONTEXT" in text:
            chunks = [{"choices": [{"delta": {"content": "OK"}}]}]
            usage = {"prompt_tokens": 40000, "completion_tokens": 2}
        else:
            chunks = [{"choices": [{"delta": {"content": "OK"}}]}]
            usage = {"prompt_tokens": 10, "completion_tokens": 2}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.flush()
            time.sleep(0.002)
        self.wfile.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StreamingBackend)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.recipe = {
            "recipe_id": "qwen38-flash-next/tensorfold-candidate",
            "deployment": {"engine_revision": "1" * 40},
            "checkpoint": {"revision": "2" * 40},
        }
        self.suite = {
            "name": "qualification-v1",
            "min_stability_seconds": 3600,
            "min_long_context_tokens": 32768,
            "tasks": [
                {"name": "load", "kind": "load", "messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 8},
                {"name": "quality", "kind": "exact", "expected": "391", "messages": [{"role": "user", "content": "Return 391 only"}], "max_tokens": 8},
                {
                    "name": "weather-tool",
                    "kind": "tool_call",
                    "expected_tool": "get_weather",
                    "expected_arguments": {"city": "Paris"},
                    "messages": [{"role": "user", "content": "Weather Paris"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                    "max_tokens": 32,
                },
                {"name": "long", "kind": "long_context", "messages": [{"role": "user", "content": "LONG_CONTEXT"}], "max_tokens": 8},
            ],
        }

    def test_benchmark_measures_real_streaming_metrics(self):
        report = run_benchmark(
            self.recipe,
            self.url,
            "served-model",
            self.suite,
            clock=lambda: "2026-12-12T00:00:00Z",
        )
        summary = report["summary"]
        self.assertTrue(summary["passed"], summary)
        self.assertEqual(summary["load_test"], "passed")
        self.assertEqual(summary["tool_calling"], "passed")
        self.assertEqual(summary["output_quality"], "passed")
        self.assertEqual(summary["long_context"], "passed")
        self.assertEqual(summary["stability_test"], "pending")
        self.assertGreater(summary["median_ttft_s"], 0)
        self.assertGreater(summary["median_end_to_end_s"], 0)
        self.assertGreater(summary["median_output_tokens_per_second"], 0)
        self.assertGreater(summary["median_prompt_tokens_per_second"], 0)
        self.assertEqual(report["recipe_id"], self.recipe["recipe_id"])
        self.assertEqual(report["engine_revision"], "1" * 40)
        self.assertNotIn("content", report["tasks"][0])

    def test_quality_failure_is_not_hidden_by_speed(self):
        self.suite["tasks"][1]["expected"] = "wrong"
        report = run_benchmark(self.recipe, self.url, "served-model", self.suite)
        self.assertFalse(report["summary"]["passed"])
        self.assertEqual(report["summary"]["output_quality"], "failed")
        self.assertEqual(report["summary"]["benchmark"], "failed")


if __name__ == "__main__":
    unittest.main()
