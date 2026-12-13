import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tfspark_suite.router import RouterError, RouterManager
from tfspark_suite.router_http import create_router_server


class BackendHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received = []

    def log_message(self, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "missing"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = json.loads(body)
        self.__class__.received.append({"path": self.path, "payload": payload})
        if self.path == "/v1/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"data: first\n\n")
            self.wfile.flush()
            self.wfile.write(b"data: second\n\n")
            self.wfile.flush()
            self.close_connection = True
            return
        self._send(200, {"echo_model": payload.get("model"), "messages": payload.get("messages", [])})


class RouterHTTPTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        BackendHandler.received = []
        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), BackendHandler)
        self.backend_thread = threading.Thread(target=self.backend.serve_forever, daemon=True)
        self.backend_thread.start()
        self.addCleanup(self.backend.server_close)
        self.addCleanup(self.backend.shutdown)
        backend_url = f"http://127.0.0.1:{self.backend.server_address[1]}/v1"
        deployments = {}
        for index, (deployment_id, served_name) in enumerate(
            (("main", "actual-main"), ("fast", "actual-fast"), ("context", "actual-context"))
        ):
            deployments[deployment_id] = {
                "kind": "external",
                "base_url": backend_url,
                "served_name": served_name,
                "memory_gib": 0,
                "large": False,
                "accepted": True,
                "engine": {"name": "test", "revision": "test"},
            }
        self.config = {
            "schema_version": 1,
            "node": {
                "id": "test-node",
                "host": "127.0.0.1",
                "port": 9000,
                "library_root": str(self.root / "library"),
                "memory_total_gib": 32,
                "memory_reserved_gib": 4,
                "max_large_models": 1,
                "activate_on_demand": False,
                "request_max_bytes": 2048,
            },
            "deployments": deployments,
            "logical_models": {
                "local-model": {"backends": ["main"]},
                "local-fast": {"backends": ["fast"]},
                "billion-context": {"backends": ["context"]},
            },
        }
        config_path = self.root / "router.json"
        config_path.write_text(json.dumps(self.config), encoding="utf-8")
        self.manager = RouterManager(self.root, config_path)
        self.router = create_router_server(self.manager, "127.0.0.1", 0)
        self.router_thread = threading.Thread(target=self.router.serve_forever, daemon=True)
        self.router_thread.start()
        self.addCleanup(self.router.server_close)
        self.addCleanup(self.router.shutdown)
        self.base_url = f"http://127.0.0.1:{self.router.server_address[1]}"

    def request(self, path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read(), response.headers

    def test_lists_three_logical_models(self):
        status, body, _headers = self.request("/v1/models")
        self.assertEqual(status, 200)
        models = json.loads(body)["data"]
        self.assertEqual({item["id"] for item in models}, {"local-model", "local-fast", "billion-context"})

    def test_rewrites_logical_model_for_backend(self):
        status, body, _headers = self.request(
            "/v1/chat/completions",
            {"model": "local-fast", "messages": [{"role": "user", "content": "hello"}]},
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["echo_model"], "actual-fast")
        self.assertEqual(payload["messages"][0]["content"], "hello")
        self.assertEqual(BackendHandler.received[-1]["payload"]["model"], "actual-fast")

    def test_unknown_model_has_openai_error_shape(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/v1/chat/completions", {"model": "missing", "messages": []})
        self.assertEqual(caught.exception.code, 404)
        payload = json.loads(caught.exception.read())
        self.assertEqual(payload["error"]["type"], "invalid_request_error")
        self.assertEqual(payload["error"]["code"], "model_not_found")

    def test_streams_backend_response(self):
        status, body, headers = self.request("/v1/stream", {"model": "local-model"})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "text/event-stream")
        self.assertIn(b"data: first", body)
        self.assertIn(b"data: second", body)

    def test_router_status_is_read_only(self):
        status, body, _headers = self.request("/v1/router/status")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["node"], "test-node")

    def test_remote_bind_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(RouterError, "remote access"):
            create_router_server(self.manager, "0.0.0.0", 0)


if __name__ == "__main__":
    unittest.main()
