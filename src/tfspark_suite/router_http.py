"""OpenAI-compatible HTTP routing for the TensorFold Spark suite."""

from __future__ import annotations

import http.client
import ipaddress
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from .router import RouterError, RouterManager


_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


class RouterHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, manager: RouterManager):
        self.manager = manager
        super().__init__(address, RouterRequestHandler)


class RouterRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "TFSparkRouter/0.1"
    sys_version = ""

    @property
    def manager(self) -> RouterManager:
        return self.server.manager

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(
        self,
        status: int,
        message: str,
        *,
        code: str = "invalid_request",
        error_type: str = "invalid_request_error",
        param: Optional[str] = "model",
    ) -> None:
        self._send_json(
            status,
            {"error": {"message": message, "type": error_type, "param": param, "code": code}},
        )

    def _router_error(self, exc: RouterError) -> None:
        error_type = "api_error" if exc.http_status >= 500 else "invalid_request_error"
        self._error(exc.http_status, str(exc), code=exc.code, error_type=error_type)

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path == "/health":
                self._send_json(200, {"status": "ok", "node": self.manager.node["id"]})
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": row["model"],
                                "object": "model",
                                "created": 0,
                                "owned_by": "tfspark",
                            }
                            for row in self.manager.list_models()
                        ],
                    },
                )
                return
            if path == "/v1/router/status":
                self._send_json(200, self.manager.status())
                return
            self._error(404, "route not found", code="not_found", param=None)
        except RouterError as exc:
            self._router_error(exc)
        except Exception as exc:
            self._error(500, str(exc), code="internal_error", error_type="api_error", param=None)

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith("/v1/router/"):
            self._error(405, "router administration is CLI-only", code="method_not_allowed", param=None)
            return
        if not path.startswith("/v1/"):
            self._error(404, "route not found", code="not_found", param=None)
            return
        try:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._error(411, "Content-Length is required", code="length_required", param=None)
                return
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise RouterError("invalid Content-Length", code="invalid_request") from exc
            if length < 0 or length > self.manager.node["request_max_bytes"]:
                self.close_connection = True
                self._error(413, "request body is too large", code="request_too_large", param=None)
                return
            body = self.rfile.read(length)
            try:
                payload = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RouterError("request body must be valid JSON", code="invalid_json") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("model"), str) or not payload["model"]:
                raise RouterError("request JSON must contain a non-empty model string", code="invalid_request")
            logical_id = payload["model"]
            deployment = self.manager.resolve(logical_id)
            payload["model"] = deployment["served_name"]
            self._proxy(deployment, payload)
        except RouterError as exc:
            self._router_error(exc)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            self._error(502, str(exc), code="backend_error", error_type="api_error", param=None)

    def _proxy(self, deployment, payload: dict) -> None:
        incoming = urllib.parse.urlsplit(self.path)
        suffix = incoming.path[len("/v1") :]
        base = urllib.parse.urlsplit(deployment["base_url"])
        target_path = base.path + suffix
        if incoming.query:
            target_path += "?" + incoming.query
        connection_class = http.client.HTTPSConnection if base.scheme == "https" else http.client.HTTPConnection
        port = base.port or (443 if base.scheme == "https" else 80)
        connection = connection_class(base.hostname, port, timeout=self.manager.node["proxy_timeout_s"])
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in _HOP_BY_HOP and key.lower() not in ("host", "content-length")
        }
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(body))
        headers["Connection"] = "close"
        response_started = False
        try:
            connection.request("POST", target_path, body=body, headers=headers)
            response = connection.getresponse()
            self.send_response(response.status, response.reason)
            for key, value in response.getheaders():
                if key.lower() not in _HOP_BY_HOP:
                    self.send_header(key, value)
            if response.getheader("Content-Length") is None:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            response_started = True
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            self.close_connection = True
            if not response_started:
                raise
        finally:
            connection.close()

    def do_PUT(self) -> None:
        self._error(405, "method not allowed", code="method_not_allowed", param=None)

    do_DELETE = do_PUT
    do_PATCH = do_PUT


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_router_server(manager: RouterManager, host: Optional[str] = None, port: Optional[int] = None) -> RouterHTTPServer:
    listen_host = host or manager.node["host"]
    if not _is_loopback(listen_host) and not manager.node["allow_remote_access"]:
        raise RouterError(
            "remote access is disabled; use an SSH tunnel or set router.node.allow_remote_access=true after adding network access controls",
            code="remote_access_disabled",
        )
    address = (listen_host, manager.node["port"] if port is None else port)
    return RouterHTTPServer(address, manager)
