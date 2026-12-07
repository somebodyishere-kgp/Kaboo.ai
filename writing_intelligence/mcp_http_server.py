"""
Universal HTTP + OpenAPI 3.1.0 + JSON-RPC 2.0 MCP Bridge for Kaboo.ai.

Enables easy integration with:
  - ChatGPT Custom GPT Actions (import GET /openapi.json over HTTPS tunnel)
  - Remote / Streamable HTTP MCP clients (POST /mcp JSON-RPC 2.0)
  - Any REST client or automation calling POST /tools/<tool_name>
"""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Type
from urllib.parse import urlparse

_WORKSPACE_ROOT = str(Path(__file__).resolve().parent.parent)
if _WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, _WORKSPACE_ROOT)

from writing_intelligence.mcp_server import (
    InvalidParamsError,
    SERVER_VERSION,
    STORE,
    TOOLS_SPEC,
    handle_call_tool,
    handle_jsonrpc_message,
)
from writing_intelligence.voice_engine import VoiceStore


def build_openapi_spec(server_url: str = "http://127.0.0.1:8765") -> Dict[str, Any]:
    """Generate an OpenAPI 3.1.0 schema from TOOLS_SPEC for ChatGPT Actions and REST clients."""
    paths: Dict[str, Any] = {}
    for tool in TOOLS_SPEC:
        name = tool["name"]
        desc = tool.get("description", "")
        schema = tool.get("inputSchema", {"type": "object", "properties": {}})
        op_id = "".join(part.capitalize() if idx else part for idx, part in enumerate(name.split("_")))
        generic_res = {
            "200": {
                "description": f"Successful output from {name}",
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "ok": {"type": "boolean"},
                                "tool": {"type": "string"},
                                "result": {},
                            },
                        }
                    }
                },
            },
            "400": {"description": "Invalid parameters"},
        }
        if name == "list_voice_profiles":
            paths[f"/tools/{name}"] = {
                "get": {
                    "operationId": op_id,
                    "summary": desc,
                    "responses": generic_res,
                }
            }
        else:
            paths[f"/tools/{name}"] = {
                "post": {
                    "operationId": op_id,
                    "summary": desc,
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": schema}},
                    },
                    "responses": generic_res,
                }
            }

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Kaboo.ai Writing Intelligence API",
            "version": SERVER_VERSION,
            "description": (
                "Multi-stage voice profiling, draft hygiene auditing, FactLock verification, "
                "and BYO-model anti-curvature humanization for Claude, ChatGPT Actions, Cursor, and REST clients."
            ),
        },
        "servers": [{"url": server_url.rstrip("/")}],
        "paths": paths,
    }


def _expected_api_token() -> str:
    return (os.environ.get("KABOO_API_TOKEN") or os.environ.get("DOBBO_API_TOKEN") or "").strip()


def make_handler(
    store: Optional[VoiceStore] = None,
    public_url: Optional[str] = None,
) -> Type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to the provided VoiceStore instance."""
    active_store = store or STORE
    tool_names = {t["name"] for t in TOOLS_SPEC}

    class KabooHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[KabooHTTP] {self.address_string()} - {format % args}\n")

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            token = _expected_api_token()
            if not token:
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            if auth == f"Bearer {token}":
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Missing or invalid Bearer token"})
            return False

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length header"})
                return None
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON body: {exc}"})
                return None
            if not isinstance(parsed, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON body must be an object"})
                return None
            return parsed

        def _dispatch_tool(self, tool_name: str, arguments: Dict[str, Any]) -> None:
            if tool_name not in tool_names:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown tool '{tool_name}'"})
                return
            try:
                res = handle_call_tool(tool_name, arguments, store=active_store)
            except InvalidParamsError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "tool": tool_name, "error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "tool": tool_name, "error": str(exc)})
                return

            text_out = ((res.get("content") or [{}])[0] or {}).get("text", "")
            try:
                parsed_out: Any = json.loads(text_out) if text_out else {}
            except json.JSONDecodeError:
                parsed_out = text_out

            if res.get("isError"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "tool": tool_name, "error": parsed_out})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "tool": tool_name, "result": parsed_out})

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path in ("/", "/health"):
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "kaboo.ai",
                        "version": SERVER_VERSION,
                        "tools": [t["name"] for t in TOOLS_SPEC],
                        "endpoints": {"openapi": "/openapi.json", "mcp_jsonrpc": "/mcp"},
                    },
                )
                return

            if path == "/openapi.json":
                proto = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip()
                host = self.headers.get("Host") or "127.0.0.1:8765"
                base = public_url or f"{proto}://{host}"
                self._send_json(HTTPStatus.OK, build_openapi_spec(server_url=base))
                return

            if not self._check_auth():
                return
            if path == "/tools/list_voice_profiles":
                self._dispatch_tool("list_voice_profiles", {})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown GET path '{path}'"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            path = urlparse(self.path).path.rstrip("/") or "/"

            if path == "/mcp":
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length header"})
                    return
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                resp = handle_jsonrpc_message(raw, store=active_store)
                if resp is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self._send_cors_headers()
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json(HTTPStatus.OK, resp)
                return

            if path.startswith("/tools/"):
                tool_name = path[len("/tools/"):].strip("/")
                body = self._read_json_body()
                if body is None:
                    return
                self._dispatch_tool(tool_name, body)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown POST path '{path}'"})

    return KabooHTTPHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaboo.ai HTTP + OpenAPI + MCP Bridge")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--public-url", default=None, help="Optional public HTTPS URL for OpenAPI servers block")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(store=STORE, public_url=args.public_url))
    sys.stderr.write(
        f"[KabooHTTP] Listening on http://{args.host}:{args.port} "
        f"(OpenAPI: /openapi.json, MCP JSON-RPC: /mcp)\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
