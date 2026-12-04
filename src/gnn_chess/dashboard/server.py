"""Loopback HTTP server for the dashboard (standard library only).

Routes (JSON unless noted; request bodies are JSON objects, at most 64 KiB):

========  =====================================  ===========================================
Method    Path                                   Purpose
========  =====================================  ===========================================
GET       ``/``                                  the single-page UI (HTML)
GET       ``/static/<file>``                     UI assets (JS, CSS, SVG)
GET       ``/api/health``                        version and parser identity
POST      ``/api/session``                       new game ``{color, horizon}`` (human colour)
GET       ``/api/session/<id>``                  game state
POST      ``/api/session/<id>/move``             human move ``{uci}``; the agent replies
POST      ``/api/session/<id>/undo``             take back the last human move
POST      ``/api/session/<id>/suggest``          model evaluation for the side to move
GET       ``/api/session/<id>/pgn``              annotated PGN (text/plain)
POST      ``/api/analyze``                       ``{fen, horizon, top}`` ranked moves
GET       ``/api/models``                        packaged models (manifest)
GET       ``/api/models/<name>``                 sections, variables, tensors, conformance
POST      ``/api/hexapawn``                      new Hexapawn game ``{color}``
GET       ``/api/hexapawn/<id>``                 Hexapawn state with the agent's G table
POST      ``/api/hexapawn/<id>/move``            human Hexapawn move ``{uci}``
========  =====================================  ===========================================

Errors are JSON ``{"error": message}`` with status 400 (bad input), 404
(unknown session, model or route) or 500.
"""

from __future__ import annotations

import ipaddress
import json
import mimetypes
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any

from gnn_chess import __version__
from gnn_chess.dashboard import sessions
from gnn_chess.dashboard.sessions import (
    ChessSession,
    HexapawnSession,
    InputError,
    NotFound,
    SessionStore,
)

MAX_BODY = 64 * 1024
_ID = r"([0-9a-f]{32})"
_ASSET = re.compile(r"^/static/([A-Za-z0-9_.-]+)$")


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _asset(name: str) -> tuple[bytes, str]:
    web = resources.files("gnn_chess.dashboard").joinpath("web")
    path = web.joinpath(name)
    if not path.is_file():
        raise NotFound(f"no asset {name}")
    kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
    if kind.startswith("text/") or kind in ("application/javascript", "image/svg+xml"):
        kind += "; charset=utf-8"
    return path.read_bytes(), kind


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer
    server_version = f"gnn-chess-dashboard/{__version__}"

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    # ---------------------------------------------------------------- output

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise InputError("request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise InputError(f"invalid JSON: {exc.msg}") from exc
        if not isinstance(data, dict):
            raise InputError("request body must be a JSON object")
        return data

    # --------------------------------------------------------------- routing

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        path = self.path.split("?", 1)[0]
        try:
            self._route(method, path)
        except InputError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except NotFound as exc:
            self._error(HTTPStatus.NOT_FOUND, str(exc.args[0] if exc.args else exc))
        except Exception as exc:  # pragma: no cover - defensive
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def _chess(self, session_id: str) -> ChessSession:
        session = self.server.store.get(session_id)
        if not isinstance(session, ChessSession):
            raise NotFound(f"unknown chess session {session_id}")
        return session

    def _hex(self, session_id: str) -> HexapawnSession:
        session = self.server.store.get(session_id)
        if not isinstance(session, HexapawnSession):
            raise NotFound(f"unknown hexapawn session {session_id}")
        return session

    def _route(self, method: str, path: str) -> None:
        store = self.server.store
        if method == "GET" and path in ("/", "/index.html"):
            content, kind = _asset("index.html")
            self._send(HTTPStatus.OK, content, kind)
            return
        if method == "GET" and (match := _ASSET.match(path)):
            content, kind = _asset(match.group(1))
            self._send(HTTPStatus.OK, content, kind)
            return
        if method == "GET" and path == "/api/health":
            from gnn_chess.gnn.spec import verified_parser

            self._json({"ok": True, "version": __version__, "parser": verified_parser().to_json()})
            return
        if method == "POST" and path == "/api/session":
            body = self._body()
            session = sessions.new_chess_session(
                store, body.get("color", "white"), body.get("horizon", 2)
            )
            with session.lock:
                self._json(session.state(), HTTPStatus.CREATED)
            return
        if match := re.fullmatch(rf"/api/session/{_ID}(/[a-z]+)?", path):
            session = self._chess(match.group(1))
            action = match.group(2)
            with session.lock:
                if method == "GET" and action is None:
                    self._json(session.state())
                elif method == "POST" and action == "/move":
                    session.human_move(self._body().get("uci"))
                    self._json(session.state())
                elif method == "POST" and action == "/undo":
                    session.undo()
                    self._json(session.state())
                elif method == "POST" and action == "/suggest":
                    self._json({"ranked": session.suggest()})
                elif method == "GET" and action == "/pgn":
                    self._send(HTTPStatus.OK, session.pgn().encode(), "text/plain; charset=utf-8")
                else:
                    raise NotFound(f"no route {method} {path}")
            return
        if method == "POST" and path == "/api/analyze":
            body = self._body()
            self._json(
                sessions.analyze(body.get("fen"), body.get("horizon", 2), body.get("top", 8))
            )
            return
        if method == "GET" and path == "/api/models":
            self._json({"models": sessions.models_json()})
            return
        if method == "GET" and (match := re.fullmatch(r"/api/models/([A-Za-z0-9_+.-]+)", path)):
            self._json(sessions.model_json(match.group(1)))
            return
        if method == "POST" and path == "/api/hexapawn":
            hexa = sessions.new_hexapawn_session(store, self._body().get("color", "white"))
            self._json(hexa.to_json(), HTTPStatus.CREATED)
            return
        if match := re.fullmatch(rf"/api/hexapawn/{_ID}(/move)?", path):
            hexa = self._hex(match.group(1))
            with hexa.lock:
                if method == "GET" and match.group(2) is None:
                    self._json(hexa.to_json())
                elif method == "POST" and match.group(2) == "/move":
                    hexa.human_move(self._body().get("uci"))
                    self._json(hexa.to_json())
                else:
                    raise NotFound(f"no route {method} {path}")
            return
        raise NotFound(f"no route {method} {path}")


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        verbose: bool = False,
        allow_remote: bool = False,
    ) -> None:
        if not allow_remote and not is_loopback(host):
            raise ValueError(f"refusing to bind non-loopback host {host!r} without allow_remote")
        self.store = SessionStore()
        self.verbose = verbose
        super().__init__((host, port), DashboardHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host!s}:{port}/"


def serve_in_thread(
    host: str = "127.0.0.1", port: int = 0
) -> tuple[DashboardServer, threading.Thread]:
    """Start a server on a background thread (``port=0`` picks a free port)."""
    server = DashboardServer(host, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def main(host: str = "127.0.0.1", port: int = 8765, *, allow_remote: bool = False) -> None:
    server = DashboardServer(host, port, verbose=True, allow_remote=allow_remote)
    print(f"Active_Chessference dashboard on {server.url} (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - interactive
        pass
    finally:
        server.server_close()
