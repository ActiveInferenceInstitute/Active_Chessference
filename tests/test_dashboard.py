"""Dashboard: the JSON API over a live loopback server, and session logic (SPEC §20.4)."""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest

from gnn_chess.dashboard import sessions
from gnn_chess.dashboard.server import DashboardServer, is_loopback, serve_in_thread


@pytest.fixture(scope="module")
def server() -> Iterator[DashboardServer]:
    srv, _ = serve_in_thread()
    yield srv
    srv.shutdown()
    srv.server_close()


# The model inspector re-derives each packaged model's tensors for its conformance
# check (seconds per endgame model on an idle machine, minutes on a loaded one).
INSPECTOR_TIMEOUT = 600


def call(
    server: DashboardServer, method: str, path: str, body: Any = None, *, timeout: float = 60
) -> tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if method == "POST":
        headers["Origin"] = server.url.rstrip("/")
    request = urllib.request.Request(
        server.url.rstrip("/") + path,
        data=data,
        method=method,
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw, kind, status = response.read(), response.headers["Content-Type"], response.status
    except urllib.error.HTTPError as error:
        raw, kind, status = error.read(), error.headers["Content-Type"], error.code
    return status, json.loads(raw) if "json" in kind else raw.decode()


def test_static_ui_is_served(server: DashboardServer) -> None:
    status, page = call(server, "GET", "/")
    assert status == 200 and "<title>Active_Chessference</title>" in page
    for asset in ("app.js", "app.css", "favicon.svg"):
        assert call(server, "GET", f"/static/{asset}")[0] == 200
    assert call(server, "GET", "/static/../pyproject.toml")[0] == 404
    status, health = call(server, "GET", "/api/health")
    assert status == 200 and health["parser"]["version"] == "6.0.0"


def test_play_a_game_through_the_api(server: DashboardServer) -> None:
    status, state = call(server, "POST", "/api/session", {"color": "white", "horizon": 1})
    assert status == 201
    assert state["human_color"] == "white" and state["turn"] == "white"
    assert len(state["legal"]) == 20 and state["last_decision"] is None
    assert state["beliefs"] == [[0.25, 0.25, 0.25, 0.25]]
    sid = state["id"]

    status, state = call(server, "POST", f"/api/session/{sid}/move", {"uci": "e2e4"})
    assert status == 200
    assert [h["by"] for h in state["history"]] == ["human", "agent"]
    decision = state["last_decision"]
    assert decision["ranked"][0]["uci"] == decision["uci"]
    row = decision["ranked"][0]
    assert set(row) >= {"G", "expected_cost", "epistemic", "future", "risk", "outcome", "q", "san"}
    assert row["G"] == pytest.approx(
        row["expected_cost"] - row["epistemic"] + row["future"], abs=1e-5
    )
    assert len(state["beliefs"]) == 2 and abs(sum(state["beliefs"][1]) - 1) < 1e-5

    status, error = call(server, "POST", f"/api/session/{sid}/move", {"uci": "e4e6"})
    assert status == 400 and "illegal" in error["error"]
    assert call(server, "POST", f"/api/session/{sid}/move", {"uci": 42})[0] == 400

    status, suggestion = call(server, "POST", f"/api/session/{sid}/suggest", {})
    assert status == 200 and suggestion["ranked"]

    status, pgn = call(server, "GET", f"/api/session/{sid}/pgn")
    assert status == 200 and pgn.startswith('[Event "Active_Chessference dashboard"]')
    assert "G=" in pgn and "1. e4" in pgn

    # Reject an empty request before it can undo the move. The legitimate
    # request below must still be able to take that move back.
    assert call(server, "POST", f"/api/session/{sid}/undo")[0] == 400
    status, state = call(server, "POST", f"/api/session/{sid}/undo", {})
    assert status == 200 and state["history"] == [] and len(state["beliefs"]) == 1
    assert call(server, "POST", f"/api/session/{sid}/undo", {})[0] == 400
    assert call(server, "GET", f"/api/session/{'0' * 32}")[0] == 404


def test_agent_moves_first_when_human_plays_black(server: DashboardServer) -> None:
    status, state = call(server, "POST", "/api/session", {"color": "black", "horizon": 1})
    assert status == 201 and state["turn"] == "black"
    assert [h["by"] for h in state["history"]] == ["agent"]
    assert call(server, "POST", "/api/session", {"color": "green"})[0] == 400
    assert call(server, "POST", "/api/session", {"horizon": 9})[0] == 400


def test_analyze(server: DashboardServer) -> None:
    status, result = call(
        server,
        "POST",
        "/api/analyze",
        {"fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "horizon": 2, "top": 3},
    )
    assert status == 200 and result["ranked"][0]["san"] == "Ra8#" and len(result["ranked"]) == 3
    assert call(server, "POST", "/api/analyze", {"fen": "not a fen"})[0] == 400
    assert call(server, "POST", "/api/analyze", {"fen": "8/8/8/8/8/8/8/8 w - - 0 1"})[0] == 400


def test_model_inspector_is_generic(server: DashboardServer) -> None:
    status, listing = call(server, "GET", "/api/models")
    names = [m["name"] for m in listing["models"]]
    assert status == 200 and {"full_board_m5", "hexapawn_m0_white", "strategic_regime"} <= set(
        names
    )
    for name in names:
        status, model = call(server, "GET", f"/api/models/{name}", timeout=INSPECTOR_TIMEOUT)
        assert status == 200, name
        assert model["conformance"] == {"ok": True, "problems": []}, name
        assert model["variables"] and model["source"].startswith("# ")
    _, hexa = call(server, "GET", "/api/models/hexapawn_m0_black", timeout=INSPECTOR_TIMEOUT)
    b = next(t for t in hexa["tensors"] if t["name"] == "B_f0")
    assert b["shape"] == [40, 40, 4] and "values" in b
    assert call(server, "GET", "/api/models/nope")[0] == 404


def test_hexapawn_session(server: DashboardServer) -> None:
    status, game = call(server, "POST", "/api/hexapawn", {"color": "white"})
    assert status == 201 and game["agent_color"] == "black" and game["g_table"] is None
    sid = game["id"]
    while game["winner"] is None:
        status, game = call(server, "POST", f"/api/hexapawn/{sid}/move", {"uci": game["legal"][0]})
        assert status == 200
        assert game["g_table"]["slots"]
    assert game["winner"] == "black"  # the exact agent wins as Black
    assert call(server, "POST", f"/api/hexapawn/{sid}/move", {"uci": "a1a2"})[0] == 400


def test_bad_requests(server: DashboardServer) -> None:
    request = urllib.request.Request(
        server.url + "api/analyze",
        data=b"[1,2",
        method="POST",
        headers={"Content-Type": "application/json", "Origin": server.url.rstrip("/")},
    )
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=30)
    assert error.value.code == 400
    assert call(server, "GET", "/api/nothing")[0] == 404


def test_loopback_only_by_default() -> None:
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("localhost")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.168.1.2")
    with pytest.raises(ValueError):
        DashboardServer("0.0.0.0", 0)


def test_session_store_is_bounded() -> None:
    store = sessions.SessionStore(limit=2)
    made = [sessions.new_hexapawn_session(store, "black") for _ in range(3)]
    assert len(store) == 2
    with pytest.raises(sessions.NotFound):
        store.get(made[0].id)
    assert store.get(made[2].id) is made[2]


def raw(
    server: DashboardServer, method: str, path: str, headers: dict[str, str], body: bytes = b""
) -> int:
    host, port = server.server_address[:2]
    connection = http.client.HTTPConnection(str(host), int(port), timeout=30)
    try:
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for name, value in headers.items():
            connection.putheader(name, value)
        connection.endheaders(body or None)
        response = connection.getresponse()
        response.read()
        return response.status
    finally:
        connection.close()


def test_requests_must_address_the_loopback_server(server: DashboardServer) -> None:
    port = server.server_address[1]
    for good in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost", f"[::1]:{port}"):
        assert raw(server, "GET", "/api/models", {"Host": good}) == 200, good
    # DNS rebinding: an attacker's name resolved to 127.0.0.1.
    assert raw(server, "GET", "/api/models", {"Host": f"evil.example:{port}"}) == 403
    assert raw(server, "GET", "/api/models", {}) == 403
    for malformed in ("localhost:bad", "localhost:65536", "user@localhost", "localhost/path"):
        assert raw(server, "GET", "/api/models", {"Host": malformed}) == 403
    own = f"127.0.0.1:{port}"
    assert raw(server, "GET", "/api/models", {"Host": own, "Origin": f"http://{own}"}) == 200
    assert raw(server, "GET", "/api/models", {"Host": own, "Origin": "https://evil.example"}) == 403
    assert raw(server, "GET", "/api/models", {"Host": own, "Origin": "null"}) == 403


def test_post_requires_one_matching_http_origin(server: DashboardServer) -> None:
    host = f"127.0.0.1:{server.server_address[1]}"
    headers = {"Host": host, "Content-Type": "application/json", "Content-Length": "2"}
    count = len(server.store)
    for origin in (None, "null", "http://127.0.0.1", f"https://{host}", f"http://{host}/"):
        request = headers if origin is None else {**headers, "Origin": origin}
        assert raw(server, "POST", "/api/session", request, b"{}") == 403
    duplicate = {**headers, "Origin": f"http://{host}", "origin": "null"}
    assert raw(server, "POST", "/api/hexapawn", duplicate, b"{}") == 403
    assert len(server.store) == count


def test_every_post_requires_a_json_object_even_without_arguments(server: DashboardServer) -> None:
    # A malformed body must be rejected even before session lookup.
    session = f"/api/session/{'0' * 32}"
    host = f"127.0.0.1:{server.server_address[1]}"
    own = {"Host": host, "Origin": f"http://{host}"}
    form = {**own, "Content-Type": "application/x-www-form-urlencoded", "Content-Length": "0"}
    declared = {**own, "Content-Type": "application/json"}
    count = len(server.store)
    for path in ("/api/session", "/api/hexapawn", f"{session}/undo", f"{session}/suggest"):
        assert raw(server, "POST", path, {**form, "Origin": "null"}) == 403
        assert raw(server, "POST", path, form) == 415
        assert raw(server, "POST", path, {**own, "Content-Length": "0"}) == 415
        assert raw(server, "POST", path, declared) == 400
        assert raw(server, "POST", path, {**declared, "Content-Length": "0"}) == 400
        assert raw(server, "POST", path, {**declared, "Content-Length": "2"}, b"[]") == 400
    assert call(server, "POST", f"{session}/undo", {})[0] == 404
    assert len(server.store) == count


def test_post_bodies_must_be_json_with_a_valid_length(server: DashboardServer) -> None:
    own = {"Host": f"127.0.0.1:{server.server_address[1]}", "Origin": server.url.rstrip("/")}
    body = b'{"color": "white"}'
    plain = {**own, "Content-Type": "text/plain", "Content-Length": str(len(body))}
    assert raw(server, "POST", "/api/hexapawn", plain, body) == 415
    json_ok = {**own, "Content-Type": "application/json", "Content-Length": str(len(body))}
    assert raw(server, "POST", "/api/hexapawn", json_ok, body) == 201
    for length in ("abc", "-1", "65537"):
        bad = {**own, "Content-Type": "application/json", "Content-Length": length}
        assert raw(server, "POST", "/api/hexapawn", bad) == 400


def test_allow_remote_accepts_any_host() -> None:
    srv = DashboardServer("127.0.0.1", 0, allow_remote=True)
    try:
        assert srv.accepts_host("dashboard.lan") and srv.accepts_host("localhost")
    finally:
        srv.server_close()
    srv = DashboardServer("127.0.0.1", 0)
    try:
        assert not srv.accepts_host("dashboard.lan") and srv.accepts_host("[::1]")
    finally:
        srv.server_close()


def test_model_view_is_computed_once_and_returned_as_a_copy() -> None:
    sessions._model_json.cache_clear()
    first = sessions.model_json("hexapawn_m0_white")
    first["variables"].clear()
    second = sessions.model_json("hexapawn_m0_white")
    assert second["variables"] and sessions._model_json.cache_info().hits == 1
    with pytest.raises(sessions.NotFound):
        sessions.model_json("no_such_model")
