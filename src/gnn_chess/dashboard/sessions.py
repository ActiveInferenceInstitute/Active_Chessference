"""Dashboard session logic, independent of HTTP (so it is testable directly).

A :class:`ChessSession` is one human-versus-GNN-agent game. The rules oracle
decides legality; the agent is bound from the packaged, digest-verified
full-board GNN document. Every agent move keeps its full ranked EFE
decomposition, and the opponent-type posterior is updated after every human
move. A :class:`HexapawnSession` is one game against the exact M0 agent.

Every public function returns plain JSON-compatible data.
"""

from __future__ import annotations

import copy
import functools
import threading
import time
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gnn_chess import __version__
from gnn_chess.aif.agent import Decision, GNNChessAgent, HexapawnAgent
from gnn_chess.aif.planner import OUTCOME_NAMES, MoveEvaluation, Planner
from gnn_chess.oracle.board import (
    PIECE_LETTERS,
    WHITE,
    Move,
    Position,
    from_fen,
    in_check,
    legal_moves,
    square_name,
    to_fen,
    transposition_key,
)
from gnn_chess.oracle.game import Game
from gnn_chess.oracle.notation import san
from gnn_chess.oracle.pgn import new_game, write_pgn
from gnn_chess.variants import hexapawn as hx

MAX_SESSIONS = 64
MAX_TENSOR_ELEMENTS = 20_000
TOP_K = 8
COLORS = ("white", "black")


class InputError(ValueError):
    """Invalid client input; the server maps it to HTTP 400."""


class NotFound(KeyError):
    """Unknown session or model; the server maps it to HTTP 404."""


# ----------------------------------------------------------------- serialise


def evaluation_json(position: Position, ev: MoveEvaluation, legal: list[Move]) -> dict[str, Any]:
    e = ev.efe
    return {
        "uci": ev.move.uci(),
        "san": san(position, ev.move, legal=legal),
        "from": square_name(ev.move.from_square),
        "to": square_name(ev.move.to_square),
        "G": round(ev.G, 6),
        "expected_cost": round(e.expected_cost, 6),
        "epistemic": round(e.epistemic, 6),
        "future": round(e.future, 6),
        "risk": round(e.risk, 6),
        "ambiguity": round(e.ambiguity, 6),
        "evaluation": round(ev.evaluation, 4),
        "outcome": {n: round(float(p), 4) for n, p in zip(OUTCOME_NAMES, ev.outcome, strict=True)},
        "q": round(ev.probability, 6),
    }


def ranked_json(
    position: Position,
    evaluations: list[MoveEvaluation] | tuple[MoveEvaluation, ...],
    top: int = TOP_K,
) -> list[dict[str, Any]]:
    legal = legal_moves(position)
    return [evaluation_json(position, ev, legal) for ev in list(evaluations)[:top]]


def legal_json(position: Position) -> list[dict[str, Any]]:
    legal = legal_moves(position)
    return [
        {
            "uci": m.uci(),
            "from": square_name(m.from_square),
            "to": square_name(m.to_square),
            "promotion": PIECE_LETTERS[m.promotion].lower() if m.promotion else None,
            "san": san(position, m, legal=legal),
        }
        for m in legal
    ]


def position_json(position: Position) -> dict[str, Any]:
    return {
        "fen": to_fen(position),
        "board": list(position.board),
        "turn": COLORS[position.turn],
        "in_check": in_check(position),
    }


def parse_color(value: object) -> int:
    if value not in COLORS:
        raise InputError(f"color must be 'white' or 'black', not {value!r}")
    return COLORS.index(str(value))


def parse_horizon(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 3:
        raise InputError("horizon must be an integer from 1 to 3")
    return value


def parse_fen(value: object) -> Position:
    if not isinstance(value, str) or len(value) > 120:
        raise InputError("fen must be a string")
    try:
        position = from_fen(value)
    except (ValueError, IndexError) as exc:
        raise InputError(f"invalid FEN: {exc}") from exc
    if position.king_square(WHITE) < 0 or position.king_square(1 - WHITE) < 0:
        raise InputError("invalid FEN: each side needs a king")
    if in_check(position, 1 - position.turn):
        raise InputError("invalid FEN: the side not to move is in check")
    return position


def parse_move(position: Position, value: object) -> Move:
    if not isinstance(value, str):
        raise InputError("uci must be a string")
    try:
        move = Move.from_uci(value)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    if move not in legal_moves(position):
        raise InputError(f"illegal move {value}")
    return move


# --------------------------------------------------------------------- chess


@dataclass
class ChessSession:
    """One human-versus-agent game."""

    id: str
    agent_color: int
    horizon: int
    agent: GNNChessAgent
    game: Game = field(default_factory=Game)
    movers: list[str] = field(default_factory=list)  # "human" | "agent" per ply
    decisions: dict[int, Decision] = field(default_factory=dict)  # ply -> agent decision
    beliefs: list[list[float]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    created: float = field(default_factory=time.monotonic)

    @property
    def human_color(self) -> int:
        return 1 - self.agent_color

    def _record_belief(self) -> None:
        self.beliefs.append([round(float(p), 6) for p in self.agent.belief])

    def _outcome(self) -> dict[str, Any] | None:
        outcome = self.game.outcome(claim_draws=True)
        if outcome is None:
            return None
        return {
            "termination": outcome.termination,
            "winner": None if outcome.winner is None else COLORS[outcome.winner],
            "result": outcome.result(),
        }

    def _agent_move(self) -> None:
        if self.game.outcome(claim_draws=True) is not None or self.game.turn != self.agent_color:
            return
        move = self.agent.select_move(self.game)
        self.decisions[self.game.ply()] = self.agent.decisions[-1]
        self.game.push(move)
        self.movers.append("agent")

    def start(self) -> None:
        self._record_belief()
        self._agent_move()

    def human_move(self, uci: object) -> None:
        if self.game.outcome(claim_draws=True) is not None:
            raise InputError("the game is over")
        if self.game.turn != self.human_color:
            raise InputError("it is not your move")
        before = self.game.position
        move = parse_move(before, uci)
        self.game.push(move)
        self.movers.append("human")
        self.agent.observe(before, move, self.game.ply() - 1)
        self._record_belief()
        self._agent_move()

    def undo(self) -> None:
        """Take back the last human move and any agent reply after it."""
        if "human" not in self.movers:
            raise InputError("nothing to undo")
        last_human = len(self.movers) - 1 - self.movers[::-1].index("human")
        keep_moves = self.game.moves[:last_human]
        keep_movers = self.movers[:last_human]
        start = self.game.positions[0]
        self.game = Game.from_position(start)
        self.movers = []
        self.agent.belief = self.agent.params.D_type.copy()
        self.agent.observations = []
        self.beliefs = []
        self._record_belief()
        for move, mover in zip(keep_moves, keep_movers, strict=True):
            before = self.game.position
            self.game.push(move)
            self.movers.append(mover)
            if mover == "human":
                self.agent.observe(before, move, self.game.ply() - 1)
                self._record_belief()
        self.decisions = {ply: d for ply, d in self.decisions.items() if ply < len(keep_moves)}
        self.agent.decisions = [self.decisions[p] for p in sorted(self.decisions)]

    def suggest(self) -> list[dict[str, Any]]:
        """The model's evaluation from the side to move (uniform type prior)."""
        planner = Planner(self.agent.params)
        history: Counter[tuple[tuple[int, ...], int, int, int]] = Counter(
            transposition_key(p) for p in self.game.positions
        )
        evaluations = planner.evaluate(
            self.game.position, self.agent.params.D_type.copy(), history=history
        )
        return ranked_json(self.game.position, evaluations)

    def pgn(self) -> str:
        record = new_game(
            start=self.game.positions[0],
            Event="Active_Chessference dashboard",
            White="gnn" if self.agent_color == WHITE else "human",
            Black="human" if self.agent_color == WHITE else "gnn",
            Annotator=f"gnn-chess {__version__}",
        )
        node = record.root
        for ply, move in enumerate(self.game.moves):
            node = node.add_variation(move)
            decision = self.decisions.get(ply)
            if decision is not None:
                node.comment = decision.comment(self.agent.type_names)
        outcome = self._outcome()
        record.headers["Result"] = outcome["result"] if outcome else "*"
        return write_pgn(record)

    def state(self) -> dict[str, Any]:
        position = self.game.position
        history = []
        replay = Game.from_position(self.game.positions[0])
        for move, mover in zip(self.game.moves, self.movers, strict=True):
            history.append({"uci": move.uci(), "san": san(replay.position, move), "by": mover})
            replay.push(move)
        last = None
        if self.decisions:
            ply = max(self.decisions)
            decision = self.decisions[ply]
            before = self.game.positions[ply]
            last = {
                "ply": ply,
                "uci": decision.move.uci(),
                "san": decision.san,
                "belief": [round(float(p), 6) for p in decision.belief],
                "ranked": ranked_json(before, decision.evaluations),
            }
        return {
            "id": self.id,
            "agent_color": COLORS[self.agent_color],
            "human_color": COLORS[self.human_color],
            "horizon": self.horizon,
            **position_json(position),
            "legal": legal_json(position) if position.turn == self.human_color else [],
            "history": history,
            "outcome": self._outcome(),
            "type_names": list(self.agent.type_names),
            "beliefs": self.beliefs,
            "last_decision": last,
            "model_sha256": self.agent.spec_sha256,
        }


# ------------------------------------------------------------------ hexapawn


def _hex_state_json(state: hx.HexState) -> dict[str, Any]:
    return {"board": list(state.board), "turn": COLORS[state.turn], "key": state.key()}


@dataclass
class HexapawnSession:
    id: str
    agent_color: int
    agent: HexapawnAgent
    state: hx.HexState = hx.START
    step: int = 0
    history: list[dict[str, str]] = field(default_factory=list)
    last_table: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    created: float = field(default_factory=time.monotonic)

    def _agent_move(self) -> None:
        if hx.winner(self.state) is not None or self.state.turn != self.agent_color:
            return
        index = self.agent.model.state_index(self.state)
        tau = min(self.step, self.agent.model.horizon - 1)
        moves = hx.legal_moves(self.state)
        plan = self.agent.plan
        self.last_table = {
            "state": self.state.key(),
            "step": tau,
            "slots": [
                {
                    "slot": slot,
                    "uci": moves[slot].uci(),
                    "G": round(float(plan.G[tau, index, slot]), 6),
                    "Q": round(float(plan.Q[tau, index, slot]), 6),
                }
                for slot in range(len(moves))
            ],
        }
        move = self.agent.select_move(self.state, self.step)
        self.state = hx.push(self.state, move)
        self.step += 1
        self.history.append({"uci": move.uci(), "by": "agent"})

    def human_move(self, uci: object) -> None:
        if hx.winner(self.state) is not None:
            raise InputError("the game is over")
        if self.state.turn == self.agent_color:
            raise InputError("it is not your move")
        if not isinstance(uci, str):
            raise InputError("uci must be a string")
        move = next((m for m in hx.legal_moves(self.state) if m.uci() == uci), None)
        if move is None:
            raise InputError(f"illegal move {uci}")
        self.state = hx.push(self.state, move)
        self.history.append({"uci": move.uci(), "by": "human"})
        self._agent_move()

    def to_json(self) -> dict[str, Any]:
        winner = hx.winner(self.state)
        human_turn = winner is None and self.state.turn != self.agent_color
        return {
            "id": self.id,
            "agent_color": COLORS[self.agent_color],
            **_hex_state_json(self.state),
            "legal": [m.uci() for m in hx.legal_moves(self.state)] if human_turn else [],
            "history": self.history,
            "winner": None if winner is None else COLORS[winner],
            "g_table": self.last_table,
            "model": "hexapawn_m0_" + COLORS[self.agent_color],
        }


# ------------------------------------------------------------------- registry


class SessionStore:
    """Thread-safe, bounded store of sessions (oldest evicted first)."""

    def __init__(self, limit: int = MAX_SESSIONS) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, ChessSession | HexapawnSession] = OrderedDict()

    def add(self, session: ChessSession | HexapawnSession) -> None:
        with self._lock:
            self._sessions[session.id] = session
            while len(self._sessions) > self._limit:
                self._sessions.popitem(last=False)

    def get(self, session_id: str) -> ChessSession | HexapawnSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise NotFound(f"unknown session {session_id}")
        return session

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)


def new_chess_session(store: SessionStore, color: object, horizon: object) -> ChessSession:
    """``color`` is the human's colour."""
    human = parse_color(color)
    depth = parse_horizon(horizon)
    agent = GNNChessAgent.from_model(horizon_plies=depth)
    session = ChessSession(uuid.uuid4().hex, 1 - human, depth, agent)
    session.start()
    store.add(session)
    return session


def new_hexapawn_session(store: SessionStore, color: object) -> HexapawnSession:
    human = parse_color(color)
    session = HexapawnSession(uuid.uuid4().hex, 1 - human, HexapawnAgent.from_model(1 - human))
    session._agent_move()
    store.add(session)
    return session


def analyze(fen: object, horizon: object = 2, top: object = TOP_K) -> dict[str, Any]:
    position = parse_fen(fen)
    depth = parse_horizon(horizon)
    if not isinstance(top, int) or isinstance(top, bool) or not 1 <= top <= 64:
        raise InputError("top must be an integer from 1 to 64")
    agent = GNNChessAgent.from_model(horizon_plies=depth)
    evaluations = agent.evaluate(Game.from_position(position))
    return {
        **position_json(position),
        "horizon": depth,
        "type_names": list(agent.type_names),
        "belief": [round(float(p), 6) for p in agent.belief],
        "ranked": ranked_json(position, evaluations, top),
    }


# --------------------------------------------------------------------- models


def models_json() -> list[dict[str, Any]]:
    from gnn_chess.models import manifest

    return [{"name": name, **entry} for name, entry in manifest()["models"].items()]


def _tensor_json(spec: Any, name: str) -> dict[str, Any]:
    variable = spec.variables.get(name)
    try:
        array = spec.tensor(name)
    except Exception as exc:  # malformed values are reported, not raised
        return {"name": name, "error": str(exc)}
    entry: dict[str, Any] = {
        "name": name,
        "shape": list(array.shape),
        "declared": list(variable.dimensions) if variable is not None else None,
        "min": float(array.min()) if array.size else None,
        "max": float(array.max()) if array.size else None,
    }
    if array.size <= MAX_TENSOR_ELEMENTS:
        entry["values"] = np.round(array, 6).tolist()
    return entry


def model_json(name: object) -> dict[str, Any]:
    from gnn_chess.models import manifest

    if not isinstance(name, str) or name not in manifest()["models"]:
        raise NotFound(f"unknown model {name!r}")
    return copy.deepcopy(_model_json(name))


@functools.cache
def _model_json(name: str) -> dict[str, Any]:
    """The inspector view of one packaged model.

    Packaged bytes cannot change while the process runs, so the view (whose
    conformance check re-derives the endgame tensors and takes seconds) is
    computed once per model.
    """
    from gnn_chess.gnn import families
    from gnn_chess.models import load, manifest, model_bytes

    entries = manifest()["models"]
    spec = load(name)
    try:
        problems = families.check(spec)
    except Exception as exc:  # report, never crash the inspector
        problems = [f"conformance check raised {type(exc).__name__}: {exc}"]
    return {
        "name": name,
        **entries[name],
        "model_name": spec.model_name,
        "parser": spec.parser.to_json() if spec.parser is not None else None,
        "sections": list(spec.sections),
        "variables": [
            {
                "name": v.name,
                "dimensions": list(v.dimensions),
                "references": list(v.references),
                "type": v.data_type,
                "comment": v.comment,
                "ontology": spec.ontology.get(v.name),
            }
            for v in spec.variables.values()
        ],
        "tensors": [_tensor_json(spec, n) for n in spec.parameters],
        "model_parameters": {k: str(v) for k, v in spec.model_parameters.items()},
        "bindings": dict(spec.bindings),
        "connections": len(spec.connections),
        "conformance": {"ok": not problems, "problems": problems},
        "source": model_bytes(name).decode("utf-8"),
    }
