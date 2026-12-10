"""UCI engine bridge: a leased subprocess runner and the agent's own UCI shim.

``UCIEngine`` runs any UCI engine as a subprocess with CPU-time and memory
limits (spec §3.3, §13.1) and never imports the engine's runtime. ``serve``
exposes the GNN agent as a UCI engine for offline analysis in standard GUIs;
it identifies itself as Active_Chessference (spec §20.5).
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import IO

from gnn_chess import __version__
from gnn_chess.oracle.board import STARTING_FEN, Move, from_fen
from gnn_chess.oracle.game import Game

ENGINE_NAME = f"Active_Chessference GNN agent {__version__}"


@dataclass
class EngineLimits:
    cpu_seconds: int = 120
    memory_bytes: int = 2 * 1024**3


def _limit(limits: EngineLimits) -> None:  # pragma: no cover - runs in the child
    import resource

    # RLIMIT_AS is not settable on every POSIX platform (macOS rejects it with
    # EINVAL); the engine still runs, just without the address-space cap.
    for limit, value in (
        (resource.RLIMIT_CPU, limits.cpu_seconds),
        (resource.RLIMIT_AS, limits.memory_bytes),
    ):
        try:
            resource.setrlimit(limit, (value, value))
        except (OSError, ValueError):
            continue


@dataclass
class UCIEngine:
    """A UCI engine in a resource-limited subprocess."""

    argv: Sequence[str]
    limits: EngineLimits = field(default_factory=EngineLimits)
    timeout: float = 30.0
    name: str = ""
    _proc: subprocess.Popen[str] | None = field(default=None, init=False, repr=False)
    _lines: queue.Queue[str | None] = field(default_factory=queue.Queue, init=False, repr=False)

    def start(self) -> UCIEngine:
        preexec = (lambda: _limit(self.limits)) if os.name == "posix" else None
        self._proc = subprocess.Popen(
            list(self.argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            preexec_fn=preexec,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        self.send("uci")
        for line in self._until("uciok"):
            if line.startswith("id name "):
                self.name = line[len("id name ") :]
        self.send("isready")
        list(self._until("readyok"))
        return self

    def _pump(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            self._lines.put(line.rstrip("\n"))
        self._lines.put(None)

    def send(self, command: str) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("engine is not running")
        self._proc.stdin.write(command + "\n")
        self._proc.stdin.flush()

    def _until(self, token: str) -> list[str]:
        seen: list[str] = []
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty as exc:
                raise TimeoutError(f"engine did not answer {token!r}") from exc
            if line is None:
                raise RuntimeError("engine exited")
            seen.append(line)
            if line.split()[:1] == [token]:
                return seen

    def best_move(
        self, fen: str = STARTING_FEN, moves: Sequence[str] = (), *, go: str = "go movetime 1000"
    ) -> tuple[str, list[str]]:
        """Return the engine's ``bestmove`` and its ``info`` lines."""
        position = "position startpos" if fen == STARTING_FEN else f"position fen {fen}"
        if moves:
            position += " moves " + " ".join(moves)
        self.send(position)
        self.send(go)
        lines = self._until("bestmove")
        return lines[-1].split()[1], [ln for ln in lines if ln.startswith("info")]

    def quit(self) -> None:
        if self._proc is not None:
            try:
                self.send("quit")
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired, RuntimeError):
                self._proc.kill()
            self._proc = None

    def __enter__(self) -> UCIEngine:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.quit()


def serve(
    stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout, *, horizon_plies: int | None = None
) -> None:
    """Run the GNN agent as a UCI engine on the given streams."""
    from gnn_chess.aif.agent import GNNChessAgent

    agent = GNNChessAgent.from_model(horizon_plies=horizon_plies)
    game = Game()

    def out(text: str) -> None:
        stdout.write(text + "\n")
        stdout.flush()

    for raw in stdin:
        tokens = raw.split()
        if not tokens:
            continue
        command = tokens[0]
        if command == "uci":
            out(f"id name {ENGINE_NAME}")
            out("id author Active Inference Institute")
            out("uciok")
        elif command == "isready":
            out("readyok")
        elif command == "ucinewgame":
            agent.reset()
            game = Game()
        elif command == "position":
            game = _position(tokens[1:])
        elif command == "go":
            if game.outcome(claim_draws=True) is not None or not game.legal_moves():
                out("bestmove 0000")
                continue
            move = agent.select_move(game)
            chosen = agent.decisions[-1].chosen()
            out(
                f"info string G {chosen.G:.4f} cost {chosen.efe.expected_cost:.4f} "
                f"epistemic {chosen.efe.epistemic:.4f} eval {chosen.evaluation:+.2f}"
            )
            out(f"bestmove {move.uci()}")
        elif command == "quit":
            return


def _position(tokens: list[str]) -> Game:
    """Rebuild the game from a UCI ``position`` command.

    The shim is stateless between ``position`` commands: it keeps the agent's
    opponent-type belief at its prior (the UCI protocol does not say which side
    the engine plays), which is the analysis use spec §20.5 asks for.
    """
    if not tokens:
        raise ValueError("position needs startpos or fen")
    if tokens[0] == "startpos":
        fen, rest = STARTING_FEN, tokens[1:]
    elif tokens[0] == "fen":
        fen, rest = " ".join(tokens[1:7]), tokens[7:]
    else:
        raise ValueError(f"unsupported position command {tokens!r}")
    game = Game.from_position(from_fen(fen))
    if rest[:1] == ["moves"]:
        for text in rest[1:]:
            game.push(Move.from_uci(text))
    return game


if __name__ == "__main__":  # pragma: no cover
    serve()
