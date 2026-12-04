"""Play games between agents, with annotated PGN and reproducible seeds."""

from __future__ import annotations

from dataclasses import dataclass

from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.oracle.board import WHITE, Position, starting_position
from gnn_chess.oracle.game import Game, Outcome
from gnn_chess.oracle.pgn import PGNGame, new_game
from gnn_chess.play.agents import ChessAgent


@dataclass(frozen=True)
class GameRecord:
    pgn: PGNGame
    outcome: Outcome | None
    plies: int
    white: str
    black: str

    @property
    def result(self) -> str:
        return self.outcome.result() if self.outcome is not None else "*"


def play_game(
    white: ChessAgent,
    black: ChessAgent,
    *,
    start: Position | None = None,
    max_plies: int = 200,
    event: str = "Active_Chessference match",
    round_: str = "1",
) -> GameRecord:
    """Play one game; draws are claimed automatically (``oracle_adjudicated``)."""
    position = start or starting_position()
    game = Game.from_position(position)
    agents = {WHITE: white, 1 - WHITE: black}
    for agent in agents.values():
        agent.reset()
    record = new_game(start=position, Event=event, Round=round_, White=white.name, Black=black.name)
    node = record.root
    outcome = game.outcome(claim_draws=True)
    while outcome is None and game.ply() < max_plies:
        mover = agents[game.turn]
        other = agents[1 - game.turn]
        before = game.position
        move = mover.select_move(game)
        game.push(move)
        node = node.add_variation(move)
        if isinstance(mover, GNNChessAgent) and mover.decisions:
            node.comment = mover.decisions[-1].comment(mover.type_names)
        other.observe(before, move, game.ply() - 1)
        outcome = game.outcome(claim_draws=True)
    record.headers["Result"] = outcome.result() if outcome is not None else "*"
    if outcome is not None:
        record.headers["Termination"] = outcome.termination
    record.headers["PlyCount"] = str(game.ply())
    return GameRecord(record, outcome, game.ply(), white.name, black.name)
