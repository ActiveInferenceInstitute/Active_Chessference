"""Tournament runner: schedule, deterministic games, adjudication, JSONL records.

Protocol (declared; ``docs/ratings.md``):

* every scheduled pairing plays each opening of :mod:`gnn_chess.rating.openings`
  once with each colour;
* games start from the opening position with fresh agents (prior beliefs);
* draws are claimed automatically (fifty moves, threefold repetition) and FIDE
  automatic terminations apply;
* a game still running after ``PLY_CAP`` plies is adjudicated: a material lead of
  at least ``ADJUDICATION_MARGIN`` pawns (P 1, N 3, B 3.25, R 5, Q 9) wins, anything
  else is a draw. Adjudicated games are flagged so the ratings can be refitted
  without them.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gnn_chess.oracle.board import PIECE_VALUES, WHITE, Position, color_of, kind_of
from gnn_chess.oracle.game import Game
from gnn_chess.rating.compute import Tally, measure
from gnn_chess.rating.openings import openings

if TYPE_CHECKING:
    from gnn_chess.play.agents import ChessAgent

PLY_CAP = 80
ADJUDICATION_MARGIN = 3.0
CORE = (
    "random",
    "greedy",
    "typed-materialist",
    "typed-positional",
    "typed-tactician",
    "gnn-h1",
    "gnn-h2",
    "gnn-h3",
    "gnn-h4",
)
EXTRAS = ("gnn-meta", "gnn-hier", "gnn-tom", "gnn-kl8", "gnn-noepi")
ANCHORS = ("gnn-h1", "gnn-h2", "typed-tactician")
COST_RANK = {
    "gnn-h4": 6,
    "gnn-h3": 5,
    "gnn-meta": 4,
    "gnn-h2": 2,
    "gnn-hier": 2,
    "gnn-tom": 2,
    "gnn-kl8": 2,
    "gnn-noepi": 2,
    # E14 dimension players (scheduling only: expensive games start first)
    "gnn-h4-b4": 9,
    "gnn-h3-b8": 8,
    "gnn-h4-static": 6,
    "gnn-h4-b1": 4,
    "gnn-h3-b2": 3,
    "gnn-h3-b1": 3,
    "gnn-h3b2-gam0": 3,
    "gnn-h3b2-gam64": 3,
    "gnn-h2-epi4": 2,
    "gnn-h2-epi16": 2,
    "gnn-h2-epi64": 2,
    "gnn-h2-lam0": 2,
    "gnn-h2-lam1": 2,
    "gnn-h2-lam3": 2,
    # E16 depth x dimension players (the horizon-1 cells are played only if active)
    "gnn-h4-gam0": 6,
    "gnn-h3-epi0": 5,
    "gnn-h3-epi16": 5,
    "gnn-h3-lam0": 5,
    "gnn-h3-lam3": 5,
    "gnn-h1-epi0": 0,
    "gnn-h1-epi16": 0,
    "gnn-h1-lam0": 0,
    "gnn-h1-lam3": 0,
}


@dataclass(frozen=True)
class GameSpec:
    index: int
    white: str
    black: str
    opening: int
    seed: int
    ply_cap: int = PLY_CAP


def material_lead(position: Position) -> float:
    """White's material minus Black's, in pawns."""
    total = 0.0
    for code in position.board:
        if code:
            value = PIECE_VALUES[kind_of(code)]
            total += value if color_of(code) == WHITE else -value
    return total


def _seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def pairings(
    core: Sequence[str] = CORE, extras: Sequence[str] = EXTRAS, anchors: Sequence[str] = ANCHORS
) -> list[tuple[str, str]]:
    pairs = [(a, b) for i, a in enumerate(core) for b in core[i + 1 :]]
    pairs += [(x, a) for x in extras for a in anchors]
    return pairs


def schedule(
    pairs: Iterable[tuple[str, str]],
    opening_indices: Sequence[int] | None = None,
    ply_cap: int = PLY_CAP,
) -> list[GameSpec]:
    """Each pairing plays every opening with both colours; expensive games first."""
    ops = range(len(openings())) if opening_indices is None else opening_indices
    specs: list[tuple[int, str, str, int]] = []
    for a, b in pairs:
        for k in ops:
            specs.append((k, a, b, 0))
            specs.append((k, b, a, 1))
    games = [
        GameSpec(i, white, black, k, _seed(white, black, k), ply_cap)
        for i, (k, white, black, _) in enumerate(specs)
    ]
    return sorted(games, key=lambda g: -(COST_RANK.get(g.white, 0) + COST_RANK.get(g.black, 0)))


def play(spec: GameSpec) -> dict[str, Any]:
    """Play one scheduled game and return its JSON record."""
    record, _ = play_with_agents(spec)
    return record


def play_with_agents(spec: GameSpec) -> tuple[dict[str, Any], tuple[ChessAgent, ChessAgent]]:
    """As :func:`play`, also returning the (white, black) agents as they ended the game.

    An experiment that needs more than the record (an agent's beliefs or
    decisions, as in E17) reads them from the returned agents.
    """
    from gnn_chess.rating.players import BY_NAME

    opening = openings()[spec.opening]
    game = Game.from_position(opening.position)
    sides = {0: BY_NAME[spec.white].build(spec.seed), 1: BY_NAME[spec.black].build(spec.seed + 1)}
    for agent in sides.values():
        agent.reset()
    tallies = {0: Tally(), 1: Tally()}
    moves: list[str] = []
    outcome = game.outcome(claim_draws=True)
    while outcome is None and game.ply() < spec.ply_cap:
        mover = game.turn
        before = game.position
        with measure() as m:
            move = sides[mover].select_move(game)
        tallies[mover].add(m)
        game.push(move)
        moves.append(move.uci())
        sides[1 - mover].observe(before, move, game.ply() - 1)
        outcome = game.outcome(claim_draws=True)
    adjudicated = False
    if outcome is not None:
        score = 0.5 if outcome.winner is None else (1.0 if outcome.winner == WHITE else 0.0)
        termination = outcome.termination
    else:
        adjudicated = True
        lead = material_lead(game.position)
        score = 1.0 if lead >= ADJUDICATION_MARGIN else 0.0 if lead <= -ADJUDICATION_MARGIN else 0.5
        termination = "adjudicated"
    record: dict[str, Any] = {
        **asdict(spec),
        "opening_name": opening.name,
        "moves": moves,
        "plies": len(moves),
        "white_score": score,
        "termination": termination,
        "adjudicated": adjudicated,
        "compute": {
            side: {
                "moves": t.moves,
                "evaluations": t.evaluations,
                "generations": t.generations,
                "seconds": round(t.seconds, 4),
            }
            for side, t in (("white", tallies[0]), ("black", tallies[1]))
        },
    }
    return record, (sides[0], sides[1])


def game_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    """Match the same GameSpec in scheduled games and persisted records."""
    return tuple(record[f] for f in ("index", "white", "black", "opening", "seed", "ply_cap"))


def run(
    specs: Sequence[GameSpec],
    workers: int = 4,
    checkpoint: Path | None = None,
    play_game: Callable[[GameSpec], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Play the scheduled games on a process pool; records sorted by schedule index.

    With ``checkpoint``, each finished game is appended to that JSONL file and
    games already recorded there for the same specification are not replayed,
    so an interrupted tournament resumes where it stopped. ``play_game``
    replaces :func:`play` (a module-level function, so worker processes can
    receive it), for experiments that record more per game.
    """
    player = play if play_game is None else play_game
    done: dict[tuple[Any, ...], dict[str, Any]] = {}
    if checkpoint is not None and checkpoint.exists():
        done = {game_key(r): r for r in read_jsonl(checkpoint)}
    wanted = {game_key(asdict(s)): s for s in specs}
    records = [r for k, r in done.items() if k in wanted]
    todo = [s for k, s in wanted.items() if k not in done]
    todo.sort(key=lambda g: -(COST_RANK.get(g.white, 0) + COST_RANK.get(g.black, 0)))
    with ExitStack() as stack:
        handle = None
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(checkpoint.open("a", encoding="utf-8"))
        results: Iterable[dict[str, Any]]
        if workers <= 1:
            results = map(player, todo)
        else:
            pool = stack.enter_context(mp.get_context("fork").Pool(workers))
            results = pool.imap_unordered(player, todo, chunksize=1)
        for record in results:
            records.append(record)
            if handle is not None:
                handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
                handle.flush()
    return sorted(records, key=lambda r: int(r["index"]))


def write_jsonl(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
