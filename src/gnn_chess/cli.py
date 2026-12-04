"""Command-line interface: ``gnn-chess <command>`` (spec §20.1)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from gnn_chess import __version__


def _cmd_generate(args: argparse.Namespace) -> int:
    from gnn_chess.generate import generate

    drift = generate(check=args.check)
    if args.check:
        if drift:
            print("generated models are stale: " + ", ".join(drift), file=sys.stderr)
            return 1
        print("generated models are current")
        return 0
    print("wrote: " + (", ".join(drift) if drift else "nothing (already current)"))
    return 0


def _cmd_perft(args: argparse.Namespace) -> int:
    from gnn_chess.oracle.board import from_fen
    from gnn_chess.oracle.perft import divide, perft

    position = from_fen(args.fen)
    if args.divide:
        for move, count in divide(position, args.depth).items():
            print(f"{move}: {count}")
    print(perft(position, args.depth))
    return 0


def _agent(spec: str, seed: int, horizon: int | None) -> object:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.play.agents import GreedyMaterialAgent, RandomAgent, TypedOpponent

    if spec == "gnn":
        return GNNChessAgent.from_model(horizon_plies=horizon, seed=seed)
    if spec == "random":
        return RandomAgent(seed)
    if spec == "greedy":
        return GreedyMaterialAgent(seed)
    if spec.startswith("typed:"):
        reference = GNNChessAgent.from_model()
        names = reference.type_names
        name = spec.split(":", 1)[1]
        if name not in names:
            raise SystemExit(f"unknown opponent type {name!r}; choose from {names}")
        return TypedOpponent(reference.params.types, names.index(name), seed=seed)
    raise SystemExit(f"unknown agent {spec!r} (gnn, random, greedy, typed:<type>)")


def _cmd_play(args: argparse.Namespace) -> int:
    from gnn_chess.oracle.pgn import write_pgn
    from gnn_chess.play.match import play_game

    out = Path(args.out) if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    summary = []
    for index in range(args.games):
        seed = args.seed + index
        white = _agent(args.white, seed, args.horizon)
        black = _agent(args.black, seed + 10_000, args.horizon)
        record = play_game(white, black, max_plies=args.max_plies, round_=str(index + 1))  # type: ignore[arg-type]
        summary.append(
            {
                "game": index + 1,
                "result": record.result,
                "plies": record.plies,
                "termination": record.outcome.termination if record.outcome else None,
            }
        )
        print(
            f"game {index + 1}: {record.white} vs {record.black} {record.result} "
            f"({record.plies} plies)"
        )
        if out is not None:
            (out / f"game_{index + 1:03d}.pgn").write_text(write_pgn(record.pgn), encoding="utf-8")
    if out is not None:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.oracle.board import from_fen
    from gnn_chess.oracle.game import Game
    from gnn_chess.oracle.notation import san

    agent = GNNChessAgent.from_model(horizon_plies=args.horizon)
    game = Game.from_position(from_fen(args.fen))
    rows = []
    for ev in agent.evaluate(game)[: args.top]:
        e = ev.efe
        rows.append(
            {
                "move": ev.move.uci(),
                "san": san(game.position, ev.move),
                "G": round(ev.G, 6),
                "expected_cost": round(e.expected_cost, 6),
                "epistemic": round(e.epistemic, 6),
                "future": round(e.future, 6),
                "risk": round(e.risk, 6),
                "ambiguity": round(e.ambiguity, 6),
                "evaluation": round(ev.evaluation, 4),
                "outcome": dict(
                    zip(
                        ("loss", "draw", "win"),
                        map(lambda p: round(float(p), 4), ev.outcome),
                        strict=True,
                    )
                ),
                "q": round(ev.probability, 6),
            }
        )
    print(json.dumps({"fen": args.fen, "moves": rows}, indent=2))
    return 0


def _cmd_hexapawn(args: argparse.Namespace) -> int:
    import random

    from gnn_chess.aif.agent import HexapawnAgent
    from gnn_chess.generate.hexapawn import boltzmann_opponent, uniform_opponent
    from gnn_chess.variants import hexapawn as hx

    opponents = {"uniform": uniform_opponent, "perfect": boltzmann_opponent(float("inf"))}
    report = {}
    for color in (hx.WHITE, hx.BLACK):
        agent = HexapawnAgent.from_model(color)
        for name, policy in opponents.items():
            rng = random.Random(args.seed)
            wins = 0
            for _ in range(args.games):
                state, step = hx.START, 0
                while hx.winner(state) is None:
                    if state.turn == color:
                        state = hx.push(state, agent.select_move(state, step))
                        step += 1
                    else:
                        moves, probs = zip(*policy(state), strict=True)
                        state = hx.push(state, rng.choices(moves, probs)[0])
                wins += hx.winner(state) == color
            report[f"{('white', 'black')[color]}_vs_{name}"] = {"games": args.games, "wins": wins}
    print(json.dumps(report, indent=2))
    return 0


def _cmd_learn(args: argparse.Namespace) -> int:
    from gnn_chess.learn.cli import run_learn

    return run_learn(args)


def _cmd_uci(args: argparse.Namespace) -> int:
    from gnn_chess.engines.uci import serve

    serve(horizon_plies=args.horizon)
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    from gnn_chess.dashboard.server import is_loopback, main

    if not args.allow_remote and not is_loopback(args.host):
        print(
            f"refusing non-loopback host {args.host!r}; pass --allow-remote to override",
            file=sys.stderr,
        )
        return 2
    main(args.host, args.port, allow_remote=args.allow_remote)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gnn-chess", description=__doc__)
    parser.add_argument("--version", action="version", version=f"gnn-chess {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="regenerate (or --check) the packaged GNN models")
    p.add_argument("--check", action="store_true")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("perft", help="count legal move-tree leaves")
    p.add_argument("--fen", default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--divide", action="store_true")
    p.set_defaults(func=_cmd_perft)

    p = sub.add_parser("play", help="play games between agents")
    p.add_argument("--white", default="gnn")
    p.add_argument("--black", default="random")
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--out", default=None, help="directory for annotated PGN and summary.json")
    p.set_defaults(func=_cmd_play)

    p = sub.add_parser("analyze", help="EFE decomposition of the top moves in a position")
    p.add_argument("--fen", required=True)
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--horizon", type=int, default=None)
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("hexapawn", help="exact M0 agents against uniform and perfect opponents")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_hexapawn)

    p = sub.add_parser("dashboard", help="serve the interactive dashboard on loopback")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-loopback host (exposes the dashboard to the network)",
    )
    p.set_defaults(func=_cmd_dashboard)

    p = sub.add_parser("learn", help="fit opponent precisions or opening habits from a PGN file")
    p.add_argument("--pgn", required=True, help="user-supplied PGN file (read offline)")
    p.add_argument("--target", choices=("opponent", "habit"), required=True)
    p.add_argument("--out", required=True, help="output directory for JSON and Markdown")
    p.add_argument("--side", choices=("white", "black", "both"), default="both")
    p.add_argument("--plies", type=int, default=None, help="opening plies (default: declared)")
    p.add_argument("--max-plies", type=int, default=None, help="plies per game used for fits")
    p.add_argument(
        "--bootstrap", type=int, default=None, help="bootstrap samples (default: declared)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_learn)

    p = sub.add_parser("uci", help="serve the GNN agent as a UCI engine (offline analysis)")
    p.add_argument("--horizon", type=int, default=None)
    p.set_defaults(func=_cmd_uci)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
