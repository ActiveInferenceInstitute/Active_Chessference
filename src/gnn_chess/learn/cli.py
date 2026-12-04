"""``gnn-chess learn``: fit opponent precisions or opening habits from a PGN file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gnn_chess.gnn.minichess_binding import bind_learning
from gnn_chess.learn.corpus import mainline, move_records, read_games
from gnn_chess.learn.habit import learn_habits
from gnn_chess.learn.opponent import fit_conditional_logit, fit_types, type_posterior
from gnn_chess.models import load
from gnn_chess.oracle.board import BLACK, WHITE

SIDES = {"white": WHITE, "black": BLACK, "both": None}


def run_learn(args: argparse.Namespace) -> int:
    config = bind_learning(load("learning_m12"))
    text = Path(args.pgn).read_text(encoding="utf-8", errors="strict")
    games = [mainline(g) for g in read_games(text)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    side = SIDES[args.side]
    if args.target == "habit":
        plies = args.plies or config.opening_plies
        table = learn_habits(games, plies=plies, alpha=config.habit_alpha, side=side)
        report = {
            "games": len(games),
            "plies": plies,
            "alpha": config.habit_alpha,
            "positions": len(table),
            "habits": table,
        }
        (out / "habit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"habit: {len(table)} positions from {len(games)} games -> {out / 'habit.json'}")
        return 0
    records = move_records(games, side=side, max_plies=args.max_plies)
    samples = config.bootstrap_samples if args.bootstrap is None else args.bootstrap
    fits = fit_types(
        records,
        config.type_names,
        config.W_opp,
        config.beta_bounds,
        bootstrap_samples=samples,
        seed=args.seed,
    )
    posterior = type_posterior(fits)
    theta = fit_conditional_logit(records) if records else None
    type_rows: list[dict[str, object]] = [
        {
            "name": f.name,
            "beta": round(f.fit.beta, 4),
            "interval95": None if f.interval is None else [round(x, 4) for x in f.interval],
            "standard_error": None
            if f.fit.standard_error is None
            else round(f.fit.standard_error, 4),
            "log_likelihood": round(f.fit.log_likelihood, 3),
            "at_bound": f.fit.at_bound,
            "posterior": round(float(p), 4),
        }
        for f, p in zip(fits, posterior, strict=True)
    ]
    report = {
        "games": len(games),
        "moves": len(records),
        "side": args.side,
        "bootstrap_samples": samples,
        "types": type_rows,
        "conditional_logit_theta": None if theta is None else [round(float(x), 4) for x in theta],
    }
    (out / "opponent.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "| Type | beta | 95% interval | log-likelihood | posterior |",
        "|---|---:|---|---:|---:|",
    ]
    for row in type_rows:
        lines.append(
            f"| {row['name']} | {row['beta']} | {row['interval95']} | {row['log_likelihood']} | "
            f"{row['posterior']} |"
        )
    (out / "opponent.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0
