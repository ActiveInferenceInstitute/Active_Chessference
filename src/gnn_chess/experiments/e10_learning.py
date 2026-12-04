"""E10: learning from games (M12) — parameter recovery, habit recovery, calibration."""

from __future__ import annotations

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

CHECKPOINTS = (1, 3, 5, 10, 15)


def _typed_games(type_index: int, beta: float, games: int, plies: int, seed: int) -> list[object]:
    from gnn_chess.aif.opponent import OpponentTypes
    from gnn_chess.generate import full_board
    from gnn_chess.oracle.board import WHITE
    from gnn_chess.oracle.game import Game
    from gnn_chess.play.agents import RandomAgent, TypedOpponent

    betas = full_board.BETA_OPP.copy()
    betas[type_index] = beta
    types = OpponentTypes(full_board.OPPONENT_TYPES, betas, full_board.W_OPP)
    out: list[object] = []
    for g in range(games):
        typed = TypedOpponent(types, type_index, seed=seed + g)
        other = RandomAgent(seed + 1000 + g)
        game = Game()
        while game.ply() < plies and game.outcome(claim_draws=True) is None:
            mover = typed if game.turn == WHITE else other
            game.push(mover.select_move(game))
        out.append((game.positions[0], list(game.moves)))
    return out


def beta_recovery(quick: bool) -> list[dict[str, object]]:
    """Refit beta on independent synthetic corpora; report bias, spread and coverage."""
    from gnn_chess.gnn.minichess_binding import bind_learning
    from gnn_chess.learn.corpus import move_records
    from gnn_chess.learn.opponent import bootstrap_interval, fit_beta, fit_types, type_posterior
    from gnn_chess.models import load
    from gnn_chess.oracle.board import WHITE

    config = bind_learning(load("learning_m12"))
    configs = [(1, 1.0), (2, 3.0)] if quick else [(1, 1.0), (1, 3.0), (2, 1.0), (2, 3.0)]
    games, plies, samples, replicates = (3, 20, 10, 1) if quick else (12, 40, 100, 4)
    rows: list[dict[str, object]] = []
    for c, (k, true_beta) in enumerate(configs):
        reps = []
        for rep in range(replicates):
            # Independent random streams per configuration and replicate.
            seed = 100_003 * (c + 1) + 7_919 * rep
            corpus = _typed_games(k, true_beta, games, plies, seed=seed)
            records = move_records(corpus, side=WHITE)  # type: ignore[arg-type]
            fit = fit_beta(records, config.W_opp[k], config.beta_bounds)
            lo, hi = bootstrap_interval(
                records, config.W_opp[k], config.beta_bounds, samples=samples, seed=rep
            )
            posterior = type_posterior(
                fit_types(records, config.type_names, config.W_opp, config.beta_bounds)
            )
            reps.append(
                {
                    "estimate": round(fit.beta, 3),
                    "interval95": [round(lo, 3), round(hi, 3)],
                    "covered": bool(lo <= true_beta <= hi),
                    "moves": fit.moves,
                    "type_map": config.type_names[int(np.argmax(posterior))],
                    "type_posterior_true": round(float(posterior[k]), 4),
                }
            )
        estimates = np.array([r["estimate"] for r in reps], dtype=float)
        correct = sum(r["type_map"] == config.type_names[k] for r in reps)
        rows.append(
            {
                "type": config.type_names[k],
                "true_beta": true_beta,
                "games_per_replicate": games,
                "replicates": reps,
                "mean_estimate": round(float(estimates.mean()), 3),
                "sd_estimate": round(float(estimates.std(ddof=1)), 3) if len(reps) > 1 else None,
                "coverage": f"{sum(bool(r['covered']) for r in reps)}/{len(reps)}",
                "type_correct": f"{correct}/{len(reps)}",
            }
        )
    return rows


def habit_recovery(quick: bool) -> list[dict[str, float | int]]:
    from gnn_chess.gnn.minichess_binding import bind_learning
    from gnn_chess.learn.corpus import mainline, read_games
    from gnn_chess.learn.habit import learn_habits, position_key
    from gnn_chess.models import load
    from gnn_chess.oracle.board import legal_moves, starting_position
    from gnn_chess.oracle.notation import san

    config = bind_learning(load("learning_m12"))
    start = starting_position()
    moves = legal_moves(start)
    truth = np.random.default_rng(0).dirichlet(np.ones(len(moves)))
    rows: list[dict[str, float | int]] = []
    for n in (10, 100) if quick else (10, 100, 1000):
        rng = np.random.default_rng(n)
        picks = rng.choice(len(moves), size=n, p=truth)
        text = "".join(
            f'[Event "habit {i}"]\n[Result "*"]\n\n1. {san(start, moves[j])} *\n\n'
            for i, j in enumerate(picks)
        )
        games = [mainline(g) for g in read_games(text)]
        table_ = learn_habits(games, plies=1, alpha=config.habit_alpha)
        learned = table_[position_key(start)]
        estimate = np.array([learned[m.uci()] for m in moves])
        empirical = np.bincount(picks, minlength=len(moves)) / n
        rows.append(
            {
                "games": n,
                "tv_posterior_mean": round(float(0.5 * np.abs(estimate - truth).sum()), 4),
                "tv_empirical": round(float(0.5 * np.abs(empirical - truth).sum()), 4),
            }
        )
    return rows


def type_calibration(quick: bool) -> dict[str, object]:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.learn.calibration import calibration
    from gnn_chess.oracle.board import WHITE
    from gnn_chess.oracle.game import Game
    from gnn_chess.play.agents import RandomAgent, TypedOpponent

    agent = GNNChessAgent.from_model()
    games, plies = (2, 12) if quick else (10, 30)
    by_t: dict[int, tuple[list[np.ndarray], list[int]]] = {t: ([], []) for t in CHECKPOINTS}
    for k in range(agent.params.types.size):
        for g in range(games):
            agent.reset()
            typed = TypedOpponent(agent.params.types, k, seed=500 + 37 * k + g)
            mover = RandomAgent(900 + 37 * k + g)
            game = Game()
            seen = 0
            while game.ply() < plies and game.outcome(claim_draws=True) is None:
                if game.turn == WHITE:
                    game.push(mover.select_move(game))
                    continue
                before = game.position
                move = typed.select_move(game)
                game.push(move)
                agent.observe(before, move)
                seen += 1
                if seen in by_t:
                    by_t[seen][0].append(agent.belief.copy())
                    by_t[seen][1].append(k)
    reports = {}
    for t, (probs, labels) in by_t.items():
        if probs:
            reports[str(t)] = calibration(np.stack(probs), labels, bins=10).to_json()
    return {"games_per_type": games, "plies": plies, "checkpoints": reports}


def run(quick: bool) -> Result:
    return {
        "beta_recovery": beta_recovery(quick),
        "habit_recovery": habit_recovery(quick),
        "calibration": type_calibration(quick),
    }


def render(result: Result) -> list[str]:
    beta_rows = [
        [
            r["type"],
            r["true_beta"],
            r["mean_estimate"],
            "n/a" if r["sd_estimate"] is None else r["sd_estimate"],
            r["coverage"],
            r["type_correct"],
            len(r["replicates"]),
            r["games_per_replicate"],
        ]
        for r in result["beta_recovery"]
    ]
    habit_rows = [
        [r["games"], r["tv_posterior_mean"], r["tv_empirical"]] for r in result["habit_recovery"]
    ]
    cal = result["calibration"]
    cal_rows = [
        [t, c["n"], c["accuracy"], c["ece"], c["brier"], c["log_loss"]]
        for t, c in cal["checkpoints"].items()
    ]
    return [
        "Parameter recovery: in independent synthetic corpora White samples from one declared",
        "type with a chosen precision against a random mover; beta is refitted by maximum",
        "likelihood with a game-level bootstrap 95% interval in every replicate, and the type",
        "is selected by penalised likelihood.",
        "",
        *table(
            [
                "Type",
                "True beta",
                "Mean estimate",
                "SD across replicates",
                "Intervals covering truth",
                "Type selected correctly",
                "Replicates",
                "Games per replicate",
            ],
            beta_rows,
        ),
        "",
        "Habit recovery: White's first move drawn from a fixed random distribution over the 20",
        "legal moves; total-variation distance of the Dirichlet posterior mean (alpha from the",
        "M12 document) and of the raw empirical frequencies from the truth.",
        "",
        *table(["Games", "TV (posterior mean)", "TV (empirical)"], habit_rows),
        "",
        f"Calibration of the M6 opponent-type posterior ({cal['games_per_type']} games per type,",
        f"{cal['plies']} plies, the agent's own side moved at random so only inference is tested).",
        "",
        *table(["Opponent moves observed", "n", "Accuracy", "ECE", "Brier", "Log loss"], cal_rows),
    ]


EXPERIMENT = Experiment("E10", "Learning from games (M12)", run, render, order=10)
