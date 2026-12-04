"""C1: computational complexity, from the GNN package's estimator and from chess itself.

* ``models``: exact accounting of every packaged GNN document (log10 joint state
  sizes, inline parameters, the dense transition an oracle replaces, sidecar
  bytes) next to the pinned GNN resource estimator's heuristics;
* ``chess``: branching-factor and game-length distributions over seeded random
  games (rules oracle and python-chess on the same moves) and GNN self-play,
  perft growth, the 218-move bound, Shannon-style game-tree estimates;
* ``planner``: positions evaluated per decision against horizon and beams,
  measured with a call counter and compared with an analytic model;
* ``exact``: enumerated and solved state spaces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gnn_chess.experiments import Experiment, Result, table

PLANNER_SETTINGS_FULL = [(1, 4, 4), (2, 4, 4), (3, 2, 2), (3, 4, 4), (4, 2, 2), (4, 4, 4)]
PLANNER_SETTINGS_QUICK = [(1, 4, 4), (2, 4, 4), (3, 2, 2)]


def run(quick: bool) -> Result:
    import gnn_chess.models as models_package
    from gnn_chess.complexity import chess_stats as cs
    from gnn_chess.complexity.accounting import account, gnn_estimates
    from gnn_chess.complexity.exact_models import exact_sizes
    from gnn_chess.complexity.planner_cost import measure, position_set
    from gnn_chess.complexity.references import RAW_ENCODING_LOG10, REFERENCES
    from gnn_chess.models import load, manifest

    model_dir = Path(models_package.__file__).parent
    models: dict[str, Any] = {}
    for name, entry in sorted(manifest()["models"].items()):
        path = model_dir / entry["file"]
        models[name] = {"exact": account(load(name), path), "gnn_estimator": gnn_estimates(path)}

    random_samples = cs.random_games(10 if quick else 200, seed=11)
    agent_samples = cs.agent_games(1 if quick else 4, 30 if quick else 80)
    chess_result: dict[str, Any] = {
        "random_oracle": cs.summarise(random_samples),
        "agent_self_play": cs.summarise(agent_samples),
        "max_moves": cs.max_moves_check(),
        "perft_growth": cs.perft_growth(),
    }
    if cs.python_chess_available():
        reference = cs.summarise(random_samples, "reference_counts")
        ours = chess_result["random_oracle"]
        chess_result["random_python_chess"] = reference
        chess_result["oracles_agree"] = reference["histogram"] == ours["histogram"]

    positions = position_set(3 if quick else 8)
    planner = measure(positions, PLANNER_SETTINGS_QUICK if quick else PLANNER_SETTINGS_FULL)

    return {
        "models": models,
        "chess": chess_result,
        "planner": planner,
        "exact": exact_sizes(quick),
        "references": [
            {"label": label, "log10": round(value, 3), "bib": key}
            for label, value, key in REFERENCES
        ]
        + [
            {
                "label": "Raw square-factor encoding, 13^64",
                "log10": round(RAW_ENCODING_LOG10, 3),
                "bib": "computed",
            }
        ],
    }


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render(result: Result) -> list[str]:
    rows = []
    for name, entry in result["models"].items():
        exact, gnn = entry["exact"], entry["gnn_estimator"]
        rows.append(
            [
                f"`{name}`",
                exact["tier"],
                exact["hidden_state_log10"],
                _fmt(exact["dense_transition_log10_entries"]),
                exact["largest_tensor_log10_entries"],
                exact["inline_values"],
                exact["sidecar_bytes"],
                _fmt(gnn.get("memory_kb")) if gnn.get("ok") else "error",
                _fmt(gnn.get("total_flops")) if gnn.get("ok") else "error",
            ]
        )
    chess = result["chess"]
    r, a = chess["random_oracle"], chess["agent_self_play"]
    plan_rows = [
        [
            p["horizon"],
            f"{p['beam']}/{p['reply_beam']}",
            p["positions"],
            p["mean_evaluations"],
            p["analytic_mean"],
            f"{p['min_evaluations']}–{p['max_evaluations']}",
        ]
        for p in result["planner"]
    ]
    exact = result["exact"]
    lines = [
        "Exact accounting (log10 sizes, from the parsed documents) beside the pinned GNN",
        "resource estimator's heuristics (`gnn.type_checker.estimation`, memory in KB at",
        "its per-type element widths, symbolic dimensions resolved by its own rules).",
        "",
        *table(
            [
                "Model",
                "Tier",
                "log10 hidden states",
                "log10 dense B avoided",
                "log10 largest tensor",
                "Inline values",
                "Sidecar bytes",
                "GNN est. memory KB",
                "GNN est. FLOPs",
            ],
            rows,
            "llrrrrrrr",
        ),
        "",
        f"Random games ({r['games']}, rules oracle): mean branching {r['mean_branching']}, "
        f"max {r['max_branching']}, mean length {r['mean_game_plies']} plies. "
        f"GNN self-play ({a['games']} games, capped): mean branching {a['mean_branching']}, "
        f"mean length {a['mean_game_plies']} plies. python-chess histogram identical: "
        f"{chess.get('oracles_agree')}. The 218-move record position: oracle "
        f"{chess['max_moves']['oracle']}, python-chess {chess['max_moves']['python_chess']}.",
        "",
        *table(
            ["Horizon", "Beams B/R", "Positions", "Mean evaluations", "Analytic", "Range"],
            plan_rows,
        ),
        "",
        f"Exact models: Hexapawn {exact['hexapawn']['reachable_positions']} reachable positions; "
        + "; ".join(
            f"{m} {v['canonical_positions']} canonical of {v['raw_indices']} raw"
            for m, v in exact["endgames"].items()
        )
        + f"; Gardner minichess perft {exact['minichess']['perft']}.",
    ]
    return lines


EXPERIMENT = Experiment(
    "C1", "Computational complexity (GNN estimator, exact sizes, chess)", run, render, order=0.7
)
