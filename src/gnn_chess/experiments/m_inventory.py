"""M: inventory of the packaged GNN models and their conformance status."""

from __future__ import annotations

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.gnn import families
    from gnn_chess.models import load, manifest

    rows: dict[str, Result] = {}
    for name, entry in manifest()["models"].items():
        spec = load(name)
        hidden = [v for v in spec.variables if v.startswith("s_f") or v == "s"]
        observed = [v for v in spec.variables if v.startswith("o_m") or v == "o"]
        problems = families.check(spec)
        rows[name] = {
            "family": entry["family"],
            "tier": entry["tier"],
            "origin": entry["origin"],
            "variables": len(spec.variables),
            "hidden_factors": len(hidden),
            "observation_modalities": len(observed),
            "connections": len(spec.connections),
            "hidden_factor_sizes": [int(spec.variables[v].dimensions[0]) for v in hidden],
            "inline_parameters": len(spec.parameters),
            "sha256": entry["sha256"],
            "conformance_ok": not problems,
            "parser": spec.parser.to_json() if spec.parser else None,
        }
    return {
        "models": rows,
        "count": len(rows),
        "all_conform": all(r["conformance_ok"] for r in rows.values()),
        "full_board_declared": _declared(),
    }


def _declared() -> Result:
    """Declared constants of the full-board document, read from the parsed file."""
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load

    params = bind_full_board(load("full_board_m5"))
    bins = params.eval_bins
    slope = float((params.C_eval[1] - params.C_eval[0]) / (bins[1] - bins[0]))
    return {
        "c_win": float(params.C_out[2]),
        "c_loss": float(params.C_out[0]),
        "lambda_eval": round(slope, 6),
        "eval_bins": len(bins),
        "eval_max": float(bins[-1]),
        "gamma": params.gamma,
        "k_eval": params.k_eval,
        "draw_band": params.draw_band,
        "horizon_plies": params.horizon_plies,
        "beta_typed": float(params.types.beta[1]),
        "types": len(params.types.names),
        "features": int(params.W_eval.shape[0]),
    }


def render(result: Result) -> list[str]:
    body = [
        [
            f"`{name}`",
            r["family"],
            r["tier"],
            r["hidden_factors"],
            r["observation_modalities"],
            r["connections"],
            r["inline_parameters"],
            "yes" if r["conformance_ok"] else "NO",
            r["sha256"][:12],
        ]
        for name, r in result["models"].items()
    ]
    return table(
        [
            "Model",
            "Family",
            "Tier",
            "Hidden factors",
            "Modalities",
            "Edges",
            "Inline tensors",
            "Conforms",
            "SHA-256",
        ],
        body,
        "lllrrrrll",
    )


EXPERIMENT = Experiment("M", "GNN model inventory", run, render, order=0.5)
