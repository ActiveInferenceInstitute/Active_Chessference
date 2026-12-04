"""E6: probing moves — what the epistemic term changes, gains and costs (M6)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

if TYPE_CHECKING:
    from gnn_chess.gnn.spec import GNNSpec

ABLATION_LINE = "parameter_information_gain: excluded"


def ablated_spec() -> GNNSpec:
    """The packaged full-board document with the epistemic term declared excluded."""
    from gnn_chess.gnn.spec import parse_gnn
    from gnn_chess.models import model_bytes

    text = model_bytes("full_board_m5").decode("utf-8")
    anchor = "state_information_gain: excluded"
    if anchor not in text:
        raise ValueError("full-board document lacks the anchor line for the ablation")
    return parse_gnn(
        text.replace(anchor, f"{anchor}\n{ABLATION_LINE}", 1).encode("utf-8"),
        path="full_board_m5.gnn.md (pragmatic-only ablation)",
    )


def _stable_identification(posteriors: list[np.ndarray], k: int) -> int:
    modes = [int(np.argmax(p)) == k for p in posteriors]
    return next((i + 1 for i in range(len(modes)) if all(modes[i:])), len(modes) + 1)


def run(quick: bool) -> Result:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.aif.efe import entropy
    from gnn_chess.play.agents import TypedOpponent
    from gnn_chess.play.match import play_game

    full = GNNChessAgent.from_model(name="gnn-epistemic")
    ablated = GNNChessAgent.from_spec(ablated_spec(), name="gnn-pragmatic-only")
    assert ablated.params.include_parameter_information is False
    type_indices = (0, 1) if quick else tuple(range(full.params.types.size))
    seeds = 1 if quick else 3
    plies = 20 if quick else 30
    out: Result = {"plies_per_game": plies, "seeds": seeds, "agents": {}}
    for agent in (full, ablated):
        changed = decisions = 0
        cost_paid: list[float] = []
        epistemic_chosen: list[float] = []
        drops: list[float] = []
        identify: dict[str, list[int]] = {}
        for k in type_indices:
            name = full.params.types.names[k]
            for seed in range(seeds):
                play_game(
                    agent, TypedOpponent(full.params.types, k, seed=300 + seed), max_plies=plies
                )
                for d in agent.decisions:
                    pragmatic = [e.efe.expected_cost + e.efe.future for e in d.evaluations]
                    best = int(np.argmin(pragmatic))
                    chosen = next(i for i, e in enumerate(d.evaluations) if e.move == d.move)
                    decisions += 1
                    epistemic_chosen.append(d.evaluations[chosen].efe.epistemic)
                    if chosen != best:
                        changed += 1
                        cost_paid.append(pragmatic[chosen] - pragmatic[best])
                prior = agent.params.D_type
                posteriors = []
                for obs in agent.observations:
                    drops.append(entropy(prior) - entropy(obs.posterior))
                    prior = obs.posterior
                    posteriors.append(obs.posterior)
                identify.setdefault(name, []).append(_stable_identification(posteriors, k))
        out["agents"][agent.name] = {
            "decisions": decisions,
            "epistemic_changed_choice": changed,
            "changed_fraction": round(changed / max(decisions, 1), 3),
            "mean_pragmatic_cost_paid_nats": round(float(np.mean(cost_paid)), 4)
            if cost_paid
            else 0.0,
            "mean_epistemic_of_chosen_nats": round(float(np.mean(epistemic_chosen)), 4),
            "mean_entropy_drop_per_opponent_move_nats": round(float(np.mean(drops)), 4),
            "median_moves_to_identify": {n: float(np.median(v)) for n, v in identify.items()},
        }
    return out


def render(result: Result) -> list[str]:
    agents = result["agents"]
    body = [
        [
            name,
            r["decisions"],
            r["changed_fraction"],
            r["mean_pragmatic_cost_paid_nats"],
            r["mean_epistemic_of_chosen_nats"],
            r["mean_entropy_drop_per_opponent_move_nats"],
        ]
        for name, r in agents.items()
    ]
    types = list(next(iter(agents.values()))["median_moves_to_identify"])
    ident = [[t, *(agents[a]["median_moves_to_identify"][t] for a in agents)] for t in types]
    return [
        f"Each agent plays {result['plies_per_game']}-ply games ({result['seeds']} seeds per "
        "type) against synthetic typed opponents. 'Changed' counts decisions where the chosen "
        "move is not the pragmatic-only minimum (expected cost plus continuation); for the "
        "ablation, which excludes the epistemic term from G, it is zero by construction.",
        "",
        *table(
            [
                "Agent",
                "Decisions",
                "Changed fraction",
                "Mean pragmatic cost paid (nats)",
                "Mean epistemic value of chosen move (nats)",
                "Mean type-entropy drop per opponent move (nats)",
            ],
            body,
        ),
        "",
        "Median opponent moves until the posterior mode stays on the true type:",
        "",
        *table(["True type", *agents], ident),
    ]


EXPERIMENT = Experiment("E6", "Probing moves: the epistemic term (M6)", run, render, order=6)
