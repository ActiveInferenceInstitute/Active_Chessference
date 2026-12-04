"""Bind the M9 GNN document and register its conformance check."""

from __future__ import annotations

import numpy as np

from gnn_chess.gnn.families import register
from gnn_chess.gnn.spec import GNNSpec, GNNSpecError
from gnn_chess.kriegspiel.agent import KriegspielAgent, KriegspielParams
from gnn_chess.kriegspiel.rules import ANNOUNCEMENT_NAMES, RESPONSE_NAMES

MODEL = "kriegspiel_krk_m9"


def bind_kriegspiel(spec: GNNSpec, *, include_epistemic: bool = True) -> KriegspielParams:
    if spec.binding("family") != "M9":
        raise GNNSpecError(f"{spec.path}: not an M9 document")
    return KriegspielParams(
        C_response=spec.tensor("C_m0"),
        C_announcement=spec.tensor("C_m1"),
        C_area=spec.tensor("C_m4"),
        C_distance=spec.tensor("C_m5"),
        p_capture=float(spec.tensor("p_capture")[0]),
        max_attempts=int(spec.model_parameters["max_attempts_per_turn"]),
        include_epistemic=include_epistemic,
    )


def agent_from_model(*, include_epistemic: bool = True, name: str | None = None) -> KriegspielAgent:
    """The M9 agent bound from the packaged, digest-checked document."""
    from gnn_chess.models import load

    params = bind_kriegspiel(load(MODEL), include_epistemic=include_epistemic)
    return KriegspielAgent(params, name=name or ("efe" if include_epistemic else "no-epistemic"))


@register("M9")
def conformance_kriegspiel(spec: GNNSpec) -> list[str]:
    """Declared labels, identities and digests against the referee code."""
    from gnn_chess.generate.kriegspiel import kriegspiel_hash
    from gnn_chess.oracle.interface import oracle_hash

    problems: list[str] = []
    if spec.binding_list("responses") != RESPONSE_NAMES:
        problems.append("chess:responses disagrees with the referee's Response enum")
    if spec.binding_list("announcements") != ANNOUNCEMENT_NAMES:
        problems.append("chess:announcements disagrees with the referee's Announcement enum")
    if spec.binding("kriegspiel_hash") != kriegspiel_hash():
        problems.append("chess:kriegspiel_hash disagrees with the referee/belief/agent sources")
    if spec.binding("rules_oracle_hash") != oracle_hash():
        problems.append("chess:rules_oracle_hash disagrees with the installed oracle")
    for name, size in (("A_m2", 64), ("A_m3", 65)):
        if not np.array_equal(spec.tensor(name), np.eye(size)):
            problems.append(f"{name} must be the identity (White's pieces are observed exactly)")
    if spec.variables["s_f0"].dimensions[0] != 64 or spec.variables["o_m0"].dimensions[0] != len(
        RESPONSE_NAMES
    ):
        problems.append("hidden-square or response cardinality disagrees with the code")
    try:
        bind_kriegspiel(spec)
    except (ValueError, KeyError) as exc:
        problems.append(f"binding failed: {exc}")
    return problems
