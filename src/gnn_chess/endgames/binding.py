"""Bind the endgame GNN documents (M2-M4) and check them across the boundary.

``bind_endgame`` reads the parsed document and its digest-pinned sidecar
(GNN is canonical: preferences, precision, horizon and defender policy come from
the document). ``conformance_endgame`` is the registered family check: sidecar
digest and schema, recorded statistics, literature golden values, source
digests, and a seeded sample cross-checked against the full rules oracle and
against the Bellman equations of the retrograde solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray

from gnn_chess.endgames.convert import to_position
from gnn_chess.endgames.exact import (
    DEFENDERS,
    EndgameAgent,
    Transitions,
    build_transitions,
    plan,
)
from gnn_chess.endgames.geometry import HALF, RAW_SIZE
from gnn_chess.endgames.movegen import DRAW_TERMINAL, EXT_KQK, EXT_KRK, INTERNAL
from gnn_chess.endgames.solve import Table, edges_for
from gnn_chess.endgames.tablebase import (
    GOLDEN_MAX_DTM_WHITE_PLIES,
    MODELS,
    endgames_hash,
    horizon,
    read_sidecar,
    statistics,
    table_from_arrays,
)
from gnn_chess.gnn.families import register
from gnn_chess.gnn.spec import GNNSpec, GNNSpecError
from gnn_chess.oracle.board import legal_moves
from gnn_chess.oracle.game import CHECKMATE, position_outcome
from gnn_chess.oracle.interface import oracle_hash

MATERIAL_BY_NAME = {"KPvK": "KPK", "KRvK": "KRK", "KQvK": "KQK"}
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EndgameBinding:
    material: str
    table: Table
    externals: dict[str, Table]
    C: FloatArray
    gamma: float
    horizon: int
    defender: str
    num_states: int
    num_slots: int


def _material(spec: GNNSpec) -> str:
    name = spec.binding("material")
    if name not in MATERIAL_BY_NAME:
        raise GNNSpecError(f"unknown endgame material {name!r}")
    return MATERIAL_BY_NAME[name]


@cache
def _packaged_table(material: str) -> Table:
    from gnn_chess.models import load

    spec = load(MODELS[material][0])
    arrays = read_sidecar(material, spec.binding("sidecar_sha256"))
    return table_from_arrays(material, arrays)


def bind_endgame(spec: GNNSpec) -> EndgameBinding:
    material = _material(spec)
    if spec.binding("family") != MODELS[material][1]:
        raise GNNSpecError("family does not match the declared material")
    arrays = read_sidecar(material, spec.binding("sidecar_sha256"))
    table = table_from_arrays(material, arrays)
    externals = {}
    if material == "KPK":
        externals = {"KQK": _packaged_table("KQK"), "KRK": _packaged_table("KRK")}
    defender = str(spec.model_parameters.get("defender_policy", ""))
    if defender not in DEFENDERS:
        raise GNNSpecError(f"unknown defender policy {defender!r}")
    steps = spec.time_horizon
    if steps is None:
        raise GNNSpecError("an endgame model needs an integer ModelTimeHorizon")
    return EndgameBinding(
        material=material,
        table=table,
        externals=externals,
        C=spec.tensor("C_m1"),
        gamma=float(spec.tensor("gamma")[0]),
        horizon=steps,
        defender=defender,
        num_states=int(spec.model_parameters["num_hidden_states"]),
        num_slots=int(spec.model_parameters["num_actions"]),
    )


@cache
def _binding(material: str) -> EndgameBinding:
    from gnn_chess.models import load

    return bind_endgame(load(MODELS[material][0]))


@cache
def _transitions(material: str, defender: str) -> Transitions:
    binding = _binding(material)
    transitions = build_transitions(binding.table, defender, binding.externals)
    if transitions.num_states != binding.num_states:
        raise GNNSpecError("derived state count differs from the document")
    return transitions


@cache
def endgame_agent(
    material: str,
    *,
    defender: str | None = None,
    gamma: float | None = None,
    horizon_moves: int | None = None,
) -> EndgameAgent:
    """The packaged model's agent; overrides are for declared experiments only."""
    binding = _binding(material)
    transitions = _transitions(material, defender or binding.defender)
    chosen = plan(
        transitions,
        binding.C,
        gamma=binding.gamma if gamma is None else gamma,
        horizon=binding.horizon if horizon_moves is None else horizon_moves,
    )
    return EndgameAgent(transitions, chosen)


def _bellman_problems(
    material: str, table: Table, externals: dict[str, Table], sample: NDArray[np.int64]
) -> list[str]:
    w_edges, b_edges = edges_for(material)
    w_ptr, b_ptr = w_edges.pointers(RAW_SIZE), b_edges.pointers(RAW_SIZE)
    problems: list[str] = []
    for raw in (int(r) for r in sample):
        wdl, dtm = int(table.wdl[raw]), int(table.dtm[raw])
        if raw < HALF:
            lo, hi = int(w_ptr[raw]), int(w_ptr[raw + 1])
            won_successors = []
            for j in range(lo, hi):
                kind, dst = int(w_edges.kind[j]), int(w_edges.dst[j])
                if kind == INTERNAL and table.wdl[dst] == 1:
                    won_successors.append(int(table.dtm[dst]))
                elif kind in (EXT_KQK, EXT_KRK):
                    ext = externals["KQK" if kind == EXT_KQK else "KRK"]
                    if ext.wdl[dst] == 1:
                        won_successors.append(int(ext.dtm[dst]))
            expected_wdl = 1 if won_successors else 0
            expected_dtm = 1 + min(won_successors) if won_successors else -1
        else:
            lo, hi = int(b_ptr[raw]), int(b_ptr[raw + 1])
            if lo == hi:
                checkmate = position_outcome(to_position(material, raw))
                mated = checkmate is not None and checkmate.termination == CHECKMATE
                expected_wdl, expected_dtm = (1, 0) if mated else (0, -1)
            else:
                lost = all(
                    int(b_edges.kind[j]) != DRAW_TERMINAL and table.wdl[b_edges.dst[j]] == 1
                    for j in range(lo, hi)
                )
                expected_wdl = 1 if lost else 0
                expected_dtm = (
                    1 + max(int(table.dtm[b_edges.dst[j]]) for j in range(lo, hi)) if lost else -1
                )
        if (wdl, dtm) != (expected_wdl, expected_dtm):
            problems.append(
                f"{material} index {raw}: table ({wdl}, {dtm}) != Bellman "
                f"({expected_wdl}, {expected_dtm})"
            )
        oracle_moves = len(legal_moves(to_position(material, raw)))
        if oracle_moves != int(table.white_moves[raw]):
            problems.append(
                f"{material} index {raw}: {table.white_moves[raw]} moves, "
                f"oracle says {oracle_moves}"
            )
    return problems


@register("M2", "M3", "M4")
def conformance_endgame(spec: GNNSpec) -> list[str]:
    problems: list[str] = []
    material = _material(spec)
    arrays = read_sidecar(material, spec.binding("sidecar_sha256"))
    stats = statistics(arrays)
    for key, value in stats.items():
        if spec.bindings.get(key) != str(value):
            problems.append(f"chess:{key}={spec.bindings.get(key)} but the sidecar gives {value}")
    if int(spec.model_parameters["num_hidden_states"]) != stats["white_nonterminal"] + 3:
        problems.append("num_hidden_states disagrees with the sidecar")
    if int(spec.model_parameters["num_actions"]) != stats["max_white_moves"]:
        problems.append("num_actions disagrees with the sidecar")
    if spec.time_horizon != horizon(stats):
        problems.append("ModelTimeHorizon disagrees with the longest mate")
    golden = GOLDEN_MAX_DTM_WHITE_PLIES.get(material)
    if golden is not None and stats["max_dtm_white_plies"] != golden:
        problems.append(
            f"{material}: longest mate {stats['max_dtm_white_plies']} plies, "
            f"literature value {golden}"
        )
    if spec.binding("rules_oracle_hash") != endgames_hash():
        problems.append("chess:rules_oracle_hash disagrees with the endgame sources")
    if spec.binding("reference_oracle_hash") != oracle_hash():
        problems.append("chess:reference_oracle_hash disagrees with the rules oracle")
    binding = bind_endgame(spec)
    rng = np.random.default_rng(sum(map(ord, material)))
    canonical = arrays["index"].astype(np.int64)
    sample = rng.choice(canonical, size=min(150, canonical.size), replace=False)
    problems += _bellman_problems(material, binding.table, binding.externals, sample)
    return problems
