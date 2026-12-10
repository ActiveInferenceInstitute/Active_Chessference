"""M0: the exact enumerated Hexapawn active inference model (tier T-A, inline tensors).

The agent's generative model treats the opponent as part of the environment
(theory-of-mind depth k = 0). Hidden states are the positions where the agent is
to move plus three absorbing outcomes (``WIN``, ``LOSS``, ``FORFEIT``). Controls are
slots in the canonical sorted-UCI legal-move list; a slot beyond the legal list
leads to ``FORFEIT``, so every ``B`` slice is column-stochastic without mass
repair, and the runtime legality mask (a hard prior) keeps the agent from ever
choosing such a slot (GCH-PLAN-001).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.gnn.emit import document, parameter, policy_declaration
from gnn_chess.variants import hexapawn as hx

OUTCOMES = ("ongoing", "win", "loss", "forfeit")
ABSORBING = ("WIN", "LOSS", "FORFEIT")
DEFAULT_PREFERENCES = (0.0, 2.0, -2.0, -4.0)
COLOR_NAMES = ("white", "black")

FloatArray = NDArray[np.float64]
OpponentPolicy = Callable[[hx.HexState], list[tuple[hx.HexMove, float]]]


def uniform_opponent(state: hx.HexState) -> list[tuple[hx.HexMove, float]]:
    moves = hx.legal_moves(state)
    return [(m, 1.0 / len(moves)) for m in moves]


def boltzmann_opponent(beta: float) -> OpponentPolicy:
    """Opponent softmax over solved values (+1 win, -1 loss); ``inf`` = perfect play."""

    def policy(state: hx.HexState) -> list[tuple[hx.HexMove, float]]:
        moves = hx.legal_moves(state)
        values = [1.0 if hx.solve(hx.push(state, m)) == state.turn else -1.0 for m in moves]
        if math.isinf(beta):
            best = max(values)
            weights = [1.0 if v == best else 0.0 for v in values]
        else:
            top = max(values)
            weights = [math.exp(beta * (v - top)) for v in values]
        total = sum(weights)
        return [(m, w / total) for m, w in zip(moves, weights, strict=True) if w > 0]

    return policy


@dataclass(frozen=True)
class HexapawnModel:
    """Tensors of the M0 model plus the bindings needed to act in the real game."""

    agent: int
    labels: tuple[str, ...]
    states: tuple[hx.HexState, ...]
    A_m0: FloatArray
    A_m1: FloatArray
    B_f0: FloatArray
    C_m0: FloatArray
    C_m1: FloatArray
    D_f0: FloatArray
    E: FloatArray
    legal_mask: NDArray[np.bool_]
    horizon: int
    opponent: str
    index: dict[hx.HexState, int] = field(repr=False, default_factory=dict)

    @property
    def num_states(self) -> int:
        return len(self.labels)

    @property
    def num_actions(self) -> int:
        return int(self.B_f0.shape[2])

    def state_index(self, state: hx.HexState) -> int:
        return self.index[state]

    def slot_move(self, state: hx.HexState, slot: int) -> hx.HexMove:
        moves = hx.legal_moves(state)
        if not 0 <= slot < len(moves):
            raise ValueError(f"slot {slot} is illegal in {state.key()}")
        return moves[slot]

    def label_digest(self) -> str:
        return "sha256:" + hashlib.sha256(",".join(self.labels).encode()).hexdigest()


def _max_agent_decisions(agent: int) -> int:
    best = 0
    for game in hx.iter_games():
        decisions = sum(1 for ply in range(len(game)) if ply % 2 == agent)
        best = max(best, decisions)
    return best


def derive(
    agent: int,
    opponent: OpponentPolicy = uniform_opponent,
    *,
    name: str = "uniform_legal",
    preferences: tuple[float, ...] = DEFAULT_PREFERENCES,
) -> HexapawnModel:
    """Derive every tensor of the agent's model from the Hexapawn rules oracle."""
    if agent not in (hx.WHITE, hx.BLACK):
        raise ValueError("agent must be WHITE or BLACK")
    decision_states = tuple(
        s for s in hx.reachable_states() if s.turn == agent and hx.winner(s) is None
    )
    labels = tuple(s.key() for s in decision_states) + ABSORBING
    index = {s: i for i, s in enumerate(decision_states)}
    n = len(labels)
    win, loss, forfeit = n - 3, n - 2, n - 1
    slots = max(len(hx.legal_moves(s)) for s in decision_states)

    def landing(state: hx.HexState) -> list[tuple[int, float]]:
        """Distribution over model states after an agent move led to ``state``."""
        result = hx.winner(state)
        if result is not None:
            return [(win if result == agent else loss, 1.0)]
        out: list[tuple[int, float]] = []
        for reply, prob in opponent(state):
            after = hx.push(state, reply)
            final = hx.winner(after)
            if final is None:
                out.append((index[after], prob))
            else:
                out.append((win if final == agent else loss, prob))
        return out

    B = np.zeros((n, n, slots))
    mask = np.zeros((n, slots), dtype=bool)
    for i, state in enumerate(decision_states):
        moves = hx.legal_moves(state)
        for slot in range(slots):
            if slot < len(moves):
                mask[i, slot] = True
                for j, prob in landing(hx.push(state, moves[slot])):
                    B[j, i, slot] += prob
            else:
                B[forfeit, i, slot] = 1.0
    for absorbing in (win, loss, forfeit):
        B[absorbing, absorbing, :] = 1.0
        mask[absorbing, :] = True

    A_m0 = np.eye(n)
    A_m1 = np.zeros((len(OUTCOMES), n))
    A_m1[0, :win] = 1.0
    A_m1[1, win] = A_m1[2, loss] = A_m1[3, forfeit] = 1.0

    D = np.zeros(n)
    if agent == hx.WHITE:
        D[index[hx.START]] = 1.0
    else:
        for j, prob in landing(hx.START):
            D[j] += prob

    return HexapawnModel(
        agent=agent,
        labels=labels,
        states=decision_states,
        A_m0=A_m0,
        A_m1=A_m1,
        B_f0=B,
        C_m0=np.zeros(n),
        C_m1=np.asarray(preferences, dtype=np.float64),
        D_f0=D,
        E=np.full(slots, 1.0 / slots),
        legal_mask=mask,
        horizon=_max_agent_decisions(agent),
        opponent=name,
        index=index,
    )


def emit(agent: int) -> str:
    """Emit the committed M0 GNN document for ``agent`` (uniform-legal opponent)."""
    model = derive(agent)
    color = COLOR_NAMES[agent]
    n, k = model.num_states, model.num_actions
    title = f"GNN model: Hexapawn exact active inference agent ({color})"
    annotation = f"""\
Exact enumerated Hexapawn model (family M0, representation tier T-A: every
tensor is inline). The agent plays {color}. Hidden state s_f0 indexes the
{n - 3} reachable positions where {color} is to move, then the absorbing
outcomes WIN, LOSS and FORFEIT; ChessBinding chess:states lists them in order.
The opponent is part of the environment and is modelled as a uniform random
legal mover (theory-of-mind depth 0). Control u_c0 is a slot in the canonical
sorted-UCI legal-move list. A slot beyond the legal list leads to FORFEIT, so
every B slice is column-stochastic; the runtime legality mask is a hard prior
and never selects such a slot. Outcome log preferences: ongoing 0, win +2,
loss -2, forfeit -4 (placeholders, spec 9.2). Tensors are derived from the
Hexapawn rules oracle by gnn_chess.generate.hexapawn.derive; the conformance
gate re-derives them and compares the parsed document value by value."""
    state_space = f"""\
{policy_declaration(k)}
s_f0[{n},1,type=int]     # position with {color} to move, or WIN/LOSS/FORFEIT
o_m0[{n},1,type=int]     # observed position (fully observed)
o_m1[4,1,type=int]      # outcome {{ongoing, win, loss, forfeit}}
u_c0[{k},1,type=int]      # legal-move slot (sorted UCI)
A_m0[{n},{n},type=float]
A_m1[4,{n},type=float]
B_f0[{n},{n},{k},type=float]
C_m0[{n},type=float]
C_m1[4,type=float]
D_f0[{n},type=float]
E[{k},type=float]
G[pi,type=float]
t[1,type=int]"""
    connections = """\
D_f0-s_f0
s_f0-A_m0
s_f0-A_m1
A_m0-o_m0
A_m1-o_m1
s_f0-B_f0
u_c0-B_f0
B_f0>s_f0
t-s_f0
E>G
C_m0>G
C_m1>G
G>u_c0"""
    params = "\n".join(
        parameter(name, value)
        for name, value in (
            ("A_m0", model.A_m0),
            ("A_m1", model.A_m1),
            ("B_f0", model.B_f0),
            ("C_m0", model.C_m0),
            ("C_m1", model.C_m1),
            ("D_f0", model.D_f0),
            ("E", model.E),
        )
    )
    equations = """\
Q(s) = sigma(ln D + ln A^T o)
G(u|s) = sum_m [ KL(Q(o_m|u) || sigma(C_m)) + E_Q(s'|u) H(A_m) ] + E_Q(s'|u) sum_u' Q(u'|s') G(u'|s')
Q(u|s) = sigma(ln E - gamma G(u|s)) restricted to the legal slots of s"""
    time = f"""\
Dynamic
DiscreteTime=t
ModelTimeHorizon={model.horizon}"""
    ontology = """\
s_f0=HiddenState
o_m0=Observation
o_m1=Observation
u_c0=Action
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
B_f0=TransitionMatrix
C_m0=LogPreferenceVector
C_m1=LogPreferenceVector
D_f0=Prior
E=Habit
pi=PolicyVector
G=ExpectedFreeEnergy
t=Time"""
    model_parameters = f"""\
b_tensor_order: next_state_previous_state_action
num_hidden_states: {n}
num_actions: {k}
num_timesteps: {model.horizon}"""
    binding = f"""\
chess:family=M0
chess:variant=hexapawn
chess:rules_oracle=gnn_chess.variants.hexapawn
chess:encoding=enumerated_position
chess:focal_color={color}
chess:tier=T-A
chess:action_encoding=legal_list_sorted_uci
chess:history_policy=explicit
chess:legality=hard_prior
chess:illegal_action=forfeit
chess:opponent_policy=uniform_legal
chess:theory_of_mind_depth=0
chess:outcomes={",".join(OUTCOMES)}
chess:states={",".join(model.labels)}
chess:states_digest={model.label_digest()}"""
    sections = [
        ("GNNSection", f"HexapawnExact{color.capitalize()}"),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", f"Hexapawn exact active inference agent ({color})"),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", state_space),
        ("Connections", connections),
        ("InitialParameterization", params),
        ("Equations", equations),
        ("Time", time),
        ("ActInfOntologyAnnotation", ontology),
        ("ModelParameters", model_parameters),
        ("ChessBinding", binding),
        ("Footer", f"HexapawnExact{color.capitalize()}"),
        ("Signature", "Generated by scripts/generate_models.py (gnn_chess.generate.hexapawn)"),
    ]
    return document(title, sections)
