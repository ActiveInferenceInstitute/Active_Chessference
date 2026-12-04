"""M2-M4 endgames: generator vs oracle, retrograde solution, sidecars, models, agents."""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gnn_chess.endgames.binding import _packaged_table, bind_endgame, endgame_agent
from gnn_chess.endgames.convert import from_position, to_position
from gnn_chess.endgames.geometry import (
    HALF,
    INVERSE,
    RAW_SIZE,
    TRANSFORMS,
    key_squares,
    key_to_uci,
    uci_key,
)
from gnn_chess.endgames.movegen import (
    DRAW_TERMINAL,
    EXT_KQK,
    EXT_KRK,
    INTERNAL,
    black_edges,
    legal_mask,
    white_edges,
)
from gnn_chess.endgames.play import Arena, play
from gnn_chess.endgames.tablebase import (
    GOLDEN_MAX_DTM_WHITE_PLIES,
    MODELS,
    read_sidecar,
    statistics,
)
from gnn_chess.gnn import sidecar
from gnn_chess.models import load
from gnn_chess.oracle.board import Move, legal_moves, push
from gnn_chess.oracle.game import CHECKMATE, STALEMATE, position_outcome

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ("KQK", "KRK", "KPK")


def test_symmetries_are_permutations_with_inverses() -> None:
    for t in range(8):
        assert sorted(TRANSFORMS[t]) == list(range(64))
        assert np.array_equal(INVERSE[t][TRANSFORMS[t]], np.arange(64))


def test_uci_keys_sort_like_uci_strings() -> None:
    rng = random.Random(3)
    keys = []
    for _ in range(500):
        origin, target, promo = rng.randrange(64), rng.randrange(64), rng.randrange(5)
        key = int(uci_key(np.asarray(origin), np.asarray(target), promo))
        assert key_squares(key) == (origin, target, promo)
        keys.append(key)
    assert sorted(keys) == sorted(keys, key=key_to_uci)


@pytest.mark.parametrize("material", MATERIALS)
def test_generator_agrees_with_full_oracle(material: str) -> None:
    """Legal move sets and successors equal the full rules oracle on a seeded sample."""
    legal = legal_mask(material)
    w, b = white_edges(material, legal), black_edges(material, legal)
    w_ptr, b_ptr = w.pointers(RAW_SIZE), b.pointers(RAW_SIZE)
    sample = np.random.default_rng(5).choice(np.flatnonzero(legal), 400, replace=False)
    for raw in (int(r) for r in sample):
        position = to_position(material, raw)
        assert from_position(position) == (material, raw)
        edges, ptr = (w, w_ptr) if raw < HALF else (b, b_ptr)
        lo, hi = int(ptr[raw]), int(ptr[raw + 1])
        ours = {key_to_uci(edges.key[j]): j for j in range(lo, hi)}
        assert sorted(ours) == sorted(m.uci() for m in legal_moves(position)), raw
        for uci, j in ours.items():
            after = push(position, Move.from_uci(uci))
            kind = int(edges.kind[j])
            if kind == INTERNAL:
                assert from_position(after) == (material, int(edges.dst[j]))
            elif kind in (EXT_KQK, EXT_KRK):
                assert from_position(after) == (
                    "KQK" if kind == EXT_KQK else "KRK",
                    int(edges.dst[j]),
                )
            else:
                assert kind == DRAW_TERMINAL
                outcome = position_outcome(after)
                assert outcome is not None and outcome.winner is None
        if hi == lo:
            outcome = position_outcome(position)
            assert outcome is not None and outcome.termination in (CHECKMATE, STALEMATE)


def test_illegal_positions_are_excluded() -> None:
    legal = legal_mask("KRK")
    # Kings adjacent (a1, b2) and Black in check with White to move (rook a8 v king h8).
    assert not legal[((0 * 64 + 0) * 64 + 9) * 64 + 40]
    assert not legal[((0 * 64 + 4) * 64 + 63) * 64 + 56]
    assert legal[((1 * 64 + 4) * 64 + 63) * 64 + 56]


@pytest.mark.parametrize("material", MATERIALS)
def test_packaged_tablebases(material: str) -> None:
    spec = load(MODELS[material][0])
    stats = statistics(read_sidecar(material, spec.binding("sidecar_sha256")))
    if material in GOLDEN_MAX_DTM_WHITE_PLIES:
        # Literature: longest mate with White to move is 10 (KQK) and 16 (KRK) moves.
        assert stats["max_dtm_white_plies"] == GOLDEN_MAX_DTM_WHITE_PLIES[material]
        assert stats["white_draws"] == 0
    assert stats["white_wins"] + stats["white_draws"] == stats["white_to_move"]


def test_sidecar_round_trip_and_digest() -> None:
    arrays = {"a": np.arange(10, dtype=np.int16), "b": np.array([[1, 2], [3, 4]], np.uint32)}
    first = sidecar.encode(arrays, {"x": 1})
    assert first == sidecar.encode(arrays, {"x": 1})
    back, meta = sidecar.read(first, sidecar.digest(first))
    assert meta == {"x": 1}
    assert all(np.array_equal(back[k], v) for k, v in arrays.items())
    with pytest.raises(sidecar.SidecarError):
        sidecar.read(first, "0" * 64)
    with pytest.raises(sidecar.SidecarError):
        sidecar.decode(b"not a sidecar")


@pytest.mark.parametrize("material", MATERIALS)
def test_binding_follows_the_document(material: str) -> None:
    spec = load(MODELS[material][0])
    binding = bind_endgame(spec)
    assert binding.defender == "tablebase_optimal"
    assert binding.num_states == int(spec.model_parameters["num_hidden_states"])
    assert binding.C[1] > binding.C[0] > binding.C[2] > binding.C[3]


def test_kqk_agent_mates_in_one() -> None:
    table = _packaged_table("KQK")
    mate_in_one = np.flatnonzero((np.arange(RAW_SIZE) < HALF) & (table.dtm == 1))[:25]
    agent = endgame_agent("KQK")
    w = white_edges("KQK")
    w_ptr = w.pointers(RAW_SIZE)
    for raw in (int(r) for r in mate_in_one):
        origin, target, promo = agent.choose(raw)
        key = int(uci_key(np.asarray(origin), np.asarray(target), promo))
        j = int(w_ptr[raw]) + int(np.flatnonzero(w.key[w_ptr[raw] : w_ptr[raw + 1]] == key)[0])
        position = to_position("KQK", raw)
        outcome = position_outcome(push(position, Move(origin, target, promo)))
        assert outcome is not None and outcome.termination == CHECKMATE
        assert table.dtm[w.dst[j]] == 0


@pytest.mark.parametrize("material", ["KQK", "KRK"])
def test_agent_mates_in_optimal_distance(material: str) -> None:
    tables = {material: _packaged_table(material)}
    arena = Arena.build(tables)
    agents = {material: endgame_agent(material)}
    states = agents[material].transitions.states
    sample = np.random.default_rng(9).choice(states, 30, replace=False)
    rng = random.Random(1)
    for raw in (int(r) for r in sample):
        game = play(arena, agents, material, raw, defender="tablebase_optimal", rng=rng)
        assert game.result == "win"
        assert game.white_moves == (int(tables[material].dtm[raw]) + 1) // 2


def test_kpk_agent_converts_through_promotion() -> None:
    tables = {m: _packaged_table(m) for m in MATERIALS}
    arena = Arena.build(tables)
    agents = {m: endgame_agent(m) for m in MATERIALS}
    states = agents["KPK"].transitions.states
    won = states[tables["KPK"].wdl[states] == 1]
    rng = random.Random(4)
    for raw in (int(r) for r in np.random.default_rng(12).choice(won, 15, replace=False)):
        game = play(arena, agents, "KPK", raw, defender="tablebase_optimal", rng=rng)
        assert game.result == "win" and game.promoted_to in ("KQK", "KRK")


@pytest.mark.slow
def test_rebuilt_tablebases_match_the_committed_sidecars() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "gnn_chess.endgames.build", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.slow
@pytest.mark.parametrize("material", MATERIALS)
def test_terminal_detection_agrees_with_oracle_on_every_terminal(material: str) -> None:
    table = _packaged_table(material)
    terminal = np.flatnonzero(table.legal & (table.white_moves == 0))
    for raw in (int(r) for r in terminal):
        outcome = position_outcome(to_position(material, raw))
        assert outcome is not None
        expected = CHECKMATE if table.wdl[raw] == 1 else STALEMATE
        assert outcome.termination == expected
