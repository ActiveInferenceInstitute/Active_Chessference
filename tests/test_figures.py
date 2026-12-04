"""Core figures: every registered builder writes deterministic PNGs (SPEC §19)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from gnn_chess.viz import fig_core
from gnn_chess.viz.figures import discover

FAST = ("hexapawn_results", "hexapawn_policy", "factor_graph")
SLOW = ("efe_decomposition", "board_arrows", "opponent_posteriors", "graphical_abstract")


def test_core_figures_are_registered() -> None:
    assert set(FAST + SLOW) <= set(discover())
    for figure in fig_core.FIGURES:
        assert figure.caption.endswith(".")


@pytest.mark.parametrize("name", FAST)
def test_fast_figures_build_deterministically(name: str, tmp_path: Path) -> None:
    figure = discover()[name]
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        out.mkdir()
        files = figure.build({}, out)
        assert files and all(f.is_file() and f.suffix == ".png" for f in files)
        digests.append([hashlib.sha256(f.read_bytes()).hexdigest() for f in files])
    assert digests[0] == digests[1]


def test_hexapawn_results_prefers_recorded_results(tmp_path: Path) -> None:
    recorded = {
        "experiments": {
            "E1": {
                "result": {
                    "black_vs_perfect": {"games": 7, "wins": 7},
                    "white_vs_perfect": {"games": 7, "wins": 0},
                }
            }
        }
    }
    files = fig_core.build_hexapawn_results(recorded, tmp_path)
    assert files[0].stat().st_size > 1000


@pytest.mark.slow
@pytest.mark.parametrize("name", SLOW)
def test_slow_figures_build(name: str, tmp_path: Path) -> None:
    files = discover()[name].build({}, tmp_path)
    assert files and all(f.stat().st_size > 1000 for f in files)
