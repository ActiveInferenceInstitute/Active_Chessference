"""Cover and graphical abstract (fig_cover): built from the receipt, exact size, deterministic."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnn_chess.viz import fig_cover
from gnn_chess.viz.figures import discover

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "output" / "results.json"
NAMES = ("cover", "ga_models", "ga_agent", "ga_strength")
#: Pixel sizes at 300 dpi: the cover is 7.0 x 5.4 in, each abstract page 7.0 x 7.0 in.
PIXELS = {
    "cover": (2100, 1620),
    "ga_models": (2100, 2100),
    "ga_agent": (2100, 2100),
    "ga_strength": (2100, 2100),
}
FAST = ("cover", "ga_models", "ga_strength")


@pytest.fixture(scope="module")
def receipt() -> dict[str, Any]:
    if not RECEIPT.is_file():
        pytest.skip("output/results.json is not recorded in this checkout")
    data: dict[str, Any] = json.loads(RECEIPT.read_text(encoding="utf-8"))
    return data


def _png_size(path: Path) -> tuple[int, int]:
    """Width and height from the PNG header (IHDR is the first chunk)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def _build_twice(name: str, results: dict[str, Any], tmp_path: Path) -> list[Path]:
    figure = discover()[name]
    digests, files = [], []
    expected = [f"{name}.png"]
    if name == "cover":
        expected.append("cover_receipt.json")
    for run in ("a", "b"):
        out = tmp_path / run
        out.mkdir()
        files = figure.build(results, out)
        assert [f.name for f in files] == expected
        digests.append([hashlib.sha256(f.read_bytes()).hexdigest() for f in files])
    assert digests[0] == digests[1], f"{name} is not byte-deterministic"
    return files


def test_figures_are_registered_with_captions() -> None:
    registry = discover()
    for name in NAMES:
        assert name in registry
        assert registry[name].caption.endswith(".")


def test_pages_without_their_receipt_write_nothing(tmp_path: Path) -> None:
    for name in ("ga_models", "ga_agent", "ga_strength"):
        assert discover()[name].build({}, tmp_path) == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", FAST)
def test_builds_from_the_receipt_deterministically(
    name: str, receipt: dict[str, Any], tmp_path: Path
) -> None:
    path = _build_twice(name, receipt, tmp_path)[0]
    assert _png_size(path) == PIXELS[name]
    assert b"Software" not in path.read_bytes()


def test_cover_receipt_records_the_worked_decision(receipt: dict[str, Any], tmp_path: Path) -> None:
    from gnn_chess.oracle.board import from_fen, legal_moves

    _, path = fig_cover.build_cover(receipt, tmp_path)
    worked = json.loads(path.read_text(encoding="utf-8"))
    position = from_fen(worked["fen_before"])
    assert worked["legal_uci"] == [move.uci() for move in legal_moves(position)]
    assert len(worked["legal_uci"]) == 43
    assert worked["selected"]["san"] == "Qe5"
    assert worked["selected"]["uci"] in worked["legal_uci"]
    assert worked["selected"]["G_nats"] < worked["runner_up"]["G_nats"]
    declared = receipt["experiments"]["M"]["result"]["full_board_declared"]
    assert worked["horizon_plies"] == declared["horizon_plies"] == 2
    assert worked["last_observed_reply"] == "g6"
    assert worked["type_belief_before_reply"]["tactician"] == pytest.approx(0.127, abs=0.0005)
    assert worked["type_belief_after_reply"]["tactician"] == pytest.approx(0.578, abs=0.0005)
    assert worked["outcome_forecast"] == pytest.approx(
        {"win": 0.605, "draw": 0.098, "loss": 0.297}, abs=0.0005
    )


@pytest.mark.slow
def test_agent_page_builds_from_the_receipt_deterministically(
    receipt: dict[str, Any], tmp_path: Path
) -> None:
    (path,) = _build_twice("ga_agent", receipt, tmp_path)
    assert _png_size(path) == PIXELS["ga_agent"]


def test_headline_numbers_are_read_from_the_receipt(
    receipt: dict[str, Any], tmp_path: Path
) -> None:
    """Changing a receipt value changes the strength page: nothing is hard-coded."""
    altered = copy.deepcopy(receipt)
    steps = altered["experiments"]["E13"]["result"]["depth_family"]["steps"]
    steps[0]["gain"] += 100.0
    pages = []
    for label, results in (("recorded", receipt), ("altered", altered)):
        out = tmp_path / label
        out.mkdir()
        (path,) = fig_cover.build_ga_strength(results, out)
        pages.append(path.read_bytes())
    assert pages[0] != pages[1]

    # Alternative text must track the same E13 and E14 records as the plate.
    registry = json.loads((ROOT / "docs/manuscript/figures.json").read_text(encoding="utf-8"))
    alt = next(f["alt_text"] for f in registry["figures"] if f["filename"] == "ga_strength.png")
    gains = receipt["experiments"]["E13"]["result"]["depth_family"]["steps"]
    for step in gains:
        assert f"{step['gain']:+.1f} Elo" in alt
    study = receipt["experiments"]["E14"]["result"]
    for row in study["sensitivity"]:
        assert f"{row['range']:.1f} Elo" in alt
    meta = next(row for row in study["global_frontier"] if row["player"] == "gnn-meta")
    assert f"{meta['elo']:,.1f} Elo" in alt


def test_plan_trace_reproduces_the_planner() -> None:
    """Panel b of the agent page: the traced plan equals the planner's own value."""
    trace = fig_cover.plan_trace()
    example = fig_cover.example()
    assert trace.move_san == "Qe5"  # the declared agent's choice at ply 4 of the seeded game
    total = trace.G
    assert total == pytest.approx(trace.future - trace.information, abs=1e-12)
    assert sum(b.weight for b in trace.branches) == pytest.approx(1.0)
    for branch in trace.branches:
        assert branch.posterior.sum() == pytest.approx(1.0)
        assert sum(q for _, _, q in branch.continuations) == pytest.approx(1.0)
    # The most likely reply under the type mixture is the reply the opponent played.
    assert trace.branches[0].reply_san == example.reply_san
    assert len(trace.ranking) == len(example.decision.evaluations)


@pytest.mark.slow
def test_example_decision_is_a_prefix_of_the_full_game() -> None:
    """The short replay behind the cover is the opening of the plotted 40-ply game."""
    example = fig_cover.example()
    trajectory = fig_cover.example_trajectory()
    observed = np.stack([o.posterior for o in example.observed])
    assert np.array_equal(trajectory[1 : 1 + len(observed)], observed)
