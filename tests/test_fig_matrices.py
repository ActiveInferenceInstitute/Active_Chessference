"""Matrix heatmaps: every declared tensor of every packaged model is accounted for (SPEC §19)."""

from __future__ import annotations

import hashlib
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

from gnn_chess.models import load, manifest, model_names
from gnn_chess.viz import fig_matrices
from gnn_chess.viz.figures import discover, pyplot

# Random and runtime variables are not model tensors: hidden states, observations,
# actions, the policy, expected free energy and time (by ontology or by GNN name).
RUNTIME_ONTOLOGY = {
    "HiddenState",
    "NextHiddenState",
    "Observation",
    "Action",
    "PolicyVector",
    "ExpectedFreeEnergy",
    "Time",
}
RUNTIME_NAME = re.compile(r"^(?:[sou](?:_[a-z]+\d*|_prime)?|π|pi|G|t)$")


@pytest.fixture(scope="module")
def inventory() -> list[dict[str, str]]:
    return fig_matrices.inventory()


def declared(model: str) -> set[str]:
    spec = load(model)
    return {
        name
        for name in spec.variables
        if spec.ontology.get(name) not in RUNTIME_ONTOLOGY and not RUNTIME_NAME.match(name)
    }


def test_one_registered_figure_per_packaged_model() -> None:
    registered = discover()
    for model in model_names():
        figure = registered[f"matrices_{model}"]
        assert figure.caption.endswith(".")
        assert manifest()["models"][model]["file"] in figure.caption


def test_every_declared_tensor_is_in_the_inventory(inventory: list[dict[str, str]]) -> None:
    for model in model_names():
        spec = load(model)
        rows = [row for row in inventory if row["model"] == model]
        names = [row["tensor"] for row in rows]
        assert len(names) == len(set(names))
        assert set(names) == declared(model)
        # every inline value of the document is a declared tensor that is drawn
        for name in spec.parameters:
            assert name in names
            row = next(r for r in rows if r["tensor"] == name)
            assert row["drawn"] in ("full", "slices"), (model, name)


def test_inventory_rows_are_well_formed(inventory: list[dict[str, str]]) -> None:
    for row in inventory:
        assert row["kind"] in fig_matrices.KINDS
        assert row["drawn"] in fig_matrices.DRAWN
        assert row["file"].startswith(row["figure"]) and row["file"].endswith(".png")
        spec = load(row["model"])
        scalar = row["tensor"] in spec.parameters and spec.tensor(row["tensor"]).size == 1
        # every drawn tensor has lettered panels except printed scalars; others have none
        assert bool(row["panels"]) == (row["drawn"] != "not drawn" and not scalar), row
        if row["drawn"] == "not drawn":
            assert row["note"].startswith("no inline value")
        if row["drawn"] == "at position":
            label = fig_matrices.stated_position().label
            assert row["note"].startswith(f"at position {label} (FEN "), row


def test_probability_tensors_fit_the_fixed_scale(inventory: list[dict[str, str]]) -> None:
    for row in inventory:
        spec = load(row["model"])
        if row["kind"] == "probability" and row["tensor"] in spec.parameters:
            value = spec.tensor(row["tensor"])
            assert float(value.min()) >= 0.0 and float(value.max()) <= 1.0, row


def test_kinds_and_treatments_of_known_tensors(inventory: list[dict[str, str]]) -> None:
    rows = {(row["model"], row["tensor"]): row for row in inventory}
    expected = {
        ("full_board_m5", "A_sq"): ("probability", "full"),
        ("full_board_m5", "C_m70"): ("preference", "full"),
        ("full_board_m5", "W_opp"): ("weight", "full"),
        ("full_board_m5", "beta_opp"): ("other", "full"),
        ("full_board_m5", "B_board"): ("probability", "not drawn"),
        ("hexapawn_m0_black", "B_f0"): ("probability", "slices"),
        ("hierarchical_m8", "B_f1"): ("probability", "slices"),
        ("kriegspiel_krk_m9", "B_f0"): ("probability", "at position"),
        ("kriegspiel_krk_m9", "A_m0"): ("probability", "at position"),
        ("kriegspiel_krk_m9", "A_m2"): ("probability", "full"),
        ("strategic_regime", "B"): ("probability", "slices"),
        ("endgame_kqk_m4", "B_f0"): ("probability", "summary"),
        ("endgame_kqk_m4", "A_m0"): ("probability", "not drawn"),
    }
    for key, (kind, drawn) in expected.items():
        assert (rows[key]["kind"], rows[key]["drawn"]) == (kind, drawn), key
    # the four action slices of Hexapawn's transition tensor are four consecutive panels
    assert re.fullmatch(r"[a-z]–[a-z]", rows[("hexapawn_m0_black", "B_f0")]["panels"])


def test_axes_are_named_from_the_document() -> None:
    spec = load("full_board_m5")
    panels = {
        panel.tensor: panel
        for part in fig_matrices._layout("full_board_m5").parts
        for panel in fig_matrices._panels_of(part)
    }
    values = spec.binding_list("square_values")
    assert panels["A_sq"].rows.labels == values and panels["A_sq"].cols.labels == values
    assert panels["W_opp"].rows.labels == spec.binding_list("opponent_types")
    assert panels["W_opp"].cols.labels == spec.binding_list("features")
    assert panels["C_m69"].cols.labels == spec.binding_list("outcomes")
    assert panels["A_m65"].cols.labels[:4] == ("–", "K", "Q", "KQ")
    # the action-major exemplar is read in its declared b_tensor_order
    strategic = load("strategic_regime")
    first = next(
        panel
        for panel in fig_matrices._panels_of(fig_matrices._layout("strategic_regime").parts[0])
        if panel.tensor == "B"
    )
    assert np.array_equal(first.data, strategic.tensor("B")[0])
    assert first.cols.labels == strategic.binding_list("states")


def test_kriegspiel_tensors_are_drawn_at_the_stated_position(
    inventory: list[dict[str, str]],
) -> None:
    import random

    from gnn_chess.experiments.e08_kriegspiel import SEED_BASE
    from gnn_chess.kriegspiel.game import random_start
    from gnn_chess.kriegspiel.rules import attempts, to_position
    from gnn_chess.oracle.board import to_fen

    # the start of E8's first game, stated by the White pieces and the FEN
    wk, wr, bk = random_start(random.Random(SEED_BASE))
    position = fig_matrices.stated_position()
    assert (position.white_king, position.rook) == (wk, wr)
    assert position.fen == to_fen(to_position(wk, wr, bk))
    assert position.attempts == tuple(a.uci() for a in attempts(wk, wr))
    assert position.label == "Kb8 Rg1"
    rows = {r["tensor"]: r for r in inventory if r["model"] == "kriegspiel_krk_m9"}
    at_position = {name for name, row in rows.items() if row["drawn"] == "at position"}
    assert at_position == set(fig_matrices.POSITION_TENSORS["M9"])
    assert not any(row["drawn"] == "not drawn" for row in rows.values())
    assert sum(bool(row["panels"]) for row in rows.values()) == len(rows) - 1  # p_capture
    panels = [
        panel
        for part in fig_matrices._layout("kriegspiel_krk_m9").parts
        for panel in fig_matrices._panels_of(part)
    ]
    for panel in panels:
        if panel.tensor in at_position:
            assert f"at position {position.label}" in panel.title, panel.title
    # A_m0 is read A[o, s, u]: responses by Black king square, one slice per attempt
    (view,) = fig_matrices.tensor_views(load("kriegspiel_krk_m9"), "A_m0")
    spec = load("kriegspiel_krk_m9")
    assert view.axes[0].labels == spec.binding_list("responses")
    assert view.axes[1].labels[:2] == ("a1", "b1") and len(view.axes[1].labels) == 64
    assert view.axes[2].labels == position.attempts
    assert len(fig_matrices.tensor_views(spec, "B_white")) == 2


def test_views_carry_the_inline_values_and_named_axes() -> None:
    for model in model_names():
        spec = load(model)
        for name in fig_matrices.declared_tensors(spec):
            views = fig_matrices.tensor_views(spec, name)
            drawn, _ = fig_matrices.treatment(spec, name)
            assert bool(views) == (drawn in ("full", "slices", "at position")), (model, name)
            for view in views:
                assert view.scale in ("probability", "diverging", "magnitude")
                assert [len(axis.labels) for axis in view.axes] == list(view.value.shape)
            if name in spec.parameters:
                assert np.array_equal(views[0].value, fig_matrices.canonical(spec, name))
        summaries = fig_matrices.endgame_summaries(spec)
        assert bool(summaries) == ("sidecar" in spec.bindings), model
        for view in summaries:
            assert view.tensor == "B_f0"
            assert "summary" in (view.heading or view.detail)


def test_every_layout_fits_the_page() -> None:
    for model in model_names():
        layout = fig_matrices._layout(model)
        for part in layout.parts:
            assert fig_matrices._height(part) <= fig_matrices.MAX_HEIGHT
            assert all(row.width <= fig_matrices.WIDTH + 1e-9 for row in part)


def test_hierarchical_slice_headings_fit_between_panels() -> None:
    layout = fig_matrices._layout("hierarchical_m8")
    (rows,) = layout.parts
    height = fig_matrices._height(rows)
    plt = pyplot()
    fig = plt.figure(figsize=(fig_matrices.WIDTH, height))
    top = height - fig_matrices._HEADER
    letters = {id(panel): letter for _, panel, letter in layout.lettered()}
    title_rows = []
    try:
        for row in rows:
            titles = []
            x = 0.0
            for item in row.items:
                width, _ = item.size()
                if isinstance(item, fig_matrices._Panel):
                    titles.append(
                        fig_matrices._draw_panel(fig, item, letters[id(item)], x, top, width)
                    )
                x += width
            title_rows.append(titles)
            top -= row.height
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for titles in title_rows:
            for left, right in itertools.pairwise(titles):
                assert left.get_window_extent(renderer).x1 < right.get_window_extent(renderer).x0, (
                    left.get_text(),
                    right.get_text(),
                )
    finally:
        plt.close(fig)


def test_small_figure_builds_deterministically(tmp_path: Path) -> None:
    figure = discover()["matrices_strategic_regime"]
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        out.mkdir()
        files = figure.build({}, out)
        assert [f.name for f in files] == ["matrices_strategic_regime.png"]
        assert files[0].stat().st_size > 10_000
        digests.append(hashlib.sha256(files[0].read_bytes()).hexdigest())
    assert digests[0] == digests[1]


@pytest.mark.slow
def test_every_matrix_figure_builds(tmp_path: Path) -> None:
    for model in model_names():
        files = fig_matrices.build_matrices(model, tmp_path)
        assert [f.name for f in files] == fig_matrices._layout(model).files()
        assert all(f.stat().st_size > 10_000 for f in files)
