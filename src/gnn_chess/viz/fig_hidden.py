"""Figures for the hidden-information families (M9 Kriegspiel, M10 perception)."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure, pyplot

FILES = "abcdefgh"


def kriegspiel_belief(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib import patheffects
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    from gnn_chess.kriegspiel.binding import MODEL, agent_from_model, bind_kriegspiel
    from gnn_chess.kriegspiel.game import DEFENDERS, play, random_start
    from gnn_chess.models import load

    plt = pyplot()
    agent = agent_from_model()
    p_capture = bind_kriegspiel(load(MODEL)).p_capture
    record = play(
        agent,
        random_start(random.Random(2003)),
        DEFENDERS["uniform"],
        p_capture=p_capture,
        seed=3,
        max_white_moves=60,
        keep_beliefs=True,
    )
    turns = np.unique(np.linspace(0, len(record.beliefs) - 1, 6).round().astype(int))
    shown = np.concatenate([record.beliefs[t] for t in turns])
    floor = 10 ** math.floor(math.log10(float(shown[shown > 0].min())))
    # One shared log scale, so a uniform belief over many squares and a belief
    # concentrated on two squares are read on the same key.
    norm = LogNorm(vmin=floor, vmax=1.0)
    cmap = plt.get_cmap(style.PROBABILITY_CMAP)
    fig, axes = style.subplots(1, len(turns), height=1.78, sharey=True)
    image = None
    for k, (ax, turn) in enumerate(zip(np.atleast_1d(axes), turns, strict=False)):
        for square in range(64):
            file, rank = square & 7, square >> 3
            ax.add_patch(
                Rectangle(
                    (file - 0.5, rank - 0.5),
                    1,
                    1,
                    facecolor="#f3f3f0" if (file + rank) % 2 == 0 else "white",
                    linewidth=0,
                    zorder=0,
                )
            )
        belief = record.beliefs[turn].reshape(8, 8)
        image = ax.imshow(
            np.ma.masked_less_equal(belief, 0.0), origin="lower", cmap=cmap, norm=norm, zorder=1
        )
        wk, wr, bk = record.positions[turn]
        for square, glyph in ((wk, "♚"), (wr, "♜")):
            text = ax.text(
                square & 7,
                (square >> 3) - 0.03,
                glyph,
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                family="DejaVu Sans",
                zorder=3,
            )
            text.set_path_effects([patheffects.withStroke(linewidth=0.9, foreground="black")])
        cross = ax.text(
            bk & 7,
            bk >> 3,
            "×",
            ha="center",
            va="center",
            color=style.INK,
            fontsize=9,
            fontweight="bold",
            zorder=3,
        )
        cross.set_path_effects([patheffects.withStroke(linewidth=1.4, foreground="white")])
        support = int((record.beliefs[turn] > 0).sum())
        note = f"move {turn + 1}\n{support} squares"
        if k == len(turns) - 1 and record.result != "checkmate":
            note = f"move {turn + 1} ({record.result})\n{support} squares"
        ax.set_title(note, fontsize=style.LABEL_SIZE, linespacing=1.1)
        ax.set_xticks(range(8), list(FILES), fontsize=style.LABEL_SIZE)
        ax.set_yticks(range(8), [str(r + 1) for r in range(8)], fontsize=style.LABEL_SIZE)
        ax.tick_params(length=0, pad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#999999")
            spine.set_linewidth(0.5)
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(-0.5, 7.5)
    bar = fig.colorbar(image, ax=axes, shrink=0.85, aspect=18, pad=0.015)
    bar.set_label("P(Black king on square)", fontsize=style.LABEL_SIZE)
    bar.ax.tick_params(labelsize=6)
    return [style.save(fig, out, "kriegspiel_belief")]


def perception_curves(results: dict[str, Any], out: Path) -> list[Path]:
    entry = results.get("experiments", {}).get("E9")
    if entry is None:
        from gnn_chess.experiments.e09_perception import run

        data = run(True)
    else:
        data = entry["result"]
    rows = data["rows"]
    noise = [r["noise"] for r in rows]
    fig, (left, right) = style.subplots(1, 2, height=2.15)
    series = (
        ("naive", style.REFERENCE, "o", "--", "naive per-square decoding"),
        ("model", style.AGENT, "s", "-", "exact posterior over legal replies (model)"),
    )
    for ax, key in ((left, "{}_accuracy"), (right, "{}_mean_posterior_true_type")):
        for name, colour, marker, ls, _ in series:
            ax.plot(
                noise,
                [r[key.format(name)] for r in rows],
                marker=marker,
                ls=ls,
                color=colour,
                ms=4,
                mec="white",
                mew=0.5,
            )
        ax.set_xlabel("camera noise (per-square misread probability)")
        ax.set_ylim(0, 1.03)
        ax.set_xlim(-0.01, max(noise) + 0.01)
        style.grid(ax, "y")
    left.set_ylabel("reply identification accuracy")
    right.set_ylabel("final posterior on the true type")
    style.panel(left, "a", "identifying the opponent's reply")
    style.panel(right, "b", "typing the opponent")
    handles = [
        style.handle(colour, label, marker=marker, ls=ls) for _, colour, marker, ls, label in series
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    return [style.save(fig, out, "perception_e9")]


FIGURES = (
    Figure(
        "kriegspiel_belief",
        "Exact belief over the hidden Black king during a seeded blind KRK game (M9).",
        kriegspiel_belief,
    ),
    Figure(
        "perception_e9",
        "Reply identification and opponent typing from noisy board readings (E9, M10).",
        perception_curves,
    ),
)
