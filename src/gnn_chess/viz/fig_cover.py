"""Cover, graphical abstract, and rating-study evidence plate.

Four registered figures share the house style (:mod:`gnn_chess.viz.style`):
its colour-blind-safe semantic palette, DejaVu Sans for a 7 in text
width, bold panel letters, and the board encoding of ``board_arrows`` (the
five lowest-G candidates as ranked arrows with numbered badges, the chosen
move in the accent colour).

* ``cover`` (7.0 x 5.4 in): the observed rule state, search, and forecast
  for one seeded decision, with a receipt of the displayed inputs.
* ``ga_models`` (7.0 x 7.0 in): how chess becomes a family of GNN documents.
* ``ga_agent`` (7.0 x 7.0 in): how the agent decides, at the cover's position.
* ``ga_strength`` (7.0 x 7.0 in): what planning costs and what it buys.

Every number drawn is read from ``output/results.json`` or computed from the
packaged models and the planner at build time; a page whose receipt entries
are missing writes no file. The images keep their exact size (no tight
bounding box) because the manuscript places them at fixed proportions.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure, pyplot

# ------------------------------------------------------------------- tokens

INK = style.INK
MUTED = "#555555"
FAINT = style.GREY
RULE = style.LIGHT_GREY
PANEL = "#F4F4F4"  # tiles and cards
PAPER = "#FFFFFF"
CHOSEN = style.ACCENT  # the chosen move, and only the chosen move
AGENT = style.AGENT
COST_OUT = style.COST  # expected cost of the outcome preference
COST_EVAL = style.tint(style.COST, 0.45)  # expected cost of the evaluation preference
INFO = style.EPISTEMIC  # information gain about the opponent's type
CONT = style.FUTURE  # the plan's continuation
NEUTRAL_SQ = ("#E4E4E4", "#F6F6F6")  # a checkerboard for quantities over squares
BOARD_RIM = "#494949"
MONO = "DejaVu Sans Mono"
DPI = 300
COVER_SIZE = (style.FULL_WIDTH, 5.4)
PAGE = style.FULL_WIDTH  # the abstract pages are square: 7.0 x 7.0 in

#: The cover and the worked example: the seeded game against the tactician that
#: the opponent-posterior figure also plays (``TypedOpponent(seed=100)``), at the
#: agent's third decision (ply 4), where its belief over types is still mixed.
EXAMPLE_TYPE = "tactician"
EXAMPLE_SEED = 100
EXAMPLE_PLY = 4
EXAMPLE_PLIES = 40
TRACE_HORIZON, TRACE_BEAM = 3, 2  # the strongest cell of the E14 grid (gnn-h3-b2)
KRK_SQUARES = (2 * 8 + 2, 3 * 8 + 3)  # the KRK motif: White king c3, rook d4
PERCEPTION_SEED = 10


def _save(fig: Any, out: Path, name: str) -> Path:
    """Write ``name.png`` at its exact size (no tight box) without a software stamp."""
    from matplotlib.transforms import Bbox

    path = out / f"{name}.png"
    width, height = fig.get_size_inches()
    fig.savefig(
        path,
        dpi=DPI,
        metadata=style.PNG_METADATA,
        facecolor=PAPER,
        bbox_inches=Bbox.from_bounds(0, 0, width, height),
    )
    pyplot().close(fig)
    return path


def _experiment(results: dict[str, Any], key: str) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get(key)
    return dict(entry["result"]) if isinstance(entry, dict) and "result" in entry else None


def _thousands(value: float) -> str:
    return f"{value:,.0f}"


def _minus(text: str) -> str:
    return text.replace("-", "−")


# ------------------------------------------------------- the worked decision


@dataclasses.dataclass(frozen=True)
class Example:
    """One recorded decision of the declared full-board agent in a seeded game."""

    type_names: tuple[str, ...]
    true_type: str
    position: Any
    decision: Any
    observed: tuple[Any, ...]  # the opponent observations up to the reply
    previous_reply_san: str  # the observation that precedes this decision
    reply_san: str  # the opponent's reply to the chosen move
    c_out: np.ndarray
    horizon_plies: int
    model_sha256: str


def _replay(plies: int) -> Any:
    """The declared agent after the seeded game against ``EXAMPLE_TYPE`` (``plies`` long)."""
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.play.agents import TypedOpponent
    from gnn_chess.play.match import play_game

    agent = GNNChessAgent.from_model()
    k = agent.type_names.index(EXAMPLE_TYPE)
    play_game(agent, TypedOpponent(agent.params.types, k, seed=EXAMPLE_SEED), max_plies=plies)
    return agent


@cache
def example() -> Example:
    """The decision at ``EXAMPLE_PLY`` and the reply to it.

    Agent and opponent are deterministic and seeded, so the game's first
    ``EXAMPLE_PLY + 2`` plies are a prefix of the full game of
    :func:`example_trajectory` (``tests/test_fig_cover.py`` checks this).
    """
    from gnn_chess.oracle.board import from_fen, push
    from gnn_chess.oracle.notation import san

    agent = _replay(EXAMPLE_PLY + 2)
    decision = next(d for d in agent.decisions if d.ply == EXAMPLE_PLY)
    reply = next(o for o in agent.observations if o.ply == EXAMPLE_PLY + 1)
    previous_reply = next(o for o in agent.observations if o.ply == EXAMPLE_PLY - 1)
    previous_decision = next(d for d in agent.decisions if d.ply == EXAMPLE_PLY - 2)
    previous_reply_position = push(from_fen(previous_decision.fen_before), previous_decision.move)
    position = from_fen(decision.fen_before)
    return Example(
        type_names=agent.type_names,
        true_type=EXAMPLE_TYPE,
        position=position,
        decision=decision,
        observed=tuple(agent.observations),
        previous_reply_san=san(previous_reply_position, previous_reply.move),
        reply_san=san(push(position, decision.move), reply.move),
        c_out=np.asarray(agent.params.C_out, dtype=float),
        horizon_plies=agent.params.horizon_plies,
        model_sha256=agent.spec_sha256,
    )


@cache
def example_trajectory() -> np.ndarray:
    """Type posterior after 0, 1, 2, ... opponent moves over the full seeded game."""
    agent = _replay(EXAMPLE_PLIES)
    return np.stack([agent.params.D_type] + [o.posterior for o in agent.observations])


@dataclasses.dataclass(frozen=True)
class Branch:
    reply_san: str
    weight: float  # renormalised over the reply beam
    probability: float  # under the type mixture, before renormalising
    posterior: np.ndarray
    continuations: tuple[tuple[str, float, float], ...]  # (SAN, G, Q)


@dataclasses.dataclass(frozen=True)
class Trace:
    move_san: str
    information: float
    future: float
    G: float
    branches: tuple[Branch, ...]
    ranking: tuple[tuple[str, float], ...]  # the whole root ranking at this horizon


@cache
def plan_trace() -> Trace:
    """The declared choice at the example position, traced through a horizon-3 plan.

    The trace re-walks the planner's recursion with the planner's own methods
    and checks that it reproduces the planner's information gain and
    continuation value, so every number drawn is the planner's.
    """
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.aif.efe import bayes_update, mutual_information, softmax
    from gnn_chess.aif.planner import Planner
    from gnn_chess.encode.features import features
    from gnn_chess.oracle.board import legal_moves, push
    from gnn_chess.oracle.notation import san

    ex = example()
    position, decision = ex.position, ex.decision
    params = dataclasses.replace(
        GNNChessAgent.from_model().params,
        horizon_plies=TRACE_HORIZON,
        beam_width=TRACE_BEAM,
        reply_beam=TRACE_BEAM,
    )
    planner = Planner(params)
    belief = decision.belief
    ranked = planner.evaluate(position, belief)
    root = next(e for e in ranked if e.move == decision.move)
    agent = position.turn
    after = push(position, decision.move)
    replies = legal_moves(after)
    feats = np.stack([features(push(after, r)) for r in replies])
    lik = params.types.likelihood(feats, after.turn)
    mixture = belief @ lik
    order = np.argsort(-mixture, kind="stable")[: params.reply_beam]
    weights = mixture[order] / mixture[order].sum()
    branches, future = [], 0.0
    for w, i in zip(weights, order, strict=True):
        posterior = bayes_update(belief, lik[:, i])
        child = push(after, replies[i])
        moves = planner._ranked(child, legal_moves(child), agent)[: params.beam_width]
        evals = [planner._g_agent(child, m, posterior, 1, agent, None) for m in moves]
        g = np.array([e.G for e in evals])
        q = softmax(-params.gamma * g)
        future += float(w) * float(q @ g)
        branches.append(
            Branch(
                reply_san=san(after, replies[i]),
                weight=float(w),
                probability=float(mixture[i]),
                posterior=posterior,
                continuations=tuple(
                    (san(child, m), float(gi), float(qi))
                    for m, gi, qi in zip(moves, g, q, strict=True)
                ),
            )
        )
    information = mutual_information(belief, lik)
    if not (
        math.isclose(future, root.efe.future, abs_tol=1e-9)
        and math.isclose(information, root.efe.epistemic, abs_tol=1e-12)
    ):
        raise RuntimeError("the plan trace does not reproduce the planner's value")
    return Trace(
        move_san=san(position, decision.move),
        information=information,
        future=future,
        G=root.G,
        branches=tuple(branches),
        ranking=tuple((san(position, e.move), e.G) for e in ranked),
    )


@cache
def krk_motif() -> tuple[np.ndarray, int, int]:
    """KRK distance to mate (plies) over every Black-king square, read from the sidecar."""
    from gnn_chess.endgames.geometry import raw_index
    from gnn_chess.endgames.tablebase import MODELS, read_sidecar, table_from_arrays
    from gnn_chess.models import load

    spec = load(MODELS["KRK"][0])
    table = table_from_arrays("KRK", read_sidecar("KRK", spec.binding("sidecar_sha256")))
    wk, wr = KRK_SQUARES
    index = raw_index(0, wk, np.arange(64), wr)
    won = table.legal[index] & (table.wdl[index] == 1)
    return np.where(won, table.dtm[index].astype(float), np.nan), wk, wr


@cache
def kriegspiel_snapshot() -> tuple[np.ndarray, int, int, int]:
    """Belief over the hidden Black king in the seeded blind KR vs K game of M9's figure.

    The turn shown is the first whose support is at most a third of the first turn's.
    """
    import random

    from gnn_chess.kriegspiel.binding import MODEL, agent_from_model, bind_kriegspiel
    from gnn_chess.kriegspiel.game import DEFENDERS, play, random_start
    from gnn_chess.models import load

    record = play(
        agent_from_model(),
        random_start(random.Random(2003)),
        DEFENDERS["uniform"],
        p_capture=bind_kriegspiel(load(MODEL)).p_capture,
        seed=3,
        max_white_moves=60,
        keep_beliefs=True,
    )
    first = int((record.beliefs[0] > 0).sum())
    turn = next(i for i, b in enumerate(record.beliefs) if 3 * int((b > 0).sum()) <= first)
    wk, wr, bk = record.positions[turn]
    return np.asarray(record.beliefs[turn]), int(wk), int(wr), int(bk)


# ------------------------------------------------------------ drawing kit


def _canvas(width: float, height: float) -> tuple[Any, Any]:
    """A figure whose root axes measure inches from the lower-left corner."""
    fig = pyplot().figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    return fig, ax


def _inset(fig: Any, x: float, y: float, w: float, h: float) -> Any:
    """Axes placed in figure inches."""
    width, height = fig.get_size_inches()
    return fig.add_axes((x / width, y / height, w / width, h / height))


def _text_width(fig: Any, artist: Any) -> float:
    bbox = artist.get_window_extent(renderer=fig.canvas.get_renderer())
    return float(bbox.width) / float(fig.dpi)


def _panel(fig: Any, ax: Any, x: float, y: float, letter: str, title: str, note: str = "") -> None:
    """A panel heading in the house manner: bold letter, title, then a muted note."""
    ax.text(x, y, letter, fontsize=8.5, fontweight="bold", color=INK, va="baseline")
    t = ax.text(x + 0.17, y, title, fontsize=8, color=INK, va="baseline")
    if note:
        ax.text(
            x + 0.17 + _text_width(fig, t) + 0.08, y, note, fontsize=7, color=MUTED, va="baseline"
        )


def _box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = PANEL,
    ec: str = "none",
    lw: float = 0.0,
    z: float = 1,
) -> None:
    from matplotlib.patches import FancyBboxPatch

    style_ = "round,pad=0,rounding_size=0.05"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style_, fc=fc, ec=ec, lw=lw, zorder=z))


def _lines(
    ax: Any,
    x: float,
    top: float,
    lines: Sequence[str],
    *,
    step: float = 0.135,
    size: float = 7.0,
    colour: str = MUTED,
    family: str = "DejaVu Sans",
    z: float = 3,
) -> None:
    for k, line in enumerate(lines):
        ax.text(
            x, top - k * step, line, fontsize=size, color=colour, va="top", family=family, zorder=z
        )


def _wrap(text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split(" "):
        trial = f"{line} {word}".strip()
        if len(trial) > width and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return [*lines, line]


def _badge(ax: Any, x: float, y: float, rank: int, colour: str, *, size: float = 6.5) -> None:
    """The numbered rank badge of ``fig_core.draw_board`` (1 = the chosen move)."""
    ax.text(
        x,
        y,
        str(rank),
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold",
        color=INK if rank == 1 else PAPER,
        zorder=9,
        bbox={
            "boxstyle": "circle,pad=0.18",
            "facecolor": colour,
            "edgecolor": PAPER,
            "linewidth": 0.6,
        },
    )


def _glyph(char: str) -> Any:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    return TextPath((0, 0), char, size=1.0, prop=FontProperties(family="DejaVu Sans"))


def _piece(
    ax: Any,
    code: int,
    x: float,
    y: float,
    size: float,
    *,
    z: float = 6,
    base: bool = False,
    height: float | None = None,
) -> None:
    """Piece ``code`` (1-6 White, 7-12 Black) as a filled outline glyph.

    ``size`` scales the font em; ``height``, when given, sets the glyph's own
    drawn height instead. ``base`` anchors the glyph's foot at ``y``.
    """
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D

    path = _glyph("♟♞♝♜♛♚"[(code - 1) % 6])
    ext = path.get_extents()
    scale = size if height is None else height / (ext.y1 - ext.y0)
    dy = -ext.y0 if base else -(ext.y0 + ext.y1) / 2
    transform = Affine2D().translate(-(ext.x0 + ext.x1) / 2, dy).scale(scale).translate(x, y)
    white = code <= 6
    ax.add_patch(
        PathPatch(
            transform.transform_path(path),
            facecolor="#FFFFFF" if white else "#1E1E1E",
            edgecolor="#1E1E1E",
            linewidth=0.55 if white else 0.3,
            zorder=z,
            joinstyle="round",
        )
    )


def flat_board(
    ax: Any,
    board: Sequence[int],
    *,
    files: int = 8,
    ranks: int = 8,
    x0: float = 0.0,
    y0: float = 0.0,
    square: float = 1.0,
    shade: Sequence[float] | None = None,
    shade_cmap: str = style.PROBABILITY_CMAP,
    pieces: bool = True,
    squares: tuple[str, str] = (style.BOARD_DARK, style.BOARD_LIGHT),
    z: float = 2,
) -> None:
    """A top-down board; ``board`` holds codes from a1 (row-major); ``shade`` in [0, 1]."""
    from matplotlib.patches import Rectangle

    cmap = pyplot().get_cmap(shade_cmap)
    for sq in range(files * ranks):
        f, r = sq % files, sq // files
        colour: Any = squares[(f + r) % 2]
        if shade is not None and shade[sq] > 0:
            colour = cmap(0.2 + 0.8 * float(min(shade[sq], 1.0)))
        x, y = x0 + f * square, y0 + r * square
        ax.add_patch(Rectangle((x, y), square, square, facecolor=colour, lw=0, zorder=z))
        if pieces and board[sq]:
            _piece(ax, board[sq], x + square / 2, y + square / 2, square * 0.8, z=z + 1)
    ax.add_patch(
        Rectangle(
            (x0, y0),
            files * square,
            ranks * square,
            facecolor="none",
            edgecolor=BOARD_RIM,
            linewidth=0.6,
            zorder=z + 0.5,
        )
    )


def _arrow_polygon(
    start: tuple[float, float], end: tuple[float, float], width: float, head: float
) -> list[tuple[float, float]]:
    """An arrow outline in board coordinates (shaft ``width``, head length ``head``)."""
    (x1, y1), (x2, y2) = start, end
    length = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    nx, ny = -uy, ux
    sx, sy = x1 + ux * 0.28, y1 + uy * 0.28
    tx, ty = x2 - ux * 0.12, y2 - uy * 0.12
    bx, by = tx - ux * head, ty - uy * head
    w, hw = width / 2, width * 1.1
    return [
        (sx + nx * w, sy + ny * w),
        (bx + nx * w, by + ny * w),
        (bx + nx * hw, by + ny * hw),
        (tx, ty),
        (bx - nx * hw, by - ny * hw),
        (bx - nx * w, by - ny * w),
        (sx - nx * w, sy - ny * w),
    ]


def _segment_distance(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
    (px, py), (ax_, ay), (bx, by) = p, a, b
    dx, dy = bx - ax_, by - ay
    t = max(0.0, min(1.0, ((px - ax_) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax_ - t * dx, py - ay - t * dy)


def candidate_arrows(
    ax: Any,
    moves: Sequence[Any],
    palette: Sequence[str],
    *,
    project: Callable[[float, float], tuple[float, float]] = lambda x, y: (x, y),
    widths: tuple[float, float] = (0.26, 0.17),
    heads: tuple[float, float] = (0.42, 0.34),
    gap: float = 0.34,
    badge_size: float = 6.3,
    z: float = 5.0,
) -> None:
    """Ranked candidate moves as arrows with numbered badges (1 = the chosen move).

    Geometry is in board coordinates (squares 0..8) and drawn through
    ``project`` (the identity for a flat board). Moves that leave one square
    along one line are offset by ``gap`` (the chosen move keeps the centre line), so
    collinear candidates never overlap; each badge sits at the first point
    along its arrow that keeps clear of every other arrow and badge. Colours
    follow ``fig_core.ranked_colours`` and the outline is white, as in
    ``draw_board``.
    """
    from matplotlib.patches import Polygon

    geometry = []
    for m in moves:
        start = ((m.from_square & 7) + 0.5, (m.from_square >> 3) + 0.5)
        end = ((m.to_square & 7) + 0.5, (m.to_square >> 3) + 0.5)
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        u = ((end[0] - start[0]) / length, (end[1] - start[1]) / length)
        geometry.append((start, end, length, u))
    groups: dict[tuple[int, float, float], list[int]] = {}
    for i, (m, (_, _, _, u)) in enumerate(zip(moves, geometry, strict=True)):
        groups.setdefault((m.from_square, round(u[0], 6), round(u[1], 6)), []).append(i)
    slot = dict.fromkeys(range(len(moves)), 0.0)
    for members in groups.values():
        odd = (0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0)
        even = (0.5, -0.5, 1.5, -1.5, 2.5, -2.5)
        for k, i in enumerate(members):
            slot[i] = (odd if len(members) % 2 else even)[k]
    lines = []
    for i, (start, end, _, u) in enumerate(geometry):
        n = (-u[1] * slot[i] * gap, u[0] * slot[i] * gap)
        lines.append(((start[0] + n[0], start[1] + n[1]), (end[0] + n[0], end[1] + n[1])))
    order = sorted(range(len(moves)), key=lambda i: (-geometry[i][2], -i))
    for layer, i in enumerate(order):
        (a, b), rank0 = lines[i], i == 0
        outline = _arrow_polygon(a, b, widths[0 if rank0 else 1], heads[0 if rank0 else 1])
        ax.add_patch(
            Polygon(
                [project(x, y) for x, y in outline],
                closed=True,
                fc=palette[i],
                ec=PAPER,
                lw=0.6,
                zorder=z + 0.01 * layer,
            )
        )
    # Each drawn shaft starts 0.28 of a square along its line (see ``_arrow_polygon``).
    shafts = [
        ((a[0] + 0.28 * (b[0] - a[0]) / g[2], a[1] + 0.28 * (b[1] - a[1]) / g[2]), b)
        for (a, b), g in zip(lines, geometry, strict=True)
    ]
    placed: list[tuple[float, float]] = []
    for i, (a, b) in enumerate(lines):
        best, best_score = None, -1.0
        for t in (0.7, 0.58, 0.82, 0.46, 0.34, 0.9):
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            arrows = [_segment_distance(p, *shafts[j]) for j in range(len(lines)) if j != i]
            badges = [math.hypot(p[0] - q[0], p[1] - q[1]) for q in placed]
            score = min([d / 0.3 for d in arrows] + [d / 0.5 for d in badges], default=9.0)
            if score >= 1.0:
                best = p
                break
            if score > best_score:
                best, best_score = p, score
        assert best is not None
        placed.append(best)
        _badge(ax, *project(*best), i + 1, palette[i], size=badge_size)


# ------------------------------------------------------------------- the cover


def build_cover(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.patches import Circle, Polygon, Rectangle

    from gnn_chess.aif.planner import OUTCOME_NAMES
    from gnn_chess.oracle.board import WHITE, legal_moves
    from gnn_chess.oracle.notation import san

    ex = example()
    position, decision = ex.position, ex.decision
    legal = legal_moves(position)
    chosen = decision.chosen()
    runner_up = decision.evaluations[1]
    runner_up_san = san(position, runner_up.move, legal=legal)
    observed = [observation for observation in ex.observed if observation.ply < decision.ply]
    type_index = ex.type_names.index(ex.true_type)
    before, after = observed[-2].posterior[type_index], decision.belief[type_index]
    outcomes = dict(zip(OUTCOME_NAMES, map(float, chosen.outcome), strict=True))
    side = "White" if position.turn == WHITE else "Black"
    _, _, castling, en_passant, _, _ = decision.fen_before.split()

    fig, ax = _canvas(*COVER_SIZE)
    ax.add_patch(Rectangle((0.10, 0.10), 6.8, 5.2, fc="#FFFFFF", ec="#BFBFBF", lw=0.75))
    x0, y0, square = 0.35, 1.62, 0.41
    ax.text(x0, 4.99, "Observed position", fontsize=15, weight="bold", color=INK)
    flat_board(
        ax,
        position.board,
        x0=x0,
        y0=y0,
        square=square,
        squares=("#B9B9B9", "#FFFFFF"),
    )
    for i, file in enumerate("abcdefgh"):
        ax.text(x0 + (i + 0.5) * square, y0 - 0.10, file, ha="center", fontsize=8, color=MUTED)
        ax.text(
            x0 + 8 * square + 0.06,
            y0 + (i + 0.5) * square,
            str(i + 1),
            va="center",
            fontsize=8,
            color=MUTED,
        )
    move = decision.move
    start = ((move.from_square & 7) + 0.5, (move.from_square >> 3) + 0.5)
    end = ((move.to_square & 7) + 0.5, (move.to_square >> 3) + 0.5)
    ax.add_patch(
        Circle(
            (x0 + end[0] * square, y0 + end[1] * square),
            0.35 * square,
            fc="none",
            ec=CHOSEN,
            lw=1.8,
            zorder=4,
        )
    )
    ax.add_patch(
        Polygon(
            [(x0 + x * square, y0 + y * square) for x, y in _arrow_polygon(start, end, 0.23, 0.48)],
            fc=CHOSEN,
            ec=PAPER,
            lw=0.85,
            zorder=5,
        )
    )
    ax.text(
        x0,
        1.24,
        f"{side} to move  ·  move {position.fullmove_number}",
        fontsize=10.5,
        weight="bold",
        color=INK,
    )
    ax.text(x0, 0.99, f"Castling rights {castling}", fontsize=9, color=MUTED)
    ep_text = "No en passant target" if en_passant == "-" else f"En passant target {en_passant}"
    ax.text(
        x0, 0.77, f"{ep_text}  ·  halfmove clock {position.halfmove_clock}", fontsize=9, color=MUTED
    )

    left, right = 4.05, 6.68
    ax.text(left, 4.99, f"{len(legal)} legal candidates", fontsize=15, weight="bold", color=INK)
    ax.text(left, 4.74, "Generated by the rules oracle", fontsize=9, color=MUTED)
    ax.hlines((4.54, 3.24, 2.13), left, right, colors="#CCCCCC", linewidth=0.75)
    ax.text(left, 4.29, f"{ex.horizon_plies}-ply look-ahead", fontsize=13, weight="bold", color=INK)
    ax.text(left, 4.07, "G = mean cost − type information", fontsize=9, color=MUTED)
    ax.text(left, 3.90, "Average over predicted legal replies", fontsize=9, color=MUTED)
    ax.text(
        left,
        3.70,
        f"Observed …{ex.previous_reply_san} updates opponent belief",
        fontsize=8.5,
        color=MUTED,
    )
    ax.text(
        left,
        3.47,
        f"{ex.true_type.capitalize()}  {before:.3f} → {after:.3f}",
        fontsize=11,
        weight="bold",
        color=INFO,
    )
    ax.text(left, 2.72, decision.san, fontsize=26, weight="bold", color=INK)
    gap = runner_up.G - chosen.G
    ax.text(
        left + 0.91,
        2.82,
        f"Lead  {gap:.3f} nats",
        fontsize=10.5,
        weight="bold",
        color=CHOSEN,
    )
    ax.text(left + 0.91, 2.59, f"Lowest G  {chosen.G:.3f} nats", fontsize=9, color=MUTED)
    ax.text(
        left + 0.91, 2.37, f"Next {runner_up_san}  {runner_up.G:.3f} nats", fontsize=9, color=MUTED
    )
    ax.text(left, 1.90, "Forecast for the selected move", fontsize=11, weight="bold", color=INK)
    ax.text(left, 1.68, f"Model heuristic for {side}, uncalibrated", fontsize=8.5, color=MUTED)
    for i, label in enumerate(reversed(OUTCOME_NAMES)):
        y, probability = 1.46 - i * 0.25, outcomes[label]
        ax.text(left, y, label.capitalize(), va="center", fontsize=9, color=INK)
        ax.add_patch(Rectangle((4.65, y - 0.042), 1.45, 0.084, fc="#DBDBDB", ec="none"))
        ax.add_patch(
            Rectangle((4.65, y - 0.042), 1.45 * probability, 0.084, fc=COST_OUT, ec="none")
        )
        ax.text(right, y, f"{probability:.3f}", ha="right", va="center", fontsize=9, color=INK)
    ax.hlines(0.60, x0, right, colors="#CCCCCC", linewidth=0.75)
    ax.text(
        x0,
        0.37,
        f"Seeded E5 replay  ·  synthetic {ex.true_type}, seed {EXAMPLE_SEED}"
        f"  ·  ply {decision.ply}",
        fontsize=8.5,
        color=MUTED,
    )

    receipt = out / "cover_receipt.json"
    data = {
        "schema": "chessference-cover-worked-decision/v1",
        "source": "Deterministic replay of the E5 worked-example opening",
        "model_sha256": ex.model_sha256,
        "opponent_type": ex.true_type,
        "seed": EXAMPLE_SEED,
        "ply": decision.ply,
        "fen_before": decision.fen_before,
        "legal_uci": [legal_move.uci() for legal_move in legal],
        "horizon_plies": ex.horizon_plies,
        "last_observed_reply": ex.previous_reply_san,
        "type_belief_before_reply": dict(
            zip(ex.type_names, observed[-2].posterior.tolist(), strict=True)
        ),
        "type_belief_after_reply": dict(zip(ex.type_names, decision.belief.tolist(), strict=True)),
        "selected": {"san": decision.san, "uci": move.uci(), "G_nats": chosen.G},
        "runner_up": {"san": runner_up_san, "uci": runner_up.move.uci(), "G_nats": runner_up.G},
        "outcome_forecast": outcomes,
        "outcome_scope": (
            f"Model heuristic from {side}'s side under the updated opponent-type belief"
        ),
    }
    receipt.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return [_save(fig, out, "cover"), receipt]


# ------------------------------------------------------- page 1: the family


def _family_thumbnails() -> dict[str, Callable[[Any, float, float, float], None]]:
    """Real views for the family cards, keyed by family code."""
    import random

    from gnn_chess.models import load
    from gnn_chess.oracle.board import starting_position
    from gnn_chess.perception.binding import bind_perception
    from gnn_chess.perception.camera import observe
    from gnn_chess.variants import hexapawn as hx
    from gnn_chess.variants.minichess import start as mini_start

    def hexapawn(ax: Any, x: float, y: float, s: float) -> None:
        board = [
            1 if c == hx.WHITE_PAWN else 7 if c == hx.BLACK_PAWN else 0 for c in hx.START.board
        ]
        flat_board(ax, board, files=3, ranks=3, x0=x, y0=y, square=s / 3)

    def endgame(ax: Any, x: float, y: float, s: float) -> None:
        dtm, wk, wr = krk_motif()
        board = [0] * 64
        # The motif's White pieces, and the Black king on its longest-resisting square.
        board[wk], board[wr], board[int(np.nanargmax(dtm))] = 6, 4, 12
        flat_board(ax, board, x0=x, y0=y, square=s / 8)

    def minichess(ax: Any, x: float, y: float, s: float) -> None:
        flat_board(ax, mini_start().board, files=5, ranks=5, x0=x, y0=y, square=s / 5)

    def full(ax: Any, x: float, y: float, s: float) -> None:
        flat_board(ax, starting_position().board, x0=x, y0=y, square=s / 8)

    def kriegspiel(ax: Any, x: float, y: float, s: float) -> None:
        from matplotlib.patches import Circle

        belief, wk, wr, bk = kriegspiel_snapshot()
        board = [0] * 64
        board[wk], board[wr] = 6, 4
        flat_board(
            ax, board, x0=x, y0=y, square=s / 8, shade=belief / belief.max(), squares=NEUTRAL_SQ
        )
        c = s / 8
        ring = (x + ((bk & 7) + 0.5) * c, y + ((bk >> 3) + 0.5) * c)
        ax.add_patch(Circle(ring, c * 0.34, fc="none", ec=INK, lw=0.8, zorder=4.5))

    def perception(ax: Any, x: float, y: float, s: float) -> None:
        from matplotlib.patches import Rectangle

        a_sq = bind_perception(load("perception_m10")).A_sq
        true = starting_position().board
        read = observe(true, a_sq, random.Random(PERCEPTION_SEED))
        flat_board(ax, read, x0=x, y0=y, square=s / 8)
        c = s / 8
        for sq in range(64):
            if read[sq] != true[sq]:
                corner = (x + (sq & 7) * c, y + (sq >> 3) * c)
                ax.add_patch(Rectangle(corner, c, c, fc="none", ec=INK, lw=1.0, zorder=4.5))

    def uncertainty(ax: Any, x: float, y: float, s: float) -> None:
        from matplotlib.patches import Rectangle

        prior = load("eval_uncertainty_m7").tensor("D_f0").ravel()
        ax.add_patch(Rectangle((x, y), s, s, fc=PANEL, ec=RULE, lw=0.5, zorder=2))
        w = s / len(prior)
        belief_ink = pyplot().get_cmap(style.PROBABILITY_CMAP)(0.7)
        for i, p in enumerate(prior):
            ax.add_patch(
                Rectangle(
                    (x + w * (i + 0.18), y + 0.22 * s),
                    w * 0.64,
                    0.7 * s * p / prior.max(),
                    fc=belief_ink,
                    ec="none",
                    zorder=3,
                )
            )
            ax.text(
                x + w * (i + 0.5),
                y + 0.04 * s,
                ("1", "2", "3", "4+")[min(i, 3)],
                ha="center",
                va="bottom",
                fontsize=6,
                color=MUTED,
                zorder=3,
            )

    return {
        "M0": hexapawn,
        "M2-M4": endgame,
        "M1": minichess,
        "M5+M6": full,
        "M9": kriegspiel,
        "M10": perception,
        "M7": uncertainty,
    }


def _cardinality(name: str, comment_prefix: str) -> int:
    """Cardinality of the hidden factor whose StateSpaceBlock comment starts with a prefix."""
    from gnn_chess.models import load

    for var, v in load(name).variables.items():
        if var.startswith("s_f") and (v.comment or "").startswith(comment_prefix):
            return int(v.dimensions[0])
    raise KeyError(f"{name}: no hidden factor '{comment_prefix}'")


def _log_track(ax: Any, x: float, y: float, w: float, low: float, high: float) -> None:
    """A thin bar on a 10^0..10^80 log axis; a thicker segment marks a range low..high."""
    from matplotlib.patches import Rectangle

    scale = 80.0
    ax.add_patch(Rectangle((x, y), w, 0.06, fc=RULE, ec="none", zorder=3))
    ax.add_patch(Rectangle((x, y), w * high / scale, 0.06, fc=AGENT, ec="none", zorder=3.1))
    if high - low > 1e-9:
        ax.add_patch(
            Rectangle(
                (x + w * low / scale, y - 0.025),
                w * (high - low) / scale,
                0.11,
                fc=AGENT,
                ec="none",
                zorder=3.2,
            )
        )
    for tick in range(0, int(scale) + 1, 20):
        ax.plot([x + w * tick / scale] * 2, [y - 0.035, y], color=FAINT, lw=0.4, zorder=3)


def build_ga_models(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.patches import Circle

    from gnn_chess.gnn.spec import read_pin
    from gnn_chess.models import load
    from gnn_chess.perception.binding import perception_noise

    m, c1 = _experiment(results, "M"), _experiment(results, "C1")
    if m is None or c1 is None:
        return []
    models = m["models"]
    exact = {k: v["exact"] for k, v in c1["models"].items()}
    pin = read_pin()
    fb = models["full_board_m5"]
    full = load("full_board_m5")
    fig, ax = _canvas(PAGE, PAGE)
    left = 0.08
    width = PAGE - 2 * left

    # ------------------------------------------------------------ a: pipeline
    _panel(fig, ax, left, 6.86, "a", "A verified route from chess rules to a bound agent")
    gap, share = 0.17, (0.98, 1.09, 0.96, 1.15, 0.82)
    unit = (width - gap * (len(share) - 1)) / sum(share)
    by, bh = 5.6, 1.12
    xs = [left + sum(share[:i]) * unit + i * gap for i in range(len(share))]
    titles = ("Generate", "Declare", "Pinned parse", "Check", "Bind")
    for i, (x, title) in enumerate(zip(xs, titles, strict=True)):
        stage_colour = AGENT if i == len(titles) - 1 else INK
        fill = style.tint(AGENT, 0.94) if i == len(titles) - 1 else PAPER
        _box(ax, x, by, share[i] * unit, bh, fc=fill, ec=RULE, lw=0.65)
        if i:
            ax.annotate(
                "",
                xy=(x - 0.025, by + bh / 2),
                xytext=(x - gap + 0.025, by + bh / 2),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.35,head_width=0.2",
                    "color": MUTED,
                    "lw": 1.05,
                },
            )
        cy = by + bh - 0.145
        ax.add_patch(Circle((x + 0.14, cy), 0.073, fc=stage_colour, ec="none", zorder=3))
        ax.text(
            x + 0.14,
            cy,
            str(i + 1),
            color=PAPER,
            fontsize=7,
            weight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
        ax.text(x + 0.26, cy, title, fontsize=8, fontweight="bold", color=stage_colour, va="center")
    top = by + bh - 0.3
    _lines(
        ax,
        xs[0] + 0.08,
        top,
        ("Deterministic", "generators write", "the same document", "bytes on each run."),
        size=6.8,
        step=0.125,
    )
    sections = [
        s
        for s in full.sections
        if s
        in (
            "StateSpaceBlock",
            "Connections",
            "InitialParameterization",
            "Equations",
            "Time",
            "ActInfOntologyAnnotation",
            "ModelParameters",
            "ChessBinding",
        )
    ]
    ax.text(
        xs[1] + 0.08,
        top + 0.01,
        "full_board_m5.gnn.md",
        fontsize=6.5,
        family=MONO,
        color=INK,
        va="top",
    )
    _lines(
        ax,
        xs[1] + 0.08,
        top - 0.15,
        (
            f"{len(sections)} sections, including",
            "ChessBinding (the",
            f"extension); {fb['variables']}",
            f"variables, {fb['connections']} edges",
        ),
        size=6.8,
        step=0.125,
    )
    ax.text(
        xs[2] + 0.08,
        top + 0.02,
        f"GNN {fb['parser']['tag']}",
        fontsize=10,
        color=INK,
        va="top",
        fontweight="bold",
    )
    _lines(
        ax,
        xs[2] + 0.08,
        top - 0.25,
        (
            f"commit {fb['parser']['commit'][:8]}",
            f"{len(pin['parser_files'])} parser files hashed",
            "bytes = manifest",
        ),
        size=6.8,
        step=0.125,
    )
    _lines(
        ax, xs[3] + 0.08, top, ("Each family compares", "document and code:"), size=6.8, step=0.125
    )
    for k, line in enumerate(
        (
            "tensors ↔ rules",
            "cardinalities ↔ encoder",
            "features ↔ feature code",
            "oracle digest ↔ sources",
        )
    ):
        yy = top - 0.27 - k * 0.125
        ax.text(xs[3] + 0.08, yy, "✓", fontsize=6.8, color=INK, va="top", fontweight="bold")
        ax.text(xs[3] + 0.2, yy, line, fontsize=6.8, color=INK, va="top")
    conform = sum(1 for v in models.values() if v["conformance_ok"])
    ax.text(
        xs[4] + 0.08,
        top + 0.03,
        f"{conform} / {m['count']}",
        fontsize=13,
        color=AGENT,
        va="top",
        fontweight="bold",
    )
    _lines(
        ax,
        xs[4] + 0.08,
        top - 0.3,
        ("models passed", "parsing and", "conformance."),
        size=6.8,
        step=0.125,
    )

    # ---------------------------------------------------------- b: the family
    _panel(
        fig,
        ax,
        left,
        5.34,
        "b",
        "What each model hides",
        "joint hidden-state counts share a log scale from 10⁰ to 10⁸⁰",
    )
    thumbs = _family_thumbnails()
    log10 = {k: v["hidden_state_log10"] for k, v in exact.items()}
    endgames = ("endgame_kqk_m4", "endgame_krk_m3", "endgame_kpk_m2")
    n_type = _cardinality("full_board_m5", "opponent type")
    n_out = _cardinality("full_board_m5", "eventual outcome")
    n_type_mini = _cardinality("minichess_gardner_m1", "opponent type")
    n_out_mini = _cardinality("minichess_gardner_m1", "eventual outcome")
    n_bk = _cardinality("kriegspiel_krk_m9", "Black king square")
    n_rank = _cardinality("eval_uncertainty_m7", "shallow rank")
    noise = perception_noise(load("perception_m10"))
    cards = [
        (
            "Hexapawn",
            "3 × 3, pawns only",
            "M0",
            "T-A",
            "nothing; solved exactly",
            ("hexapawn_m0_black",),
        ),
        (
            "Endgames",
            "KQK · KRK · KPK",
            "M2–M4",
            "T-B + T-C",
            "nothing; solved by retrograde analysis",
            endgames,
        ),
        (
            "Minichess",
            "Gardner 5 × 5",
            "M1",
            "T-C",
            f"opponent type ({n_type_mini}), outcome ({n_out_mini})",
            ("minichess_gardner_m1",),
        ),
        (
            "Full board",
            "standard chess",
            "M5 + M6",
            "T-C",
            f"opponent type ({n_type}), outcome ({n_out})",
            ("full_board_m5",),
        ),
        (
            "Kriegspiel",
            "blind KR vs K",
            "M9",
            "T-C",
            f"the board: where the Black king stands ({n_bk})",
            ("kriegspiel_krk_m9",),
        ),
        (
            "Perception",
            "a noisy camera",
            "M10",
            "T-C",
            f"the board behind noise {noise:g}; type, outcome",
            ("perception_m10",),
        ),
        (
            "Evaluation",
            "uncertainty",
            "M7",
            "T-A",
            f"true value: where the best move ranks ({n_rank})",
            ("eval_uncertainty_m7",),
        ),
    ]
    keys = ("M0", "M2-M4", "M1", "M5+M6", "M9", "M10", "M7")
    cols, cgap = 4, 0.1
    cw = (width - (cols - 1) * cgap) / cols
    ch, row_top, thumb = 1.12, 5.22, 0.5
    for i, ((name, sub, fam, tier, hidden, names), key) in enumerate(zip(cards, keys, strict=True)):
        x = left + (i % cols) * (cw + cgap)
        y = row_top - (i // cols + 1) * ch - (i // cols) * cgap
        _box(ax, x, y, cw, ch, fc=PAPER, ec=RULE, lw=0.6)
        thumbs[key](ax, x + 0.07, y + ch - 0.07 - thumb, thumb)
        tx = x + thumb + 0.15
        ax.text(tx, y + ch - 0.07, name, fontsize=8, fontweight="bold", color=INK, va="top")
        ax.text(tx, y + ch - 0.24, sub, fontsize=6.8, color=MUTED, va="top")
        ax.text(tx, y + ch - 0.4, f"{fam}  ·  {tier}", fontsize=6.8, color=INK, va="top")
        divider = y + ch - 0.61
        ax.hlines(divider, x + 0.07, x + cw - 0.07, colors=RULE, linewidth=0.55)
        ax.text(
            x + 0.07, y + ch - 0.67, "Hides", fontsize=6.7, color=MUTED, weight="bold", va="top"
        )
        ax.text(
            x + 0.42,
            y + ch - 0.67,
            "\n".join(_wrap(hidden, 23)),
            fontsize=6.8,
            color=INK,
            va="top",
            linespacing=1.15,
        )
        lo, hi = min(log10[k] for k in names), max(log10[k] for k in names)
        label = f"$10^{{{hi:.1f}}}$" if hi - lo < 1e-9 else f"$10^{{{lo:.1f}-{hi:.1f}}}$"
        _log_track(ax, x + 0.07, y + 0.1, cw - 0.14 - 0.58, lo, hi)
        ax.text(x + cw - 0.07, y + 0.13, label, fontsize=7, color=INK, ha="right", va="center")
    x = left + 3 * (cw + cgap)
    y = row_top - 2 * ch - cgap
    _box(ax, x, y, cw, ch)
    shown = {
        "hexapawn_m0_black",
        "hexapawn_m0_white",
        "minichess_gardner_m1",
        "full_board_m5",
        "kriegspiel_krk_m9",
        "perception_m10",
        "eval_uncertainty_m7",
        *endgames,
    }
    named = {
        "hierarchical_m8": ("plans over moves", "M8"),
        "learning_m12": ("learning from games", "M12"),
        "multiagent_m11": ("theory of mind", "M11"),
        "strategic_regime": ("a strategic exemplar", ""),
    }
    ax.text(
        x + 0.08,
        y + ch - 0.07,
        "Also packaged",
        fontsize=8,
        fontweight="bold",
        color=INK,
        va="top",
    )
    for k, other in enumerate(sorted(set(models) - shown)):
        text, code = named.get(other, (other, ""))
        yy = y + ch - 0.3 - k * 0.15
        ax.text(x + 0.08, yy, text, fontsize=6.8, color=MUTED, va="top")
        ax.text(x + cw - 0.08, yy, code, fontsize=6.8, color=INK, va="top", ha="right")
    ax.text(
        x + 0.08,
        y + 0.08,
        f"{m['count']} documents in all",
        fontsize=7,
        color=INK,
        va="bottom",
        fontweight="bold",
    )

    # ---------------------------------------------- c: representation tiers
    _panel(
        fig,
        ax,
        left,
        2.64,
        "c",
        "Three ways to represent model tensors",
        "the tier codes match the model cards above",
    )
    tgap = 0.12
    tw = (width - 2 * tgap) / 3
    ty, th = 0.02, 2.5
    tiles = [left + i * (tw + tgap) for i in range(3)]
    hexa, krk, big = exact["hexapawn_m0_black"], exact["endgame_krk_m3"], exact["full_board_m5"]
    b_dims = " × ".join(str(d) for d in load("hexapawn_m0_black").variables["B_f0"].dimensions)
    positions = c1["exact"]["endgames"]["KRK"]["canonical_positions"]
    texts = [
        (
            "T-A",
            "inline",
            (
                "The document stores every value.",
                f"Hexapawn writes {_thousands(hexa['inline_values'])} values.",
                f"Its transition B is {b_dims}.",
            ),
        ),
        (
            "T-B",
            "sidecar",
            (
                "The document pins its sidecar by SHA-256.",
                f"KRK uses {_thousands(krk['sidecar_bytes'])} bytes",
                f"for {_thousands(positions)} positions.",
            ),
        ),
        (
            "T-C",
            "oracle",
            (
                "A digest-pinned oracle computes",
                "transitions; a dense B would hold",
                f"$10^{{{big['dense_transition_log10_entries']:.0f}}}$ entries. "
                f"Inline: {_thousands(big['inline_values'])} values.",
            ),
        ),
    ]
    for x, (code, name, lines) in zip(tiles, texts, strict=True):
        _box(ax, x, ty, tw, th, fc=PAPER, ec=RULE, lw=0.65)
        ax.text(x + 0.09, ty + th - 0.08, code, fontsize=7.2, color=MUTED, va="top")
        ax.text(
            x + 0.40,
            ty + th - 0.08,
            name.capitalize(),
            fontsize=8.5,
            weight="bold",
            color=INK,
            va="top",
        )
        _lines(ax, x + 0.09, ty + 0.46, lines, size=6.8, step=0.13)
    _tier_inline(fig, tiles[0], ty + 0.55, tw, th - 0.85)
    _tier_sidecar(fig, ax, tiles[1], ty + 0.55, tw, th - 0.85)
    _tier_oracle(ax, tiles[2] + 0.08, ty + 0.74, tw - 0.16, th - 1.2)
    return [_save(fig, out, "ga_models")]


def _tier_inline(fig: Any, x: float, y: float, w: float, h: float) -> None:
    """Hexapawn's inline transition tensor (nonzero entries, summed over move slots)."""
    from matplotlib.colors import ListedColormap

    from gnn_chess.models import load

    b = load("hexapawn_m0_black").tensor("B_f0").sum(axis=2)
    side = h - 0.2
    inset = _inset(fig, x + (w - side) / 2 + 0.06, y + 0.16, side, side)
    inset.imshow(b > 0, cmap=ListedColormap([PAPER, AGENT]), interpolation="nearest")
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color(RULE)
        spine.set_linewidth(0.6)
    inset.set_xlabel("previous state", fontsize=6.5, labelpad=2, color=MUTED)
    inset.set_ylabel("next state", fontsize=6.5, labelpad=2, color=MUTED)


def _tier_sidecar(fig: Any, ax: Any, x: float, y: float, w: float, h: float) -> None:
    """KRK distance to mate over every Black-king square, read from the pinned sidecar."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    dtm, wk, wr = krk_motif()
    moves = (dtm + 1) // 2
    side = h - 0.3
    bx, by = x + 0.12, y + 0.04
    c = side / 8
    cmap = LinearSegmentedColormap.from_list("dtm", [style.tint(AGENT, 0.85), AGENT])
    norm = Normalize(float(np.nanmin(moves)), float(np.nanmax(moves)))
    for sq in range(64):
        f, r = sq & 7, sq >> 3
        colour = NEUTRAL_SQ[(f + r) % 2] if np.isnan(moves[sq]) else cmap(norm(moves[sq]))
        ax.add_patch(Rectangle((bx + f * c, by + r * c), c, c, fc=colour, ec="none", zorder=2))
    ax.add_patch(Rectangle((bx, by), side, side, fc="none", ec=RULE, lw=0.6, zorder=3))
    board = [0] * 64
    board[wk], board[wr] = 6, 4
    for sq in (wk, wr):
        _piece(ax, board[sq], bx + ((sq & 7) + 0.5) * c, by + ((sq >> 3) + 0.5) * c, c * 0.85, z=4)
    bar = _inset(fig, bx + side + 0.12, by + 0.05, 0.07, side - 0.1)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=bar)
    colorbar.outline.set_visible(False)
    bar.tick_params(labelsize=6.5, length=2, width=0.5)
    ax.text(
        bx,
        by + side + 0.06,
        "Moves to mate by Black-king square\nBlank squares are illegal",
        fontsize=6.6,
        color=MUTED,
        va="bottom",
        linespacing=1.08,
    )


def _tier_oracle(ax: Any, x: float, y: float, w: float, h: float) -> None:
    """The full-board document's graph, drawn from its parsed connections."""
    import re
    from collections import Counter

    from matplotlib.patches import Circle, Rectangle

    from gnn_chess.models import load

    spec = load("full_board_m5")

    def group(name: str) -> str:
        match = re.fullmatch(r"(s_f|o_m|A_m)(\d+)", name)
        if not match:
            return name
        kind, i = match.group(1), int(match.group(2))
        if i < 64:
            return {"s_f": "squares", "o_m": "obs", "A_m": "A_sq"}[kind]
        return "aux" if kind == "s_f" and i < 68 else name

    counts = Counter(frozenset((group(a), group(b))) for a, _, b in spec.connections)
    # (x, y) in the tile, label, colour, variable or factor, label side
    nodes: dict[str, tuple[float, float, str, str, str, str]] = {
        "squares": (0.1, 0.68, "64 squares", INK, "var", "left"),
        "aux": (0.1, 0.33, "4 board\nfactors", INK, "var", "left"),
        "s_f68": (0.1, 0.0, "opponent\ntype", INFO, "var", "left"),
        "B_board": (0.56, 1.0, "rules oracle", MUTED, "fac", "above"),
        "A_sq": (0.56, 0.7, "tied A_sq", INK, "fac", "right"),
        "A_m68": (0.56, 0.38, "reply", INFO, "fac", "below"),
        "s_f69": (0.56, 0.04, "outcome", COST_OUT, "var", "right"),
        "u_c0": (0.96, 1.0, "move", MUTED, "var", "above"),
        "A_m70": (0.96, 0.38, "eval\nreadout", COST_OUT, "fac", "below"),
    }

    def at(key: str) -> tuple[float, float]:
        nx, ny, *_ = nodes[key]
        return x + 0.36 + nx * (w - 0.46), y + ny * h

    for pair, n in sorted(counts.items(), key=lambda kv: sorted(kv[0])):
        ends = sorted(pair)
        if len(ends) != 2 or not all(e in nodes for e in ends):
            continue
        (x1, y1), (x2, y2) = at(ends[0]), at(ends[1])
        colour = INFO if "s_f68" in ends else FAINT
        ax.plot(
            [x1, x2],
            [y1, y2],
            color=colour,
            lw=0.35 + 0.4 * math.log1p(n),
            zorder=2,
            alpha=0.85,
            solid_capstyle="round",
        )
    offsets = {
        "left": (-0.08, 0, "right", "center"),
        "right": (0.08, 0, "left", "center"),
        "above": (0, 0.08, "center", "bottom"),
        "below": (0, -0.08, "center", "top"),
    }
    for key, (_, _, label, colour, kind, side) in nodes.items():
        cx, cy = at(key)
        if kind == "var":
            ax.add_patch(Circle((cx, cy), 0.05, fc=colour, ec=PAPER, lw=0.8, zorder=5))
        else:
            ax.add_patch(
                Rectangle(
                    (cx - 0.045, cy - 0.045), 0.09, 0.09, fc=PAPER, ec=colour, lw=0.9, zorder=5
                )
            )
        dx, dy, ha, va = offsets[side]
        ax.text(
            cx + dx,
            cy + dy,
            label,
            fontsize=6.5,
            color=MUTED if colour == INK else colour,
            ha=ha,
            va=va,
            zorder=6,
            linespacing=1.0,
        )


# ------------------------------------------------- page 2: how the agent decides


def _type_bars(
    ax: Any,
    x: float,
    y: float,
    values: Sequence[float],
    colours: Sequence[str],
    *,
    w: float = 0.07,
    h: float = 0.32,
    gap: float = 0.02,
) -> None:
    """Small vertical bars, one per opponent type, in the type colours."""
    from matplotlib.patches import Rectangle

    for k, (p, colour) in enumerate(zip(values, colours, strict=True)):
        bx = x + k * (w + gap)
        ax.add_patch(Rectangle((bx, y), w, h, fc=PANEL, ec=RULE, lw=0.4, zorder=5))
        ax.add_patch(
            Rectangle((bx, y), w, max(float(p), 0.0) * h, fc=colour, ec="none", zorder=5.1)
        )


def build_ga_agent(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    from gnn_chess.oracle.notation import san
    from gnn_chess.viz.fig_core import draw_board, ranked_colours, type_colour

    m, e5 = _experiment(results, "M"), _experiment(results, "E5")
    if m is None or e5 is None:
        return []
    declared = m["full_board_declared"]
    ex = example()
    trace = plan_trace()
    position, decision = ex.position, ex.decision
    move_san = san(position, decision.move)
    n_opp = sum(1 for o in ex.observed if o.ply < decision.ply)
    type_colours = [type_colour(n, k) for k, n in enumerate(ex.type_names)]
    fig, ax = _canvas(PAGE, PAGE)
    left = 0.08

    # ------------------------------------------------------------ a: objective
    _panel(
        fig,
        ax,
        left,
        6.86,
        "a",
        "Score each legal move",
        "expected free energy combines preference costs, information, and continuation",
    )
    loss, win = _minus(f"{declared['c_loss']:g}"), f"+{declared['c_win']:g}"
    chips = [
        (
            r"$\mathrm{E}\,[-\ln\sigma(C_{\mathrm{out}})]$",
            COST_OUT,
            ("expected cost, outcome:", f"log preferences {loss}, 0, {win}", "for loss, draw, win"),
        ),
        (
            r"$\mathrm{E}\,[-\ln\sigma(C_{\mathrm{eval}})]$",
            COST_EVAL,
            (
                "expected cost, evaluation:",
                f"{declared['eval_bins']} bins, slope {declared['lambda_eval']:g} per",
                "pawn of advantage",
            ),
        ),
        (
            r"$I\,(\mathrm{type};\ \mathrm{reply}\mid u)$",
            INFO,
            ("information gain about", "the opponent's type:", f"{declared['types']} types, exact"),
        ),
        (
            r"$\mathrm{E}_r\,[\Sigma_{u'}\,Q(u')\,G(u')]$",
            CONT,
            (
                "continuation: the agent's",
                "own next choices, beyond",
                f"{declared['horizon_plies']} plies",
            ),
        ),
    ]
    cy, chip_h, cw, op = 6.43, 0.36, 1.44, 0.16
    ax.text(left, cy, r"$G(u)\ =$", fontsize=10, color=INK, va="center")
    cx = left + 0.6
    for k, (formula, colour, notes) in enumerate(chips):
        _box(ax, cx, cy - chip_h / 2, cw, chip_h, fc=style.tint(colour, 0.85), ec=colour, lw=0.8)
        ax.text(cx + cw / 2, cy, formula, fontsize=8, ha="center", va="center", color=INK, zorder=3)
        _lines(ax, cx + 0.03, cy - chip_h / 2 - 0.07, notes, size=6.8, step=0.12)
        if k < len(chips) - 1:
            ax.text(
                cx + cw + op / 2,
                cy,
                "−" if k == 1 else "+",
                fontsize=10,
                color=INK,
                ha="center",
                va="center",
            )
        cx += cw + op
    ax.text(
        left, 5.66, r"$Q(u) = \sigma(\ln E - \gamma\,G(u))$", fontsize=8, color=INK, va="center"
    )
    ax.text(
        left + 1.65,
        5.66,
        f"γ = {declared['gamma']:g}; the habit E is uniform over legal moves; the agent plays "
        "the most probable move.",
        fontsize=7,
        color=MUTED,
        va="center",
    )

    # ------------------------------------------------------- b: plan tree
    _panel(
        fig,
        ax,
        left,
        5.36,
        "b",
        "Look beyond the declared choice",
        f"trace {move_san} at {TRACE_HORIZON} plies with beam width {TRACE_BEAM}",
    )
    col = {
        "root": left,
        "move": 1.42,
        "reply": 2.25,
        "bayes": 3.78,
        "cont": 4.5,
        "q": 5.25,
        "g": 6.90,
    }
    heads = (
        ("root", "board and belief", "left"),
        ("move", "trace move", "center"),
        ("reply", "opponent reply", "left"),
        ("bayes", "posterior", "left"),
        ("cont", "continuation", "left"),
        ("g", "G(u′), nats", "right"),
    )
    for key, text, ha in heads:
        ax.text(col[key], 5.12, text, fontsize=7, color=MUTED, va="center", ha=ha)
    side, mid = 0.85, 4.33
    by = mid - side / 2
    flat_board(ax, position.board, x0=col["root"], y0=by, square=side / 8)
    mv, c = decision.move, side / 8
    ax.add_patch(
        FancyArrowPatch(
            (
                col["root"] + ((mv.from_square & 7) + 0.5) * c,
                by + ((mv.from_square >> 3) + 0.5) * c,
            ),
            (col["root"] + ((mv.to_square & 7) + 0.5) * c, by + ((mv.to_square >> 3) + 0.5) * c),
            arrowstyle="-|>,head_length=2.2,head_width=1.4",
            color=CHOSEN,
            lw=1.6,
            shrinkA=2,
            shrinkB=1,
            zorder=6,
        )
    )
    ax.text(
        col["root"],
        by - 0.06,
        f"belief after {n_opp} opponent moves",
        fontsize=6.5,
        color=MUTED,
        va="top",
    )
    for k, (name, p) in enumerate(zip(ex.type_names, decision.belief, strict=True)):
        yy = by - 0.27 - k * 0.11
        ax.text(col["root"] + 0.6, yy, name, fontsize=6.5, color=INK, ha="right", va="center")
        ax.add_patch(_rect(col["root"] + 0.64, yy - 0.04, 0.3, 0.08, PANEL))
        ax.add_patch(_rect(col["root"] + 0.64, yy - 0.04, 0.3 * float(p), 0.08, type_colours[k]))
        ax.text(col["root"] + 0.98, yy, f"{p:.2f}", fontsize=6.5, color=INK, va="center")
    move_xy = (col["move"], mid)
    ax.plot([col["root"] + side + 0.04, move_xy[0] - 0.08], [mid, mid], color=CHOSEN, lw=1.0)
    ax.add_patch(Circle(move_xy, 0.075, fc=CHOSEN, ec=PAPER, lw=0.8, zorder=6))
    ax.text(
        move_xy[0],
        mid + 0.13,
        move_san,
        fontsize=8,
        color=INK,
        fontweight="bold",
        ha="center",
        va="bottom",
    )
    ax.text(
        move_xy[0],
        mid - 0.13,
        f"I = {trace.information:.2f}",
        fontsize=6.8,
        color=INFO,
        ha="center",
        va="top",
    )
    for branch, yb in zip(trace.branches, (4.76, 3.9), strict=True):
        rx = col["reply"]
        ax.plot(
            [move_xy[0] + 0.08, rx - 0.06],
            [mid, yb],
            color=INK,
            lw=0.5 + 2.2 * branch.weight,
            alpha=0.7,
            zorder=3,
            solid_capstyle="round",
        )
        ax.add_patch(Circle((rx, yb), 0.06, fc=INK, ec=PAPER, lw=0.8, zorder=6))
        ax.text(
            rx + 0.12,
            yb + 0.07,
            f"…{branch.reply_san}",
            fontsize=7.5,
            color=INK,
            fontweight="bold",
            va="center",
        )
        ax.text(
            rx + 0.12,
            yb - 0.11,
            f"p {branch.probability:.2f} · w {branch.weight:.2f}",
            fontsize=6.8,
            color=MUTED,
            va="center",
        )
        ax.annotate(
            "",
            xy=(col["bayes"] - 0.05, yb),
            xytext=(rx + 1.2, yb),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.35,head_width=0.18",
                "color": INFO,
                "lw": 0.7,
            },
        )
        _type_bars(ax, col["bayes"], yb - 0.16, branch.posterior.tolist(), type_colours)
        for j, (u_san, g, q) in enumerate(branch.continuations):
            cy2 = yb + (0.18 if j == 0 else -0.18)
            ax.plot(
                [col["bayes"] + 0.38, col["cont"] - 0.06],
                [yb, cy2],
                color=CONT,
                lw=0.4 + 2.0 * q,
                alpha=0.85,
                zorder=3,
                solid_capstyle="round",
            )
            ax.add_patch(
                Circle(
                    (col["cont"], cy2),
                    0.05,
                    fc=CONT if q > 0.5 else PAPER,
                    ec=CONT,
                    lw=0.8,
                    zorder=6,
                )
            )
            ax.text(col["cont"] + 0.11, cy2, u_san, fontsize=7, color=INK, va="center")
            ax.text(col["q"], cy2, f"Q {q:.2f}", fontsize=6.8, color=CONT, va="center")
            ax.text(col["g"], cy2, f"{g:.2f}", fontsize=7, color=INK, va="center", ha="right")
    ax.text(
        col["reply"] - 0.05,
        3.44,
        f"p = probability under the type mixture, w = normalised beam weight, "
        f"Q = σ(−γG′), γ = {declared['gamma']:g}",
        fontsize=6.5,
        color=MUTED,
        va="center",
    )
    best_san, best_g = trace.ranking[0]
    ax.text(
        left,
        3.20,
        f"G({move_san}) = −I + Σ w Σ Q G′ = −{trace.information:.2f} + {trace.future:.2f} = "
        f"{trace.G:.2f} nats at {TRACE_HORIZON} plies",
        fontsize=7.1,
        color=INK,
        va="center",
    )
    ax.text(
        left,
        3.03,
        f"{declared['horizon_plies']}-ply choice {move_san}   ·   "
        f"{TRACE_HORIZON}-ply leader {best_san} ({best_g:.2f} nats)",
        fontsize=7.4,
        color=INK,
        weight="bold",
        va="center",
    )

    # ---------------------------------------------------- c: worked example
    _panel(
        fig,
        ax,
        left,
        2.81,
        "c",
        "The declared decision",
        f"{declared['horizon_plies']}-ply ranking at the worked position",
    )
    top5 = list(decision.evaluations[:5])
    palette = ranked_colours(len(top5))
    board_ax = _inset(fig, left + 0.12, 0.63, 2.00, 2.00)
    draw_board(board_ax, position, glyph_size=11.5)
    candidate_arrows(
        board_ax,
        [e.move for e in top5],
        palette,
        widths=(0.2, 0.14),
        heads=(0.4, 0.32),
        badge_size=6,
        z=6,
    )
    ax.text(
        left, 0.51, "Five lowest-G moves (1 is selected)", fontsize=6.8, color=MUTED, va="center"
    )
    _decomposition(fig, ax, 3.05, 0.73, 1.62, 1.55, ex, palette)

    _box(ax, left, 0.04, 4.70, 0.36, ec=RULE, lw=0.5)
    ax.text(left + 0.10, 0.26, f"Forecast after {move_san}", fontsize=7, weight="bold", zorder=3)
    ax.text(
        left + 0.10,
        0.11,
        "conditional on the current type belief",
        fontsize=6.5,
        color=MUTED,
        zorder=3,
    )
    for i, (label, probability) in enumerate(
        zip(("Win", "Draw", "Loss"), decision.chosen().outcome[::-1], strict=True)
    ):
        x = 2.02 + i * 0.92
        ax.text(x, 0.26, f"{label} {probability:.3f}", fontsize=7, color=INK, zorder=3)
        ax.add_patch(Rectangle((x, 0.11), 0.73, 0.06, fc=RULE, ec="none", zorder=3))
        ax.add_patch(
            Rectangle((x, 0.11), 0.73 * probability, 0.06, fc=COST_OUT, ec="none", zorder=4)
        )

    # ------------------------------------------------ d: opponent inference
    _panel(fig, ax, 4.90, 2.81, "d", "Learning the opponent type")
    _posterior_panel(
        fig, ax, 4.90, 0.02, PAGE - 4.90 - 0.08, 2.67, ex, e5, move_san, n_opp, type_colours
    )
    return [_save(fig, out, "ga_agent")]


def _rect(x: float, y: float, w: float, h: float, colour: str) -> Any:
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), w, h, fc=colour, ec="none", zorder=5)


def _decomposition(
    fig: Any, ax: Any, x: float, y: float, w: float, h: float, ex: Example, palette: Sequence[str]
) -> None:
    """Differences from the chosen move: outcome cost, evaluation cost, information, G."""
    from gnn_chess.aif.efe import log_softmax
    from gnn_chess.oracle.notation import san

    rows = list(ex.decision.evaluations[: len(palette)])
    out_cost = -log_softmax(ex.c_out)
    parts = []
    for r in rows:
        oc = float(r.outcome @ out_cost)
        parts.append((oc, r.efe.expected_cost - oc, r.efe.epistemic, r.G))
    base = parts[0]
    inset = _inset(fig, x, y, w, h)
    n = len(rows)
    ys = np.arange(n)[::-1].astype(float)
    terms = (
        ("Δ outcome cost", COST_OUT, [p[0] - base[0] for p in parts]),
        ("Δ evaluation cost", COST_EVAL, [p[1] - base[1] for p in parts]),
        ("−Δ information gain", INFO, [-(p[2] - base[2]) for p in parts]),
    )
    start = np.zeros(n)
    for label, colour, values in terms:
        v = np.array(values)
        inset.barh(ys, v, left=start, height=0.56, color=colour, label=label, zorder=3, lw=0)
        start = start + v
    dg = [p[3] - base[3] for p in parts]
    inset.vlines(dg, ys - 0.38, ys + 0.38, color=INK, lw=1.3, zorder=4, label="ΔG")
    for yy, r, g in zip(ys, rows, dg, strict=True):
        inset.text(max(g, 0) + 0.12, yy, f"{r.G:.2f}", fontsize=6.5, color=MUTED, va="center")
    inset.set_ylim(-0.6, n - 0.4)
    inset.set_yticks(ys, [san(ex.position, r.move) for r in rows])
    inset.tick_params(axis="y", length=0, pad=14)
    labels = inset.get_yticklabels()
    labels[0].set_fontweight("bold")
    for yy, rank in zip(ys, range(1, n + 1), strict=True):
        inset.text(
            -0.065,
            yy,
            str(rank),
            transform=inset.get_yaxis_transform(),
            ha="center",
            va="center_baseline",
            fontsize=6,
            fontweight="bold",
            color=INK if rank == 1 else PAPER,
            zorder=9,
            clip_on=False,
            bbox={
                "boxstyle": "circle,pad=0.18",
                "facecolor": palette[rank - 1],
                "edgecolor": PAPER,
                "linewidth": 0.6,
            },
        )
    inset.axvline(0, color="#555555", lw=0.6, zorder=2)
    inset.set_xlim(-0.3, max(dg) * 1.5)
    inset.set_xlabel(f"nats above {san(ex.position, rows[0].move)} (labels: G)", fontsize=6.8)
    inset.spines["left"].set_visible(False)
    handles, names = inset.get_legend_handles_labels()
    order = [names.index(t[0]) for t in terms] + [names.index("ΔG")]
    handles, names = [handles[i] for i in order], [names[i] for i in order]
    inset.legend(
        handles,
        names,
        fontsize=6.5,
        loc="lower left",
        bbox_to_anchor=(-0.3, 1.02),
        ncol=2,
        handlelength=1.0,
        columnspacing=0.8,
        handletextpad=0.4,
        borderaxespad=0,
    )


def _posterior_panel(
    fig: Any,
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    ex: Example,
    e5: dict[str, Any],
    move_san: str,
    n_opp: int,
    colours: Sequence[str],
) -> None:
    """Posterior over the four types in the example game, and E5's identification counts."""
    from matplotlib.patches import Rectangle

    traj = example_trajectory()
    top = y + h
    ax.text(
        x,
        top - 0.08,
        f"Seeded replay, {ex.true_type} opponent",
        fontsize=6.8,
        color=MUTED,
        va="center",
    )
    for k, name in enumerate(ex.type_names):
        lx, ly = x + (k % 2) * 1.0, top - 0.3 - (k // 2) * 0.15
        ax.add_patch(Rectangle((lx, ly - 0.045), 0.09, 0.09, fc=colours[k], ec="none"))
        ax.text(lx + 0.14, ly, name, fontsize=6.8, color=INK, va="center")
    inset = _inset(fig, x + 0.33, y + 0.85, w - 0.48, h - 1.46)
    xs = np.arange(len(traj))
    inset.stackplot(xs, traj.T, colors=colours, linewidth=0, zorder=2)
    inset.axvline(n_opp, color=CHOSEN, lw=1.1, ls=(0, (2, 1.5)), zorder=3)
    inset.set_xlim(0, len(traj) - 1)
    inset.set_ylim(0, 1)
    inset.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    inset.set_xlabel("opponent moves observed", fontsize=6.8)
    inset.set_ylabel("q(type)", fontsize=6.8)
    k = ex.type_names.index(ex.true_type)
    after = traj[n_opp + 1, k]
    inset.annotate(
        f"{move_san}, …{ex.reply_san}:\nq({ex.true_type})\n{traj[n_opp, k]:.2f} → {after:.2f}",
        xy=(n_opp + 1, after),
        xytext=(n_opp + 5, 0.45),
        fontsize=6.5,
        color=PAPER,
        arrowprops={"arrowstyle": "-", "color": PAPER, "lw": 0.7},
        zorder=5,
        va="center",
        linespacing=1.15,
    )
    types = e5["types"]
    ax.text(
        x,
        y + 0.42,
        "E5 cohort, modal type correct",
        fontsize=6.8,
        color=MUTED,
        va="center",
    )
    for k, name in enumerate(ex.type_names):
        t = types[name]
        ax.text(
            x + (k % 2) * 1.0,
            y + 0.24 - (k // 2) * 0.15,
            f"{name} {t['mode_correct']}/{t['games']}",
            fontsize=6.8,
            color=INK,
            va="center",
        )


# -------------------------------------- page 3: what planning costs and buys


def _contrast(colour: str) -> float:
    """WCAG contrast ratio of ``colour`` against white."""
    from matplotlib.colors import to_rgb

    channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(colour)]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return 1.05 / (luminance + 0.05)


def _legible(colour: str, minimum: float = 3.0, towards: str = INK) -> str:
    """``colour`` moved towards ``towards`` in small steps until it reaches ``minimum`` on white."""
    from matplotlib.colors import to_hex, to_rgb

    rgb, end = np.array(to_rgb(colour)), np.array(to_rgb(towards))
    for k in range(21):
        mixed = to_hex(tuple(rgb + (end - rgb) * k / 20))
        if _contrast(mixed) >= minimum:
            return mixed
    return to_hex(tuple(end))


#: The house horizon ramp (light to dark indigo), its pale steps darkened along
#: the ramp so that each keeps at least 3:1 contrast on white and the order shows.
HORIZONS = {
    h: _legible(c, 3.0 + 0.6 * (h - 1), towards=style.INDIGO)
    for h, c in style.HORIZON_COLOURS.items()
}


def _count_word(n: int) -> str:
    words = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    return words[n] if 0 <= n < len(words) else str(n)


def _short(player: str) -> str:
    """``gnn-h3-b2`` -> ``h3, 2/2``; ``gnn-h3b2-gam64`` -> ``h3, 2/2, γ 64``."""
    import re

    name = player.removeprefix("gnn-")
    grid = re.fullmatch(r"h(\d)-b(\d+)", name)
    if grid:
        return f"h{grid[1]}, {grid[2]}/{grid[2]}"
    swept = re.fullmatch(r"h(\d)b(\d+)-gam(\d+)", name)
    if swept:
        return f"h{swept[1]}, {swept[2]}/{swept[2]}, γ {swept[3]}"
    return name


def build_ga_strength(results: dict[str, Any], out: Path) -> list[Path]:
    from gnn_chess.viz.fig_dimensions import DIMENSION_TITLES

    c1, e13, e14 = (_experiment(results, k) for k in ("C1", "E13", "E14"))
    if c1 is None or e13 is None or e14 is None:
        return []
    ratings = {r["player"]: r for r in e14["joint_ratings"]}
    compute = e14["compute"]
    steps = e13["depth_family"]["steps"]
    sensitivity = e14["sensitivity"]
    frontier = e14["global_frontier"]
    quad = e14["pooled"]["quadratic"]
    depth = next(d for d in sensitivity if d["dimension"] == "depth")
    clear = [d for d in sensitivity if d["interval"][0] > 0]
    meta = next(f for f in frontier if f["player"] == "gnn-meta")
    best = max(frontier, key=lambda f: (f["elo"], -f["evaluations_per_move"]))
    share = meta["evaluations_per_move"] / best["evaluations_per_move"]
    grid = {(c["horizon"], c["beam"]): (name, c) for name, c in e14["cells"].items()}
    fig, ax = _canvas(PAGE, PAGE)
    left = 0.03

    # ------------------------------------------------------------- headline
    gap = 0.12
    cw = (PAGE - 2 * left - 3 * gap) / 4
    cards = [
        (
            f"+{steps[0]['gain']:.0f} Elo",
            (
                "from a second ply of planning,",
                f"for {steps[0]['cost_ratio']:.0f}× the positions per move",
            ),
            "E13",
        ),
        (
            f"+{steps[1]['gain']:.0f}, +{steps[2]['gain']:.1f}",
            ("from a third and a fourth ply:", "both smaller than the first gain"),
            "E13",
        ),
        (
            f"{depth['range']:.0f} Elo",
            (
                "swing across planning depth; the",
                f"other {_count_word(len(sensitivity) - len(clear))}: intervals include zero",
            ),
            "E14",
        ),
        (
            f"{_thousands(meta['elo'])} Elo",
            (
                f"metareasoning: {best['elo'] - meta['elo']:.0f} Elo below",
                f"the best at {share:.0%} of its cost",
            ),
            "E14",
        ),
    ]
    for i, (value, lines, source) in enumerate(cards):
        x = left + i * (cw + gap)
        _box(ax, x, 6.2, cw, 0.78)
        ax.text(x + 0.09, 6.9, value, fontsize=13, color=AGENT, fontweight="bold", va="top")
        ax.text(x + cw - 0.07, 6.9, source, fontsize=6.5, color=FAINT, ha="right", va="top")
        _lines(ax, x + 0.09, 6.56, lines, size=6.5, step=0.12)

    # ------------------------------------------- a: strength against compute
    _panel(
        fig,
        ax,
        left,
        5.92,
        "a",
        "Strength against compute",
        "internal Elo (random mover = 0), one joint fit of E12 and E14; 95% intervals",
    )
    xlim = (14, 3.5e4)
    elo_ax = _inset(fig, 0.5, 3.98, PAGE - 0.55, 1.5)
    lad_ax = _inset(fig, 0.5, 3.18, PAGE - 0.55, 0.7)
    for a in (elo_ax, lad_ax):
        a.set_xscale("log")
        a.set_xlim(*xlim)
        style.grid(a, "x")
    pooled = [compute[n]["evaluations_per_move"] for n in e14["pooled"]["players"]]
    xs = np.linspace(math.log10(min(pooled)) - 0.05, math.log10(max(pooled)) + 0.05, 120)
    elo_ax.plot(
        10**xs,
        quad["a"] + quad["b"] * xs + quad["c"] * xs**2,
        color=style.MODEL,
        lw=1.0,
        ls=(0, (4, 2)),
        zorder=2,
    )

    def point(name: str, horizon: int, label: str) -> None:
        """As in ``grid_cost_plane``: horizon 3 labelled above its interval, 4 below."""
        r, x = ratings[name], compute[name]["evaluations_per_move"]
        colour = HORIZONS[horizon]
        style.point_interval(
            elo_ax,
            x,
            r["elo"],
            r["low"],
            r["high"],
            colour,
            marker="s" if horizon == 4 else "o",
            size=4.2,
        )
        if horizon == 3:
            xy, offset, va, ha = (x, r["high"]), (0, 2), "bottom", "center"
        elif horizon == 4:
            xy, offset, va, ha = (x, r["low"]), (0, -2), "top", "center"
        else:
            xy, offset, va, ha = (x, r["elo"]), (5, -4), "top", "left"
        elo_ax.annotate(
            label,
            xy,
            textcoords="offset points",
            xytext=offset,
            fontsize=6.5,
            color=colour,
            ha=ha,
            va=va,
            fontweight="bold",
        )

    point("gnn-h1", 1, "h1")
    point("gnn-h2", 2, "h2")
    chain = [
        (compute[n]["evaluations_per_move"], ratings[n]["elo"])
        for n in ("gnn-h1", "gnn-h2", "gnn-h3")
    ]
    elo_ax.plot(*zip(*chain, strict=True), color=FAINT, lw=0.9, ls=":", zorder=2)
    for horizon in (3, 4):
        row = sorted((beam, nc) for (h, beam), nc in grid.items() if h == horizon)
        for beam, (name, _) in row:
            point(name, horizon, f"{beam}/{beam}")
        pts = [(c["evaluations_per_move"], c["elo"]) for _, (_, c) in row]
        elo_ax.plot(*zip(*pts, strict=True), color=HORIZONS[horizon], lw=1.0, zorder=2.5)
    shown = {"gnn-h1", "gnn-h2", *(n for n, _ in grid.values())}
    elo_ax.set_ylim(
        min(ratings[n]["low"] for n in shown) - 45, max(ratings[n]["high"] for n in shown) + 45
    )
    elo_ax.set_ylabel("internal Elo")
    elo_ax.tick_params(labelbottom=False)
    keys = [
        style.handle(
            style.MODEL,
            _minus(
                f"pooled quadratic in log cost: curvature {quad['c']:.1f} "
                f"[{quad['c_interval'][0]:.1f}, {quad['c_interval'][1]:.1f}], "
                f"negative in {quad['p_c_negative']:.0%} of replicates"
            ),
            ls=(0, (4, 2)),
            marker="",
        ),
        style.handle(HORIZONS[3], "horizon 3, beams 1/1 → 8/8"),
        style.handle(HORIZONS[4], "horizon 4, beams 1/1 → 4/4", marker="s"),
        style.handle(FAINT, "one more ply, h1 → h2 → h3 (4/4)", ls=":", marker=""),
    ]
    # Above the axes, so the legend never meets a label or a point.
    elo_ax.legend(
        handles=[keys[0], keys[3], keys[1], keys[2]],
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.0),
        fontsize=6.5,
        ncol=2,
        borderaxespad=0.2,
    )

    rows = sorted(c1["planner"], key=lambda r: (r["horizon"], r["beam"]))
    for k, r in enumerate(rows):
        colour = HORIZONS[r["horizon"]]
        marker = "s" if r["horizon"] == 4 else "o"
        lad_ax.plot(
            [r["min_evaluations"], r["max_evaluations"]],
            [k, k],
            color=colour,
            lw=2.4,
            alpha=0.6,
            solid_capstyle="butt",
            zorder=3,
        )
        lad_ax.plot(
            r["mean_evaluations"], k, marker, color=colour, ms=3.8, zorder=4, mec=PAPER, mew=0.4
        )
        lad_ax.plot(r["analytic_at_mean_b"], k, marker="|", color=INK, ms=6, mew=0.9, zorder=4)
        label = (
            f"h{r['horizon']}, {r['beam']}/{r['reply_beam']}: {_thousands(r['mean_evaluations'])}"
        )
        right = r["max_evaluations"] < 1.2e4
        lad_ax.text(
            r["max_evaluations"] * 1.15 if right else r["min_evaluations"] / 1.15,
            k,
            label,
            fontsize=6.5,
            color=INK,
            va="center",
            ha="left" if right else "right",
        )
    lad_ax.set_ylim(-0.7, len(rows) - 0.3)
    lad_ax.set_yticks([])
    lad_ax.spines["left"].set_visible(False)
    lad_ax.set_xlabel("positions evaluated per agent move (log scale)")
    ax.text(
        left,
        3.72,
        "cost\nladder",
        fontsize=7,
        color=INK,
        fontweight="bold",
        va="center",
        linespacing=1.0,
    )
    ax.text(
        left,
        3.42,
        f"C1: {rows[0]['positions']}\nfixed\npositions",
        fontsize=6.5,
        color=MUTED,
        va="center",
        linespacing=1.05,
    )
    lad_ax.text(
        0.995,
        0.02,
        f"dot: mean · band: range · tick: beam model at b = {rows[0]['mean_root_branching']:.1f}",
        transform=lad_ax.transAxes,
        fontsize=6.5,
        color=MUTED,
        ha="right",
        va="bottom",
    )

    # ------------------------------------------------------ b: sensitivity
    _panel(
        fig,
        ax,
        left,
        2.68,
        "b",
        "Which dimension moves strength",
    )
    ax.text(
        left + 0.17,
        2.5,
        "E14 sensitivity (width: see the grid in a)",
        fontsize=7,
        color=MUTED,
        va="center",
    )
    sens_ax = _inset(fig, 1.42, 0.38, 1.92, 1.98)
    ordered = sensitivity[::-1]
    for yy, d in enumerate(ordered):
        colour = style.DIMENSION_COLOURS.get(d["dimension"], FAINT)
        sens_ax.barh(yy, d["range"], height=0.55, color=colour, alpha=0.85, zorder=2, lw=0)
        sens_ax.plot(d["interval"], [yy, yy], color=INK, lw=1.0, zorder=3)
        sens_ax.text(
            d["interval"][1] + 12, yy, f"{d['range']:.0f}", fontsize=7, color=INK, va="center"
        )
    sens_ax.set_yticks(
        range(len(ordered)),
        [
            DIMENSION_TITLES.get(d["dimension"], d["dimension"]).replace(
                "Anticipated belief updates", "Anticipated\nbelief updates"
            )
            for d in ordered
        ],
    )
    sens_ax.tick_params(axis="y", length=0)
    sens_ax.spines["left"].set_visible(False)
    sens_ax.axvline(0, color=INK, lw=0.6, zorder=1)
    sens_ax.set_xlim(
        min(d["interval"][0] for d in sensitivity) - 20,
        max(d["interval"][1] for d in sensitivity) + 80,
    )
    sens_ax.set_xlabel("Elo, best minus worst value; line: 95% interval")
    style.grid(sens_ax, "x")

    # ------------------------------------------------------- c: frontier
    _panel(
        fig,
        ax,
        3.72,
        2.68,
        "c",
        "The Elo–cost frontier",
        f"{e14['global_frontier_of']} searching configurations",
    )
    fr_ax = _inset(fig, 4.15, 0.38, PAGE - 4.15 - 0.05, 2.1)
    on = {f["player"] for f in frontier}
    for n, r in ratings.items():
        evals = float(compute.get(n, {}).get("evaluations_per_move", 0))
        if n in on or not n.startswith("gnn-") or evals <= 0:
            continue
        fr_ax.plot(
            evals, r["elo"], "o", color=style.LIGHT_GREY, mec=FAINT, mew=0.5, ms=3.6, zorder=3
        )
    fx = [f["evaluations_per_move"] for f in frontier]
    fy = [f["elo"] for f in frontier]
    fr_ax.step([*fx, xlim[1]], [*fy, fy[-1]], where="post", color=INK, lw=0.9, zorder=2)
    for f in frontier:
        fr_ax.plot(
            f["evaluations_per_move"],
            f["elo"],
            "o",
            color=AGENT,
            ms=4.6,
            mec=PAPER,
            mew=0.5,
            zorder=4,
        )
    labels = {
        "gnn-h1": ("h1", (5, 3), "left"),
        "gnn-meta": ("metareasoning", (-5, 5), "right"),
        best["player"]: (_short(best["player"]), (5, -10), "left"),
    }
    for f in frontier:
        if f["player"] in labels:
            text, offset, ha = labels[f["player"]]
            fr_ax.annotate(
                text,
                (f["evaluations_per_move"], f["elo"]),
                textcoords="offset points",
                xytext=offset,
                fontsize=6.5,
                color=AGENT,
                ha=ha,
            )
    fr_ax.set_xscale("log")
    fr_ax.set_xlim(*xlim)
    fr_ax.set_xlabel("positions evaluated per agent move")
    fr_ax.set_ylabel("internal Elo")
    style.grid(fr_ax, "both")
    fr_ax.legend(
        handles=[
            style.handle(AGENT, "on the frontier", ls="none"),
            style.handle(style.LIGHT_GREY, "beaten for its cost", ls="none", mec=FAINT),
        ],
        loc="upper left",
        fontsize=6.5,
    )
    return [_save(fig, out, "ga_strength")]


FIGURES: tuple[Figure, ...] = (
    Figure(
        "cover",
        "Cover and receipt for the observed rule state, search, and scoped outcome forecast.",
        build_cover,
    ),
    Figure(
        "ga_models",
        "Graphical abstract I traces chess rules to executable GNN models.",
        build_ga_models,
    ),
    Figure(
        "ga_agent",
        "Graphical abstract II traces move ranking, planning, and opponent inference.",
        build_ga_agent,
    ),
    Figure(
        "ga_strength",
        "Rating-study evidence plate: what planning costs and what it buys.",
        build_ga_strength,
    ),
)
