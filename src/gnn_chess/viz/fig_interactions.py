"""Interactions of model dimensions with planning depth (E16).

Three figures read the receipt (``output/results.json``): a heatmap of every
depth x setting cell per factor, the classic interaction plot (Elo against
depth, one line per setting) and the interaction contrasts (differences in
differences between depths). Ratings are internal to the tournament pool
(random mover = 0), not FIDE Elo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure

TITLES = {
    "epistemic": "Epistemic weight",
    "pragmatic": "Evaluation preference",
    "sophistication": "Future-choice precision",
}
#: Light-to-dark tints of a factor's colour for its low, declared and high settings.
TINTS = {3: (0.5, 0.25, 0.0), 2: (0.45, 0.0)}
MARKERS = ("o", "s", "D")


def _e16(results: dict[str, Any]) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get("E16")
    return None if entry is None else dict(entry["result"])


def _factors(e16: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [(k, e16["factors"][k]) for k in TITLES if k in e16.get("factors", {})]


def _setting_label(f: dict[str, Any], s: float, *, symbol: bool = True) -> str:
    text = f"{f['symbol']} = {s:g}" if symbol else f"{s:g}"
    return text + ("\n(declared)" if s == f["declared"] else "")


def _colours(key: str, f: dict[str, Any]) -> dict[float, str]:
    base = style.DIMENSION_COLOURS.get(key, style.GREY)
    tints = TINTS.get(len(f["settings"]), tuple(np.linspace(0.6, 0.0, len(f["settings"]))))
    return {s: style.tint(base, t) for s, t in zip(f["settings"], tints, strict=True)}


def _grid(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    e16 = _e16(results)
    if e16 is None:
        return []
    factors = _factors(e16)
    rated = [c for _, f in factors for c in f["cells"] if "elo" in c]
    if not rated:
        return []
    widths = [len(f["settings"]) for _, f in factors]
    fig, axes = style.subplots(
        1, len(factors), height=3.75, squeeze=False, gridspec_kw={"width_ratios": widths}
    )
    cmap = LinearSegmentedColormap.from_list(
        "elo", [style.tint(style.AGENT, 0.9), style.tint(style.AGENT, 0.35), style.AGENT]
    )
    lo = 50 * np.floor(min(c["elo"] for c in rated) / 50)
    hi = 50 * np.ceil(max(c["elo"] for c in rated) / 50)
    norm = Normalize(lo, hi)
    image = None
    for k, (ax, (key, f)) in enumerate(zip(axes.flat, factors, strict=True)):
        depths, settings = f["depths"], f["settings"]
        table = np.full((len(depths), len(settings)), np.nan)
        by = {(c["depth"], c["setting"]): c for c in f["cells"]}
        for i, d in enumerate(depths):
            for j, s in enumerate(settings):
                if "elo" in by[(d, s)]:
                    table[i, j] = by[(d, s)]["elo"]
        image = ax.imshow(
            np.ma.masked_invalid(table), cmap=cmap, norm=norm, aspect="auto", zorder=1
        )
        for i, d in enumerate(depths):
            for j, s in enumerate(settings):
                c = by[(d, s)]
                if "elo" not in c:
                    ax.add_patch(
                        _rect(j, i, facecolor="white", edgecolor=style.LIGHT_GREY, hatch="////")
                    )
                    ax.text(j, i, "–", ha="center", va="center")
                    continue
                dark = norm(c["elo"]) > 0.55
                ink = "white" if dark else style.INK
                text = f"{c['elo']:.0f}\n[{c['low']:.0f},\n{c['high']:.0f}]"
                if c["status"] == "degenerate":
                    ax.add_patch(
                        _rect(j, i, facecolor="none", edgecolor=ink, hatch="////", alpha=0.35)
                    )
                    text += "\nAlias"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=style.LABEL_SIZE,
                    color=ink,
                    fontweight="bold" if c["declared"] else "normal",
                    linespacing=1.15,
                )
        ax.set_xticks(range(len(settings)), [_setting_label(f, s) for s in settings])
        ax.set_yticks(range(len(depths)), [f"h{d}" for d in depths])
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks(np.arange(len(settings) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(depths) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel(f"Setting (beams {f['beams']}/{f['beams']})")
        style.panel(ax, "abc"[k], f"{TITLES[key]} {f['symbol']}")
    axes[0, 0].set_ylabel("planning horizon")
    bar = fig.colorbar(image, ax=axes, shrink=0.9, aspect=22, pad=0.012)
    bar.set_label("internal Elo (random = 0)")
    bar.outline.set_visible(False)
    handles = [
        style.patch(
            "white",
            "Structural alias: uses the declared player's rating",
            edgecolor=style.GREY,
            hatch="////",
            linewidth=0.4,
        ),
    ]
    handles.append(style.handle(style.GREY, "–  No recorded rating", ls="none", marker="none"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    return [style.save(fig, out, "interaction_grid")]


def _rect(x: float, y: float, **kwargs: Any) -> Any:
    from matplotlib.patches import Rectangle

    return Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, linewidth=0.0, zorder=2, **kwargs)


def _lines(results: dict[str, Any], out: Path) -> list[Path]:
    e16 = _e16(results)
    if e16 is None:
        return []
    factors = _factors(e16)
    if not any("elo" in c for _, f in factors for c in f["cells"]):
        return []
    widths = [max(len(f["depths"]), 2) for _, f in factors]
    fig, axes = style.subplots(
        1,
        len(factors),
        height=3.5,
        squeeze=False,
        sharey=True,
        gridspec_kw={"width_ratios": widths},
    )
    for k, (ax, (key, f)) in enumerate(zip(axes.flat, factors, strict=True)):
        colours = _colours(key, f)
        n = len(f["settings"])
        by = {(c["depth"], c["setting"]): c for c in f["cells"]}
        for j, s in enumerate(f["settings"]):
            dodge = (j - (n - 1) / 2) * 0.09
            pts = [(d, by[(d, s)]) for d in f["depths"] if "elo" in by[(d, s)]]
            if not pts:
                continue
            xs = [d + dodge for d, _ in pts]
            ax.plot(xs, [c["elo"] for _, c in pts], "-", color=colours[s], lw=1.1, zorder=2)
            for x, (_, c) in zip(xs, pts, strict=True):
                style.point_interval(
                    ax,
                    x,
                    c["elo"],
                    c["low"],
                    c["high"],
                    colours[s],
                    marker=MARKERS[j % len(MARKERS)],
                    filled=c["status"] != "degenerate",
                    size=4.6,
                )
        ax.set_xticks(f["depths"], [f"h{d}" for d in f["depths"]])
        ax.set_xlim(min(f["depths"]) - 0.35, max(f["depths"]) + 0.35)
        ax.set_xlabel(f"Horizon (plies) · beams {f['beams']}/{f['beams']}")
        style.grid(ax, "y")
        style.panel(ax, "abc"[k], f"{TITLES[key]} {f['symbol']}")
        handles = [
            style.handle(
                colours[s],
                _setting_label(f, s).replace("\n", " "),
                marker=MARKERS[j % len(MARKERS)],
            )
            for j, s in enumerate(f["settings"])
        ]
        ax.legend(handles=handles, loc="lower right", handlelength=1.4)
    axes[0, 0].set_ylabel("internal Elo (random = 0)")
    handles = [
        style.handle(style.GREY, "95% pointwise interval"),
        style.handle(
            style.GREY,
            "Hollow: structural alias",
            ls="none",
            mfc="white",
            mec=style.GREY,
            mew=1.1,
        ),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    return [style.save(fig, out, "interaction_lines")]


def _contrasts(results: dict[str, Any], out: Path) -> list[Path]:
    e16 = _e16(results)
    if e16 is None:
        return []
    rows = [(key, f, c) for key, f in _factors(e16) for c in f["interactions"] if c.get("interval")]
    if not rows:
        return []
    supplement = results.get("archived_analysis", {}).get("e16")
    simultaneous = {}
    if supplement is not None:
        for record in supplement["contrasts"]:
            contrast_key = (record["symbol"], record["key"])
            if contrast_key in simultaneous:
                raise ValueError(f"duplicate archived E16 contrast {contrast_key}")
            simultaneous[contrast_key] = record
        expected = {(f["symbol"], c["key"]) for _, f, c in rows}
        if set(simultaneous) != expected:
            raise ValueError("archived E16 intervals do not cover the plotted contrasts")

    fig, ax = style.subplots(height=0.30 * len(rows) + 1.0)
    ordered = rows[::-1]
    domain = [0.0]
    for y, (key, factor, c) in enumerate(ordered):
        colour = style.DIMENSION_COLOURS.get(key, style.GREY)
        domain.extend(c["interval"])
        if simultaneous:
            record = simultaneous[(factor["symbol"], c["key"])]
            if record["estimate"] != c["estimate"] or record["pointwise_interval"] != c["interval"]:
                raise ValueError(
                    f"archived E16 estimate or pointwise interval differs for {c['key']}"
                )
            low, high = record["simultaneous_interval"]
            domain.extend((low, high))
            ax.hlines(y, low, high, colors=colour, linewidth=1.1, linestyles="--", zorder=2)
        style.point_interval(
            ax,
            c["estimate"],
            y,
            c["interval"][0],
            c["interval"][1],
            colour,
            horizontal=True,
            linewidth=1.6,
            size=5,
            filled=c["adjacent"],
        )
    keys = [k for k, _, _ in ordered]
    for y in range(1, len(keys)):
        if keys[y] != keys[y - 1]:
            ax.axhline(y - 0.5, color=style.LIGHT_GREY, lw=0.8)
    ax.set_yticks(
        range(len(ordered)),
        [
            f"{f['symbol']} {c['high']:g} − {c['low']:g}:  h{c['deep']} vs h{c['shallow']}"
            for _, f, c in ordered
        ],
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(ordered) - 0.4)
    ax.axvline(0, color="#555555", lw=0.7)
    ax.set_xlabel("Difference in setting effects (deeper − shallower, internal Elo)")
    lo, hi = min(domain), max(domain)
    span = max(hi - lo, 100.0)
    ax.set_xlim(lo - 0.05 * span, hi + 0.05 * span)
    style.grid(ax, "x")
    handles = [
        style.handle(style.INK, "95% pointwise", marker="none", lw=1.6),
        style.handle(style.INK, "Adjacent horizons", ls="none"),
        style.handle(
            style.INK,
            "Extreme horizons",
            ls="none",
            mfc="white",
            mec=style.INK,
            mew=1.1,
        ),
    ]
    if simultaneous:
        handles.insert(1, style.handle(style.INK, "95% simultaneous", ls="--", marker="none"))
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    return [style.save(fig, out, "interaction_contrasts")]


FIGURES = (
    Figure(
        "interaction_grid",
        "Internal Elo (random mover = 0) of every planning-horizon × setting cell for "
        "epistemic weight ω (beams 4/4), evaluation-preference slope λ (beams 4/4) and "
        "future-choice precision γ (beams 2/2), with 95% bootstrap intervals on one colour "
        "scale; declared settings in bold. Hatched structural aliases inherit the declared "
        "player's rating because the setting changes no decision at that horizon (E16).",
        _grid,
    ),
    Figure(
        "interaction_lines",
        "Internal Elo (random mover = 0) against planning horizon, one line per setting of "
        "each dimension, with 95% bootstrap intervals and settings offset slightly for "
        "legibility; parallel lines mean the dimension's effect does not depend on depth (E16).",
        _lines,
    ),
    Figure(
        "interaction_contrasts",
        "Interaction contrasts: the change in each dimension's effect (Elo of the high minus "
        "the low setting) from a shallower to a deeper planning horizon, with 95% bootstrap "
        "intervals; filled for adjacent horizons, hollow for the extreme ones; zero means the "
        "effect does not depend on depth (E16).",
        _contrasts,
    ),
)
