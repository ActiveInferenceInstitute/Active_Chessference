"""Board rendering: SVG boards with move arrows and per-square overlays (spec §19)."""

from __future__ import annotations

from collections.abc import Sequence

from gnn_chess.oracle.board import Move, Position

LIGHT, DARK = "#eeeed2", "#769656"
_GLYPHS = " ♙♘♗♖♕♔♟♞♝♜♛♚"


def _xy(square: int, size: int) -> tuple[float, float]:
    return ((square & 7) + 0.5) * size, (7 - (square >> 3) + 0.5) * size


def board_svg(
    position: Position,
    *,
    arrows: Sequence[tuple[Move, str, float]] = (),
    overlay: Sequence[float] | None = None,
    size: int = 48,
    title: str = "",
) -> str:
    """Render ``position``; ``arrows`` are ``(move, colour, width)`` and ``overlay``
    is a per-square intensity in [0, 1] (e.g. a belief marginal)."""
    width = 8 * size
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {width}" '
        f'width="{width}" height="{width}" role="img">',
    ]
    if title:
        parts.append(f"<title>{title}</title>")
    parts.append(
        '<defs><marker id="head" markerWidth="4" markerHeight="4" refX="2" refY="2" '
        'orient="auto"><path d="M0,0 L4,2 L0,4 z" fill="context-stroke"/></marker></defs>'
    )
    for square in range(64):
        x = (square & 7) * size
        y = (7 - (square >> 3)) * size
        colour = LIGHT if ((square & 7) + (square >> 3)) % 2 else DARK
        parts.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="{colour}"/>')
        if overlay is not None and overlay[square] > 0:
            alpha = min(max(float(overlay[square]), 0.0), 1.0) * 0.6
            parts.append(
                f'<rect x="{x}" y="{y}" width="{size}" height="{size}" '
                f'fill="#d33" fill-opacity="{alpha:.3f}"/>'
            )
        code = position.board[square]
        if code:
            cx, cy = _xy(square, size)
            parts.append(
                f'<text x="{cx}" y="{cy + size * 0.3}" font-size="{size * 0.8}" '
                f'text-anchor="middle">{_GLYPHS[code]}</text>'
            )
    for move, colour, stroke in arrows:
        x1, y1 = _xy(move.from_square, size)
        x2, y2 = _xy(move.to_square, size)
        parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" '
            f'stroke-width="{stroke:.1f}" stroke-opacity="0.8" marker-end="url(#head)"/>'
        )
    parts.append("</svg>")
    return "".join(parts)
