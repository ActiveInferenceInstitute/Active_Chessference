"""SVG board rendering (spec §19)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from gnn_chess.oracle import Move, starting_position
from gnn_chess.viz.board_svg import board_svg


def test_board_svg_is_well_formed_with_pieces_arrows_and_overlay() -> None:
    overlay = [0.0] * 64
    overlay[28] = 1.0
    svg = board_svg(
        starting_position(),
        arrows=[(Move.from_uci("e2e4"), "#36c", 6.0)],
        overlay=overlay,
        title="start",
    )
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert len(root.findall(f"{ns}text")) == 32
    assert len(root.findall(f"{ns}line")) == 1
    assert len(root.findall(f"{ns}rect")) == 64 + 1
    assert root.find(f"{ns}title") is not None
