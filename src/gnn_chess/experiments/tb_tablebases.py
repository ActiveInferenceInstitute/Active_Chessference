"""TB: statistics of the packaged endgame tablebases (digest-verified sidecars)."""

from __future__ import annotations

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.endgames.binding import _packaged_table

    rows: Result = {}
    for material in ("KQK", "KRK", "KPK"):
        tb = _packaged_table(material)
        stats = tb.stats()
        rows[material] = {**stats, "max_white_mate_moves": (stats["white_max_dtm"] + 1) // 2}
    return rows


def render(result: Result) -> list[str]:
    body = []
    for material, s in result.items():
        body.append([material] + [s[k] for k in sorted(s)])
    keys = sorted(next(iter(result.values())))
    return table(["Endgame", *keys], body)


EXPERIMENT = Experiment("TB", "Endgame tablebases (packaged sidecars)", run, render, order=1.5)
