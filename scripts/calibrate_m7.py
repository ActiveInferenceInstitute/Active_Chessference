"""Calibrate the M7 likelihoods: shallow vs deep vs reference search on sampled positions.

    uv run --locked --no-sync python scripts/calibrate_m7.py [--positions 40]

Positions come from seeded games of the shallow full-board agent against
synthetic typed opponents (``gnn_chess.aif.metareasoning.sample_positions``,
seeds 0..N-1). For each position, with the opponent-type belief at its prior,
the script records the shallow G gap, the shallow rank of the deep search's
choice and the shallow rank of the reference search's choice. The generator
turns these records into Dirichlet(1)-smoothed likelihoods; this file is the
evidence, so it is committed and its SHA-256 is recorded in the M7 document.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "gnn_chess" / "generate" / "data" / "m7_calibration.json"


def main(argv: list[str] | None = None) -> int:
    from gnn_chess.aif.metareasoning import history_of, sample_positions, shallow_gap
    from gnn_chess.aif.planner import Planner
    from gnn_chess.generate.cognition import M7_PLANNER
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load
    from gnn_chess.oracle.board import to_fen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=int, default=40)
    args = parser.parse_args(argv)
    params = bind_full_board(load("full_board_m5"))
    shallow = Planner(replace(params, horizon_plies=M7_PLANNER["horizon_shallow"]))
    deep = Planner(
        replace(
            params,
            horizon_plies=M7_PLANNER["horizon_deep"],
            beam_width=M7_PLANNER["deep_beam_width"],
            reply_beam=M7_PLANNER["deep_reply_beam"],
        )
    )
    reference = Planner(
        replace(
            params,
            horizon_plies=M7_PLANNER["reference_horizon"],
            beam_width=M7_PLANNER["reference_beam_width"],
            reply_beam=M7_PLANNER["reference_reply_beam"],
        )
    )
    start = time.perf_counter()
    games = sample_positions(range(args.positions), args.positions)
    records = []
    for game in games:
        history = history_of(game)
        belief = params.D_type
        ranked = shallow.evaluate(game.position, belief, history=history)
        order = [e.move for e in ranked]
        t0 = time.perf_counter()
        deep_best = deep.evaluate(game.position, belief, history=history)[0].move
        t1 = time.perf_counter()
        ref_best = reference.evaluate(game.position, belief, history=history)[0].move
        t2 = time.perf_counter()
        records.append(
            {
                "fen": to_fen(game.position),
                "moves": [m.uci() for m in game.moves],
                "legal_moves": len(order),
                "gap": shallow_gap(ranked),
                "deep_rank": order.index(deep_best) + 1,
                "reference_rank": order.index(ref_best) + 1,
                "deep_seconds": round(t1 - t0, 3),
                "reference_seconds": round(t2 - t1, 3),
            }
        )
        print(
            f"{len(records)}/{len(games)} gap={records[-1]['gap']:.3f} "
            f"deep={records[-1]['deep_rank']} ref={records[-1]['reference_rank']}",
            flush=True,
        )
    gaps = np.array([r["gap"] for r in records])
    thresholds = [round(float(x), 6) for x in np.quantile(gaps, [0.25, 0.5, 0.75])]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if dirty:
        commit += "+dirty"
    data = {
        "schema": "gnn-chess-m7-calibration/v1",
        "command": "uv run --locked --no-sync python scripts/calibrate_m7.py "
        f"--positions {args.positions}",
        "commit": commit,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": f"{platform.system()} {platform.machine()}",
        },
        "settings": {**M7_PLANNER, "positions": args.positions, "belief": "prior D_f68"},
        "gap_thresholds": thresholds,
        "gap_threshold_rule": "empirical quartiles of the recorded gaps",
        "seconds": round(time.perf_counter() - start, 1),
        "records": records,
    }
    OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(records)} records, {data['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
