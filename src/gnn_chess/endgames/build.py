"""Rebuild the endgame tablebase sidecars.

    uv run --locked --no-sync python -m gnn_chess.endgames.build          # write
    uv run --locked --no-sync python -m gnn_chess.endgames.build --check  # compare

After a rebuild that changes bytes, regenerate the models
(``gnn-chess generate``): each document pins its sidecar's SHA-256.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from gnn_chess.endgames.solve import solve_all
from gnn_chess.endgames.tablebase import encode, sidecar_name, statistics
from gnn_chess.gnn import sidecar

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    tables = solve_all()
    drift = []
    for material, table in tables.items():
        content = encode(table)
        path = MODELS_DIR / sidecar_name(material)
        current = path.read_bytes() if path.is_file() else None
        arrays, _ = sidecar.decode(content)
        print(f"{material}: {sidecar.digest(content)} {len(content)} bytes {statistics(arrays)}")
        if current != content:
            drift.append(path.name)
            if not args.check:
                path.write_bytes(content)
    print(f"solved in {time.perf_counter() - start:.1f} s")
    if args.check and drift:
        print("stale sidecars: " + ", ".join(drift), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
