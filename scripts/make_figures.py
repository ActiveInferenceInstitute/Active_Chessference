"""Build every registered figure into ``output/figures/`` with a digest manifest.

uv run --locked --no-sync python scripts/make_figures.py [--only name,name]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "figures"


def main(argv: list[str] | None = None) -> int:
    from gnn_chess.viz.figures import discover

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="")
    args = parser.parse_args(argv)
    results_path = ROOT / "output" / "results.json"
    results = json.loads(results_path.read_text()) if results_path.is_file() else {}
    archived = ROOT / "output" / "archived_analysis.json"
    if archived.is_file():
        results["archived_analysis"] = json.loads(archived.read_text(encoding="utf-8"))
    registry = discover()
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(registry)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    for name in names:
        figure = registry[name]
        files = figure.build(results, OUT)
        manifest[name] = {
            "caption": figure.caption,
            "files": {
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
            },
        }
        print(f"{name}: {', '.join(f.name for f in files)}")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
