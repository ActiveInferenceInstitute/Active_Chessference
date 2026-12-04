"""Inline a game trace into the explorer template: output/web/game_explorer.html.

uv run --locked --no-sync python scripts/explorer/build.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    trace = json.loads((ROOT / "output/web/game_trace.json").read_text(encoding="utf-8"))
    template = (Path(__file__).parent / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(trace, separators=(",", ":")).replace("</", "<\\/")
    out = ROOT / "output/web/game_explorer.html"
    out.write_text(template.replace("__TRACE__", payload), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
