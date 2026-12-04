"""Screenshot the dashboard in the pre-installed Chromium (Playwright via node).

    uv run --locked --no-sync python scripts/screenshot_dashboard.py [--phone] [--dark]

Starts the dashboard on an ephemeral loopback port, plays two moves through the
UI, and writes ``output/figures/dashboard.png`` (device scale factor 2). The
screenshot is a review aid for documentation; it is not committed evidence.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    from gnn_chess.dashboard.server import serve_in_thread

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "output" / "figures" / "dashboard.png"))
    parser.add_argument("--phone", action="store_true", help="also write dashboard_phone.png")
    parser.add_argument("--dark", action="store_true", help="also write dashboard_models_dark.png")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    server, _ = serve_in_thread()
    try:
        phone = str(out.with_name("dashboard_phone.png")) if args.phone else "-"
        dark = str(out.with_name("dashboard_models_dark.png")) if args.dark else "-"
        script = str(ROOT / "scripts" / "dashboard_screenshot.mjs")
        return subprocess.call(["node", script, server.url, str(out), phone, dark])
    finally:
        server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
