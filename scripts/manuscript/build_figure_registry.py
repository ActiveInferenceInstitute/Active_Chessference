"""Write ``output/figures/figure_registry.json`` for the locked Template.

The registry lists every labelled manuscript figure with its exact file name
and alternative text. Labels and alternative text are authored in
``docs/manuscript/figures.json``; this script checks each file exists under
``output/figures/`` and that every ``{#fig:...}`` label used in the prose is
registered (and vice versa), then writes the registry.

    uv run --locked --no-sync python scripts/manuscript/build_figure_registry.py [--check]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "manuscript" / "figures.json"
REGISTRY = ROOT / "output" / "figures" / "figure_registry.json"
LABEL = re.compile(r"\]\(\.\./\.\./output/figures/([^)]+)\)\{#(fig:[A-Za-z0-9_-]+)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    authored = json.loads(SOURCE.read_text(encoding="utf-8"))["figures"]
    used: dict[str, str] = {}
    for path in sorted(SOURCE.parent.glob("*.md")):
        for filename, label in LABEL.findall(path.read_text(encoding="utf-8")):
            used[label] = filename
    problems = []
    by_label = {f["label"]: f for f in authored}
    for label, filename in used.items():
        entry = by_label.get(label)
        if entry is None:
            problems.append(f"{label} is used in the prose but not in docs/manuscript/figures.json")
        elif entry["filename"] != filename:
            problems.append(
                f"{label}: prose uses {filename}, figures.json says {entry['filename']}"
            )
    for entry in authored:
        if not (ROOT / "output" / "figures" / entry["filename"]).is_file():
            problems.append(f"{entry['filename']} is missing; run scripts/make_figures.py")
        if not entry.get("alt_text", "").strip():
            problems.append(f"{entry['label']} has no alternative text")
        if entry["label"] not in used:
            problems.append(f"{entry['label']} is registered but not used in the prose")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    text = json.dumps({"figures": authored}, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        current = REGISTRY.read_text(encoding="utf-8") if REGISTRY.is_file() else None
        return 0 if current == text else 1
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(text, encoding="utf-8")
    print(f"registered {len(authored)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
