"""Documentation gate: relative Markdown links resolve and the index lists every doc."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
SKIP_DIRS = {".git", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}


def markdown_files() -> list[Path]:
    return sorted(
        p
        for p in ROOT.rglob("*.md")
        # Hydrated copies retain links relative to the authored manuscript.
        if not p.is_relative_to(ROOT / "output" / "manuscript")
        and not SKIP_DIRS & set(p.relative_to(ROOT).parts)
        and not p.name.endswith(".gnn.md")
    )


def main() -> int:
    problems: list[str] = []
    for path in markdown_files():
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for target in LINK.findall(text):
            if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                continue
            relative = target.split("#", 1)[0]
            if not relative:
                continue
            if not (path.parent / relative).resolve().exists():
                problems.append(f"{path.relative_to(ROOT)}: broken link {target}")
    index = ROOT / "docs" / "README.md"
    if index.is_file():
        listed = index.read_text(encoding="utf-8")
        for doc in sorted((ROOT / "docs").glob("*.md")):
            if doc.name not in ("README.md", "AGENTS.md") and f"({doc.name})" not in listed:
                problems.append(f"docs/README.md does not link docs/{doc.name}")
    else:
        problems.append("docs/README.md is missing")
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"checked {len(markdown_files())} Markdown files: {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
