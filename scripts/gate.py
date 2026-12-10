"""The repository gate. Every arm is defined once here; CI calls the same arms.

python scripts/gate.py lint       ruff check + ruff format --check
python scripts/gate.py types      mypy (strict) over src/gnn_chess
python scripts/gate.py test       fast suite (excludes the slow marker)
python scripts/gate.py test-full  every test, including slow
python scripts/gate.py docs       relative links, the documentation index, model explorer drift
python scripts/gate.py gnn        importer reader + generated-model drift + conformance
python scripts/gate.py manuscript module footprints, token bindings, figure registry, hydration
python scripts/gate.py package    source distribution, wheel, and installed first use
python scripts/gate.py all        lint, types, docs, test, gnn, manuscript (stops at first failure)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
PIN = ".github/gnn-pin.json"
WORKFLOW = ".github/workflows/ci.yml"
JOB = "gnn-conformance"

ARMS: dict[str, list[list[str]]] = {
    "lint": [
        [PY, "-m", "ruff", "check", "."],
        [PY, "-m", "ruff", "format", "--check", "."],
    ],
    "types": [[PY, "-m", "mypy"]],
    "test": [[PY, "-m", "pytest", "-q", "-m", "not slow"]],
    "test-full": [[PY, "-m", "pytest", "-q"]],
    "docs": [
        [PY, "scripts/check_docs.py"],
        [PY, "scripts/explorer/build_models.py", "--check"],
    ],
    "gnn": [
        [
            PY,
            "-m",
            "gnn.importers",
            "check",
            "--repo",
            ".",
            "--require-pointer",
            "--workflow",
            WORKFLOW,
            "--job",
            JOB,
            "--typecheck",
        ],
        [PY, "-m", "gnn_chess.cli", "generate", "--check"],
        [PY, "scripts/validate_gnn_spec.py"],
    ],
    "manuscript": [
        [PY, "scripts/manuscript/check_modules.py"],
        [PY, "scripts/manuscript/bind_tokens.py", "--check"],
        [PY, "scripts/manuscript/build_figure_registry.py", "--check"],
        [PY, "scripts/manuscript/hydrate.py", "--check"],
    ],
    "package": [[PY, "-I", "scripts/check_installed_package.py"]],
}
ALL = ("lint", "types", "docs", "test", "gnn", "manuscript")


def run(arm: str) -> int:
    for command in ARMS[arm]:
        print(f"[{arm}] $ {' '.join(Path(c).name if c == PY else c for c in command)}", flush=True)
        code = subprocess.call(command, cwd=ROOT)
        if code != 0:
            print(f"[{arm}] failed with exit code {code}", file=sys.stderr)
            return code
    return 0


def main(argv: list[str]) -> int:
    arms = argv or ["test"]
    for name in arms:
        if name == "all":
            for arm in ALL:
                if (code := run(arm)) != 0:
                    return code
            continue
        if name not in ARMS:
            print(f"unknown arm {name!r}; choose from {', '.join([*ARMS, 'all'])}", file=sys.stderr)
            return 2
        if (code := run(name)) != 0:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
