"""Conformance validator for the committed GNN models.

For every model in ``src/gnn_chess/models/manifest.json`` it checks, against the
pinned upstream parser:

1. the installed ``generalized-notation-notation`` is the pinned release and its
   parser files carry the pinned SHA-256 digests;
2. the upstream parser accepts the document and ``validate_gnn_syntax`` passes;
3. the document's SHA-256 equals the manifest, and a generated document is
   byte-identical to what its generator emits now (drift guard);
4. the document binds: the runtime model is built from the parsed values, and
   the cross-boundary checks pass (declared tensors equal oracle-derived
   tensors for M0; declared factors, features and oracle digest equal the code
   for the full-board model; canonical B orientation for the exemplar).

Exit codes: 0 pass, 1 conformance failure, 2 pinned runtime unavailable.
Exit 2 is never a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _runtime() -> dict[str, Any] | None:
    try:
        from gnn_chess.gnn.spec import GNNSpecError, verified_parser
    except ImportError as exc:  # pragma: no cover - environment failure
        print(f"cannot import gnn_chess: {exc}", file=sys.stderr)
        return None
    try:
        return verified_parser().to_json()
    except GNNSpecError as exc:
        print(f"pinned GNN runtime unavailable: {exc}", file=sys.stderr)
        return None


def _check_model(name: str, entry: dict[str, Any]) -> list[str]:
    from gnn.parsers.basic import validate_gnn_syntax

    from gnn_chess.generate import MODELS
    from gnn_chess.gnn import families
    from gnn_chess.gnn.spec import GNNSpecError, parse_gnn

    path = ROOT / "src" / "gnn_chess" / "models" / entry["file"]
    content = path.read_bytes()
    problems: list[str] = []
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        problems.append("SHA-256 differs from the manifest")
    ok, errors = validate_gnn_syntax(path)
    if not ok:
        problems.append(f"validate_gnn_syntax: {errors}")
    try:
        spec = parse_gnn(content, path=str(path.relative_to(ROOT)))
    except GNNSpecError as exc:
        return [*problems, str(exc)]
    generator = next(m for m in MODELS if m.name == name)
    if generator.emit is not None and generator.emit() != content.decode("utf-8"):
        problems.append("document differs from its generator output (run gnn-chess generate)")
    try:
        problems += families.check(spec)
    except (GNNSpecError, KeyError, ValueError) as exc:
        problems.append(f"binding failed: {exc}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    runtime = _runtime()
    if runtime is None:
        return 2
    manifest = json.loads((ROOT / "src/gnn_chess/models/manifest.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"parser": runtime, "models": {}}
    failed = False
    for name, entry in manifest["models"].items():
        problems = _check_model(name, entry)
        report["models"][name] = {"file": entry["file"], "ok": not problems, "problems": problems}
        failed |= bool(problems)
    report["ok"] = not failed
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for name, result in report["models"].items():
            status = "ok" if result["ok"] else "FAILED"
            print(f"{name}: {status}")
            for problem in result["problems"]:
                print(f"  - {problem}")
        print(f"parser: {runtime['distribution']} {runtime['version']} @ {runtime['commit'][:12]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
