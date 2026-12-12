"""Check the manuscript's module registry (``docs/manuscript/modules.json``).

    uv run --locked --no-sync python scripts/manuscript/check_modules.py

Every manuscript file is a module that declares its evidence footprint: the
experiments whose receipts its tokens read, the figures and tables it defines,
and (for family modules) the model families it covers. This check derives each
footprint from the prose and fails when:

- a manuscript file is unregistered, a registered file is missing, or the
  registry is not in render (filename) order;
- a module's tokens read an experiment it does not declare, or it declares one
  it does not read; likewise for the figures and tables it defines;
- an experiment in ``output/results.json`` is cited by no module, or a figure
  in ``docs/manuscript/figures.json`` is placed in no module or in two;
- a packaged model family has no family module;
- a family or analysis module cites no measured evidence or states no limits;
- a cross-reference (``@fig:``, ``@tbl:``, ``@sec:``, ``@eq:``) names no label
  or starts a sentence (the Template renders its prefix in lower case), a
  figure or table is defined but never referenced, or a citation key is not
  in ``references.bib``;
- a generated supplement is stale.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT = ROOT / "docs" / "manuscript"
SKIP = {"preamble.md", "AGENTS.md", "README.md"}
SCHEMA = "gnn-chess-manuscript-modules/v2"
EVIDENCE_KINDS = {"family", "analysis"}
LIMIT_WORDS = ("not fitted", "limitation", "synthetic", "not a", "declared", "does not")

TOKEN = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
CODE_SPAN = re.compile(r"`[^`\n]*`")
LABEL = re.compile(r"\{#((?:fig|tbl|sec|eq):[A-Za-z0-9_-]+)\}")
CROSSREF = re.compile(r"@((?:fig|tbl|sec|eq):[A-Za-z0-9_-]*[A-Za-z0-9])")
CROSSREF_AT = CROSSREF
CITATION = re.compile(r"(?<![\w.])@([A-Za-z][A-Za-z0-9_]*\d{4}[A-Za-z0-9_]*)")
BIB_KEY = re.compile(r"^@\w+\{([^,\s]+),", re.M)


def _all_tokens() -> dict[str, Any]:
    """Explicit and family-expanded tokens, as ``bind_tokens.py`` binds them."""
    spec = importlib.util.spec_from_file_location(
        "bind_tokens", Path(__file__).with_name("bind_tokens.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokens: dict[str, Any] = module.all_tokens()
    return tokens


def _experiment_of(pointer: str) -> str | None:
    parts = pointer.lstrip("/").split("/")
    return parts[1] if len(parts) > 1 and parts[0] == "experiments" else None


def footprint(text: str, tokens: dict[str, Any]) -> dict[str, set[str]]:
    """Derive a module's evidence footprint from its prose."""
    prose = CODE_SPAN.sub("", text)
    experiments = set()
    for name in TOKEN.findall(prose):
        entry = tokens.get(name)
        key = _experiment_of(entry["pointer"]) if entry else None
        if key:
            experiments.add(key)
    labels = set(LABEL.findall(prose))
    return {
        "experiments": experiments,
        "figures": {label for label in labels if label.startswith("fig:")},
        "tables": {label for label in labels if label.startswith("tbl:")},
    }


def main() -> int:
    from gnn_chess.models import manifest

    registry = json.loads((MANUSCRIPT / "modules.json").read_text(encoding="utf-8"))
    tokens = _all_tokens()
    results = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    authored_figures = {
        f["label"]
        for f in json.loads((MANUSCRIPT / "figures.json").read_text(encoding="utf-8"))["figures"]
    }
    bib_keys = set(BIB_KEY.findall((MANUSCRIPT / "references.bib").read_text(encoding="utf-8")))

    problems: list[str] = []
    if registry.get("schema") != SCHEMA:
        problems.append(f"modules.json schema must be {SCHEMA}")
    modules = registry["modules"]
    files = {p.name for p in MANUSCRIPT.glob("*.md")} - SKIP
    registered = [m["file"] for m in modules]
    for name in sorted(files - set(registered)):
        problems.append(f"{name} is not registered in modules.json")
    for name in registered:
        if name not in files:
            problems.append(f"{name} is registered but missing")
    if registered != sorted(registered):
        problems.append("modules.json must list files in render (filename) order")

    texts = {
        m["file"]: (MANUSCRIPT / m["file"]).read_text(encoding="utf-8")
        for m in modules
        if m["file"] in files
    }
    cited_experiments: set[str] = set()
    placed_figures: dict[str, str] = {}
    for module in modules:
        name = module["file"]
        if name not in texts:
            continue
        text = texts[name]
        derived = footprint(text, tokens)
        for field in ("experiments", "figures", "tables"):
            declared = set(module.get(field, []))
            if declared != derived[field]:
                missing = sorted(derived[field] - declared)
                extra = sorted(declared - derived[field])
                problems.append(
                    f"{name}: {field} undeclared {missing}, declared but unused {extra}"
                )
        cited_experiments |= derived["experiments"]
        for label in derived["figures"]:
            if label in placed_figures:
                problems.append(f"{label} is defined in {placed_figures[label]} and {name}")
            placed_figures[label] = name
        if module.get("kind") in EVIDENCE_KINDS:
            if not derived["experiments"] and "@sec:results" not in text:
                problems.append(f"{name} cites no measured evidence (tokens or @sec:results)")
            if not any(word in text.lower() for word in LIMIT_WORDS):
                problems.append(f"{name} states no limits of its evidence")

    for key in sorted(set(results["experiments"]) - cited_experiments):
        problems.append(f"experiment {key} is in output/results.json but cited by no module")
    for label in sorted(authored_figures - set(placed_figures)):
        problems.append(f"{label} is in figures.json but placed in no module")

    covered = {f for m in modules for f in m.get("families", [])}
    packaged = {entry["family"] for entry in manifest()["models"].values()}
    for family in sorted(packaged - covered):
        problems.append(f"family {family} has no manuscript module")

    corpus = "\n".join(CODE_SPAN.sub("", t) for t in texts.values())
    corpus += "\n" + (MANUSCRIPT / "preamble.md").read_text(encoding="utf-8")
    defined = set(LABEL.findall(corpus))
    referenced = set(CROSSREF.findall(corpus))
    for label in sorted(referenced - defined):
        problems.append(f"cross-reference @{label} names no label")
    for label in sorted(defined - referenced):
        if label.startswith(("fig:", "tbl:")):
            problems.append(f"{label} is defined but never referenced")
    for name, text in texts.items():
        prose = CODE_SPAN.sub("", text)
        for match in CROSSREF_AT.finditer(prose):
            before = prose[: match.start()]
            lead = before.rstrip(" \n*_")  # a bold or italic run-in lead still starts a sentence
            if not lead.strip() or lead.endswith((".", ":")) or before.endswith("\n\n"):
                problems.append(
                    f"{name}: @{match.group(1)} starts a sentence (rendered in lower case)"
                )
    for key in sorted(set(CITATION.findall(corpus)) - bib_keys):
        problems.append(f"citation @{key} is not in references.bib")

    stale = subprocess.run(
        [sys.executable, "scripts/manuscript/build_supplements.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if stale.returncode != 0:
        problems.append(stale.stderr.strip() or "generated supplements are stale")
    for problem in problems:
        print(problem, file=sys.stderr)
    print(
        f"{len(modules)} modules, {len(packaged)} model families, "
        f"{len(cited_experiments)} experiments, {len(placed_figures)} figures: "
        f"{len(problems)} problems"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
