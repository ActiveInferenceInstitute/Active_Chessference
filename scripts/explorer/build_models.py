"""Build the self-contained model explorer: output/web/model_explorer.html.

One page for every packaged GNN document, each parsed with the pinned upstream
parser (``gnn_chess.models.load``): its family, tier, digest and parser; its
state-space variables and connections (a table and a small factor graph); and
every declared tensor as an interactive heatmap. The arrays, axis names, colour
scales, the endgame sidecar summaries and the Kriegspiel tensors at the stated
position are the ones the matrix figures draw (``gnn_chess.viz.fig_matrices``),
and how each tensor is drawn or why it is not is read from
``fig_matrices.inventory()``. 3-D tensors carry every slice.

The page needs no network: script, styles and data are inline. The output is
byte-deterministic (no timestamps, sorted keys); ``--check`` fails when the
committed page differs from a fresh build.

    uv run --locked --no-sync python scripts/explorer/build_models.py
    uv run --locked --no-sync python scripts/explorer/build_models.py --check
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "web" / "model_explorer.html"
TEMPLATE = Path(__file__).with_name("model_template.html")
STOPS = 256  # matplotlib's colour-map resolution, so the page shows the figure's colours
GROUPED = re.compile(r"^([so]_[fm])(\d+)$")
SQUARE = re.compile(r"\b[a-h][1-8]\b")


def _number(value: float) -> float | int | None:
    """Exact JSON for one value: integers without a decimal point, NaN as null."""
    if not math.isfinite(value):
        return None
    return int(value) if value == int(value) and abs(value) < 2**53 else value


def _axis(axis: Any) -> dict[str, Any]:
    return {"title": axis.title, "labels": list(axis.labels)}


def _view(view: Any) -> dict[str, Any]:
    from gnn_chess.viz.fig_matrices import colour_range

    value = np.asarray(view.value, dtype=np.float64)
    low, high = colour_range(view.scale, value)
    return {
        "axes": [_axis(axis) for axis in view.axes],
        "detail": view.detail,
        "heading": view.heading,
        "range": [_number(low), _number(high)],
        "scale": view.scale,
        "shape": list(value.shape),
        "style": view.style,
        "values": [_number(float(v)) for v in value.reshape(-1)],
    }


def _role(spec: Any, name: str) -> str:
    ontology = spec.ontology.get(name, "")
    roles = {
        "HiddenState": "state",
        "NextHiddenState": "state",
        "Observation": "observation",
        "Action": "action",
        "PolicyVector": "action",
        "ExpectedFreeEnergy": "efe",
        "Time": "time",
    }
    if ontology in roles:
        return roles[ontology]
    for prefix, role in (("A", "likelihood"), ("B", "transition"), ("C", "preference")):
        if re.match(rf"^{prefix}(?:_|$)", name):
            return role
    if name == "E" or name.startswith("gamma"):  # habit and policy precision: the policy column
        return "policy"
    if re.match(r"^D(?:_|$)", name):
        return "prior"
    return "parameter"


def _graph(spec: Any, tensors: set[str]) -> dict[str, Any]:
    """Nodes and edges of the factor graph; runs of three or more indexed factors or
    modalities that differ only in their square (``s_f0`` … ``s_f63``) become one node."""
    dimensions = spec.dimension_names()
    names = [name for name in spec.variables if name not in dimensions]
    group: dict[str, str] = {}
    nodes: list[dict[str, Any]] = []
    k = 0
    while k < len(names):
        name = names[k]
        match = GROUPED.match(name)
        run = [name]
        if match is not None:

            def key(var: str) -> tuple[Any, ...]:
                v = spec.variables[var]
                return (v.dimensions, spec.ontology.get(var), SQUARE.sub("#", v.comment or ""))

            j = k + 1
            while j < len(names):
                nxt = GROUPED.match(names[j])
                if nxt is None or nxt.group(1) != match.group(1) or key(names[j]) != key(name):
                    break
                if int(nxt.group(2)) != int(match.group(2)) + (j - k):
                    break
                run.append(names[j])
                j += 1
        if len(run) < 3:
            run = [name]
        label = name if len(run) == 1 else f"{run[0]}…{run[-1]}"
        for member in run:
            group[member] = label
        nodes.append(
            {
                "id": label,
                "count": len(run),
                "role": _role(spec, name),
                "tensor": name if name in tensors else None,
            }
        )
        k += len(run)
    edges: list[list[Any]] = []
    seen: set[tuple[str, str, bool]] = set()
    for source, kind, target in spec.connections:
        a, b = group[source], group[target]
        directed = kind != "undirected"
        if a == b or (a, b, directed) in seen or (not directed and (b, a, False) in seen):
            continue
        seen.add((a, b, directed))
        edges.append([a, b, directed])
    return {"edges": edges, "nodes": nodes}


def _declared(variable: Any) -> str:
    """A variable's declared dimensions, symbolic ones by name (``num_attempts,1``)."""
    dims = zip(variable.dimensions, variable.references, strict=True)
    return ",".join(ref or str(dim) for dim, ref in dims)


def _family_order(family: str, name: str) -> tuple[int, str]:
    digits = re.search(r"\d+", family)
    return (int(digits.group()) if digits else 99, name)


def _model(name: str, entry: dict[str, Any], inventory: list[dict[str, str]]) -> dict[str, Any]:
    from gnn_chess.models import load
    from gnn_chess.viz.fig_matrices import endgame_summaries, tensor_views

    spec = load(name)
    rows = [row for row in inventory if row["model"] == name]
    tensors = []
    for row in rows:
        tensor = row["tensor"]
        views = tensor_views(spec, tensor)
        if row["drawn"] == "summary":
            views = endgame_summaries(spec)
        tensors.append(
            {
                "comment": (spec.variables[tensor].comment or "").strip(),
                "drawn": row["drawn"],
                "file": row["file"],
                "kind": row["kind"],
                "name": tensor,
                "note": row["note"],
                "panels": row["panels"],
                "shape": row["shape"],
                "views": [_view(view) for view in views],
            }
        )
    variables = [
        {
            "comment": (v.comment or "").strip(),
            "name": v.name,
            "ontology": spec.ontology.get(v.name, ""),
            "role": _role(spec, v.name),
            "shape": f"[{_declared(v)}]",
            "type": v.data_type,
        }
        for v in spec.variables.values()
    ]
    annotation = " ".join(spec.sections.get("ModelAnnotation", "").split())
    return {
        "annotation": annotation,
        "connections": [[s, "-" if k == "undirected" else ">", t] for s, k, t in spec.connections],
        "family": entry["family"],
        "file": entry["file"],
        "graph": _graph(spec, {row["tensor"] for row in rows}),
        "name": name,
        "origin": entry.get("origin", ""),
        "parameters": {key: str(value) for key, value in spec.model_parameters.items()},
        "sha256": entry["sha256"],
        "tensors": tensors,
        "tier": entry["tier"],
        "title": spec.model_name,
        "variables": variables,
    }


def _colour_maps() -> dict[str, list[str]]:
    from matplotlib.colors import to_hex

    from gnn_chess.viz.fig_matrices import COLOUR_MAPS
    from gnn_chess.viz.figures import pyplot

    plt = pyplot()
    maps = {}
    for scale, name in COLOUR_MAPS.items():
        cmap = plt.get_cmap(name).resampled(STOPS)
        maps[scale] = [to_hex(cmap(k)) for k in range(STOPS)]
    return maps


def build() -> dict[str, Any]:
    from gnn_chess.models import load, manifest
    from gnn_chess.viz.fig_matrices import MISSING_COLOUR, inventory, stated_position

    entries = manifest()["models"]
    inv = inventory()
    order = sorted(entries, key=lambda n: _family_order(entries[n]["family"], n))
    parser = load(order[0]).parser
    position = stated_position()
    return {
        "colours": _colour_maps(),
        "missing": MISSING_COLOUR,
        "models": [_model(name, entries[name], inv) for name in order],
        "parser": parser.to_json() if parser is not None else None,
        "position": {"fen": position.fen, "label": position.label, "source": position.source},
    }


def render(data: dict[str, Any]) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return template.replace("__DATA__", payload.replace("</", "<\\/"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if the page is stale")
    args = parser.parse_args(argv)
    data = build()
    page = render(data)
    relative = OUT.relative_to(ROOT)
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else None
        if current != page:
            print(
                f"{relative} is stale: run scripts/explorer/build_models.py and commit it",
                file=sys.stderr,
            )
            return 1
        print(f"{relative} is current ({len(page.encode())} bytes)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {relative} ({OUT.stat().st_size} bytes, {len(data['models'])} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
