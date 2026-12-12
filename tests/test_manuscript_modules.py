"""Contract tests for the manuscript module registry and its checker."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def _checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_modules", ROOT / "scripts" / "manuscript" / "check_modules.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_footprint_derives_experiments_figures_and_tables() -> None:
    checker = _checker()
    tokens = {
        "A_X": {"pointer": "/experiments/A/result/x"},
        "B_Y": {"pointer": "/experiments/B/result/y"},
    }
    text = (
        "We saw {{A_X}} and {{B_Y}}; `{{C_Z}}` is syntax.\n\n"
        "![cap](../output/figures/a.png){#fig:alpha}\n\n"
        ": table {#tbl:beta}\n"
    )
    fp = checker.footprint(text, tokens)
    assert fp == {"experiments": {"A", "B"}, "figures": {"fig:alpha"}, "tables": {"tbl:beta"}}


def test_crossref_and_citation_patterns() -> None:
    checker = _checker()
    text = "See @fig:alpha, @sec:results. and [@friston2017deep; @baker2009inverse]."
    assert set(checker.CROSSREF.findall(text)) == {"fig:alpha", "sec:results"}
    assert set(checker.CITATION.findall(text)) == {"friston2017deep", "baker2009inverse"}
    assert checker.CITATION.findall("mail user@example.org") == []


def test_registry_is_v2_and_in_render_order() -> None:
    registry = json.loads(
        (ROOT / "docs" / "manuscript" / "modules.json").read_text(encoding="utf-8")
    )
    assert registry["schema"] == "gnn-chess-manuscript-modules/v2"
    files = [m["file"] for m in registry["modules"]]
    assert files == sorted(files)
    kinds = {m["kind"] for m in registry["modules"]}
    assert kinds <= {"front", "core", "family", "analysis", "synthesis", "supplement", "back"}


def test_checker_passes_on_the_committed_manuscript() -> None:
    assert _checker().main() == 0


def _binder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "bind_tokens", ROOT / "scripts" / "manuscript" / "bind_tokens.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_token_families_expand_lists_objects_and_wildcards() -> None:
    binder = _binder()
    document = {
        "experiments": {
            "X": {
                "result": {
                    "ratings": [
                        {"player": "gnn-h2", "elo": 10.5, "low": None},
                        {"player": "random", "elo": 0.0, "low": -3.0},
                    ],
                    "sweeps": {
                        "epistemic": {"points": [{"player": "gnn-h2-epi4", "elo": 7.0}]},
                        "depth": {"points": [{"player": "gnn-h1", "elo": 1.0}]},
                    },
                    "compute": {"gnn-h1": {"evaluations_per_move": 28.0}},
                }
            }
        }
    }
    fields = {
        "ELO": {"pointer": "elo", "format": "fixed:0"},
        "LOW": {"pointer": "low", "format": "fixed:0"},
    }
    listed = binder.expand_family(
        {"prefix": "X", "each": "/experiments/X/result/ratings", "key": "player", "fields": fields},
        document,
    )
    assert set(listed) == {"X_GNN_H2_ELO", "X_RANDOM_ELO", "X_RANDOM_LOW"}  # null low skipped
    assert listed["X_RANDOM_LOW"]["pointer"] == "/experiments/X/result/ratings/1/low"
    wild = binder.expand_family(
        {
            "prefix": "S",
            "each": "/experiments/X/result/sweeps/*/points",
            "key": "player",
            "fields": {"ELO": {"pointer": "elo", "format": "fixed:0"}},
        },
        document,
    )
    assert set(wild) == {"S_EPISTEMIC_GNN_H2_EPI4_ELO", "S_DEPTH_GNN_H1_ELO"}
    objects = binder.expand_family(
        {
            "prefix": "C",
            "each": "/experiments/X/result/compute",
            "fields": {"EVALS": {"pointer": "evaluations_per_move", "format": "fixed:0"}},
        },
        document,
    )
    assert objects == {
        "C_GNN_H1_EVALS": {
            "pointer": "/experiments/X/result/compute/gnn-h1/evaluations_per_move",
            "format": "fixed:0",
            "about": "gnn-h1 evals",
        }
    }
