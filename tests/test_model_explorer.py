"""The model explorer page: every packaged model and declared tensor, self-contained, stable."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from gnn_chess.models import load, manifest, model_names
from gnn_chess.viz import fig_matrices

ROOT = Path(__file__).resolve().parents[1]


def _builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_models", ROOT / "scripts" / "explorer" / "build_models.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built() -> tuple[ModuleType, dict[str, Any]]:
    builder = _builder()
    return builder, builder.build()


def test_every_model_and_declared_tensor_is_on_the_page(
    built: tuple[ModuleType, dict[str, Any]],
) -> None:
    _, data = built
    models = {m["name"]: m for m in data["models"]}
    assert set(models) == set(model_names())
    inventory = fig_matrices.inventory()
    for name, model in models.items():
        entry = manifest()["models"][name]
        assert (model["family"], model["tier"], model["sha256"]) == (
            entry["family"],
            entry["tier"],
            entry["sha256"],
        )
        spec = load(name)
        assert [v["name"] for v in model["variables"]] == list(spec.variables)
        assert len(model["connections"]) == len(spec.connections)
        rows = [r for r in inventory if r["model"] == name]
        assert [t["name"] for t in model["tensors"]] == [r["tensor"] for r in rows]
        for tensor, row in zip(model["tensors"], rows, strict=True):
            # how a tensor is drawn, and why one is not, is the inventory's own text
            assert (tensor["drawn"], tensor["note"]) == (row["drawn"], row["note"])
            assert bool(tensor["views"]) == (row["drawn"] != "not drawn"), (name, row)
            for view in tensor["views"]:
                assert len(view["values"]) == math.prod(view["shape"])
                assert [len(a["labels"]) for a in view["axes"]] == view["shape"]
                assert view["scale"] in data["colours"]


def test_inline_values_are_exact_and_3d_tensors_keep_every_slice(
    built: tuple[ModuleType, dict[str, Any]],
) -> None:
    _, data = built
    hexapawn = next(m for m in data["models"] if m["name"] == "hexapawn_m0_black")
    b = next(t for t in hexapawn["tensors"] if t["name"] == "B_f0")
    (view,) = b["views"]
    value = fig_matrices.canonical(load("hexapawn_m0_black"), "B_f0")
    assert view["shape"] == list(value.shape)
    assert view["values"] == [float(v) for v in value.reshape(-1)]
    kriegspiel = next(m for m in data["models"] if m["name"] == "kriegspiel_krk_m9")
    a_m0 = next(t for t in kriegspiel["tensors"] if t["name"] == "A_m0")
    position = fig_matrices.stated_position()
    assert a_m0["views"][0]["axes"][2]["labels"] == list(position.attempts)
    assert a_m0["note"].startswith(f"at position {position.label}")
    assert data["position"]["fen"] == position.fen
    endgame = next(m for m in data["models"] if m["name"] == "endgame_krk_m3")
    b_f0 = next(t for t in endgame["tensors"] if t["name"] == "B_f0")
    assert b_f0["drawn"] == "summary" and len(b_f0["views"]) == 3
    assert all("summary" in (v["heading"] or v["detail"]) for v in b_f0["views"])


def test_page_is_self_contained_and_deterministic(
    built: tuple[ModuleType, dict[str, Any]],
) -> None:
    builder, data = built
    page = builder.render(data)
    assert "__DATA__" not in page
    assert not re.search(r"https?://", page)
    assert not re.search(r"<(?:link|img|iframe)\b|\bsrc=|@import|\bfetch\(", page)
    assert builder.render(builder.build()) == page
    payload = page.split("const DATA = ", 1)[1].split(";\nconst $", 1)[0]
    assert json.loads(payload.replace("<\\/", "</")) == json.loads(json.dumps(data))
    assert len(page.encode()) < 10_000_000
    # the probability colours are the house style's map, sampled at matplotlib's resolution
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    probability = colormaps[fig_matrices.COLOUR_MAPS["probability"]]
    assert data["colours"]["probability"][0] == to_hex(probability(0))
    assert data["colours"]["probability"][-1] == to_hex(probability(probability.N - 1))
    # Keep every sampled scale printable in neutral and red inks.
    for samples in data["colours"].values():
        for colour in samples:
            red, green, blue = bytes.fromhex(colour[1:])
            assert red >= green == blue
    signed = data["colours"]["diverging"]
    assert signed[0] == "#a01212"
    assert signed[-1] == "#171717"
