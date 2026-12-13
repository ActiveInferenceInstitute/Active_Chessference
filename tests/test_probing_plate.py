"""The additional graphical abstract uses E17's fixed-position and paired designs."""

import copy
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest
import yaml

from gnn_chess.viz.figures import discover

ROOT = Path(__file__).resolve().parents[1]


def _results() -> dict[str, Any]:
    return json.loads((ROOT / "output/results.json").read_text())


def test_plate_rejects_missing_contrasts(tmp_path: Path) -> None:
    build = discover()["ga_probing"].build
    assert build({}, tmp_path) == []
    receipt = _results()
    rows = receipt["experiments"]["E17"]["result"]["benefits"]["posterior_10"]
    rows.pop()
    with pytest.raises(ValueError, match="paired"):
        build(receipt, tmp_path)
    assert not list(tmp_path.iterdir())


def test_probing_plate_uses_the_recorded_contrasts(tmp_path: Path) -> None:
    from gnn_chess.viz.fig_probing_summary import paired_rows

    receipt = _results()
    result = receipt["experiments"]["E17"]["result"]
    pairs = paired_rows(result)
    assert [r["benefit"] for _, r in pairs] == [0.065, 0.019, -0.012, 0.013]
    assert [r["js_typed"] for r, _ in pairs] == [0.16534, 0.06154, 0.01411, 0.00111]
    build = discover()["ga_probing"].build
    (first,) = build(receipt, tmp_path)
    data = first.read_bytes()
    assert struct.unpack(">II", data[16:24]) == (2100, 2100)
    (second,) = build(copy.deepcopy(receipt), tmp_path)
    assert second.read_bytes() == data
    pairs[0][1]["benefit"] += 0.002
    (changed,) = build(receipt, tmp_path)
    assert changed.read_bytes() != data


def test_opening_pages_match_the_figure_manifest() -> None:
    paper = ROOT / "docs/manuscript"
    figures = ROOT / "output/figures"
    config = yaml.safe_load((paper / "config.yaml").read_text())["paper"]
    names = ("ga_models", "ga_agent", "ga_probing", "ga_strength")
    docs = [f"00_ga{i}_{n[3:]}.md" for i, n in enumerate(names, 1)]
    assert config["frontmatter"] == docs
    assert config["cover"]["image"] == "figures/cover.png"
    manifest = json.loads((figures / "manifest.json").read_text())
    for section, name in zip(docs, names, strict=True):
        assert f"output/figures/{name}.png" in (paper / section).read_text()
    digests = set()
    for name in ("cover", *names):
        image = figures / f"{name}.png"
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        assert digest == manifest[name]["files"][f"output/figures/{name}.png"]
        digests.add(digest)
    assert len(digests) == 5
