"""GNN conformance: pinned parser, manifest, drift guard and cross-boundary binding."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gnn_chess.encode.features import FEATURE_NAMES
from gnn_chess.encode.square_factor import FACTOR_SIZES
from gnn_chess.generate import MODELS, generate
from gnn_chess.generate.hexapawn import derive
from gnn_chess.gnn.binding import (
    bind_full_board,
    bind_hexapawn,
    bind_strategic,
    canonical_b,
    check_full_board,
)
from gnn_chess.gnn.spec import GNNSpecError, parse_gnn, verified_parser
from gnn_chess.models import load, model_bytes, model_names

ROOT = Path(__file__).resolve().parents[1]


def test_pinned_parser_is_verified() -> None:
    identity = verified_parser()
    pin = json.loads((ROOT / ".github" / "gnn-pin.json").read_text())
    assert identity.version == pin["tag"].removeprefix("v")
    assert identity.commit == pin["commit"]


def test_pin_lists_every_packaged_model() -> None:
    pin = json.loads((ROOT / ".github" / "gnn-pin.json").read_text())
    assert sorted(pin["spec_files"]) == sorted(f"src/gnn_chess/models/{m.file}" for m in MODELS)


def test_generated_models_are_current(tmp_path: Path) -> None:
    assert generate(check=True) == []


def test_all_models_parse() -> None:
    assert set(model_names()) == {m.name for m in MODELS}
    for name in model_names():
        spec = load(name)
        assert spec.parser is not None
        assert spec.bindings["family"]


def test_tampered_model_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from gnn_chess import models

    original = models.manifest()
    tampered = json.loads(json.dumps(original))
    tampered["models"]["strategic_regime"]["sha256"] = "0" * 64
    monkeypatch.setattr(models, "manifest", lambda: tampered)
    with pytest.raises(GNNSpecError):
        model_bytes("strategic_regime")


@pytest.mark.parametrize("name", ["hexapawn_m0_white", "hexapawn_m0_black"])
def test_hexapawn_document_equals_oracle_derivation(name: str) -> None:
    model = bind_hexapawn(load(name))
    reference = derive(model.agent)
    for field in ("A_m0", "A_m1", "B_f0", "C_m0", "C_m1", "D_f0", "E", "legal_mask"):
        assert np.array_equal(getattr(model, field), getattr(reference, field)), field
    assert model.labels == reference.labels
    assert model.horizon == reference.horizon


def test_full_board_declaration_matches_code() -> None:
    spec = load("full_board_m5")
    assert check_full_board(spec) == []
    params = bind_full_board(spec)
    assert params.types.names == ("uniform", "materialist", "positional", "tactician")
    assert params.types.weights.shape == (4, len(FEATURE_NAMES))
    assert params.include_state_information is False
    assert len(FACTOR_SIZES) == 68
    assert spec.variables["s_f0"].dimensions[0] == 13
    assert spec.variables["u_c0"].references[0] == "num_legal_moves"


def test_full_board_check_detects_drift() -> None:
    spec = load("full_board_m5")
    text = model_bytes("full_board_m5").decode()
    broken = text.replace("chess:features=material,", "chess:features=materiel,")
    problems = check_full_board(parse_gnn(broken.encode(), path="broken"))
    assert any("features" in p for p in problems)
    assert spec.binding("rules_oracle") == "gnn_chess.oracle"


def test_strategic_exemplar_canonical_orientation() -> None:
    spec = load("strategic_regime")
    model = bind_strategic(spec)
    assert np.allclose(model.B.sum(axis=0), 1.0)
    # SPEC Appendix A: action 0 (consolidate), previous state 0 -> next (0.7, 0.3, 0.0).
    assert np.allclose(model.B[:, 0, 0], [0.7, 0.3, 0.0])
    assert np.allclose(canonical_b(spec, "B")[:, 2, 2], [0.1, 0.2, 0.7])
    assert model.actions == ("consolidate", "maintain", "attack")


def test_strategic_exemplar_inference_step() -> None:
    """One posterior update and the EFE of each stance, computed from the document."""
    from gnn_chess.aif.efe import ambiguity, risk, softmax

    model = bind_strategic(load("strategic_regime"))
    posterior = softmax(np.log(model.D) + np.log(model.A[2]))  # observe 'eval positive'
    assert np.allclose(posterior, np.array([0.2 * 0.1, 0.6 * 0.2, 0.2 * 0.7]) / 0.28)
    g = []
    for u in range(3):
        q_s = model.B[:, :, u] @ posterior
        g.append(risk(model.A @ q_s, model.C) + ambiguity(q_s, model.A))
    assert np.argmin(g) in (0, 1, 2) and np.all(np.isfinite(g))


def test_validator_script_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/validate_gnn_spec.py", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] and all(m["ok"] for m in report["models"].values())


def test_upstream_importer_reader_passes() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gnn.importers",
            "check",
            "--repo",
            ".",
            "--require-pointer",
            "--workflow",
            ".github/workflows/ci.yml",
            "--job",
            "gnn-conformance",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] and report["specs"]["count"] == len(MODELS)


def test_registries_discover_core_entries() -> None:
    from gnn_chess.experiments import discover as experiments
    from gnn_chess.gnn.families import registry
    from gnn_chess.viz.figures import discover as figures

    assert {"E1", "E5", "B"} <= set(experiments())
    assert {"M0", "M5+M6", "strategic_exemplar"} <= set(registry())
    assert isinstance(figures(), dict)
