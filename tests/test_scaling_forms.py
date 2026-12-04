"""E15 scaling laws: the fitters, model selection, the experiment and its figures.

Everything here runs on synthetic data written to temporary files; the real
receipt is not required.
"""

from __future__ import annotations

import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnn_chess.experiments import e15_scaling_forms as e15
from gnn_chess.rating import forms
from gnn_chess.viz import fig_scaling

X = np.linspace(1.4, 4.3, 12)
#: Known parameters per form, in ``forms.FORMS[form].parameters`` order. The logistic's
#: k and x0 lie between grid nodes, so recovering them exercises the refinement.
TRUTH = {
    "linear": [400.0, 150.0],
    "quadratic": [50.0, 480.0, -64.0],
    "power": [1000.0, 380.0, 0.5],
    "logistic": [600.0, 1000.0, 3.0, 2.6],
}
SD = 5.0


def _whiten(n: int, sd: float = SD) -> np.ndarray:
    return forms.diagonal_whitener(np.full(n, 1.0 / sd**2))


def _clean(form: str, x: np.ndarray = X) -> np.ndarray:
    return forms.predict(form, np.array(TRUTH[form]), x, float(x.min()))[0]


@pytest.mark.parametrize("form", list(TRUTH))
def test_each_fitter_recovers_known_parameters(form: str) -> None:
    fit = forms.fit(form, X, _clean(form), _whiten(X.size))
    assert fit.params.shape == (1, forms.FORMS[form].k)
    assert not fit.at_bound[0]
    # Measured: linear, quadratic and power recover to 1e-9; the logistic to 1e-4
    # (k 2.99989, x0 2.599997, E_low 599.997).
    assert fit.params[0] == pytest.approx(TRUTH[form], rel=1e-3, abs=1e-2)
    assert fit.chi2[0] < 1e-4


def test_replicate_fits_equal_one_at_a_time_fits() -> None:
    rng = np.random.default_rng(7)
    rows = _clean("power") + rng.normal(0.0, 20.0, (3, X.size))
    together = forms.fit("power", X, rows, _whiten(X.size, 20.0))
    for i, row in enumerate(rows):
        alone = forms.fit("power", X, row, _whiten(X.size, 20.0))
        assert together.params[i] == pytest.approx(alone.params[0], rel=1e-9)
        assert together.chi2[i] == pytest.approx(alone.chi2[0], rel=1e-9)


def test_alpha_near_zero_is_flagged_as_a_bound() -> None:
    """A straight line has no saturation: the power law runs to its smallest alpha."""
    fit = forms.fit("power", X, _clean("linear"), _whiten(X.size))
    assert fit.at_bound[0]
    assert fit.params[0, 2] == pytest.approx(forms.ALPHA_BOUNDS[0], rel=1e-2)


@pytest.mark.parametrize("form", list(TRUTH))
def test_selection_picks_the_generating_form_on_clean_data(form: str) -> None:
    y = _clean(form)
    scores = np.array(
        [
            forms.aicc(forms.fit(f, X, y, _whiten(X.size)).chi2[0], g.k, X.size)
            for f, g in forms.FORMS.items()
        ]
    )
    weights = forms.akaike_weights(scores)
    assert weights.sum() == pytest.approx(1.0)
    assert list(forms.FORMS)[int(np.argmax(weights))] == form


def test_bootstrap_selection_prefers_the_generating_form_under_noise() -> None:
    rng = np.random.default_rng(11)
    rows = _clean("power") + rng.normal(0.0, SD, (100, X.size))
    scores = np.stack(
        [
            forms.aicc(forms.fit(f, X, rows, _whiten(X.size)).chi2, g.k, X.size)
            for f, g in forms.FORMS.items()
        ],
        axis=1,
    )
    share = np.bincount(np.argmin(scores, axis=1), minlength=4) / len(rows)
    # Measured: 0.985 of 200 such replicates select the power law.
    assert share[list(forms.FORMS).index("power")] > 0.9


@pytest.mark.parametrize("form", list(TRUTH))
def test_slope_is_the_derivative_of_the_law(form: str) -> None:
    params, x_ref, h = np.array(TRUTH[form]), float(X.min()), 1e-6
    points = np.array([1.7, 2.6, 3.9])
    numeric = (
        forms.predict(form, params, points + h, x_ref)
        - forms.predict(form, params, points - h, x_ref)
    ) / (2 * h)
    assert forms.slope(form, params, points, x_ref)[0] == pytest.approx(numeric[0], rel=1e-5)


def test_ninety_percent_point_of_each_saturating_law() -> None:
    x_ref = float(X.min())
    power = np.array(TRUTH["power"])
    assert forms.x_at_fraction("power", power, x_ref, 0.9)[0] == pytest.approx(x_ref + 1 / 0.5)
    logistic = np.array(TRUTH["logistic"])
    x90 = forms.x_at_fraction("logistic", logistic, x_ref, 0.9)[0]
    start = forms.predict("logistic", logistic, np.array([x_ref]), x_ref)[0, 0]
    reached = forms.predict("logistic", logistic, np.array([x90]), x_ref)[0, 0]
    assert reached - start == pytest.approx(0.9 * (logistic[1] - start))
    with pytest.raises(ValueError, match="no upper asymptote"):
        forms.x_at_fraction("quadratic", np.array(TRUTH["quadratic"]), x_ref, 0.9)


def test_aicc_penalty_and_leave_one_out() -> None:
    assert forms.aicc(0.0, 2, 12) == pytest.approx(4 + 12 / 9)
    with pytest.raises(ValueError, match="more than 5 points"):
        forms.aicc(0.0, 4, 5)
    errors, at_bound = forms.leave_one_out(
        "linear", X, _clean("linear"), np.eye(X.size) * SD**2, float(X.min())
    )
    assert np.max(np.abs(errors)) < 1e-8
    assert not at_bound.any()


# The experiment on a synthetic receipt -----------------------------------------------------

COSTS = {
    "gnn-h1": 27.0,
    "gnn-h2": 1100.0,
    "gnn-h3-b1": 2200.0,
    "gnn-meta": 2600.0,
    "gnn-h3": 6000.0,
    "gnn-h4": 7200.0,
    "gnn-h3-b8": 10000.0,
    "gnn-h4-b4": 19000.0,
}
POOLED = ["gnn-h1", "gnn-h2", "gnn-h3-b1", "gnn-h3", "gnn-h3-b8", "gnn-h4", "gnn-h4-b4"]
DEPTH = ["gnn-h1", "gnn-h2", "gnn-h3", "gnn-h4"]


def _receipt(root: Path, replicates: int = 60) -> Path:
    """An E14-shaped receipt whose point ratings follow a power law exactly."""
    rng = np.random.default_rng(3)
    x = np.log10(np.array(list(COSTS.values())))
    elo = forms.predict("power", np.array([1000.0, 380.0, 0.5]), x, float(x.min()))[0]
    shift = rng.normal(0.0, 20.0, (replicates, 1))  # a common shift correlates the ratings
    boot = elo + shift + rng.normal(0.0, 35.0, (replicates, x.size))
    names = list(COSTS)
    boot_doc = {n: [round(float(v), 2) for v in boot[:, i]] for i, n in enumerate(names)}
    boot_doc["random"] = [0.0] * replicates
    ratings = [
        {
            "player": n,
            "elo": round(float(elo[i]), 1),
            "low": round(float(np.percentile(boot[:, i], 2.5)), 1),
            "high": round(float(np.percentile(boot[:, i], 97.5)), 1),
        }
        for i, n in enumerate(names)
    ] + [{"player": "random", "elo": 0.0, "low": 0.0, "high": 0.0}]
    compute = {
        n: {"evaluations_per_move": c, "seconds_per_move": c * 2.4e-4} for n, c in COSTS.items()
    }
    compute["random"] = {"evaluations_per_move": 0.0, "seconds_per_move": 6e-5}
    point = {r["player"]: r["elo"] for r in ratings}
    steps = []
    for lo, hi in pairwise(DEPTH):
        diff = boot[:, names.index(hi)] - boot[:, names.index(lo)]
        steps.append(
            {
                "from": lo,
                "to": hi,
                "elo_gain": round(point[hi] - point[lo], 1),
                "interval": [round(float(v), 1) for v in np.percentile(diff, [2.5, 97.5])],
            }
        )
    e14 = {
        "protocol": {"joint_games": 1234},
        "bootstrap_file": "output/tournament/boot.json",
        "joint_ratings": ratings,
        "compute": compute,
        "pooled": {"players": POOLED},
        "sweeps": {"depth": {"points": [{"player": n} for n in DEPTH], "steps": steps}},
    }
    (root / "output" / "tournament").mkdir(parents=True)
    (root / "output" / "tournament" / "boot.json").write_text(json.dumps(boot_doc))
    receipt = root / "output" / "results.json"
    receipt.write_text(
        json.dumps({"experiments": {"E14": {"result": e14, "environment": {"commit": "abc"}}}})
    )
    return receipt


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("e15")
    result = e15.run_from(_receipt(root), root, quick=False)
    return root, result


def test_experiment_runs_on_a_synthetic_receipt(synthetic: tuple[Path, dict[str, Any]]) -> None:
    _, result = synthetic
    assert result["source"] == {
        "experiment": "E14",
        "joint_games": 1234,
        "bootstrap_file": "output/tournament/boot.json",
        "replicates": 60,
        "e14_commit": "abc",
    }
    for axis in e15.AXES:
        for name, n in (("depth_width", len(POOLED)), ("all_gnn", len(COSTS))):
            block = result[axis][name]
            assert block["n"] == n and block["cheapest"] == "gnn-h1"
            weights = [f["akaike_weight"] for f in block["forms"].values()]
            selected = [f["selected_fraction"] for f in block["forms"].values()]
            assert sum(weights) == pytest.approx(1.0, abs=2e-3)
            assert sum(selected) == pytest.approx(1.0, abs=2e-3)
            assert list(block["forms"]["power"]["per_doubling"]) == DEPTH
            assert block["forms"]["quadratic"]["peak"]["p_concave"] >= 0.0
    ev = result["evaluations"]["depth_width"]
    # The point ratings lie exactly on a power law, so it has chi2 0 and the most weight.
    assert ev["best"] == "power" and ev["best_saturating"] == "power"
    power = ev["forms"]["power"]
    fitted = power["parameters"]
    assert fitted["E_inf"] == pytest.approx(1000.0, abs=0.5)
    assert fitted["G"] == pytest.approx(380.0, abs=0.5)
    assert fitted["alpha"] == pytest.approx(0.5, abs=0.002)
    saturation = power["saturation"]
    assert saturation["cost"] == pytest.approx(27.0 * 10 ** (1 / fitted["alpha"]), rel=5e-3)
    assert saturation["beyond_observed"] is False
    first = ev["steps"][0]
    assert first["observed"]["per_doubling"] == pytest.approx(
        first["elo_gain"] / math.log2(1100 / 27), abs=0.051
    )
    assert ev["steps"][2]["observed"] is None  # h3 -> h4 costs x1.2, under sqrt 2
    lines = e15.render(result)
    text = "\n".join(lines)
    assert "| saturating power law |" in text and "Best saturating form" in text
    assert "against seconds" in text
    # The receipt is stored with sorted keys; rendering it must keep the laws' order.
    stored = json.loads(json.dumps(result, sort_keys=True))
    assert e15.render(stored) == lines


def test_quick_mode_uses_fewer_replicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e15, "QUICK_REPLICATES", 20)
    receipt = _receipt(tmp_path, replicates=30)
    assert e15.run_from(receipt, tmp_path, quick=True)["source"]["replicates"] == 20


def test_missing_inputs_fail_clearly(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="run E14 first"):
        e15.run_from(tmp_path / "results.json", tmp_path, quick=True)
    receipt = tmp_path / "results.json"
    receipt.write_text(json.dumps({"experiments": {}}))
    with pytest.raises(RuntimeError, match="needs E14"):
        e15.run_from(receipt, tmp_path, quick=True)
    receipt.write_text(
        json.dumps({"experiments": {"E14": {"result": {"bootstrap_file": "missing.json"}}}})
    )
    with pytest.raises(RuntimeError, match="bootstrap replicates"):
        e15.run_from(receipt, tmp_path, quick=True)


BUILDERS = (
    fig_scaling.build_scaling_forms,
    fig_scaling.build_marginal_returns,
    fig_scaling.build_scaling_selection,
)
NAMES = ["scaling_forms.png", "marginal_returns.png", "scaling_selection.png"]


def _figure_inputs(synthetic: tuple[Path, dict[str, Any]]) -> tuple[Path, dict[str, Any]]:
    root, result = synthetic
    e14 = json.loads((root / "output" / "results.json").read_text())["experiments"]["E14"]
    return root, {"experiments": {"E14": e14, "E15": {"result": result}}}


def test_scaling_figures_build(synthetic: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    root, results = _figure_inputs(synthetic)
    assert {f.name for f in fig_scaling.FIGURES} == {n.removesuffix(".png") for n in NAMES}
    files = [f for build in BUILDERS for f in build(results, tmp_path, root)]
    assert [f.name for f in files] == NAMES
    assert all(f.stat().st_size > 10_000 for f in files)
    assert all(build({}, tmp_path, root) == [] for build in BUILDERS)


@pytest.mark.slow
def test_scaling_figures_are_deterministic(
    synthetic: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    root, results = _figure_inputs(synthetic)
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        out.mkdir()
        files = [f for build in BUILDERS for f in build(results, out, root)]
        digests.append([hashlib.sha256(f.read_bytes()).hexdigest() for f in files])
    assert digests[0] == digests[1]
