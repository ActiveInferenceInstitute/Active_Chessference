"""Candidate laws of internal Elo against log compute, fitted by variable projection.

With ``x = log10(cost per move)`` and ``x_c`` the cheapest configuration's ``x``:

* ``linear``     ``E = a + b x``
* ``quadratic``  ``E = a + b x + c x^2``
* ``power``      ``E = E_inf - G (N / N_c)^(-alpha) = E_inf - G 10^(-alpha (x - x_c))``,
  ``alpha > 0``: a saturating power law in ``N`` whose gain from ``N_c`` to the
  asymptote is ``G``. A saturating exponential in ``x``, ``E_inf - A exp(-r x)``,
  is the same law with ``alpha = r / ln 10``, so it is not a separate candidate.
* ``logistic``   ``E = E_low + (E_inf - E_low) / (1 + exp(-k (x - x0)))``, ``k > 0``:
  a sigmoid in ``x`` with both asymptotes free.

Every law is linear in all but at most two parameters. Those are found by a
grid search refined by golden-section search, and the linear ones by
(generalised) least squares at each trial value: variable projection (Golub
and Pereyra, 1973). Fits are vectorised over response vectors, so one call fits
the point ratings or every bootstrap replicate. NumPy only.

Residuals are whitened by a matrix ``W`` with ``W cov W^T = I``: for
independent errors ``W = diag(1 / sd)``, the inverse-variance weights of E13
and E14. The returned ``chi2`` is the whitened residual sum of squares.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Form:
    key: str
    label: str
    formula: str
    parameters: tuple[str, ...]

    @property
    def k(self) -> int:
        """Number of fitted parameters of the mean (the noise variances are known)."""
        return len(self.parameters)


FORMS: dict[str, Form] = {
    f.key: f
    for f in (
        Form("linear", "linear in log N", "E = a + b x", ("intercept", "slope")),
        Form("quadratic", "quadratic in log N", "E = a + b x + c x^2", ("a", "b", "c")),
        Form(
            "power",
            "saturating power law",
            "E = E_inf - G (N / N_c)^(-alpha)",
            ("E_inf", "G", "alpha"),
        ),
        Form(
            "logistic",
            "logistic in log N",
            "E = E_low + (E_inf - E_low) / (1 + exp(-k (x - x0)))",
            ("E_low", "E_inf", "k", "x0"),
        ),
    )
}
SATURATING = ("power", "logistic")

#: Search bounds of the nonlinear parameters (alpha and k on a log grid; x0 in decades
#: beyond the data). A fit that ends on a bound is flagged: alpha at its lower bound is
#: indistinguishable from a straight line; k at its upper bound is a step.
ALPHA_BOUNDS = (0.01, 5.0)
K_BOUNDS = (0.25, 40.0)
X0_MARGIN = 0.5
_GRID_ALPHA = 121
_GRID_K = 41
_GRID_X0 = 61
_GOLDEN_ITERATIONS = 40
_LOGISTIC_ROUNDS = 3
_BOUND_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Fits:
    """Fits of one form to ``R`` response vectors."""

    form: str
    params: FloatArray  # (R, k), in the order of ``FORMS[form].parameters``
    chi2: FloatArray  # (R,)
    at_bound: BoolArray  # (R,): a nonlinear parameter ended on a search bound


def diagonal_whitener(weights: FloatArray) -> FloatArray:
    """``W = diag(sqrt(w))`` for independent errors with inverse-variance weights ``w``."""
    return np.diag(np.sqrt(np.asarray(weights, dtype=np.float64)))


def covariance_whitener(cov: FloatArray) -> FloatArray:
    """``W = L^-1`` with ``cov = L L^T``, so ``W cov W^T = I`` (generalised least squares)."""
    lower = np.linalg.cholesky(np.asarray(cov, dtype=np.float64))
    return np.asarray(np.linalg.inv(lower), dtype=np.float64)


def _sigmoid(z: FloatArray) -> FloatArray:
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * z)), dtype=np.float64)


def _solve(design: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Batched least squares of whitened ``y (..., n)`` on whitened ``design (..., n, p)``.

    Two columns (every nonlinear law at fixed nonlinear parameters) are solved in closed
    form; when they are collinear to working precision the second coefficient is set to 0,
    which leaves the fitted values, and so chi2, those of the least-squares projection.
    """
    if design.shape[-1] == 2:
        gram = np.einsum("...np,...nq->...pq", design, design)
        rhs = np.einsum("...np,...n->...p", design, y)
        g00, g01, g11 = gram[..., 0, 0], gram[..., 0, 1], gram[..., 1, 1]
        det = g00 * g11 - g01 * g01
        degenerate = det <= 1e-12 * g00 * g11
        safe = np.where(degenerate, 1.0, det)
        first = np.where(
            degenerate, rhs[..., 0] / g00, (g11 * rhs[..., 0] - g01 * rhs[..., 1]) / safe
        )
        second = np.where(degenerate, 0.0, (g00 * rhs[..., 1] - g01 * rhs[..., 0]) / safe)
        coef = np.stack([first, second], axis=-1)
    else:
        coef = np.einsum("...pn,...n->...p", np.linalg.pinv(design), y)
    resid = y - np.einsum("...np,...p->...n", design, coef)
    return coef, np.sum(resid * resid, axis=-1)


def _grid_search(
    design: FloatArray, y: FloatArray, chunk: int = 64
) -> tuple[NDArray[np.intp], FloatArray]:
    """Best grid index and its chi2 for each response, over shared designs ``(G, n, p)``."""
    best = np.full(y.shape[0], np.inf)
    index = np.zeros(y.shape[0], dtype=np.intp)
    for start in range(0, design.shape[0], chunk):
        _, chi2 = _solve(design[start : start + chunk, None], y[None])  # (g, R)
        local = np.argmin(chi2, axis=0)
        value = chi2[local, np.arange(y.shape[0])]
        better = value < best
        best = np.where(better, value, best)
        index = np.where(better, local + start, index)
    return index, best


def _golden(
    objective: Callable[[FloatArray], FloatArray], low: FloatArray, high: FloatArray
) -> FloatArray:
    """Vectorised golden-section minimisation of ``objective`` on ``[low, high]``.

    One new evaluation per iteration: the surviving interior point is reused.
    """
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = low.copy(), high.copy()
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = objective(c), objective(d)
    for _ in range(_GOLDEN_ITERATIONS):
        left = fc <= fd  # the minimum lies in [a, d]; otherwise in [c, b]
        a, b = np.where(left, a, c), np.where(left, d, b)
        probe = np.where(left, b - ratio * (b - a), a + ratio * (b - a))
        value = objective(probe)
        c, d = np.where(left, probe, d), np.where(left, c, probe)
        fc, fd = np.where(left, value, fd), np.where(left, fc, value)
    return np.asarray(0.5 * (a + b), dtype=np.float64)


def _bracket(grid: FloatArray, index: NDArray[np.intp]) -> tuple[FloatArray, FloatArray]:
    low = grid[np.maximum(index - 1, 0)]
    high = grid[np.minimum(index + 1, grid.size - 1)]
    return low, high


def _power_design(x: FloatArray, x_ref: float, log_alpha: FloatArray) -> FloatArray:
    """Unwhitened ``[1, -10^(-alpha (x - x_ref))]`` for each alpha: shape ``(..., n, 2)``."""
    alpha = np.exp(log_alpha)[..., None]
    decay = 10.0 ** (-alpha * (x - x_ref))
    return np.stack([np.ones_like(decay), -decay], axis=-1)


def _logistic_design(x: FloatArray, log_k: FloatArray, x0: FloatArray) -> FloatArray:
    """Unwhitened ``[1, sigmoid(k (x - x0))]``: shape ``(..., n, 2)``."""
    s = _sigmoid(np.exp(log_k)[..., None] * (x - x0[..., None]))
    return np.stack([np.ones_like(s), s], axis=-1)


def fit(
    form: str, x: FloatArray, y: FloatArray, whiten: FloatArray, x_ref: float | None = None
) -> Fits:
    """Fit ``form`` to each row of ``y`` (shape ``(R, n)`` or ``(n,)``) at abscissae ``x``.

    ``whiten`` is the ``(n, n)`` whitening matrix; ``x_ref`` (default ``min(x)``) is the
    reference of the power law's gain ``G``.
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.atleast_2d(np.asarray(y, dtype=np.float64))
    w = np.asarray(whiten, dtype=np.float64)
    yw = ys @ w.T
    ref = float(xs.min()) if x_ref is None else float(x_ref)
    rows = ys.shape[0]
    never = np.zeros(rows, dtype=np.bool_)
    if form in ("linear", "quadratic"):
        columns = [np.ones_like(xs), xs] + ([xs * xs] if form == "quadratic" else [])
        design = w @ np.stack(columns, axis=1)
        coef, chi2 = _solve(np.broadcast_to(design, (rows, *design.shape)), yw)
        return Fits(form, coef, chi2, never)
    if form == "power":
        lo, hi = math.log(ALPHA_BOUNDS[0]), math.log(ALPHA_BOUNDS[1])
        grid = np.linspace(lo, hi, _GRID_ALPHA)
        index, grid_chi2 = _grid_search(w @ _power_design(xs, ref, grid), yw)

        def objective(theta: FloatArray) -> FloatArray:
            return _solve(w @ _power_design(xs, ref, theta), yw)[1]

        theta = _golden(objective, *_bracket(grid, index))
        coef, chi2 = _solve(w @ _power_design(xs, ref, theta), yw)
        keep_grid = grid_chi2 < chi2
        theta = np.where(keep_grid, grid[index], theta)
        coef, chi2 = _solve(w @ _power_design(xs, ref, theta), yw)
        params = np.column_stack([coef[:, 0], coef[:, 1], np.exp(theta)])
        at_bound = (theta - lo < _BOUND_TOLERANCE) | (hi - theta < _BOUND_TOLERANCE)
        return Fits(form, params, chi2, at_bound)
    if form == "logistic":
        k_lo, k_hi = math.log(K_BOUNDS[0]), math.log(K_BOUNDS[1])
        x0_lo, x0_hi = float(xs.min()) - X0_MARGIN, float(xs.max()) + X0_MARGIN
        k_grid = np.linspace(k_lo, k_hi, _GRID_K)
        x0_grid = np.linspace(x0_lo, x0_hi, _GRID_X0)
        kk, xx = np.meshgrid(k_grid, x0_grid, indexing="ij")
        index, grid_chi2 = _grid_search(w @ _logistic_design(xs, kk.ravel(), xx.ravel()), yw)
        ik, ix = np.unravel_index(index, kk.shape)
        log_k, x0 = k_grid[ik], x0_grid[ix]
        k_bracket, x0_bracket = _bracket(k_grid, ik), _bracket(x0_grid, ix)
        for _ in range(_LOGISTIC_ROUNDS):  # alternating golden-section refinement
            fixed_x0 = x0

            def over_k(theta: FloatArray, fixed: FloatArray = fixed_x0) -> FloatArray:
                return _solve(w @ _logistic_design(xs, theta, fixed), yw)[1]

            log_k = _golden(over_k, *k_bracket)
            fixed_k = log_k

            def over_x0(theta: FloatArray, fixed: FloatArray = fixed_k) -> FloatArray:
                return _solve(w @ _logistic_design(xs, fixed, theta), yw)[1]

            x0 = _golden(over_x0, *x0_bracket)
        coef, chi2 = _solve(w @ _logistic_design(xs, log_k, x0), yw)
        keep_grid = grid_chi2 < chi2
        log_k = np.where(keep_grid, k_grid[ik], log_k)
        x0 = np.where(keep_grid, x0_grid[ix], x0)
        coef, chi2 = _solve(w @ _logistic_design(xs, log_k, x0), yw)
        params = np.column_stack([coef[:, 0], coef[:, 0] + coef[:, 1], np.exp(log_k), x0])
        at_bound = (
            (log_k - k_lo < _BOUND_TOLERANCE)
            | (k_hi - log_k < _BOUND_TOLERANCE)
            | (x0 - x0_lo < _BOUND_TOLERANCE)
            | (x0_hi - x0 < _BOUND_TOLERANCE)
        )
        return Fits(form, params, chi2, at_bound)
    raise ValueError(f"unknown form {form!r}; choose from {', '.join(FORMS)}")


def predict(form: str, params: FloatArray, x: FloatArray, x_ref: float) -> FloatArray:
    """Fitted Elo at ``x`` for each parameter row: shape ``(R, m)``."""
    p = np.atleast_2d(np.asarray(params, dtype=np.float64))
    xs = np.asarray(x, dtype=np.float64)[None, :]
    if form == "linear":
        return np.asarray(p[:, :1] + p[:, 1:2] * xs, dtype=np.float64)
    if form == "quadratic":
        return np.asarray(p[:, :1] + p[:, 1:2] * xs + p[:, 2:3] * xs * xs, dtype=np.float64)
    if form == "power":
        return np.asarray(
            p[:, :1] - p[:, 1:2] * 10.0 ** (-p[:, 2:3] * (xs - x_ref)), dtype=np.float64
        )
    if form == "logistic":
        s = _sigmoid(p[:, 2:3] * (xs - p[:, 3:4]))
        return np.asarray(p[:, :1] + (p[:, 1:2] - p[:, :1]) * s, dtype=np.float64)
    raise ValueError(f"unknown form {form!r}")


def slope(form: str, params: FloatArray, x: FloatArray, x_ref: float) -> FloatArray:
    """``dE/dx``, Elo per decade of cost, at ``x``; times ``log10 2`` it is Elo per doubling."""
    p = np.atleast_2d(np.asarray(params, dtype=np.float64))
    xs = np.asarray(x, dtype=np.float64)[None, :]
    if form == "linear":
        return np.asarray(np.broadcast_to(p[:, 1:2], (p.shape[0], xs.shape[1])), dtype=np.float64)
    if form == "quadratic":
        return np.asarray(p[:, 1:2] + 2.0 * p[:, 2:3] * xs, dtype=np.float64)
    if form == "power":
        decay = 10.0 ** (-p[:, 2:3] * (xs - x_ref))
        return np.asarray(p[:, 1:2] * p[:, 2:3] * math.log(10.0) * decay, dtype=np.float64)
    if form == "logistic":
        s = _sigmoid(p[:, 2:3] * (xs - p[:, 3:4]))
        return np.asarray((p[:, 1:2] - p[:, :1]) * p[:, 2:3] * s * (1.0 - s), dtype=np.float64)
    raise ValueError(f"unknown form {form!r}")


def x_at_fraction(form: str, params: FloatArray, x_ref: float, fraction: float) -> FloatArray:
    """``x`` at which a saturating form has gained ``fraction`` of its gain from ``x_ref``
    to the upper asymptote: shape ``(R,)``.

    Power law: ``x_ref + log10(1 / (1 - fraction)) / alpha`` (for 90%, ``N = N_c 10^(1/alpha)``).
    Logistic: the ``x`` with ``sigmoid = s_c + fraction (1 - s_c)``, ``s_c`` its value at ``x_ref``.
    """
    p = np.atleast_2d(np.asarray(params, dtype=np.float64))
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie strictly between 0 and 1")
    if form == "power":
        return np.asarray(x_ref + math.log10(1.0 / (1.0 - fraction)) / p[:, 2], dtype=np.float64)
    if form == "logistic":
        k, x0 = p[:, 2], p[:, 3]
        z = k * (x_ref - x0)
        # 1 - s_target = (1 - fraction) (1 - s_c), with 1 - s_c = sigmoid(-z), kept in logs.
        log_tail = math.log(1.0 - fraction) - np.logaddexp(0.0, z)
        logit = np.log1p(-np.exp(log_tail)) - log_tail
        return np.asarray(x0 + logit / k, dtype=np.float64)
    raise ValueError(f"{form!r} has no upper asymptote")


def aicc(chi2: FloatArray | float, k: int, n: int) -> FloatArray:
    """AICc for Gaussian errors with known variances: ``chi2 + 2k + 2k(k+1)/(n-k-1)``.

    ``-2 log L = chi2 + sum log(2 pi sd^2)``; the sum is the same for every form on the
    same data, so it is dropped. Requires ``n > k + 1``.
    """
    if n <= k + 1:
        raise ValueError(f"AICc needs more than {k + 1} points, got {n}")
    return np.asarray(chi2, dtype=np.float64) + 2.0 * k + 2.0 * k * (k + 1) / (n - k - 1)


def akaike_weights(scores: FloatArray) -> FloatArray:
    """``exp(-delta / 2)`` normalised over the last axis (``delta`` from the minimum)."""
    s = np.asarray(scores, dtype=np.float64)
    delta = s - np.min(s, axis=-1, keepdims=True)
    raw = np.exp(-0.5 * delta)
    return np.asarray(raw / np.sum(raw, axis=-1, keepdims=True), dtype=np.float64)


def leave_one_out(
    form: str, x: FloatArray, y: FloatArray, cov: FloatArray, x_ref: float
) -> tuple[FloatArray, BoolArray]:
    """Prediction error ``y_i - fit_without_i(x_i)`` for each point, and whether that refit
    ended on a search bound (its prediction is then set by the bound, not the data).

    Each refit uses the remaining points' covariance block, and ``x_ref`` stays fixed so
    the power law's parameters keep their meaning.
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    errors = np.empty(xs.size)
    at_bound = np.zeros(xs.size, dtype=np.bool_)
    for i in range(xs.size):
        keep = np.arange(xs.size) != i
        whiten = covariance_whitener(cov[np.ix_(keep, keep)])
        fits = fit(form, xs[keep], ys[keep], whiten, x_ref)
        errors[i] = ys[i] - predict(form, fits.params, xs[i : i + 1], x_ref)[0, 0]
        at_bound[i] = bool(fits.at_bound[0])
    return errors, at_bound
