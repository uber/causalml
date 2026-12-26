"""Factor-adjusted regression for mediation analysis (FARMA)."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

__all__ = ["MediationEffects", "estimate_farma"]


@dataclass(frozen=True)
class MediationEffects:
    """Counterfactual means and their natural effect contrasts.

    The first index of each mean is the outcome treatment, the second is
    the treatment generating the joint latent mediator. For example,
    ``theta10`` is the mean outcome under treatment with the mediator set
    to its natural value under control.
    """

    theta00: float
    theta10: float
    theta11: float

    @property
    def nde(self):
        """Natural direct effect, mediator held at its control value."""
        return self.theta10 - self.theta00

    @property
    def nie(self):
        """Joint natural indirect effect, treatment held at one."""
        return self.theta11 - self.theta10

    @property
    def te(self):
        """Total effect."""
        return self.theta11 - self.theta00


def _array(value, name, ndim):
    arr = np.asarray(value)
    if arr.ndim != ndim or arr.size == 0 or arr.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a nonempty {ndim}D real numeric array.")
    return arr


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _finite(values, name):
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")


def _svd_directions(data, rank, name, rtol):
    _, s, vt = np.linalg.svd(data, full_matrices=False)
    if s[rank - 1] <= rtol * s[0]:
        raise ValueError(f"Insufficient numerical rank in the {name} training fold.")
    return vt[:rank].T


def _directions(panel, train, rank, name, batch_size):
    """Learn the projection basis and center from the training fold only."""
    width = panel.shape[1]
    rtol = np.finfo(float).eps * max(len(train), width)
    if batch_size is None:
        data = panel[train].astype(float, copy=False)
        mean = data.mean(axis=0)
        data -= mean
        return _svd_directions(data, rank, name, rtol), mean

    # Merge centered cross-products for tall panels. Memory for the scatter
    # matrix grows quadratically in the number of columns.
    scatter = np.zeros((width, width))
    mean = np.zeros(width)
    for start in range(0, len(train), batch_size):
        rows = panel[train[start : start + batch_size]].astype(float, copy=False)
        center = rows.mean(axis=0)
        rows -= center
        delta = center - mean
        weight = len(rows) / (start + len(rows))
        scatter += rows.T @ rows
        scatter += start * weight * np.outer(delta, delta)
        mean += weight * delta
    values, vectors = np.linalg.eigh(scatter)
    if values[-rank] > rtol * values[-1]:
        return vectors[:, -rank:], mean

    # Scatter eigenvalues are squared singular values. Near roundoff they
    # cannot distinguish weak directions from rank deficiency. Block QR
    # preserves singular values and right singular vectors in a small R.
    r = np.empty((0, width))
    for start in range(0, len(train), batch_size):
        rows = panel[train[start : start + batch_size]].astype(float, copy=False)
        r = np.linalg.qr(np.vstack((r, rows - mean)), mode="r")
    return _svd_directions(r, rank, name, rtol), mean


def _project(panel, train, evaluate, rank, name, batch_size):
    basis, mean = _directions(panel, train, rank, name, batch_size)
    basis = basis / np.sqrt(panel.shape[1])
    scores = np.empty((len(evaluate), rank))
    step = batch_size or len(evaluate)
    for start in range(0, len(evaluate), step):
        sl = slice(start, start + step)
        rows = panel[evaluate[sl]].astype(float, copy=False)
        rows -= mean
        scores[sl] = rows @ basis
    return scores


def _ols(design, response, arm):
    coef, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(f"Rank-deficient regression design in treatment arm {arm}.")
    return coef


def _fold(fx, fm, a, y):
    baseline = np.column_stack((np.ones(len(a)), fx))
    full = np.column_stack((baseline, fm))
    coef = []
    for arm in (0, 1):
        rows = a == arm
        coef.append(_ols(full[rows], y[rows], arm))

    # For linear models, evaluating at the mean baseline is equivalent to
    # averaging predictions over every row of this fold, across both arms.
    mean_baseline = baseline.mean(axis=0)

    def mean(outcome_arm, mediator_arm):
        rows = a == mediator_arm
        beta = coef[outcome_arm][: baseline.shape[1]]
        gamma = coef[outcome_arm][baseline.shape[1] :]
        med_coef = _ols(baseline[rows], fm[rows] @ gamma, mediator_arm)
        return mean_baseline @ (beta + med_coef)

    return np.array([mean(0, 0), mean(1, 0), mean(1, 1)])


def estimate_farma(
    X, y, *, treatment, mediator, rank_x, rank_m, random_state=None, batch_size=None
):
    """Estimate joint natural effects by two-fold factor-adjusted regression.

    This experimental estimator builds on Algorithms 1 and 2 of Yadav,
    Bo, Ghassami and Mukherjee (2026),
    `Causal Mediation Analysis with High-Dimensional Surrogates
    <https://arxiv.org/abs/2611.03167>`_. Each half supplies the panel means
    and projection directions for the other half's arm-specific linear
    regressions. Counterfactual predictions are averaged over the observed
    baseline distribution, giving each observation equal weight.

    Args:
        X (array-like): Baseline proxies of shape (n_samples, n_features).
        y (array-like): Continuous outcomes of shape (n_samples,).
        treatment (array-like): Assignments of shape (n_samples,), coded 0 and 1.
        mediator (array-like): Post-treatment proxies of shape (n_samples,
            n_mediators). Rows of all inputs must align by position.
        rank_x (int): Prespecified working dimension for baseline factors.
        rank_m (int): Prespecified working dimension for mediator factors.
        random_state (int, optional): Nonnegative seed for the random split.
        batch_size (int, optional): Process this many rows at a time when
            learning and applying projections. This uses covariance
            eigendecomposition for tall, well-conditioned panels, retaining
            a square matrix per panel and the low-dimensional scores.
            If the requested rank is numerically uncertain, a second pass
            over the training rows uses block QR followed by SVD.
            Defaults to direct SVD, preferable for wide or ill-conditioned
            panels.

    Returns:
        MediationEffects: Population-average point estimates. Access the
        natural direct, joint natural indirect and total effects through
        ``nde``, ``nie`` and ``te``, respectively.

    Notes:
        The proxy model assumes linear measurement and structural equations
        and adequate recovery of the latent factors. Baseline proxies do not
        need to be centered in advance.
        Identification from proxies is approximate. Interpreting these
        contrasts causally also requires consistency, overlap and sequential
        exchangeability, including a cross-world assumption. Random treatment
        assignment alone does not rule out mediator-outcome confounding.

    Examples:
        >>> import numpy as np
        >>> from causalml.inference.mediation import estimate_farma
        >>> rng = np.random.default_rng(7)
        >>> X = rng.normal(size=(200, 4))
        >>> a = rng.integers(0, 2, 200)
        >>> M = rng.normal(size=(200, 3)) + a[:, None]
        >>> y = X[:, 0] + a + M[:, 0] + rng.normal(size=200)
        >>> result = estimate_farma(
        ...     X, y, treatment=a, mediator=M, rank_x=2, rank_m=1, random_state=7
        ... )
        >>> bool(np.isclose(result.te, result.nde + result.nie))
        True
    """
    x = _array(X, "X", 2)
    m = _array(mediator, "mediator", 2)
    a = _array(treatment, "treatment", 1)
    y = _array(y, "y", 1).astype(float, copy=False)
    if len({len(x), len(m), len(a), len(y)}) != 1:
        raise ValueError("All inputs must have the same number of rows.")
    _finite(y, "y")
    if not np.array_equal(np.unique(a), [0, 1]):
        raise ValueError("treatment must contain exactly the two values 0 and 1.")
    rank_x = _positive_int(rank_x, "rank_x")
    rank_m = _positive_int(rank_m, "rank_m")
    if rank_x > x.shape[1] or rank_m > m.shape[1]:
        raise ValueError("Each rank must fit within its panel's column count.")
    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or random_state < 0
    ):
        raise ValueError("random_state must be a nonnegative integer or None.")
    if batch_size is not None:
        batch_size = _positive_int(batch_size, "batch_size")
    step = batch_size or len(a)
    for start in range(0, len(a), step):
        _finite(x[start : start + step], "X")
        _finite(m[start : start + step], "mediator")

    rng = np.random.default_rng(random_state)
    left, right = np.array_split(rng.permutation(len(a)), 2)
    for idx in (left, right):
        if batch_size is not None:
            # Keep each random fold intact but read memory-mapped rows in order.
            idx.sort()
        if min(np.sum(a[idx] == arm) for arm in (0, 1)) < 1 + rank_x + rank_m:
            raise ValueError("Too few observations per arm in a regression fold.")
    means = np.zeros(3)
    for train, evaluate in ((left, right), (right, left)):
        fx = _project(x, train, evaluate, rank_x, "X", batch_size)
        fm = _project(m, train, evaluate, rank_m, "mediator", batch_size)
        means += len(evaluate) * _fold(fx, fm, a[evaluate], y[evaluate])
    means /= len(a)
    if not np.isfinite(means).all():
        raise FloatingPointError("Nonfinite estimated means. Check input scaling.")
    return MediationEffects(*map(float, means))
