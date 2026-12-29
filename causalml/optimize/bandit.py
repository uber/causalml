"""
Batched Thompson sampling for binary outcomes.

This module is highly experimental. It is not exported from
``causalml.optimize``, and its API may change without a deprecation period.
"""

import numbers
import warnings

import numpy as np
from scipy.special import expit, logit

# Batches with fewer events (or non-events) than this trigger a warning about the
# Gaussian approximation. It marks single-digit counts, not a validated cutoff.
SPARSE_BATCH_EVENTS = 10


class _BatchedThompsonSampler:
    """Input checks and allocation shared by the samplers in this module."""

    def __init__(self, n_arms, n_draws=10000, random_state=None):
        _check_integer("n_arms", n_arms)
        _check_integer("n_draws", n_draws)
        if n_arms < 2:
            raise ValueError(f"n_arms must be at least 2, got {n_arms}.")
        if n_draws < 1:
            raise ValueError(f"n_draws must be positive, got {n_draws}.")

        self.n_arms = n_arms
        self.n_draws = n_draws
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)
        self._updated = False

    def update(self, *, treatment, y):
        """
        Updates the posterior with the outcomes of one batch.

        Parameters
        ----------
        treatment : array-like of int, shape = [n_samples]
            The arm each unit received, coded from 0 to ``n_arms - 1``. Arms
            without units in the batch are allowed.

        y : array-like, shape = [n_samples]
            The binary outcome of each unit, coded as 0 or 1.
        """
        n, events = self._count(treatment, y)
        self._update_posterior(n, events)

    def allocate(self, floor=0.0):
        """
        Returns the assignment shares for the next batch.

        An arm's share is its posterior probability of being the best arm,
        estimated from ``n_draws`` posterior draws. Before the posterior has been
        updated, the shares are equal.

        The shares are not cached. Every call after the first update takes fresh
        draws and advances the random generator, so repeated calls before the
        next ``update()`` return shares that differ by Monte Carlo error. Call
        ``allocate()`` once per batch and keep the result, since the logged
        assignment probabilities must be the shares that were actually used.

        Assign the units of the next batch at random with exactly these shares.
        The assignment probability of each unit is then ``p = shares[treatment]``,
        which the CATE learners and ``PolicyLearner`` accept as a known propensity
        score.

        Parameters
        ----------
        floor : float, optional (default=0.0)
            The minimum share of every arm. Arms below it are raised to it and the
            other arms are scaled down to fill the remainder. With ``floor=0`` a
            share can reach 0, which breaks the overlap that later estimation from
            the logs relies on.

        Returns
        -------
        shares : numpy.ndarray, shape = [n_arms]
            The shares after the floor is applied, summing to 1.
        """
        if not 0.0 <= floor <= 1.0 / self.n_arms:
            raise ValueError(
                f"floor must be between 0 and 1 / n_arms = {1 / self.n_arms:.4g}, "
                f"got {floor}."
            )
        if not self._updated:
            return np.full(self.n_arms, 1.0 / self.n_arms)

        best = self._sample_scores(self.n_draws).argmax(axis=1)
        shares = np.bincount(best, minlength=self.n_arms) / self.n_draws
        return _apply_floor(shares, floor)

    def _count(self, treatment, y):
        """Validates one batch and returns the units and events of each arm."""
        treatment, y = np.asarray(treatment), np.asarray(y)

        if treatment.ndim != 1 or treatment.shape != y.shape:
            raise ValueError(
                "treatment and y must be one-dimensional and of equal length, got "
                f"shapes {treatment.shape} and {y.shape}."
            )
        if treatment.size == 0:
            raise ValueError("The batch is empty.")
        if not np.issubdtype(treatment.dtype, np.integer):
            raise ValueError(
                f"treatment must contain integer arm codes, got dtype {treatment.dtype}."
            )
        if treatment.min() < 0 or treatment.max() >= self.n_arms:
            raise ValueError(f"treatment must be between 0 and {self.n_arms - 1}.")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("y must be binary, coded as 0 or 1.")

        n = np.bincount(treatment, minlength=self.n_arms)
        events = np.bincount(treatment[y == 1], minlength=self.n_arms)
        return n, events

    def _update_posterior(self, n, events):
        raise NotImplementedError

    def _sample_scores(self, size):
        """Draws scores of shape [size, n_arms] whose row-wise maximum is the best arm."""
        raise NotImplementedError


class BatchedEffectThompsonSampler(_BatchedThompsonSampler):
    """
    A highly experimental implementation of odds-ratio Thompson sampling (OR-TS)
    proposed by Kim (2026): batched Thompson sampling on the posterior of the
    treatment effects.

    Each batch is a randomized experiment with known, fixed assignment shares.
    Within a batch, a logistic regression is fitted with the batch's own intercept
    and each arm's log odds ratio against the control arm. Only the posterior of
    the log odds ratios is carried forward, as the prior for the next batch. The
    intercept has a flat prior and is fitted afresh in every batch, so a change
    that moves the log odds of all arms together, such as a promotion or a weekday,
    does not enter the effects.

    Parameters
    ----------
    n_arms : int
        The number of arms including the control arm.

    control_name : int, optional (default=0)
        The code of the control arm. The effects are reported against it.

    prior_sd : float, optional (default=sqrt(2))
        The prior standard deviation of each arm's latent effect on the log odds
        scale. The prior standard deviation of the log odds ratio between any two
        arms is ``sqrt(2) * prior_sd``. The prior treats all arms alike, so the
        choice of the control arm does not affect the allocation.

    n_draws : int, optional (default=10000)
        The number of posterior draws used by ``allocate()``.

    random_state : int, numpy.random.Generator or None, optional (default=None)
        The seed or generator for the posterior draws. Every draw advances the
        generator, so the same seed and the same sequence of calls reproduce the
        same shares.

    Attributes
    ----------
    effect_ : numpy.ndarray, shape = [n_arms]
        The posterior mean of each arm's log odds ratio against the control arm.
        The entry of the control arm is 0.

    effect_cov_ : numpy.ndarray, shape = [n_arms, n_arms]
        The posterior covariance of ``effect_``. The row and the column of the
        control arm are 0.

    Notes
    -----
    **Scale.** The effects are log odds ratios, while the uplift metrics in CausalML
    typically report risk differences. Both rank the arms in the same order, so the
    allocation does not depend on the choice. Translating an effect into a risk
    difference requires a baseline rate ``p0``::

        expit(logit(p0) + effect) - p0

    **Sparse batches.** The posterior is approximated by a Gaussian (Laplace)
    distribution, which degrades when a batch has few events or few non-events. In
    Supplement G of Kim (2026), the error in the probability of being the best arm
    reaches several percentage points with a handful of events per batch.
    ``update()`` warns when a batch has a single-digit number of either. A batch
    with no events or no non-events, or with units in fewer than two arms, carries
    no information about the effects under the flat intercept prior, and is skipped
    with a warning. A sampler that has only seen skipped batches still allocates
    equal shares.

    **Inference from the logs.** The shares depend on earlier outcomes, so the usual
    standard errors and confidence intervals need not be valid on data pooled over
    batches, even with known assignment probabilities. See Hadad et al. (2021).

    References
    ----------
    Kim, Sulgi. 2026. "Odds-Ratio Thompson Sampling: A Specification and Design
    Guide for Contrast-Based Multi-Armed Bandits." https://arxiv.org/abs/2609.19709.

    Hadad, Vitor, David A. Hirshberg, Ruohan Zhan, Stefan Wager, and Susan Athey.
    2021. "Confidence Intervals for Policy Evaluation in Adaptive Experiments."
    https://arxiv.org/abs/1911.02768.

    Examples
    --------
    >>> import numpy as np
    >>> from causalml.optimize.bandit import BatchedEffectThompsonSampler
    >>> rng = np.random.default_rng(0)
    >>> sampler = BatchedEffectThompsonSampler(n_arms=3, random_state=0)
    >>> for base_rate in [0.10, 0.20, 0.05]:
    ...     shares = sampler.allocate(floor=0.05)
    ...     treatment = rng.choice(3, size=5000, p=shares)
    ...     p = shares[treatment]  # log this with the batch
    ...     y = rng.binomial(1, base_rate * np.array([1.0, 1.1, 1.3])[treatment])
    ...     sampler.update(treatment=treatment, y=y)
    """

    def __init__(
        self,
        n_arms,
        control_name=0,
        prior_sd=np.sqrt(2),
        n_draws=10000,
        random_state=None,
    ):
        super().__init__(n_arms=n_arms, n_draws=n_draws, random_state=random_state)
        _check_integer("control_name", control_name)
        if control_name not in range(n_arms):
            raise ValueError(
                f"control_name must be an arm code between 0 and {n_arms - 1}, "
                f"got {control_name!r}."
            )
        if not (np.isfinite(prior_sd) and prior_sd > 0):
            raise ValueError(f"prior_sd must be positive and finite, got {prior_sd}.")

        self.control_name = control_name
        self.prior_sd = prior_sd

        # The state covers the arms other than the control arm. Independent latent
        # arm effects with standard deviation prior_sd imply this precision for
        # their differences from the control arm.
        self._arms = np.delete(np.arange(n_arms), control_name)
        self._mean = np.zeros(n_arms - 1)
        self._precision = (np.eye(n_arms - 1) - 1.0 / n_arms) / prior_sd**2

    @property
    def effect_(self):
        effect = np.zeros(self.n_arms)
        effect[self._arms] = self._mean
        return effect

    @property
    def effect_cov_(self):
        cov = np.zeros((self.n_arms, self.n_arms))
        cov[np.ix_(self._arms, self._arms)] = np.linalg.inv(self._precision)
        return cov

    def sample_effects(self, size):
        """
        Draws from the posterior of the effects.

        Parameters
        ----------
        size : int
            The number of draws.

        Returns
        -------
        effects : numpy.ndarray, shape = [size, n_arms]
            The log odds ratios against the control arm, whose column is 0.
        """
        # With precision = L L', solving L' x = z gives x the covariance inv(L L').
        chol = np.linalg.cholesky(self._precision)
        z = self._rng.standard_normal((self.n_arms - 1, size))
        effects = np.zeros((size, self.n_arms))
        effects[:, self._arms] = self._mean + np.linalg.solve(chol.T, z).T
        return effects

    def _sample_scores(self, size):
        return self.sample_effects(size)

    def _update_posterior(self, n, events):
        if np.count_nonzero(n) < 2:
            warnings.warn(
                "The batch has units in fewer than two arms, so it carries no "
                "information about the effects. The posterior is left unchanged.",
                stacklevel=3,
            )
            return
        n_events, n_non_events = events.sum(), (n - events).sum()
        if min(n_events, n_non_events) == 0:
            warnings.warn(
                "The batch has no events or no non-events, so it carries no "
                "information about the effects. The posterior is left unchanged.",
                stacklevel=3,
            )
            return
        if min(n_events, n_non_events) < SPARSE_BATCH_EVENTS:
            warnings.warn(
                f"The batch has only {n_events} events and {n_non_events} non-events. "
                "The Gaussian approximation of the effect posterior can be inaccurate "
                "for batches this sparse. Consider larger batches.",
                stacklevel=3,
            )

        self._mean, self._precision = _fit_batch(
            n=np.append(n[self._arms], n[self.control_name]),
            events=np.append(events[self._arms], events[self.control_name]),
            prior_mean=self._mean,
            prior_precision=self._precision,
        )
        self._updated = True


class BetaBernoulliThompsonSampler(_BatchedThompsonSampler):
    """
    A highly experimental implementation of Beta-Bernoulli Thompson sampling, the
    standard baseline for ``BatchedEffectThompsonSampler``.

    Every arm has an independent Beta posterior on its outcome rate, which pools the
    counts of all batches. There is no decay or tempering. When the rates of all
    arms move together between batches while the shares change, pooling confounds
    the comparison of the arms with the batches in which they were assigned.

    Parameters
    ----------
    n_arms : int
        The number of arms including the control arm.

    prior_alpha : float, optional (default=1.0)
        The first parameter of the Beta prior of every arm.

    prior_beta : float, optional (default=1.0)
        The second parameter of the Beta prior of every arm.

    n_draws : int, optional (default=10000)
        The number of posterior draws used by ``allocate()``.

    random_state : int, numpy.random.Generator or None, optional (default=None)
        The seed or generator for the posterior draws.

    Attributes
    ----------
    alpha_ : numpy.ndarray, shape = [n_arms]
        The prior parameter plus the number of events of each arm.

    beta_ : numpy.ndarray, shape = [n_arms]
        The prior parameter plus the number of non-events of each arm.
    """

    def __init__(
        self, n_arms, prior_alpha=1.0, prior_beta=1.0, n_draws=10000, random_state=None
    ):
        super().__init__(n_arms=n_arms, n_draws=n_draws, random_state=random_state)
        for name, value in [("prior_alpha", prior_alpha), ("prior_beta", prior_beta)]:
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}.")

        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.alpha_ = np.full(n_arms, float(prior_alpha))
        self.beta_ = np.full(n_arms, float(prior_beta))

    def _sample_scores(self, size):
        return self._rng.beta(self.alpha_, self.beta_, size=(size, self.n_arms))

    def _update_posterior(self, n, events):
        self.alpha_ = self.alpha_ + events
        self.beta_ = self.beta_ + n - events
        self._updated = True


def _check_integer(name, value):
    """Rejects values that are not integers, including booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}.")


def _fit_batch(n, events, prior_mean, prior_precision, max_iter=100, tol=1e-10):
    """
    Fits one batch by Newton's method and integrates out the intercept.

    The last entry of ``n`` and ``events`` is the control arm. Returns the mean and
    the precision of the Gaussian approximation to the posterior of the effects.
    """
    k = len(prior_mean)
    # The log odds of the arms are design @ [effects, intercept].
    design = np.column_stack([np.eye(k + 1, k), np.ones(k + 1)])
    precision = np.zeros((k + 1, k + 1))
    precision[:k, :k] = prior_precision
    mean = np.append(prior_mean, 0.0)

    def loss(theta):
        # Written as a sum of non-negative terms: the shorter form with
        # ``- events @ eta`` loses its digits to cancellation in very large batches.
        eta, diff = design @ theta, theta - mean
        return (
            events @ np.logaddexp(0, -eta)
            + (n - events) @ np.logaddexp(0, eta)
            + 0.5 * diff @ precision @ diff
        )

    def weights(theta):
        rate = expit(design @ theta)
        return n * rate * (1 - rate)

    theta = np.append(prior_mean, logit(events.sum() / n.sum()))
    current = loss(theta)
    for _ in range(max_iter):
        gradient = design.T @ (n * expit(design @ theta) - events) + precision @ (
            theta - mean
        )
        hessian = design.T @ (weights(theta)[:, None] * design) + precision
        step = np.linalg.solve(hessian, gradient)
        # The squared Newton decrement is the squared distance to the mode in
        # posterior standard deviations.
        decrement = gradient @ step
        if decrement < tol:
            theta = theta - step
            break
        # Near the mode of a very large batch the required decrease is smaller
        # than the rounding error of the loss, so allow for that error.
        slack = 10 * np.finfo(float).eps * abs(current)
        scale = 1.0
        while loss(theta - scale * step) > current - 1e-4 * scale * decrement + slack:
            scale /= 2
            if scale < 1e-10:
                raise RuntimeError("The fit of the batch did not converge.")
        theta = theta - scale * step
        current = loss(theta)
    else:
        raise RuntimeError("The fit of the batch did not converge.")

    # The Schur complement of the intercept in the Hessian at the mode.
    w = weights(theta)
    effect_precision = (
        prior_precision + np.diag(w[:k]) - np.outer(w[:k], w[:k]) / w.sum()
    )
    return theta[:k], effect_precision


def _apply_floor(shares, floor):
    """Raises shares below the floor to it and scales the others to sum to 1."""
    fixed = np.zeros(len(shares), dtype=bool)
    result = shares
    while (result[~fixed] < floor).any():
        fixed |= result < floor
        if fixed.all():
            return np.full(len(shares), 1.0 / len(shares))
        remainder = 1.0 - floor * fixed.sum()
        result = np.where(fixed, floor, shares * remainder / shares[~fixed].sum())
    return result
