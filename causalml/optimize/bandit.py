"""Experimental batched Thompson sampling for binary outcomes without covariates.

Keep the returned probabilities fixed throughout a randomized batch. Log the
actual assignment probability for each observation before updating the sampler.
Use a separate generator for assignments so they do not affect posterior draws.
Positive assignment probabilities preserve overlap. Inference from the logged
data still needs to account for adaptive allocation across batches.

>>> sampler = BatchedEffectThompsonSampler(n_arms=3, control_name=0, random_state=0)
>>> shares = sampler.allocate(floor=0.05)
>>> rng = np.random.default_rng(1)
>>> treatment = rng.choice(3, size=1000, p=shares)
>>> p = shares[treatment]
>>> y = rng.binomial(1, np.array([0.10, 0.12, 0.09])[treatment])
>>> _ = sampler.update(treatment=treatment, y=y)

The API is experimental and may change before a stable release.
"""

import warnings
from numbers import Integral, Real

import numpy as np
from scipy.linalg import solve, solve_triangular
from scipy.special import expit, logit


class _BatchedThompsonSampler:
    def __init__(self, n_arms, random_state, n_draws, min_share):
        for name, value, lower in (("n_arms", n_arms, 2), ("n_draws", n_draws, 1)):
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or value < lower
            ):
                raise ValueError(f"{name} must be an integer >= {lower}")
        self.n_arms = int(n_arms)
        self.n_draws = int(n_draws)
        self.min_share = self._validate_floor(min_share)
        self._rng = np.random.default_rng(random_state)
        self._shares = np.full(self.n_arms, 1 / self.n_arms)

    def _validate_floor(self, floor):
        if not isinstance(floor, Real) or not 0 <= float(floor) <= 1 / self.n_arms:
            raise ValueError("The allocation floor must be between 0 and 1 / n_arms")
        return float(floor)

    def allocate(self, *, floor=None):
        """Return an array of assignment probabilities indexed by integer arm ID.

        The first batch is uniform. Calls with the same floor return identical
        probabilities until an informative update. Use the returned shares for
        both assignment and logging.

        Args:
            floor: Minimum probability per arm for this batch, between zero and
                1 / n_arms. Defaults to the sampler's min_share. Arms above the
                floor retain their relative weights.
        """
        floor = self.min_share if floor is None else self._validate_floor(floor)
        if self._shares is None:
            winners = self._sample_scores().argmax(axis=1)
            self._shares = np.bincount(winners, minlength=self.n_arms) / self.n_draws
        shares = self._shares.copy()
        # Rescaling the remaining arms can push another arm below the floor.
        while np.any(shares < floor):
            free = shares > floor
            shares[~free] = floor
            if not free.any():
                break
            remaining = 1 - floor * np.count_nonzero(~free)
            shares[free] *= remaining / shares[free].sum()
        return shares

    def update(self, *, treatment, y):
        """Update from one complete randomized batch and return this sampler.

        Args:
            treatment: One-dimensional integer arm IDs from 0 to n_arms - 1.
            y: One binary outcome (0 or 1) per assignment in the same order.
        """
        treatment = np.asarray(treatment)
        y = np.asarray(y)
        if treatment.ndim != 1 or not treatment.size or y.shape != treatment.shape:
            raise ValueError(
                "treatment and y must be nonempty 1D arrays of equal length"
            )
        if (
            treatment.dtype.kind not in "iu"
            or treatment.min() < 0
            or treatment.max() >= self.n_arms
        ):
            raise ValueError("treatment must contain integer arm IDs in [0, n_arms)")
        if y.dtype.kind not in "biuf" or not np.all((y == 0) | (y == 1)):
            raise ValueError("y must contain only binary outcomes (0 or 1)")

        ids = treatment.astype(np.intp, copy=False)
        totals = np.bincount(ids, minlength=self.n_arms)
        events = np.bincount(ids, weights=y, minlength=self.n_arms)
        if self._update_posterior(totals, events):
            self._shares = None
        return self


def _laplace_update(totals, events, arms, mean, precision):
    """Fit the batch intercept and contrasts, then marginalize the intercept."""
    # One row per arm. Only the contrasts have prior precision (Supplement A).
    design = np.column_stack((np.ones(totals.size), np.eye(totals.size)[:, arms]))
    prior = np.zeros_like(design)
    prior[1:, 1:] = precision
    start = np.r_[logit(events.sum() / totals.sum()), mean]
    theta = start.copy()

    for _ in range(100):
        logits = design @ theta
        rates = expit(logits)
        weights = totals * rates * expit(-logits)
        score = design.T @ (events - totals * rates) - prior @ (theta - start)
        hessian = design.T @ (weights[:, None] * design) + prior
        step = solve(hessian, score, assume_a="pos")
        # Limit each Newton step to one logit unit to avoid overshooting
        # when an arm has only successes or only failures.
        change = np.max(np.abs(design @ step))
        if change < 1e-9:
            break
        theta += step / max(1.0, change)
    else:
        raise RuntimeError("OR-TS posterior mode did not converge")

    # The Schur complement accounts for uncertainty in the shared intercept.
    # Dropping its row and column alone would condition on the fitted level.
    cross = hessian[1:, 0]
    return theta[1:], hessian[1:, 1:] - np.outer(cross, cross) / hessian[0, 0]


class BatchedEffectThompsonSampler(_BatchedThompsonSampler):
    """Experimental odds-ratio Thompson sampling (OR-TS) for a fixed set of arms.

    Each batch gets a fresh logistic intercept. Only the joint Gaussian
    posterior of the log odds ratios relative to the control is carried forward.
    The symmetric prior gives every pairwise log odds ratio a standard deviation
    of 2. The control has score zero in each joint posterior draw.

    These effects are on the log-odds scale. To obtain uplift as a risk
    difference at a control rate p0, use expit(logit(p0) + effect) - p0.
    The Laplace approximation can be inaccurate with single-digit event counts.
    Batches with one outcome value or only one observed arm are skipped.

    Args:
        n_arms: Number of arms including the control, at least two.
        control_name: Integer ID of the reference arm.
        random_state: Seed or NumPy Generator for posterior draws.
        n_draws: Number of joint draws used to estimate win probabilities.
        min_share: Optional assignment floor per arm. Zero allows zero shares.

    Attributes:
        effect_mean_: Posterior means in ascending arm order excluding control.
        effect_precision_: Joint inverse covariance in the same order.

    References:
        Kim (2026), Odds-Ratio Thompson Sampling, Algorithm 1 and Supplements
        A and G. https://arxiv.org/abs/2609.19709
    """

    def __init__(
        self,
        n_arms,
        control_name=0,
        random_state=None,
        *,
        n_draws=10_000,
        min_share=0.0,
    ):
        super().__init__(n_arms, random_state, n_draws, min_share)
        if (
            not isinstance(control_name, Integral)
            or isinstance(control_name, bool)
            or not 0 <= control_name < self.n_arms
        ):
            raise ValueError("control_name must be an integer arm ID in [0, n_arms)")
        self.control_name = int(control_name)
        self._arms = np.delete(np.arange(self.n_arms), self.control_name)
        self.effect_mean_ = np.zeros(self.n_arms - 1)
        # Inverse of the exchangeable contrast covariance 2 * (I + 11').
        self.effect_precision_ = (np.eye(self.n_arms - 1) - 1 / self.n_arms) / 2

    def _update_posterior(self, totals, events):
        minority = min(events.sum(), totals.sum() - events.sum())
        if minority == 0 or np.count_nonzero(totals) < 2:
            warnings.warn(
                "Skipping OR-TS batch. At least two observed arms and both outcome "
                "values are needed to learn a contrast.",
                stacklevel=3,
            )
            return False
        if minority < 10:
            warnings.warn(
                "The OR-TS Laplace approximation may be inaccurate with fewer "
                "than 10 events or non-events in a batch.",
                stacklevel=3,
            )
        self.effect_mean_, self.effect_precision_ = _laplace_update(
            totals, events, self._arms, self.effect_mean_, self.effect_precision_
        )
        return True

    def _sample_scores(self):
        # If precision = L L', solving L' x = z gives covariance precision^-1.
        factor = np.linalg.cholesky(self.effect_precision_)
        noise = self._rng.standard_normal((self.n_arms - 1, self.n_draws))
        scores = np.zeros((self.n_draws, self.n_arms))
        scores[:, self._arms] = self.effect_mean_ + solve_triangular(factor.T, noise).T
        return scores


class BetaBernoulliThompsonSampler(_BatchedThompsonSampler):
    """Experimental independent Beta-Bernoulli Thompson sampling baseline.

    Each arm starts with a Beta(1, 1) prior. The posterior parameters
    alpha_ and beta_ accumulate successes and failures respectively across
    all batches, with no discounting.

    Args:
        n_arms: Number of arms, at least two.
        random_state: Seed or NumPy Generator for posterior draws.
        n_draws: Number of draws used to estimate win probabilities.
        min_share: Optional assignment floor per arm. Zero allows zero shares.
    """

    def __init__(self, n_arms, random_state=None, *, n_draws=10_000, min_share=0.0):
        super().__init__(n_arms, random_state, n_draws, min_share)
        self.alpha_ = np.ones(self.n_arms)
        self.beta_ = np.ones(self.n_arms)

    def _update_posterior(self, totals, events):
        self.alpha_ += events
        self.beta_ += totals - events
        return True

    def _sample_scores(self):
        return self._rng.beta(self.alpha_, self.beta_, size=(self.n_draws, self.n_arms))
