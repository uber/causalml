"""
Risk differences from batched adaptive experiments with binary outcomes.

This module is highly experimental. It is not exported from
``causalml.optimize``, and its API may change without a deprecation period.
"""

import numbers
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from .bandit import _check_integer

# Batches with fewer events (or non-events) than this in one of the two arms count as
# sparse. It marks small counts, not a validated cutoff.
SPARSE_ARM_EVENTS = 5


def estimate_batched_effects(
    *, treatment, y, batch, shares, control_name=0, alpha=0.05
):
    """
    Estimates the risk difference of each arm against the control arm.

    Combines differences within batches of an adaptive experiment, such as one
    run with the samplers in ``causalml.optimize.bandit``, and reports a normal
    confidence interval for each contrast.

    Parameters
    ----------
    treatment : array-like of int, shape = [n_samples]
        The arm each unit received, coded from 0 to ``n_arms - 1``. Pass the units
        of all arms, also when only one contrast is of interest, because the
        weights use the size of the whole batch.
    y : array-like, shape = [n_samples]
        The binary outcome of each unit, coded as 0 or 1.
    batch : array-like of int, shape = [n_samples]
        The row of ``shares`` for each unit. Series are matched by position.
    shares : array-like, shape = [n_batches, n_arms]
        The assignment shares actually used for each batch, as returned by
        ``allocate()``. Rows without units are allowed.
    control_name : int, optional (default=0)
        The code of the control arm.
    alpha : float, optional (default=0.05)
        The error probability for each two-sided interval.

    Returns
    -------
    pandas.DataFrame
        One row per arm other than the control, indexed by ``treatment``, with
        columns ``effect``, ``se``, ``ci_lower``, ``ci_upper``, and ``n_batches``.
        A batch is used if both arms have positive shares and at least two units.
        With no usable batches, the effect, SE, and bounds are NaN. With zero
        estimated variance, the SE and bounds are NaN.

    Notes
    -----
    **Validity.** Units are randomized independently within a batch with exactly
    these shares, and the shares stay above a positive floor. Batch sizes and the
    number of batches do not depend on the outcomes (no stopping early on results).
    Within a batch, given the past and its assignments, outcomes are independent
    draws with a fixed event rate per arm, strictly between 0 and 1. The rates may
    move between batches, but not in response to earlier results. Arms to compare are chosen beforehand. There is no adjustment for several arms
    or for picking the winner. Each unit enters once.

    **Weights.** A batch with ``n`` units has the weight
    ``n / sqrt(1 / share_arm + 1 / share_control)``, which is known before its
    outcomes. The scheme is inspired by the constant-allocation weights of Hadad et
    al. (2021), whose Section 3 weights a contrast of AIPW scores. Here the
    difference in means within the batch takes the place of the scores. When the two
    arms have equal outcome variance in a batch, the leading variance of its weighted
    difference given the past (before dividing by the sum of the weights) does not
    depend on the shares. For a fixed number of growing batches, the error of the
    estimate around its target, divided by the standard error, is then approximately
    standard normal. This adapts the batch-wise argument of Zhang, Janson and Murphy
    (2020). When the outcome variances of the arms differ, a normal limit is not
    guaranteed unless the shares settle.

    **Target.** A base rate that moves between batches cancels within each batch.
    If the risk difference itself moves (for example a constant odds ratio with
    a moving base rate), the estimate is an average over batches with weights
    that depend on the shares, so on earlier outcomes.

    **Small counts.** The intervals can be too narrow when an arm has few events or
    non-events per batch. In simulations with three equal arms at a rate of 0.1, a
    floor of 0.05 and ten batches, nominal 95% intervals covered 94% with 1000
    units per batch (about 5 expected events in an arm at the floor), and 91% to
    92% with 200 units (about 1 event). The function warns when batches with fewer
    than 5 events or non-events in one of the two arms carry more than half of the
    weight.

    **No arm values.** With a moving base rate, the value of a single arm would need
    a chosen mix of batches.

    References
    ----------
    Hadad, Vitor, David A. Hirshberg, Ruohan Zhan, Stefan Wager, and Susan Athey.
    2021. "Confidence Intervals for Policy Evaluation in Adaptive Experiments."
    https://arxiv.org/abs/1911.02768.

    Zhang, Kelly W., Lucas Janson, and Susan A. Murphy. 2020.
    "Inference for Batched Bandits." https://arxiv.org/abs/2002.03217.

    Examples
    --------
    >>> import numpy as np
    >>> from causalml.optimize.bandit import BatchedEffectThompsonSampler
    >>> from causalml.optimize.bandit_inference import estimate_batched_effects
    >>> rng = np.random.default_rng(0)
    >>> sampler = BatchedEffectThompsonSampler(n_arms=2, random_state=0)
    >>> treatments, outcomes, batches, shares = [], [], [], []
    >>> for b, base_rate in enumerate([0.10, 0.20, 0.05]):
    ...     allocation = sampler.allocate(floor=0.05)
    ...     treatment = rng.choice(2, size=5000, p=allocation)
    ...     y = rng.binomial(1, base_rate + 0.02 * treatment)
    ...     treatments.append(treatment)
    ...     outcomes.append(y)
    ...     batches.append(np.full(treatment.size, b))
    ...     shares.append(allocation)
    ...     sampler.update(treatment=treatment, y=y)
    >>> effects = estimate_batched_effects(
    ...     treatment=np.concatenate(treatments),
    ...     y=np.concatenate(outcomes),
    ...     batch=np.concatenate(batches),
    ...     shares=shares,
    ... )
    >>> int(effects.loc[1, "n_batches"])
    3
    """
    treatment, y, batch = np.asarray(treatment), np.asarray(y), np.asarray(batch)
    if (
        treatment.ndim != 1
        or treatment.shape != y.shape
        or treatment.shape != batch.shape
    ):
        raise ValueError(
            "treatment, y, and batch must be one-dimensional and of equal length, "
            f"got shapes {treatment.shape}, {y.shape}, and {batch.shape}."
        )
    if treatment.size == 0:
        raise ValueError("The log is empty.")

    shares = np.asarray(shares)
    if shares.ndim != 2 or shares.shape[1] < 2:
        raise ValueError(
            "shares must be two-dimensional with at least 2 arms, "
            f"got shape {shares.shape}."
        )
    if shares.dtype.kind not in "biuf" or not np.isfinite(shares).all():
        raise ValueError("shares must contain finite real numbers.")
    if (shares < 0).any():
        raise ValueError("shares must be nonnegative.")
    if not np.isclose(shares.sum(axis=1, dtype=float), 1.0, rtol=0, atol=1e-6).all():
        raise ValueError("Each row of shares must sum to 1 within 1e-6.")
    shares = shares.astype(np.result_type(shares.dtype, float), copy=False)

    n_batches, n_arms = shares.shape
    for name, codes, size in [
        ("treatment", treatment, n_arms),
        ("batch", batch, n_batches),
    ]:
        if codes.dtype.kind not in "iu":
            raise ValueError(
                f"{name} must contain integer codes, got dtype {codes.dtype}."
            )
        if codes.min() < 0 or codes.max() >= size:
            raise ValueError(f"{name} must be between 0 and {size - 1}.")
    if not pd.Series(y).isin([0, 1]).all():
        raise ValueError("y must be binary, coded as 0 or 1.")
    if (shares[batch, treatment] == 0).any():
        raise ValueError("The log has a unit assigned to an arm with a zero share.")

    _check_integer("control_name", control_name)
    if control_name not in range(n_arms):
        raise ValueError(
            f"control_name must be an arm code between 0 and {n_arms - 1}, "
            f"got {control_name!r}."
        )
    control_name = int(control_name)
    if not isinstance(alpha, numbers.Real) or not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}.")

    cell = batch.astype(np.intp) * n_arms + treatment.astype(np.intp)
    units = np.bincount(cell, minlength=shares.size).reshape(shares.shape)
    events = np.bincount(cell[y == 1], minlength=shares.size).reshape(shares.shape)
    batch_sizes = units.sum(axis=1)
    critical_value = norm.isf(float(alpha) / 2)

    arms = [arm for arm in range(n_arms) if arm != control_name]
    rows = []
    sparse_arms = []
    for arm in arms:
        pair = [arm, control_name]
        n_zero = (shares[np.ix_(batch_sizes > 0, pair)] == 0).any(axis=1).sum()
        if n_zero > 0:
            warnings.warn(
                f"The share of arm {arm} or of the control is 0 in {n_zero} "
                "batch(es), which are left out. The interval assumes shares above a positive "
                "floor.",
                stacklevel=2,
            )
        # A zero share implies zero units after checking the log above.
        used = (units[:, pair] >= 2).all(axis=1)
        n_used = used.sum()
        if n_used == 0:
            warnings.warn(
                f"Arm {arm} has no usable batch against the control.", stacklevel=2
            )
            rows.append((np.nan, np.nan, np.nan, np.nan, 0))
            continue

        cells = np.ix_(used, pair)
        sizes = units[cells]
        counts = events[cells]
        rates = counts / sizes
        differences = rates[:, 0] - rates[:, 1]
        variances = (rates * (1 - rates) / (sizes - 1)).sum(axis=1)

        low, high = np.sort(shares[cells], axis=1).T
        # The same as n / sqrt(1 / low + 1 / high), but safe for tiny shares.
        weights = batch_sizes[used] * np.sqrt(low) / np.sqrt(1 + low / high)
        weights /= weights.sum()
        effect = weights @ differences
        se = np.sqrt(weights**2 @ variances)
        if se == 0:
            warnings.warn(f"Arm {arm} has zero estimated variance.", stacklevel=2)
            se = np.nan
        margin = critical_value * se
        rows.append((effect, se, effect - margin, effect + margin, n_used))

        smallest_counts = np.minimum(counts, sizes - counts).min(axis=1)
        if weights[smallest_counts < SPARSE_ARM_EVENTS].sum() > 0.5:
            sparse_arms.append(arm)

    if sparse_arms:
        names = ", ".join(str(arm) for arm in sparse_arms)
        warnings.warn(
            f"For treatment arms {names} against the control, batches with fewer than "
            f"{SPARSE_ARM_EVENTS} events or non-events in an arm carry most of the "
            "weight. The confidence intervals can be too narrow.",
            stacklevel=2,
        )

    return pd.DataFrame(
        rows,
        index=pd.Index(arms, name="treatment"),
        columns=["effect", "se", "ci_lower", "ci_upper", "n_batches"],
    )
