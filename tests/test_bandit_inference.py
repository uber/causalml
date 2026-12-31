import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import causalml.optimize
from causalml.optimize.bandit import BetaBernoulliThompsonSampler
from causalml.optimize.bandit_inference import estimate_batched_effects

from .const import RANDOM_SEED


def expand_log(units, events):
    """Makes unit-level arrays from the counts in each batch and arm."""
    units = np.asarray(units)
    treatment = np.tile(np.arange(units.shape[1]), units.shape[0])
    y = np.concatenate([np.arange(n) < e for n, e in zip(units.flat, np.ravel(events))])
    batch = np.repeat(np.arange(units.shape[0]), units.sum(axis=1))
    return dict(treatment=np.repeat(treatment, units.ravel()), y=y, batch=batch)


def test_not_exported_from_optimize():
    assert not hasattr(causalml.optimize, "estimate_batched_effects")


def test_requires_keyword_arguments():
    with pytest.raises(TypeError):
        estimate_batched_effects([0, 0, 1, 1], [0, 1, 0, 1], [0] * 4, [[0.5, 0.5]])


def test_two_unequal_batches():
    log = expand_log(units=[[10, 20], [25, 50]], events=[[5, 15], [10, 15]])
    result = estimate_batched_effects(**log, shares=[[0.5, 0.5], [0.2, 0.8]])

    # The differences are 1/4 and -1/10, and the weights are 15 and 30.
    effect = 1 / 60
    first_variance = 0.25 / 9 + 0.1875 / 19
    second_variance = 0.24 / 24 + 0.21 / 49
    se = np.sqrt(first_variance + 4 * second_variance) / 3
    margin = 1.959963984540054 * se
    expected = pd.DataFrame(
        {
            "effect": [effect],
            "se": [se],
            "ci_lower": [effect - margin],
            "ci_upper": [effect + margin],
            "n_batches": [2],
        },
        index=pd.Index([1], name="treatment"),
    )
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("control_name", [0, 1, np.uint64(2)])
def test_matches_unit_level_calculation(control_name):
    rng = np.random.default_rng(RANDOM_SEED)
    shares = np.array([[0.3, 0.5, 0.2], [0.2, 0.3, 0.5], [0.4, 0.4, 0.2]])
    sizes = [500, 900, 400]
    batch = np.repeat(np.arange(len(shares)), sizes)
    treatment = np.concatenate([rng.choice(3, n, p=p) for n, p in zip(sizes, shares)])
    y = rng.binomial(1, 0.2 + 0.1 * batch + 0.05 * treatment)
    result = estimate_batched_effects(
        treatment=treatment,
        y=y,
        batch=batch,
        shares=shares,
        control_name=control_name,
        alpha=0.1,
    )

    assert list(result.index) == [arm for arm in range(3) if arm != control_name]
    for arm, row in result.iterrows():
        weights, differences, variances = [], [], []
        for b, p in enumerate(shares):
            in_batch = batch == b
            treated = y[in_batch & (treatment == arm)]
            control = y[in_batch & (treatment == control_name)]
            weights.append(in_batch.sum() / np.sqrt(1 / p[arm] + 1 / p[control_name]))
            differences.append(treated.mean() - control.mean())
            variances.append(
                treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size
            )
        effect = np.average(differences, weights=weights)
        se = np.sqrt(np.dot(np.square(weights), variances)) / sum(weights)
        margin = norm.ppf(0.95) * se
        np.testing.assert_allclose(
            row, [effect, se, effect - margin, effect + margin, 3]
        )


def test_one_batch_matches_unpooled_difference():
    log = expand_log(units=[[40, 30]], events=[[10, 15]])
    treatment, y = log["treatment"], log["y"]
    result = estimate_batched_effects(**log, shares=[[0.8, 0.2]]).loc[1]
    treated, control = y[treatment == 1], y[treatment == 0]

    assert result.effect == pytest.approx(treated.mean() - control.mean())
    assert result.se == pytest.approx(
        np.sqrt(treated.var(ddof=1) / 30 + control.var(ddof=1) / 40)
    )
    assert result.n_batches == 1


@pytest.mark.parametrize("shares", [[1.0, 1e-310, 0.0], [5e-324, 5e-324, 1.0]])
def test_tiny_positive_shares_keep_their_batch(shares):
    log = expand_log([[2, 2, 0]], [[1, 1, 0]])
    with pytest.warns(UserWarning):
        result = estimate_batched_effects(**log, shares=[shares]).loc[1]

    assert result.effect == 0
    assert result.se == pytest.approx(np.sqrt(0.5))


def test_low_precision_alpha_matches_python_float():
    log = expand_log([[20, 20]], [[8, 12]])
    alpha = np.float16(6e-8)
    result = estimate_batched_effects(**log, shares=[[0.5, 0.5]], alpha=alpha)
    expected = estimate_batched_effects(**log, shares=[[0.5, 0.5]], alpha=float(alpha))

    assert np.isfinite(result.ci_lower).all()
    pd.testing.assert_frame_equal(result, expected)


def test_common_base_rate_shift_leaves_effect_unchanged():
    units = [[50, 100], [100, 50]]
    shares = [[0.3, 0.7], [0.8, 0.2]]
    original = estimate_batched_effects(
        **expand_log(units=units, events=[[10, 30], [20, 20]]), shares=shares
    )
    shifted = estimate_batched_effects(
        **expand_log(units=units, events=[[20, 50], [20, 20]]), shares=shares
    )

    np.testing.assert_allclose(shifted.effect, original.effect)


@pytest.mark.parametrize("as_series", [False, True])
def test_row_order_and_series_index_do_not_matter(as_series):
    log = expand_log(units=[[40, 20], [30, 40]], events=[[10, 10], [10, 15]])
    shares = [[0.7, 0.3], [0.4, 0.6]]
    expected = estimate_batched_effects(**log, shares=shares)
    order = np.random.default_rng(RANDOM_SEED).permutation(log["y"].size)
    shuffled = {name: column[order] for name, column in log.items()}
    if as_series:
        shuffled = {
            name: pd.Series(column, index=order + i * len(order))
            for i, (name, column) in enumerate(shuffled.items())
        }

    pd.testing.assert_frame_equal(
        estimate_batched_effects(**shuffled, shares=shares), expected
    )


@pytest.mark.parametrize("control_name", [0, 1])
@pytest.mark.parametrize("units", [0, 1])
def test_skips_batches_with_too_few_units(control_name, units):
    initial = expand_log(units=[[30, 30]], events=[[10, 15]])
    log = expand_log(units=[[30, 30], [30, units]], events=[[10, 15], [30, units]])
    expected = estimate_batched_effects(
        **initial, shares=[[0.5, 0.5]], control_name=control_name
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = estimate_batched_effects(
            **log, shares=[[0.5, 0.5]] * 2, control_name=control_name
        )

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("control_name", [0, 1])
def test_zero_share_warns_and_counts_populated_batches(control_name):
    log = expand_log(
        units=[[30, 30], [30, 0], [20, 0]], events=[[10, 15], [10, 0], [8, 0]]
    )
    arm = 1 - control_name
    with pytest.warns(
        UserWarning,
        match=rf"The share of arm {arm} or of the control is 0 in 2 batch\(es\)",
    ) as caught:
        result = estimate_batched_effects(
            **log, shares=[[0.5, 0.5], [1, 0], [1, 0]], control_name=control_name
        )

    assert len(caught) == 1
    assert result.loc[arm, "n_batches"] == 1
    assert result.loc[arm, "effect"] == pytest.approx((1 - 2 * control_name) / 6)


def test_unused_share_rows_and_unsigned_codes():
    log = expand_log(units=[[20, 30]], events=[[8, 15]])
    expected = estimate_batched_effects(**log, shares=[[0.5, 0.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = estimate_batched_effects(
            treatment=log["treatment"].astype(np.uint64),
            y=log["y"],
            batch=log["batch"].astype(np.uint64) + 1,
            shares=[[1, 0], [0.5, 0.5], [0, 1]],
        )

    pd.testing.assert_frame_equal(result, expected)


def test_no_usable_batch():
    log = expand_log(units=[[20, 20, 1]], events=[[8, 12, 0]])
    with pytest.warns(UserWarning, match="Arm 2 has no usable batch") as caught:
        result = estimate_batched_effects(**log, shares=[[0.4, 0.4, 0.2]])

    assert len(caught) == 1
    assert result.loc[2, ["effect", "se", "ci_lower", "ci_upper"]].isna().all()
    assert result.loc[2, "n_batches"] == 0
    assert result.loc[1, "effect"] == pytest.approx(0.2)


def test_zero_variance_keeps_effect():
    log = expand_log(units=[[10, 10]], events=[[0, 10]])
    with pytest.warns(UserWarning) as caught:
        result = estimate_batched_effects(**log, shares=[[0.5, 0.5]]).loc[1]

    assert len(caught) == 2
    assert any("Arm 1 has zero estimated variance" in str(w.message) for w in caught)
    assert result.effect == 1
    assert result.n_batches == 1
    assert result[["se", "ci_lower", "ci_upper"]].isna().all()


def test_sparse_minority_warns_when_it_carries_most_weight():
    log = expand_log(
        units=[[50, 50], [50, 50], [9900, 100]],
        events=[[10, 10], [10, 10], [99, 0]],
    )
    shares = [[0.5, 0.5], [0.5, 0.5], [0.99, 0.01]]
    with pytest.warns(UserWarning, match="batches with fewer than 5 events") as caught:
        estimate_batched_effects(**log, shares=shares)

    assert len(caught) == 1


def test_sparse_majority_is_quiet_when_it_carries_less_than_half_the_weight():
    log = expand_log(
        units=[[199, 2]] * 2 + [[50, 50]], events=[[10, 2]] * 2 + [[10, 10]]
    )
    shares = [[0.999, 0.001]] * 2 + [[0.5, 0.5]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        estimate_batched_effects(**log, shares=shares)


@pytest.mark.parametrize("borderline_count", [4, 5])
def test_sparse_warning_requires_more_than_half_the_weight_and_names_arms(
    borderline_count,
):
    log = expand_log(
        units=[[20] * 4] * 4,
        events=[
            [1, 10, 10, 10],
            [10, 1, 19, 10],
            [10, borderline_count, 20 - borderline_count, 10],
            [10, 10, 10, 10],
        ],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimate_batched_effects(**log, shares=[[0.25] * 4] * 4)

    expected = (
        "For treatment arms 1, 2 against the control, batches with fewer than "
        "5 events or non-events in an arm carry most of the weight. "
        "The confidence intervals can be too narrow."
    )
    assert [str(w.message) for w in caught] == (
        [expected] if borderline_count == 4 else []
    )


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"treatment": [[0, 0, 1, 1]]}, "one-dimensional"),
        ({"y": [[0, 1, 0, 1]]}, "one-dimensional"),
        ({"batch": [[0, 0, 0, 0]]}, "one-dimensional"),
        (
            {"treatment": [[0, 0, 1, 1]], "y": [[0, 1, 0, 1]], "batch": [[0] * 4]},
            "one-dimensional",
        ),
        ({"y": [0, 1]}, "equal length"),
        ({"batch": [0, 0]}, "equal length"),
        ({"treatment": [], "y": [], "batch": []}, "empty"),
        ({"treatment": [0.0, 0.0, 1.0, 1.0]}, "treatment must contain integer codes"),
        (
            {"treatment": [False, False, True, True]},
            "treatment must contain integer codes",
        ),
        ({"batch": [0.0] * 4}, "batch must contain integer codes"),
        ({"batch": [False] * 4}, "batch must contain integer codes"),
        ({"treatment": [-1, 0, 1, 1]}, "treatment must be between 0 and 1"),
        ({"treatment": [0, 0, 1, 2]}, "treatment must be between 0 and 1"),
        ({"batch": [-1, 0, 0, 0]}, "batch must be between 0 and 0"),
        ({"batch": [0, 0, 0, 1]}, "batch must be between 0 and 0"),
        ({"y": [0, 1, 2, 1]}, "y must be binary"),
        ({"y": [0, 1, np.nan, 1]}, "y must be binary"),
        ({"y": pd.Series([0, 1, pd.NA, 1], dtype="Int64")}, "y must be binary"),
        ({"shares": [0.5, 0.5]}, "two-dimensional"),
        ({"shares": [[1.0]]}, "at least 2 arms"),
        ({"shares": [[0.5, np.nan]]}, "finite real numbers"),
        ({"shares": [[0.5, np.inf]]}, "finite real numbers"),
        ({"shares": [[0.5j, 0.5]]}, "finite real numbers"),
        ({"shares": [[-0.1, 1.1]]}, "nonnegative"),
        ({"shares": [[0.5, 0.500002]]}, "must sum to 1 within 1e-6"),
        ({"shares": [[0.0, 1.0]]}, "assigned to an arm with a zero share"),
        ({"control_name": True}, "control_name must be an integer"),
        ({"control_name": 1.0}, "control_name must be an integer"),
        ({"control_name": -1}, "control_name must be an arm code between 0 and 1"),
        ({"control_name": 2}, "control_name must be an arm code between 0 and 1"),
        ({"alpha": 0}, "alpha must be between 0 and 1"),
        ({"alpha": 1}, "alpha must be between 0 and 1"),
        ({"alpha": np.nan}, "alpha must be between 0 and 1"),
        ({"alpha": "0.05"}, "alpha must be between 0 and 1"),
    ],
)
def test_rejects_invalid_log(changes, match):
    kwargs = dict(
        treatment=[0, 0, 1, 1], y=[0, 1, 0, 1], batch=[0] * 4, shares=[[0.5, 0.5]]
    )
    kwargs.update(changes)
    with pytest.raises(ValueError, match=match):
        estimate_batched_effects(**kwargs)


def test_share_sums_within_tolerance_are_accepted():
    log = expand_log(units=[[20, 20]], events=[[8, 12]])
    result = estimate_batched_effects(**log, shares=[[0.5, 0.5000005]])

    assert result.loc[1, "n_batches"] == 1


def test_coverage_with_rising_base_rate():
    rng = np.random.default_rng(RANDOM_SEED)
    base_rates = np.linspace(0.05, 0.20, 10)
    batch = np.repeat(np.arange(10), 1000)
    batched_covered = np.zeros(2, dtype=int)
    pooled_covered = np.zeros(2, dtype=int)
    critical_value = norm.ppf(0.975)

    # Sparse counts can occur in some replicates. Include those intervals too.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="For treatment arms .* batches with fewer than"
        )
        for _ in range(400):
            sampler = BetaBernoulliThompsonSampler(
                n_arms=3, n_draws=256, random_state=rng
            )
            shares, treatments, outcomes = [], [], []
            for rate in base_rates:
                allocation = sampler.allocate(floor=0.05)
                treatment = rng.choice(3, 1000, p=allocation)
                y = rng.binomial(1, rate, 1000)
                sampler.update(treatment=treatment, y=y)
                shares.append(allocation)
                treatments.append(treatment)
                outcomes.append(y)

            treatment, y = np.concatenate(treatments), np.concatenate(outcomes)
            result = estimate_batched_effects(
                treatment=treatment, y=y, batch=batch, shares=shares
            )
            batched_covered += (
                (result.ci_lower <= 0) & (result.ci_upper >= 0)
            ).to_numpy()

            outcomes = [y[treatment == arm] for arm in range(3)]
            means = np.array([values.mean() for values in outcomes])
            variances = np.array(
                [values.var(ddof=1) / values.size for values in outcomes]
            )
            margin = critical_value * np.sqrt(variances[1:] + variances[0])
            pooled_covered += np.abs(means[1:] - means[0]) <= margin

    batched_coverage = batched_covered / 400
    pooled_coverage = pooled_covered / 400
    assert (batched_coverage >= 0.92).all(), batched_coverage
    assert (pooled_coverage < 0.60).all(), pooled_coverage
