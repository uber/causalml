import numpy as np
import pytest
from scipy.special import expit, ndtr

from causalml.optimize.bandit import (
    BatchedEffectThompsonSampler,
    BetaBernoulliThompsonSampler,
)

SAMPLERS = [BatchedEffectThompsonSampler, BetaBernoulliThompsonSampler]


def _batch(totals, events):
    return {
        "treatment": np.repeat(np.arange(len(totals)), totals),
        "y": np.concatenate([np.arange(n) < c for n, c in zip(totals, events)]),
    }


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
def test_fixed_batch_shares_and_reproducibility(sampler_cls):
    first = sampler_cls(n_arms=3, random_state=42)
    replay = sampler_cls(n_arms=3, random_state=42)
    np.testing.assert_array_equal(first.allocate(), np.full(3, 1 / 3))

    for events in ([20, 30, 25], [55, 60, 50]):
        batch = _batch([100, 100, 100], events)
        first.update(**batch)
        replay.update(**batch)
        shares = first.allocate()
        assert np.all(shares >= 0)
        assert shares.sum() == pytest.approx(1)
        np.testing.assert_array_equal(first.allocate(), shares)
        shares[:] = 0
        np.testing.assert_array_equal(first.allocate(), replay.allocate())


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
def test_min_share_reserves_exploration_for_every_arm(sampler_cls):
    sampler = sampler_cls(3, min_share=0.05, random_state=3)
    sampler.update(**_batch([200, 200, 200], [0, 200, 0]))
    np.testing.assert_allclose(sampler.allocate(), [0.05, 0.9, 0.05])


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
def test_allocation_floor_preserves_relative_weights_and_cached_draws(sampler_cls):
    sampler = sampler_cls(3, random_state=42, min_share=0.1)
    sampler.update(**_batch([100] * 3, [5, 20, 24]))
    raw = sampler.allocate(floor=0)
    shares = sampler.allocate()
    assert shares[0] == 0.1
    np.testing.assert_allclose(shares[1:], 0.9 * raw[1:] / raw[1:].sum())
    # Raising arm 0 to 23% leaves too little mass for arm 1 to stay above 23%.
    np.testing.assert_allclose(sampler.allocate(floor=0.23), [0.23, 0.23, 0.54])
    np.testing.assert_allclose(sampler.allocate(floor=1 / 3), 1 / 3)
    np.testing.assert_array_equal(sampler.allocate(floor=0), raw)
    np.testing.assert_array_equal(sampler.allocate(), shares)


@pytest.mark.parametrize("floor", [-0.1, 0.4, np.nan])
def test_allocate_rejects_invalid_floor(floor):
    with pytest.raises(ValueError, match="floor"):
        BatchedEffectThompsonSampler(3).allocate(floor=floor)


def test_beta_bernoulli_counts_and_win_probability():
    sampler = BetaBernoulliThompsonSampler(2, random_state=0, n_draws=50_000)
    sampler.update(treatment=[0, 1], y=[0, 1])
    # P(Beta(2, 1) > Beta(1, 2)) = integral_0^1 2x (2x - x^2) dx.
    assert sampler.allocate()[1] == pytest.approx(5 / 6, abs=0.01)

    sampler.update(treatment=[0, 0, 0], y=[1, 1, 1])
    sampler.update(treatment=[1, 1], y=[0, 0])
    np.testing.assert_array_equal(sampler.alpha_, [4, 2])
    np.testing.assert_array_equal(sampler.beta_, [2, 3])


def test_joint_posterior_preserves_symmetry_after_equal_rates():
    sampler = BatchedEffectThompsonSampler(3, random_state=0, n_draws=50_000)
    sampler.update(**_batch([100] * 3, [20] * 3))
    # Each arm contributes information 100 * .2 * .8 = 16. Marginalizing
    # the intercept adds 16 * (I - 11' / 3) to the symmetric prior precision.
    np.testing.assert_allclose(sampler.effect_mean_, 0, atol=1e-10)
    np.testing.assert_allclose(sampler.effect_precision_, [[11, -5.5], [-5.5, 11]])
    # Independent contrast draws would give the control only 1/4 of traffic.
    np.testing.assert_allclose(sampler.allocate(), 1 / 3, atol=0.01)


def test_two_arm_mode_and_laplace_win_probability():
    sampler = BatchedEffectThompsonSampler(2, random_state=7, n_draws=50_000)
    sampler.update(**_batch([100, 100], [45, 55]))
    # Complementary rates imply logits -b/2 and b/2. The prior variance is 4.
    b = sampler.effect_mean_[0]
    rate = expit(b / 2)
    assert 55 - 100 * rate == pytest.approx(b / 4, abs=1e-7)
    precision = 0.25 + 50 * rate * (1 - rate)
    assert sampler.effect_precision_[0, 0] == pytest.approx(precision)
    assert sampler.allocate()[1] == pytest.approx(
        ndtr(b * np.sqrt(precision)), abs=0.01
    )


def test_batch_intercepts_avoid_reversal_when_traffic_and_base_rate_shift():
    effect = BatchedEffectThompsonSampler(2, random_state=1)
    baseline = BetaBernoulliThompsonSampler(2, random_state=1)
    # Arm 1 wins within both batches (12% vs 10%, 55% vs 50%) yet loses
    # after pooling (16.3% vs 46%) because it got more low-rate traffic.
    for batch in (_batch([100, 900], [10, 108]), _batch([900, 100], [450, 55])):
        effect.update(**batch)
        baseline.update(**batch)
    assert effect.effect_mean_[0] == pytest.approx(0.20, abs=0.002)
    assert effect.allocate()[1] > 0.8
    assert baseline.allocate()[1] < 0.01


def test_only_within_batch_information_accumulates():
    sampler = BatchedEffectThompsonSampler(2)
    sampler.update(**_batch([100, 900], [10, 90]))
    sampler.update(**_batch([900, 100], [450, 50]))
    # w0*w1/(w0+w1) is 8.1 then 22.5. Count the prior exactly once.
    np.testing.assert_allclose(sampler.effect_mean_, 0, atol=1e-10)
    np.testing.assert_allclose(sampler.effect_precision_, [[0.25 + 8.1 + 22.5]])


def test_changing_control_preserves_comparisons_and_arm_order():
    first = BatchedEffectThompsonSampler(3, control_name=0, random_state=11)
    second = BatchedEffectThompsonSampler(3, control_name=1, random_state=12)
    for batch in (_batch([80, 70, 90], [15, 16, 21]), _batch([80, 0, 60], [40, 0, 35])):
        first.update(**batch)
        second.update(**batch)

    b1, b2 = first.effect_mean_
    np.testing.assert_allclose(second.effect_mean_, [-b1, b2 - b1], atol=1e-8)
    np.testing.assert_allclose(second.allocate(), first.allocate(), atol=0.025)


@pytest.mark.parametrize(
    "batch",
    [_batch([20, 20], [0, 0]), _batch([20, 20], [20, 20]), _batch([0, 20], [0, 10])],
)
def test_uninformative_batch_keeps_prior_or_last_fitted_state(batch):
    sampler = BatchedEffectThompsonSampler(2, random_state=0)
    for fitted in [False, True]:
        if fitted:
            sampler.update(**_batch([50, 50], [12, 15]))
        before = sampler.allocate()
        mean = sampler.effect_mean_.copy()
        precision = sampler.effect_precision_.copy()
        with pytest.warns(UserWarning, match="Skipping OR-TS"):
            sampler.update(**batch)
        np.testing.assert_array_equal(sampler.allocate(), before)
        np.testing.assert_array_equal(sampler.effect_mean_, mean)
        np.testing.assert_array_equal(sampler.effect_precision_, precision)


@pytest.mark.parametrize("events", [[0, 3], [20, 17]])
def test_sparse_batch_warns_but_fits_with_separated_arm(events):
    sampler = BatchedEffectThompsonSampler(2, random_state=0)
    with pytest.warns(UserWarning, match="Laplace"):
        sampler.update(**_batch([20, 20], events))
    assert np.isfinite(sampler.effect_mean_).all()
    assert sampler.effect_precision_[0, 0] > 0.25
    assert (sampler.allocate()[1] > 0.5) == (events[1] > events[0])


@pytest.mark.parametrize("sampler_cls", SAMPLERS)
@pytest.mark.parametrize(
    "treatment, y",
    [
        ([], []),
        ([0, 1], [1]),
        ([[0], [1]], [[1], [0]]),
        ([0, 1], [[0], [1]]),
        ([-1, 0], [0, 1]),
        ([0, 2], [0, 1]),
        ([0.5, 1], [0, 1]),
        ([0, 1], [0, 2]),
        ([0, 1], [0, np.nan]),
    ],
)
def test_invalid_batch_is_rejected(sampler_cls, treatment, y):
    sampler = sampler_cls(2)
    with pytest.raises(ValueError):
        sampler.update(treatment=treatment, y=y)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_arms": 1},
        {"n_arms": 2.5},
        {"n_arms": 3, "control_name": -1},
        {"n_arms": 3, "control_name": 3},
        {"n_arms": 3, "n_draws": 0},
        {"n_arms": 3, "min_share": -0.1},
        {"n_arms": 3, "min_share": 0.4},
        # The nearest float32 to 1/3 is just above the feasible floor.
        {"n_arms": 3, "min_share": np.float32(1 / 3)},
        {"n_arms": 3, "min_share": np.nan},
    ],
)
def test_invalid_sampler_parameters(kwargs):
    with pytest.raises(ValueError):
        BatchedEffectThompsonSampler(**kwargs)
