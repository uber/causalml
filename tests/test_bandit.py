import warnings

import numpy as np
import pytest
from scipy.special import expit, logit

import causalml.optimize
from causalml.optimize.bandit import (
    BatchedEffectThompsonSampler,
    BetaBernoulliThompsonSampler,
)

from .const import RANDOM_SEED

SAMPLERS = [BatchedEffectThompsonSampler, BetaBernoulliThompsonSampler]

# Log odds ratios of three arms against arm 0.
EFFECTS = np.array([0.0, 0.2, 0.5])


def simulate_batch(rng, shares, intercept, n=20000, effects=EFFECTS):
    treatment = rng.choice(len(effects), size=n, p=shares)
    y = rng.binomial(1, expit(intercept + effects[treatment]))
    return treatment, y


def expand(n, events):
    """Unit-level arrays with the given units and events per arm."""
    treatment = np.repeat(np.arange(len(n)), n)
    y = np.concatenate([np.repeat([1, 0], [e, m - e]) for m, e in zip(n, events)])
    return treatment, y


def test_not_exported_from_optimize():
    assert not hasattr(causalml.optimize, "BatchedEffectThompsonSampler")
    assert not hasattr(causalml.optimize, "BetaBernoulliThompsonSampler")


@pytest.mark.parametrize("sampler_class", SAMPLERS)
def test_allocate_before_update_is_equal(sampler_class):
    sampler = sampler_class(n_arms=4, random_state=RANDOM_SEED)
    np.testing.assert_allclose(sampler.allocate(), np.full(4, 0.25))


def test_effect_matches_two_arm_logistic_regression():
    # With two arms and a nearly flat prior, the posterior mean is the sample log
    # odds ratio and the posterior variance is the sum of the reciprocal cells.
    sampler = BatchedEffectThompsonSampler(n_arms=2, prior_sd=1e4)
    sampler.update(
        treatment=expand([1000, 1000], [100, 150])[0],
        y=expand([1000, 1000], [100, 150])[1],
    )

    assert sampler.effect_[1] == pytest.approx(
        logit(150 / 1000) - logit(100 / 1000), abs=1e-6
    )
    assert sampler.effect_cov_[1, 1] == pytest.approx(
        1 / 100 + 1 / 900 + 1 / 150 + 1 / 850, rel=1e-6
    )
    assert sampler.effect_[0] == 0
    assert not sampler.effect_cov_[0].any()


def test_effect_recovers_log_odds_ratios_under_moving_baseline():
    rng = np.random.default_rng(RANDOM_SEED)
    sampler = BatchedEffectThompsonSampler(n_arms=3, random_state=RANDOM_SEED)

    for intercept in [-3.0, -1.0, -2.0, 0.0, -2.5, -0.5]:
        treatment, y = simulate_batch(rng, sampler.allocate(floor=0.1), intercept)
        sampler.update(treatment=treatment, y=y)

    sd = np.sqrt(np.diag(sampler.effect_cov_))[1:]
    assert (np.abs(sampler.effect_[1:] - EFFECTS[1:]) < 4 * sd).all()
    assert (sd < 0.05).all()


def test_baseline_shift_misleads_pooled_rates_but_not_effects():
    # Arm 1 is better within every batch. It gets most of the units in the batch
    # with the low baseline, so its pooled rate is the lower one.
    low = expand([1000, 9000], [50, 540])
    high = expand([9000, 1000], [2700, 330])

    effect = BatchedEffectThompsonSampler(n_arms=2, random_state=RANDOM_SEED)
    pooled = BetaBernoulliThompsonSampler(n_arms=2, random_state=RANDOM_SEED)
    for treatment, y in [low, high]:
        effect.update(treatment=treatment, y=y)
        pooled.update(treatment=treatment, y=y)

    assert effect.effect_[1] > 0
    assert effect.allocate()[1] > 0.95
    assert pooled.allocate()[1] < 0.05


def test_common_intercept_shift_leaves_effect_unchanged():
    # Odds of 1/9 and 2/9 in one batch, 1/1 and 2/1 in the other: the same odds
    # ratio at two baselines must give the same fit of a single batch.
    low, high = expand([900, 1100], [90, 200]), expand([900, 1100], [450, 733])
    first = BatchedEffectThompsonSampler(n_arms=2, prior_sd=1e4)
    second = BatchedEffectThompsonSampler(n_arms=2, prior_sd=1e4)
    first.update(treatment=low[0], y=low[1])
    second.update(treatment=high[0], y=high[1])

    assert first.effect_[1] == pytest.approx(np.log(2), abs=1e-3)
    assert second.effect_[1] == pytest.approx(np.log(2), abs=5e-3)


def test_allocation_does_not_depend_on_control_arm():
    rng = np.random.default_rng(RANDOM_SEED)
    batches = [simulate_batch(rng, [0.2, 0.3, 0.5], a, n=3000) for a in [-2.0, -1.0]]

    samplers = [
        BatchedEffectThompsonSampler(n_arms=3, control_name=c, n_draws=200000)
        for c in range(3)
    ]
    for sampler in samplers:
        for treatment, y in batches:
            sampler.update(treatment=treatment, y=y)

    reference = samplers[0]
    for sampler in samplers[1:]:
        c = sampler.control_name
        np.testing.assert_allclose(
            sampler.effect_, reference.effect_ - reference.effect_[c], atol=1e-6
        )
        np.testing.assert_allclose(sampler.allocate(), reference.allocate(), atol=0.01)


def test_arm_absent_from_batch_adds_no_information_about_it():
    # A batch without arm 2 adds nothing to the rows of the posterior precision
    # that involve arm 2. Its effect can still move, through its posterior
    # correlation with the arms that were observed.
    rng = np.random.default_rng(RANDOM_SEED)
    sampler = BatchedEffectThompsonSampler(n_arms=3)
    treatment, y = simulate_batch(rng, [0.3, 0.3, 0.4], -1.0)
    sampler.update(treatment=treatment, y=y)
    before = np.linalg.inv(sampler.effect_cov_[1:, 1:])

    treatment, y = simulate_batch(rng, [0.5, 0.5, 0.0], -2.0)
    sampler.update(treatment=treatment, y=y)
    after = np.linalg.inv(sampler.effect_cov_[1:, 1:])

    np.testing.assert_allclose(after[1], before[1], rtol=1e-8)
    assert after[0, 0] > before[0, 0]
    assert np.isfinite(sampler.effect_).all()


def test_sample_effects_matches_posterior():
    rng = np.random.default_rng(RANDOM_SEED)
    sampler = BatchedEffectThompsonSampler(n_arms=3, random_state=RANDOM_SEED)
    treatment, y = simulate_batch(rng, [0.3, 0.3, 0.4], -1.0, n=2000)
    sampler.update(treatment=treatment, y=y)

    draws = sampler.sample_effects(200000)

    assert draws.shape == (200000, 3)
    assert not draws[:, 0].any()
    np.testing.assert_allclose(draws.mean(axis=0), sampler.effect_, atol=2e-3)
    np.testing.assert_allclose(np.cov(draws.T), sampler.effect_cov_, atol=2e-4)


def test_beta_bernoulli_counts():
    sampler = BetaBernoulliThompsonSampler(n_arms=3, prior_alpha=2.0, prior_beta=3.0)
    sampler.update(treatment=[0, 0, 1, 1, 1], y=[1, 0, 1, 1, 0])
    sampler.update(treatment=[0, 1], y=[1, 0])

    np.testing.assert_array_equal(sampler.alpha_, [4.0, 4.0, 2.0])
    np.testing.assert_array_equal(sampler.beta_, [4.0, 5.0, 3.0])


@pytest.mark.parametrize("sampler_class", SAMPLERS)
def test_allocation_favors_best_arm(sampler_class):
    rng = np.random.default_rng(RANDOM_SEED)
    sampler = sampler_class(n_arms=3, random_state=RANDOM_SEED)
    for _ in range(5):
        treatment, y = simulate_batch(rng, sampler.allocate(floor=0.05), -2.0)
        sampler.update(treatment=treatment, y=y)

    shares = sampler.allocate()
    assert shares.argmax() == 2
    assert shares.sum() == pytest.approx(1)


@pytest.mark.parametrize("sampler_class", SAMPLERS)
@pytest.mark.parametrize("floor", [0.05, 0.2, 1 / 3])
def test_floor_is_respected(sampler_class, floor):
    sampler = sampler_class(n_arms=3, random_state=RANDOM_SEED)
    treatment, y = expand([5000, 5000, 5000], [500, 600, 900])
    sampler.update(treatment=treatment, y=y)
    assert sampler.allocate().min() < 0.01

    shares = sampler.allocate(floor=floor)

    assert shares.min() >= floor - 1e-12
    assert shares.sum() == pytest.approx(1)
    assert shares.argmax() == 2


@pytest.mark.parametrize("sampler_class", SAMPLERS)
def test_same_seed_reproduces_shares(sampler_class):
    rng = np.random.default_rng(RANDOM_SEED)
    batches = [simulate_batch(rng, [0.3, 0.3, 0.4], a, n=500) for a in [-1.0, -2.0]]

    runs = []
    for _ in range(2):
        sampler = sampler_class(n_arms=3, random_state=RANDOM_SEED)
        shares = []
        for treatment, y in batches:
            sampler.update(treatment=treatment, y=y)
            shares.append(sampler.allocate())
        runs.append(shares)

    np.testing.assert_array_equal(runs[0], runs[1])


def test_sparse_batch_warns():
    sampler = BatchedEffectThompsonSampler(n_arms=2)
    treatment, y = expand([500, 500], [2, 4])
    with pytest.warns(UserWarning, match="only 6 events"):
        sampler.update(treatment=treatment, y=y)
    assert sampler.effect_[1] > 0


def test_batch_without_events_is_skipped():
    sampler = BatchedEffectThompsonSampler(n_arms=2)
    for y in [np.zeros(100, dtype=int), np.ones(100, dtype=int)]:
        with pytest.warns(UserWarning, match="left unchanged"):
            sampler.update(treatment=np.repeat([0, 1], 50), y=y)

    assert not sampler.effect_.any()
    np.testing.assert_allclose(sampler.allocate(), [0.5, 0.5])


def test_single_arm_batch_is_skipped():
    # Without a second arm, the batch's own intercept absorbs everything.
    sampler = BatchedEffectThompsonSampler(n_arms=3, random_state=RANDOM_SEED)
    treatment, y = expand([0, 200, 0], [0, 80, 0])
    with pytest.warns(UserWarning, match="fewer than two arms"):
        sampler.update(treatment=treatment, y=y)

    assert not sampler.effect_.any()
    np.testing.assert_array_equal(sampler.allocate(), np.full(3, 1 / 3))


def test_single_arm_batch_leaves_posterior_unchanged():
    sampler = BatchedEffectThompsonSampler(n_arms=3)
    treatment, y = expand([500, 500, 500], [50, 60, 90])
    sampler.update(treatment=treatment, y=y)
    effect, cov = sampler.effect_, sampler.effect_cov_

    treatment, y = expand([200, 0, 0], [80, 0, 0])
    with pytest.warns(UserWarning, match="fewer than two arms"):
        sampler.update(treatment=treatment, y=y)

    np.testing.assert_array_equal(sampler.effect_, effect)
    np.testing.assert_array_equal(sampler.effect_cov_, cov)


def test_beta_bernoulli_uses_single_arm_batch():
    sampler = BetaBernoulliThompsonSampler(n_arms=2)
    treatment, y = expand([0, 200], [0, 80])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler.update(treatment=treatment, y=y)

    np.testing.assert_array_equal(sampler.alpha_, [1.0, 81.0])
    np.testing.assert_array_equal(sampler.beta_, [1.0, 121.0])


def test_arm_with_only_events_has_finite_effect():
    sampler = BatchedEffectThompsonSampler(n_arms=2)
    treatment, y = expand([200, 20], [100, 20])
    sampler.update(treatment=treatment, y=y)

    assert np.isfinite(sampler.effect_).all()
    assert 0 < sampler.effect_[1] < 10


def test_very_large_batch_converges():
    # Near the mode, the decrease of the loss is below its rounding error here.
    sampler = BatchedEffectThompsonSampler(n_arms=3)
    n = np.array([3396447, 3463341, 349373])
    events = np.array([3391822, 3462268, 349143])
    sampler._update_posterior(n, events)

    rate = events / n
    # The prior shrinks the effects by less than the tolerance.
    np.testing.assert_allclose(sampler.effect_, logit(rate) - logit(rate[0]), atol=1e-3)


def test_dense_batch_does_not_warn():
    sampler = BatchedEffectThompsonSampler(n_arms=2)
    treatment, y = expand([500, 500], [50, 60])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler.update(treatment=treatment, y=y)


@pytest.mark.parametrize("sampler_class", SAMPLERS)
def test_update_requires_keyword_arguments(sampler_class):
    sampler = sampler_class(n_arms=2)
    with pytest.raises(TypeError):
        sampler.update([0, 1], [1, 0])


@pytest.mark.parametrize("sampler_class", SAMPLERS)
@pytest.mark.parametrize(
    "treatment, y, match",
    [
        ([0, 1, 2], [1, 0, 1], "between 0 and 1"),
        ([0, -1], [1, 0], "between 0 and 1"),
        ([0.0, 1.0], [1, 0], "integer arm codes"),
        ([0, 1], [1, 2], "binary"),
        ([0, 1], [1, 0, 1], "equal length"),
        ([[0, 1]], [[1, 0]], "one-dimensional"),
        ([], [], "empty"),
    ],
)
def test_update_rejects_invalid_batches(sampler_class, treatment, y, match):
    sampler = sampler_class(n_arms=2)
    with pytest.raises(ValueError, match=match):
        sampler.update(treatment=np.array(treatment), y=np.array(y))


@pytest.mark.parametrize("sampler_class", SAMPLERS)
@pytest.mark.parametrize("kwargs", [{"n_arms": 1}, {"n_arms": 2, "n_draws": 0}])
def test_invalid_shared_parameters(sampler_class, kwargs):
    with pytest.raises(ValueError):
        sampler_class(**kwargs)


@pytest.mark.parametrize("sampler_class", SAMPLERS)
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_arms": True}, "n_arms must be an integer"),
        ({"n_arms": 2.5}, "n_arms must be an integer"),
        ({"n_arms": 3.0}, "n_arms must be an integer"),
        ({"n_arms": "3"}, "n_arms must be an integer"),
        ({"n_arms": 2, "n_draws": True}, "n_draws must be an integer"),
        ({"n_arms": 2, "n_draws": 100.5}, "n_draws must be an integer"),
    ],
)
def test_non_integer_shared_parameters(sampler_class, kwargs, match):
    with pytest.raises(ValueError, match=match):
        sampler_class(**kwargs)


@pytest.mark.parametrize("control_name", [True, False, 1.0, 0.5, "control", None])
def test_non_integer_control_name(control_name):
    with pytest.raises(ValueError, match="control_name must be an integer"):
        BatchedEffectThompsonSampler(n_arms=2, control_name=control_name)


@pytest.mark.parametrize("sampler_class", SAMPLERS)
def test_numpy_integer_parameters_are_accepted(sampler_class):
    sampler = sampler_class(n_arms=np.int64(3), n_draws=np.int32(100))
    assert sampler.allocate().shape == (3,)
    BatchedEffectThompsonSampler(n_arms=3, control_name=np.int64(2))


@pytest.mark.parametrize(
    "sampler_class, kwargs",
    [
        (BatchedEffectThompsonSampler, {"control_name": 2}),
        (BatchedEffectThompsonSampler, {"control_name": "control"}),
        (BatchedEffectThompsonSampler, {"prior_sd": 0}),
        (BetaBernoulliThompsonSampler, {"prior_alpha": 0}),
        (BetaBernoulliThompsonSampler, {"prior_beta": -1}),
    ],
)
def test_invalid_parameters(sampler_class, kwargs):
    with pytest.raises(ValueError):
        sampler_class(n_arms=2, **kwargs)


@pytest.mark.parametrize("sampler_class", SAMPLERS)
@pytest.mark.parametrize("floor", [-0.1, 0.6])
def test_invalid_floor(sampler_class, floor):
    with pytest.raises(ValueError, match="floor"):
        sampler_class(n_arms=2).allocate(floor=floor)
