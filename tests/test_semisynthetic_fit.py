import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from causalml.dataset import semiSynthetic
from causalml.dataset.semiSynthetic import SemiSynthDataGenerator, miu_cv, miu_m

from .const import RANDOM_SEED


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_logistic_does_not_wrap_unsigned_integers(dtype):
    result = semiSynthetic.logistic(np.array([0, 1, 2], dtype=dtype))
    expected = [0.5, 0.7310585786300049, 0.8807970779778823]
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.filterwarnings("error")
def test_logistic_does_not_overflow_for_large_inputs():
    result = semiSynthetic.logistic(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_array_equal(result, [0, 0.5, 1])


def _cv_trial(binary=False):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    w = rng.integers(0, 2, len(X))
    y = X[:, 0] + w + rng.normal(size=len(X))
    return (y > 0.5).astype(int) if binary else y, w, X


@pytest.mark.parametrize("binary", [False, True])
def test_miu_cv_shares_splits_across_candidates(binary, monkeypatch):
    splits = []
    miu = semiSynthetic.miu
    y, w, X = _cv_trial(binary)

    def record_split(**kwargs):
        if kwargs["val_X"] is not None:
            train = frozenset(kwargs["X"].index)
            val = frozenset(kwargs["val_X"].index)
            test = frozenset(range(len(X))) - train - val
            splits.append((train, val, test))
        return miu(**kwargs)

    monkeypatch.setattr(semiSynthetic, "miu", record_split)
    np.random.seed(0)
    result = miu_cv(
        y, w, X, real_tau=0.2, B=3, M=1, max_depths=[1, 2], lambdas=[1.0], n_jobs=1
    )
    scores = result["params_loss"][["loss", "r_sq"]]
    pd.testing.assert_series_equal(scores.iloc[0], scores.iloc[1], check_names=False)
    assert splits[:3] == splits[3:]
    assert all(len(set(partitions)) == 3 for partitions in zip(*splits[:3]))


def test_miu_cv_reproduces_results_across_worker_counts():
    results = []
    for n_jobs in (1, 2):
        np.random.seed(0)
        result = miu_cv(
            *_cv_trial(),
            real_tau=1,
            B=3,
            M=2,
            max_depths=[1, 2],
            lambdas=[1.0],
            n_jobs=n_jobs,
        )
        results.append(result["params_loss"])
    pd.testing.assert_frame_equal(*results, check_exact=True)


def test_semi_synth_fit_estimates_the_initial_taus():
    rng = np.random.default_rng(RANDOM_SEED)
    X = pd.DataFrame(rng.uniform(size=(200, 2)), columns=["a", "b"])
    w = pd.Series(rng.integers(0, 2, 200), name="w")
    y = X["a"] + w + rng.normal(size=200)

    generator = SemiSynthDataGenerator(
        Q=2, B=1, M=2, maxdepths=[1], lambdas=[1.0], n_jobs=1
    )
    generator.fit(X, w, y)

    datasets = generator.generate(K=1)
    assert len(datasets) == 2
    for tau, (data,) in zip(generator.taus, datasets):
        np.testing.assert_allclose(data["tau_i"].mean(), tau, atol=0.05)


@pytest.mark.parametrize("fails", [False, True])
def test_semi_synth_fit_keeps_the_global_random_state(fails):
    rng = np.random.default_rng(RANDOM_SEED)
    X = pd.DataFrame(rng.uniform(size=(100, 2)), columns=["a", "b"])
    w = pd.Series(rng.integers(0, 2, 100), name="w")
    y = X["a"] + w + rng.normal(size=100)

    draws, taus = [], []
    for seed in (1, 2):
        np.random.seed(seed)
        expected = np.random.rand()
        np.random.seed(seed)
        generator = SemiSynthDataGenerator(
            Q=1, B=1, M=1, maxdepths=[1], lambdas=[1.0], n_jobs=1
        )
        if fails:
            with pytest.raises(ValueError):
                generator.fit(X, w, y[:50])
        else:
            generator.fit(X, w, y)
            taus.append(generator.taus)
        draws.append(np.random.rand())
        assert draws[-1] == expected
    assert draws[0] != draws[1]
    # fit() still uses its own seed, so its result does not depend on the caller's.
    if not fails:
        np.testing.assert_array_equal(*taus)


def _two_segment_trial(rows, ones):
    """Return X, w and a 0/1 outcome with these counts, by arm (row) and segment."""
    w, segment = np.repeat([[0, 0, 1, 1], [0, 1, 0, 1]], np.ravel(rows), axis=1)
    y = np.concatenate([np.arange(n) < k for n, k in zip(np.ravel(rows), ones.flat)])
    return pd.DataFrame({"segment": segment}), pd.Series(w), pd.Series(y.astype(int))


def test_first_model_is_the_least_squares_fit_for_large_outcomes():
    X, w, y = _two_segment_trial(np.full((2, 2), 300), np.array([[60, 120], [60, 240]]))
    y, effect = 1e6 * (y + 10), 1e5
    control, treated = miu_m(y, w, X, real_tau=effect)
    np.testing.assert_allclose(control(X), np.mean(y - effect * w))
    np.testing.assert_allclose(treated(X), np.mean(y - effect * w) + effect)


@pytest.mark.parametrize("with_validation_data", [False, True])
@pytest.mark.parametrize("lambda_", [0.0, 1.0])
@pytest.mark.parametrize("binary", [True, False])
def test_leaf_values_minimize_the_penalized_loss(binary, lambda_, with_validation_data):
    # Only 9% of the rows are treated, and 1% to 10% of the outcomes are 1.
    rows = np.array([[1500, 500], [120, 80]])
    totals = np.array([[15, 15], [3, 8]])
    X, w, y = _two_segment_trial(rows, totals)
    constraint_rows = rows.sum(axis=0)
    validation_data = {}
    if with_validation_data:
        validation_data = {"val_X": X[:400], "val_w": w[:400], "val_y": y[:400]}
        constraint_rows = constraint_rows + [400, 0]
    if binary:
        mean, slope = expit, lambda pred: expit(pred) * expit(-pred)
    else:
        y, totals = 50 * y, 50 * totals
        mean, slope = np.asarray, np.ones_like

    def predict(model):
        return np.array([model[arm](X.drop_duplicates()) for arm in (0, 1)])

    def average_effect(pred):
        return np.average(mean(pred[1]) - mean(pred[0]), weights=constraint_rows)

    first = miu_m(y, w, X, real_tau=0.03)
    second = miu_m(
        y, w, X, miu_m_minus_1=first, max_depth=1, lambda_=lambda_, **validation_data
    )
    pred = predict(second)
    leaf_values = pred - predict(first)

    assert average_effect(pred) == pytest.approx(
        average_effect(predict(first)), abs=1e-6
    )
    # Lagrange condition for the lowest loss with that effect held fixed: for every leaf
    # value, the slope of the loss (over the rows of the leaf's own arm) is the same
    # multiple of the slope of the average effect.
    loss_slope = rows * (mean(pred) + lambda_ * leaf_values) - totals
    constraint_slope = constraint_rows * np.array([[-1], [1]]) * slope(pred)
    multiple = loss_slope / constraint_slope
    np.testing.assert_allclose(multiple, multiple[0, 0], atol=1e-3)


@pytest.mark.parametrize("binary", [True, False])
def test_semi_synth_data_keep_the_segment_effects(binary):
    # The treatment does nothing in segment 0 and raises the rate by 0.4 in segment 1.
    X, w, y = _two_segment_trial(np.full((2, 2), 300), np.array([[60, 120], [60, 240]]))
    scale = 1 if binary else 10
    y = scale * y

    generator = SemiSynthDataGenerator(
        Q=1, B=3, M=5, maxdepths=[1], lambdas=[0.1], n_jobs=1
    )
    generator.fit(X, w, y, initial_taus=[y[w == 1].mean() - y[w == 0].mean()])
    ((data,),) = generator.generate(K=1)

    effects = data.groupby("segment")["tau_i"].mean()
    np.testing.assert_allclose(effects / scale, [0, 0.4], atol=0.05)


def test_generate_preserves_requested_sample_size():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.uniform(size=(100, 2)), columns=["a", "b"])
    w = pd.Series([0] * 29 + [1] * 71, name="w")
    y = X["a"] + w + rng.normal(size=len(X))
    generator = SemiSynthDataGenerator(
        Q=2, B=1, M=2, maxdepths=[1], lambdas=[1.0], n_jobs=1
    )
    generator.fit(X, w, y, initial_taus=[0.5, 1.0])

    for n in (None, 1, 5, 101):
        expected = len(X) if n is None else n
        for batch in generator.generate(K=2, n=n):
            for data in batch:
                assert len(data) == expected
                assert abs(data["w"].sum() - expected * w.mean()) <= 0.5


@pytest.mark.parametrize("scale", [1, 10])
def test_generate_preserves_feature_named_y_w(scale):
    X, w, y = _two_segment_trial(np.full((2, 2), 100), np.array([[20, 40], [20, 80]]))
    X = X.rename(columns={"segment": "y_w"})
    generator = SemiSynthDataGenerator(
        Q=1, B=1, M=2, maxdepths=[1], lambdas=[0.1], n_jobs=1
    )
    generator.fit(X, w, scale * y, initial_taus=[0.2 * scale])
    ((data,),) = generator.generate(K=1)

    pd.testing.assert_series_equal(data["y_w"], X.loc[data.index, "y_w"])
