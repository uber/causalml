import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from causalml.inference.meta import (
    BaseSLearner,
    BaseSRegressor,
    BaseSClassifier,
    LRSRegressor,
    BaseXLearner,
    BaseXRegressor,
    BaseXClassifier,
    BaseTLearner,
    BaseTRegressor,
    BaseTClassifier,
    BaseDRRegressor,
    BaseRLearner,
    XGBTRegressor,
    MLPTRegressor,
    XGBTClassifier,
)


def make_dummy_data(n=100):
    np.random.seed(42)
    X = np.random.normal(size=(n, 4))
    w = np.random.binomial(1, 0.5, size=n)
    y = X[:, 0] + 0.5 * w + np.random.normal(scale=0.1, size=n)
    p = np.full(n, 0.5)
    return X, w, y, p


def test_slearner_bootstrap_reproducibility():
    X, w, y, _ = make_dummy_data()
    learner1 = BaseSRegressor(LinearRegression(), random_state=42)
    learner1.fit(X, treatment=w, y=y)
    np.random.rand(100)
    ci1 = learner1.estimate_ate(X, treatment=w, y=y, bootstrap_ci=True, n_bootstraps=5)
    cate1 = learner1.fit_predict(X, treatment=w, y=y, return_ci=True, n_bootstraps=5)

    learner2 = BaseSRegressor(LinearRegression(), random_state=42)
    learner2.fit(X, treatment=w, y=y)
    np.random.rand(100)
    ci2 = learner2.estimate_ate(X, treatment=w, y=y, bootstrap_ci=True, n_bootstraps=5)
    cate2 = learner2.fit_predict(X, treatment=w, y=y, return_ci=True, n_bootstraps=5)

    assert np.allclose(ci1[1], ci2[1])
    assert np.allclose(ci1[2], ci2[2])
    assert np.allclose(cate1[1], cate2[1])
    assert np.allclose(cate1[2], cate2[2])


def test_xlearner_bootstrap_reproducibility():
    X, w, y, p = make_dummy_data()
    learner1 = BaseXRegressor(LinearRegression(), random_state=42)
    learner1.fit(X, treatment=w, y=y, p=p)
    np.random.rand(100)
    ci1 = learner1.estimate_ate(
        X, treatment=w, y=y, p=p, bootstrap_ci=True, n_bootstraps=5
    )
    cate1 = learner1.fit_predict(
        X, treatment=w, y=y, p=p, return_ci=True, n_bootstraps=5
    )

    learner2 = BaseXRegressor(LinearRegression(), random_state=42)
    learner2.fit(X, treatment=w, y=y, p=p)
    np.random.rand(100)
    ci2 = learner2.estimate_ate(
        X, treatment=w, y=y, p=p, bootstrap_ci=True, n_bootstraps=5
    )
    cate2 = learner2.fit_predict(
        X, treatment=w, y=y, p=p, return_ci=True, n_bootstraps=5
    )

    assert np.allclose(ci1[1], ci2[1])
    assert np.allclose(ci1[2], ci2[2])
    assert np.allclose(cate1[1], cate2[1])
    assert np.allclose(cate1[2], cate2[2])


@pytest.mark.parametrize("n", [100, 12000])
def test_bootstrap_size_defaults_to_input_rows(n):
    X, w, y, _ = make_dummy_data(n)

    def interval(**kwargs):
        learner = BaseTRegressor(LinearRegression(), random_state=42)
        _, lb, ub = learner.estimate_ate(
            X, treatment=w, y=y, bootstrap_ci=True, n_bootstraps=5, **kwargs
        )
        return lb, ub

    default = interval()
    np.testing.assert_allclose(default, interval(bootstrap_size=n))
    assert not np.allclose(default, interval(bootstrap_size=n // 2))


@pytest.mark.parametrize(
    "options, expected", [({}, 100), ({"bootstrap_size": 150}, 150)]
)
def test_stored_bootstrap_size(options, expected):
    X, w, y, _ = make_dummy_data()
    learner = BaseTRegressor(KNeighborsRegressor(), random_state=42)
    learner.fit(X, treatment=w, y=y, store_bootstraps=True, n_bootstraps=3, **options)
    for model in learner.bootstrap_models_:
        assert (
            model.model_c.n_samples_fit_ + model.models_t[1].n_samples_fit_ == expected
        )


def test_tlearner_bootstrap_reproducibility():
    X, w, y, _ = make_dummy_data()
    learner1 = BaseTRegressor(LinearRegression(), random_state=42)
    learner1.fit(X, treatment=w, y=y)
    np.random.rand(100)
    ci1 = learner1.estimate_ate(X, treatment=w, y=y, bootstrap_ci=True, n_bootstraps=5)
    cate1 = learner1.fit_predict(X, treatment=w, y=y, return_ci=True, n_bootstraps=5)

    learner2 = BaseTRegressor(LinearRegression(), random_state=42)
    learner2.fit(X, treatment=w, y=y)
    np.random.rand(100)
    ci2 = learner2.estimate_ate(X, treatment=w, y=y, bootstrap_ci=True, n_bootstraps=5)
    cate2 = learner2.fit_predict(X, treatment=w, y=y, return_ci=True, n_bootstraps=5)

    assert np.allclose(ci1[1], ci2[1])
    assert np.allclose(ci1[2], ci2[2])
    assert np.allclose(cate1[1], cate2[1])
    assert np.allclose(cate1[2], cate2[2])


@pytest.mark.parametrize(
    "learner_class",
    [
        BaseSLearner,
        BaseSRegressor,
        BaseSClassifier,
        BaseXLearner,
        BaseXRegressor,
        BaseXClassifier,
        BaseTLearner,
        BaseTRegressor,
        BaseTClassifier,
    ],
)
def test_clone_roundtrip(learner_class):
    learner = learner_class(random_state=42)
    params = learner.get_params()
    assert params.get("random_state") == 42

    cloned_learner = clone(learner)
    assert cloned_learner.random_state == 42


@pytest.mark.parametrize(
    "learner_class",
    [
        LRSRegressor,
        XGBTClassifier,
    ],
)
def test_specialized_clone_roundtrip(learner_class):
    learner = learner_class(random_state=42)
    params = learner.get_params()
    assert params.get("random_state") == 42

    cloned_learner = clone(learner)
    assert cloned_learner.random_state == 42


def test_tlearner_predict_ci_constructor_seed():
    X, w, y, _ = make_dummy_data()

    learner1 = BaseTRegressor(LinearRegression(), random_state=42)
    learner1.fit(X, treatment=w, y=y, store_bootstraps=True, n_bootstraps=5)
    np.random.rand(100)
    te1, lb1, ub1 = learner1.predict(X, return_ci=True)

    learner2 = BaseTRegressor(LinearRegression(), random_state=42)
    learner2.fit(X, treatment=w, y=y, store_bootstraps=True, n_bootstraps=5)
    np.random.rand(100)
    te2, lb2, ub2 = learner2.predict(X, return_ci=True)

    assert np.allclose(lb1, lb2)
    assert np.allclose(ub1, ub2)


def test_positional_args_backward_compatibility():
    clf = XGBTClassifier(0.05, 0, {"max_depth": 4})
    assert clf.xgb_kwargs == {"max_depth": 4}
    assert clf.random_state is None

    # MLP hyperparameters are keyword-only since #1101.
    with pytest.raises(TypeError):
        MLPTRegressor(0.05, 0, (50, 50))

    reg_kw = MLPTRegressor(0.05, 0, hidden_layer_sizes=(50, 50))
    assert reg_kw.learner.hidden_layer_sizes == (50, 50)
    assert reg_kw.random_state is None

    clf_seeded = XGBTClassifier(0.05, 0, {"max_depth": 4}, random_state=42)
    assert clf_seeded.xgb_kwargs == {"max_depth": 4}
    assert clf_seeded.random_state == 42

    reg_seeded = MLPTRegressor(0.05, 0, random_state=42)
    assert reg_seeded.random_state == 42


def test_bootstrap_positional_indexing_with_custom_series_index():
    """Bootstrap helpers must index Series positionally when index labels are offset."""
    from causalml.inference.meta.base import _fit_bootstrap_clone

    X, w, y, p = make_dummy_data()
    custom_index = np.arange(100, 100 + len(y))
    X_df = pd.DataFrame(X, index=custom_index)
    w_s = pd.Series(w, index=custom_index)
    y_s = pd.Series(y, index=custom_index)
    p_dict = {1: pd.Series(p, index=custom_index)}

    template = BaseSRegressor(LinearRegression(), random_state=42)
    fitted = _fit_bootstrap_clone(
        template, X_df, w_s, y_s, p_dict, seed=42, bootstrap_size=50
    )
    preds = fitted.predict(X_df)
    assert preds.shape[0] == len(X_df)

    # Also verify BaseLearner.bootstrap with custom integer index.
    learner = BaseSRegressor(LinearRegression(), random_state=42)
    boot_preds = learner.bootstrap(
        X_df, treatment=w_s, y=y_s, p=p_dict, size=50, rng=np.random.RandomState(42)
    )
    assert boot_preds.shape[0] == len(X_df)


def test_drlearner_bootstrap_matches_series_by_position():
    """A shuffled Series index must not change which rows are drawn together."""
    X, w, y, _ = make_dummy_data()
    p = np.linspace(0.3, 0.7, len(y))
    index = np.random.RandomState(0).permutation(len(y))
    learner = BaseDRRegressor(LinearRegression())

    def bootstrap(wrap):
        return learner.bootstrap(
            X,
            treatment=wrap(w),
            y=wrap(y),
            p={1: wrap(p)},
            size=len(y),
            rng=np.random.default_rng(1),
            seed=1,
        )

    np.testing.assert_allclose(
        bootstrap(lambda values: pd.Series(values, index=index)),
        bootstrap(np.asarray),
    )


@pytest.mark.parametrize("known_p", [True, False])
@pytest.mark.parametrize(
    "learner",
    [
        BaseDRRegressor(LinearRegression()),
        BaseRLearner(LinearRegression(), cv_n_jobs=1),
    ],
    ids=["DR", "R"],
)
def test_bootstrap_ensemble_seed_fixes_cross_fitting(learner, known_p):
    """random_state sets the rows of each bootstrap sample and its folds."""
    X, w, y, p = make_dummy_data(n=200)

    def ensemble_effects(random_state):
        learner.fit_bootstrap_ensemble(
            X,
            treatment=w,
            y=y,
            p=p if known_p else None,
            n_bootstraps=2,
            random_state=random_state,
        )
        return np.hstack([model.predict(X) for model in learner.bootstrap_models_])

    first = ensemble_effects(random_state=7)
    np.testing.assert_allclose(ensemble_effects(random_state=7), first)
    assert not np.allclose(ensemble_effects(random_state=8), first)


def test_bootstrap_ensemble_keeps_the_folds_of_an_rlearner_seed():
    X, w, y, p = make_dummy_data()
    learner = BaseRLearner(LinearRegression(), random_state=3, cv_n_jobs=1)
    learner.fit_bootstrap_ensemble(X, treatment=w, y=y, p=p, n_bootstraps=2)
    assert [model.random_state for model in learner.bootstrap_models_] == [3, 3]


@pytest.mark.parametrize("learner_class", [BaseTRegressor, BaseXRegressor])
def test_bootstrap_ensemble_accepts_the_propensity_types_of_fit(learner_class):
    X, w, y, _ = make_dummy_data()
    p = np.random.default_rng(0).uniform(0.2, 0.8, size=len(y))
    # The labels differ from the row positions.
    series = pd.Series(p, index=np.arange(len(y))[::-1])
    learner = learner_class(LinearRegression())

    effects = []
    for scores in ({1: p}, p, series):
        learner.fit_bootstrap_ensemble(
            X, treatment=w, y=y, p=scores, n_bootstraps=2, random_state=0
        )
        effects.append(
            np.hstack([model.predict(X, p=p) for model in learner.bootstrap_models_])
        )
    np.testing.assert_allclose(effects[1], effects[0])
    np.testing.assert_allclose(effects[2], effects[0])
