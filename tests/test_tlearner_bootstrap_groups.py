"""Treatment labels must stay aligned across T-learner bootstrap draws."""

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from causalml.inference.meta import BaseTClassifier, BaseTRegressor


def _data(rare=True, variable=False):
    counts = [20, 19, 1] if rare else [20, 20, 20]
    treatment = np.repeat([0, 1, 2], counts)
    X = np.zeros((len(treatment), 1))
    y = np.repeat([0.0, 2.0, 10.0], counts)
    if variable:
        y += np.arange(len(y)) / 100
    return X, treatment, y


def _learner():
    return BaseTRegressor(DummyRegressor(), random_state=0)


def _interval(learner, X, treatment, y, method):
    if method == "cate":
        return learner.fit_predict(
            X, treatment=treatment, y=y, return_ci=True, n_bootstraps=30, verbose=False
        )
    if method == "ate":
        return learner.estimate_ate(
            X, treatment=treatment, y=y, bootstrap_ci=True, n_bootstraps=30
        )
    learner.fit(X, treatment=treatment, y=y, store_bootstraps=True, n_bootstraps=30)
    return learner.predict(X, return_ci=True)


@pytest.mark.parametrize("method", ["cate", "ate", "stored"])
def test_bootstrap_rejects_missing_treatment_group(method):
    X, treatment, y = _data()
    learner = _learner()
    with pytest.raises(ValueError, match="Bootstrap.*treatment groups"):
        _interval(learner, X, treatment, y, method)
    np.testing.assert_array_equal(learner.t_groups, [1, 2])
    np.testing.assert_allclose(learner.predict(X), np.tile([2, 10], (len(X), 1)))


@pytest.mark.parametrize("method", ["cate", "ate", "stored"])
def test_bootstrap_preserves_valid_group_intervals(method):
    X, treatment, y = _data(rare=False)
    point, lower, upper = _interval(_learner(), X, treatment, y, method)
    expected = [2, 10] if method == "ate" else np.tile([2, 10], (len(X), 1))
    np.testing.assert_allclose(point, expected)
    np.testing.assert_allclose(lower, expected)
    np.testing.assert_allclose(upper, expected)


@pytest.mark.parametrize("method", ["cate", "ate"])
def test_failed_bootstrap_restores_full_sample_fit(method):
    X, treatment, y = _data(variable=True)
    reference = _learner().fit(X, treatment=treatment, y=y)
    learner = _learner()
    with pytest.raises(ValueError, match="Bootstrap.*treatment groups"):
        _interval(learner, X, treatment, y, method)
    np.testing.assert_allclose(learner.predict(X), reference.predict(X))
    assert learner._classes == reference._classes
    assert all(model is learner.model_c for model in learner.models_c.values())


def test_stored_ensemble_with_missing_group_cannot_be_used():
    X, treatment, y = _data()
    learner = _learner().fit(X, treatment=treatment, y=y)
    # A previously stored/loaded ensemble can contain an incomplete draw.
    mask = treatment != 2
    learner.bootstrap_models_ = [
        _learner().fit(X[mask], treatment=treatment[mask], y=y[mask])
    ]
    with pytest.raises(ValueError, match="Bootstrap.*treatment groups"):
        learner.predict(X, return_ci=True)


@pytest.mark.parametrize("method", ["cate", "stored"])
def test_classifier_bootstrap_rejects_missing_treatment_group(method):
    X, treatment, _ = _data()
    y = (treatment == 2).astype(int)
    learner = BaseTClassifier(DummyClassifier(), random_state=0)
    with pytest.raises(ValueError, match="Bootstrap.*treatment groups"):
        _interval(learner, X, treatment, y, method)
    np.testing.assert_allclose(learner.predict(X), np.tile([0, 1], (len(X), 1)))


def test_pretrained_ate_failure_preserves_stored_ensemble():
    X, treatment, y = _data(variable=True)
    learner = _learner().fit(
        X,
        treatment=treatment,
        y=y,
        store_bootstraps=True,
        bootstrap_size=400,
        n_bootstraps=3,
    )
    previous = learner.bootstrap_models_
    before = learner.predict(X, return_ci=True)
    with pytest.raises(ValueError, match="Bootstrap.*treatment groups"):
        learner.estimate_ate(
            X,
            treatment=treatment,
            y=y,
            bootstrap_ci=True,
            n_bootstraps=30,
            pretrain=True,
        )
    assert learner.bootstrap_models_ is previous
    np.testing.assert_allclose(learner.predict(X, return_ci=True), before)
