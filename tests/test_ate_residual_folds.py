import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from causalml.inference.meta import (
    BaseTClassifier,
    BaseTRegressor,
    BaseXClassifier,
    BaseXRegressor,
    MLPTRegressor,
    XGBTRegressor,
)

REGRESSORS = [BaseTRegressor, BaseXRegressor]


def _data(seed=7, arm_sizes=(40, 35, 30)):
    rng = np.random.default_rng(seed)
    treatment = np.repeat([0, 1, 2], arm_sizes)
    X = rng.normal(size=(len(treatment), 3))
    y = X[:, 0] + treatment * X[:, 1] + rng.normal(size=len(X))
    p = {1: np.full(len(X), 0.45), 2: np.full(len(X), 0.35)}
    return dict(X=X, treatment=treatment, y=y, p=p)


def _outcome_models(learner):
    if isinstance(learner, BaseXRegressor):
        return learner.model_mu_c, *learner.models_mu_t.values()
    return learner.model_c, *learner.models_t.values()


def _check_interval(learner, data, outcome_models, result):
    X, treatment, y, p = (data[key] for key in ("X", "treatment", "y", "p"))
    _, control, treated = learner.predict(X=X, p=p, return_components=True)
    folds = KFold(4, shuffle=True, random_state=0)
    residual_vars = []
    for arm, model in enumerate(outcome_models):
        mask = treatment == arm
        pred = cross_val_predict(model, X[mask], y[mask], cv=folds)
        residual_vars.append(np.var(y[mask] - pred))

    point, lower, upper = result
    for idx, arm in enumerate((1, 2)):
        mask = (treatment == 0) | (treatment == arm)
        if isinstance(learner, BaseXRegressor):
            effect = p[arm] * control[arm] + (1 - p[arm]) * treated[arm]
        else:
            effect = treated[arm] - control[arm]
        se = np.sqrt(
            residual_vars[0] / np.sum(treatment == 0)
            + residual_vars[arm] / np.sum(treatment == arm)
            + np.var(effect[mask]) / np.sum(mask)
        )
        margin = norm.ppf(0.975) * se
        assert_allclose(
            [lower[idx], upper[idx]], [point[idx] - margin, point[idx] + margin]
        )


@pytest.mark.parametrize("learner_class", REGRESSORS)
def test_residual_folds_matches_armwise_standard_error(learner_class):
    control = Ridge(alpha=2)
    treated = DecisionTreeRegressor(max_depth=3, random_state=7)
    if learner_class is BaseTRegressor:
        learner = learner_class(control_learner=control, treatment_learner=treated)
    else:
        learner = learner_class(
            learner=LinearRegression(),
            control_outcome_learner=control,
            treatment_outcome_learner=treated,
        )
    data = _data()
    default = learner.estimate_ate(**data)
    result = learner.estimate_ate(**data, residual_folds=4)
    assert_array_equal(result[0], default[0])
    _check_interval(learner, data, (control, treated, treated), result)
    assert_array_equal(learner.estimate_ate(**data, residual_folds=4), result)


@pytest.mark.parametrize("learner_class", REGRESSORS)
def test_residual_folds_widens_overfit_intervals(learner_class):
    learner = learner_class(learner=DecisionTreeRegressor(random_state=7))
    data = _data()
    _, lower, upper = learner.estimate_ate(**data)
    _, oof_lower, oof_upper = learner.estimate_ate(**data, residual_folds=5)
    assert np.all(oof_upper - oof_lower > upper - lower)


def test_residual_folds_x_learner_pretrain_uses_evaluation_rows():
    outcome = LinearRegression()
    learner = BaseXRegressor(learner=outcome).fit(**_data())
    models = (
        *_outcome_models(learner),
        *learner.models_tau_c.values(),
        *learner.models_tau_t.values(),
    )
    coefficients = [model.coef_.copy() for model in models]
    vars_c, vars_t = learner.vars_c, learner.vars_t
    variances = (vars_c.copy(), vars_t.copy())
    data = _data(seed=8, arm_sizes=(30, 20, 15))
    data["y"] *= 8

    default = learner.estimate_ate(**data, pretrain=True)
    result = learner.estimate_ate(**data, pretrain=True, residual_folds=4)

    assert_array_equal(result[0], default[0])
    _check_interval(learner, data, (outcome,) * 3, result)
    assert learner.vars_c is vars_c and learner.vars_t is vars_t
    assert (learner.vars_c, learner.vars_t) == variances
    assert models == (
        *_outcome_models(learner),
        *learner.models_tau_c.values(),
        *learner.models_tau_t.values(),
    )
    for model, coef in zip(models, coefficients):
        assert_array_equal(model.coef_, coef)


@pytest.mark.parametrize("learner_class", REGRESSORS)
def test_residual_folds_pretrain_with_a_missing_group(learner_class):
    learner = learner_class(learner=LinearRegression()).fit(**_data())
    data = _data(seed=8, arm_sizes=(30, 20, 0))
    point, lower, upper = learner.estimate_ate(**data, pretrain=True, residual_folds=4)
    default = learner.estimate_ate(**data, pretrain=True)
    assert_array_equal(point, default[0])
    assert lower[0] < point[0] < upper[0]
    assert np.isnan([lower[1], upper[1]]).all()


@pytest.mark.parametrize("learner_class", REGRESSORS)
def test_residual_folds_preserves_fitted_outcome_rng(learner_class):
    outcome = XGBRegressor(
        n_estimators=3, n_jobs=1, random_state=np.random.RandomState(7)
    )
    data = _data()
    learner = learner_class(learner=outcome).fit(**data)
    rngs = [model.random_state for model in _outcome_models(learner)]
    states = [rng.get_state() for rng in rngs]

    learner.estimate_ate(**data, pretrain=True, residual_folds=2)

    for rng, state in zip(rngs, states):
        name, keys, pos, has_gauss, cached_gaussian = rng.get_state()
        assert_array_equal(keys, state[1])
        assert (name, pos, has_gauss, cached_gaussian) == (state[0], *state[2:])


@pytest.mark.parametrize("learner_class", REGRESSORS)
@pytest.mark.parametrize("folds", [1, 0, 2.5, True])
def test_invalid_residual_folds_rejected_before_fit(learner_class, folds):
    learner = learner_class(learner=LinearRegression())
    with pytest.raises(ValueError, match="n_splits|number of folds"):
        learner.estimate_ate(**_data(), residual_folds=folds)
    assert not hasattr(learner, "t_groups")


@pytest.mark.parametrize("learner_class", REGRESSORS)
def test_residual_folds_rejects_bootstrap_before_fit(learner_class):
    learner = learner_class(learner=LinearRegression())
    with pytest.raises(ValueError, match="residual_folds.*bootstrap_ci"):
        learner.estimate_ate(**_data(), residual_folds=3, bootstrap_ci=True)
    assert not hasattr(learner, "t_groups")


@pytest.mark.parametrize("learner_class", [BaseTClassifier, BaseXClassifier])
def test_residual_folds_rejects_classifier_before_fit(learner_class):
    learner = learner_class()
    with pytest.raises(ValueError, match="residual_folds.*regressor"):
        learner.estimate_ate(**_data(), residual_folds=3)
    assert not hasattr(learner, "t_groups")


@pytest.mark.parametrize("learner_class", REGRESSORS)
@pytest.mark.parametrize("frame", ["pandas", "polars", "lazy"])
def test_residual_folds_native_frames(learner_class, frame):
    data = _data()
    learner = learner_class(learner=LinearRegression())
    expected = learner.estimate_ate(**data, residual_folds=3)
    if frame == "pandas":
        data["X"] = pd.DataFrame(data["X"])
        series = pd.Series
    else:
        pl = pytest.importorskip("polars")
        data["X"] = pl.DataFrame(data["X"])
        if frame == "lazy":
            data["X"] = data["X"].lazy()
        series = pl.Series
    data["treatment"] = series(data["treatment"])
    data["y"] = series(data["y"])
    data["p"] = {arm: series(values) for arm, values in data["p"].items()}
    assert_allclose(learner.estimate_ate(**data, residual_folds=3), expected)


@pytest.mark.parametrize(
    "learner",
    [
        XGBTRegressor(n_estimators=3, n_jobs=1),
        MLPTRegressor(solver="lbfgs", activation="identity", random_state=7),
    ],
)
def test_residual_folds_resolved_outcome_learners(learner):
    data = _data()
    default = learner.estimate_ate(**data)
    result = learner.estimate_ate(**data, pretrain=True, residual_folds=3)
    assert_array_equal(result[0], default[0])
    assert np.isfinite(result).all()
