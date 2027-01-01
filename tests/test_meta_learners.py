import warnings

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    RepeatedKFold,
    ShuffleSplit,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from scipy.stats import norm
from xgboost import XGBRegressor
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from causalml.dataset import synthetic_data
from causalml.inference.meta import (
    BaseSLearner,
    BaseSRegressor,
    BaseSClassifier,
    LRSRegressor,
)
from causalml.inference.meta import (
    BaseTLearner,
    BaseTRegressor,
    BaseTClassifier,
    XGBTRegressor,
    MLPTRegressor,
    XGBTClassifier,
)
from causalml.inference.meta import BaseXLearner, BaseXClassifier, BaseXRegressor
from causalml.inference.meta import (
    BaseRLearner,
    BaseRClassifier,
    BaseRRegressor,
    XGBRRegressor,
    XGBRClassifier,
)
from causalml.inference.meta import rlearner
from causalml.inference.meta import TMLELearner
from causalml.inference.meta.tmle import _joint_propensity
from causalml.inference.meta import BaseDRLearner
from causalml.inference.meta import BaseDRRegressor
from causalml.inference.meta import BaseDRClassifier
from causalml.inference.meta import XGBDRRegressor
from causalml.inference.meta.explainer import Explainer
from causalml.inference.meta.utils import (
    check_treatment_vector,
    concat_treatment_col,
    predict_positive_proba,
    prepend_column,
)
from causalml.propensity import ElasticNetPropensityModel
from causalml.metrics import ape, auuc_score

from .const import RANDOM_SEED, N_SAMPLE, ERROR_THRESHOLD, CONTROL_NAME, CONVERSION


class ReadOnlyLinearRegression:
    """Minimal regressor that marks input arrays read-only like CatBoost."""

    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X, y):
        self.model.fit(X, y)
        X.flags.writeable = False
        return self

    def predict(self, X):
        result = self.model.predict(X)
        X.flags.writeable = False
        return result


def test_synthetic_data():
    y, X, treatment, tau, b, e = synthetic_data(mode=1, n=N_SAMPLE, p=8, sigma=0.1)

    assert (
        y.shape[0] == X.shape[0]
        and y.shape[0] == treatment.shape[0]
        and y.shape[0] == tau.shape[0]
        and y.shape[0] == b.shape[0]
        and y.shape[0] == e.shape[0]
    )

    y, X, treatment, tau, b, e = synthetic_data(mode=2, n=N_SAMPLE, p=8, sigma=0.1)

    assert (
        y.shape[0] == X.shape[0]
        and y.shape[0] == treatment.shape[0]
        and y.shape[0] == tau.shape[0]
        and y.shape[0] == b.shape[0]
        and y.shape[0] == e.shape[0]
    )

    y, X, treatment, tau, b, e = synthetic_data(mode=3, n=N_SAMPLE, p=8, sigma=0.1)

    assert (
        y.shape[0] == X.shape[0]
        and y.shape[0] == treatment.shape[0]
        and y.shape[0] == tau.shape[0]
        and y.shape[0] == b.shape[0]
        and y.shape[0] == e.shape[0]
    )

    y, X, treatment, tau, b, e = synthetic_data(mode=4, n=N_SAMPLE, p=8, sigma=0.1)

    assert (
        y.shape[0] == X.shape[0]
        and y.shape[0] == treatment.shape[0]
        and y.shape[0] == tau.shape[0]
        and y.shape[0] == b.shape[0]
        and y.shape[0] == e.shape[0]
    )


def test_BaseSLearner(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseSLearner(learner=LinearRegression())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)


def test_BaseSLearner_predict_with_readonly_arrays(generate_regression_data):
    y, X, treatment, _, _, _ = generate_regression_data()
    X_readonly = np.array(X, copy=True)
    X_readonly.flags.writeable = False

    learner = BaseSLearner(learner=ReadOnlyLinearRegression())

    # Exercise both fit() and predict() with read-only array behavior.
    learner.fit(X=X_readonly, treatment=treatment, y=y)
    cate = learner.predict(X=X_readonly)

    assert cate.shape == (X.shape[0], 1)
    assert not X_readonly.flags.writeable


def test_BaseSRegressor(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseSRegressor(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, n_bootstraps=10)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, n_bootstraps=10, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_LRSRegressor(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = LRSRegressor()

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)


def test_LRSRegressor_uses_the_current_ate_alpha(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()
    data = dict(X=X, treatment=treatment, y=y)
    expected = LRSRegressor(ate_alpha=0.5).estimate_ate(**data)

    learner = LRSRegressor()
    learner.estimate_ate(**data)
    learner.set_params(ate_alpha=0.5)

    for pretrain in (True, False):
        result = learner.estimate_ate(**data, pretrain=pretrain)
        np.testing.assert_allclose(result, expected)


def test_LRSRegressor_dataframe(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()
    X_df = pd.DataFrame(X, columns=["col_" + str(i) for i in range(X.shape[1])])
    learner = LRSRegressor()
    result = learner.estimate_ate(X=X_df, treatment=treatment, y=y)

    assert isinstance(result, tuple) and len(result) == 3
    ate_p, lb, ub = result
    assert isinstance(ate_p, np.ndarray) and ate_p.shape == (1,)
    assert isinstance(lb, np.ndarray) and lb.shape == (1,)
    assert isinstance(ub, np.ndarray) and ub.shape == (1,)
    assert (ate_p >= lb) and (ate_p <= ub)


def test_BaseTLearner(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseTLearner(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5

    # test of using control_learner and treatment_learner
    learner = BaseTLearner(
        learner=XGBRegressor(),
        control_learner=RandomForestRegressor(),
        treatment_learner=RandomForestRegressor(),
    )
    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD


@pytest.mark.parametrize(
    ("learner_cls", "estimator"),
    [
        (BaseTRegressor, LinearRegression()),
        (BaseTClassifier, LogisticRegression()),
    ],
)
def test_tlearner_fit_predict_rejects_return_ci_with_components(learner_cls, estimator):
    model = learner_cls(learner=estimator)

    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    treatment = np.array([0, 1, 0, 1])
    y = np.array([0, 1, 0, 1])

    with pytest.raises(
        ValueError,
        match="return_ci and return_components cannot both be True",
    ):
        model.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            return_ci=True,
            return_components=True,
        )


def test_BaseTRegressor(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseTRegressor(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_MLPTRegressor(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = MLPTRegressor()

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_XGBTRegressor(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = XGBTRegressor()

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_BaseXLearner(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseXLearner(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, p=e, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5

    # basic test of using outcome_learner and effect_learner
    learner = BaseXLearner(
        learner=XGBRegressor(),
        control_outcome_learner=RandomForestRegressor(),
        treatment_outcome_learner=RandomForestRegressor(),
        control_effect_learner=RandomForestRegressor(),
        treatment_effect_learner=RandomForestRegressor(),
    )
    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD


def test_BaseXRegressor(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseXRegressor(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, p=e, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_BaseXLearner_without_p(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseXLearner(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert ate_p_pt == ate_p
    assert lb_pt == lb
    assert ub_pt == ub

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_BaseXRegressor_without_p(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseXRegressor(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_BaseRLearner(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseRLearner(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, p=e, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5

    # basic test of using outcome_learner and effect_learner
    learner = BaseRLearner(
        learner=XGBRegressor(),
        outcome_learner=RandomForestRegressor(),
        effect_learner=RandomForestRegressor(),
    )
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert (
        ape(tau.mean(), ate_p) < ERROR_THRESHOLD * 5
    )  # might need to look into higher ape


def test_BaseRLearner_uses_custom_propensity_learner_on_first_fit(
    generate_regression_data,
):
    # Regression test: a user-supplied propensity_learner must be used on the
    # very first fit of a fresh object. Previously model_p was assigned after
    # _set_propensity_models ran, so the first fit silently fell back to the
    # default ElasticNet and only a second fit of the same object honored it.
    from causalml.propensity import ElasticNetPropensityModel

    class MarkerPropensityModel(ElasticNetPropensityModel):
        pass

    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseRLearner(
        learner=XGBRegressor(),
        propensity_learner=MarkerPropensityModel(),
    )
    learner.fit(X=X, treatment=treatment, y=y, p=None)

    for group in learner.t_groups:
        assert isinstance(learner.propensity_model[group], MarkerPropensityModel)


def test_BaseRRegressor(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseRRegressor(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, p=e, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_explainer_auto_importance_catboost(generate_regression_data):
    catboost = pytest.importorskip("catboost")

    y, X, treatment, tau, b, e = generate_regression_data()

    model_tau = catboost.CatBoostRegressor(
        iterations=10,
        verbose=False,
        random_seed=RANDOM_SEED,
    )

    explainer = Explainer(
        method="auto",
        control_name=CONTROL_NAME,
        X=X,
        tau=tau,
        classes={CONTROL_NAME: 0},
        model_tau=model_tau,
    )

    importance = explainer.get_importance()

    assert len(importance) == 1
    assert CONTROL_NAME in importance
    assert isinstance(importance[CONTROL_NAME], pd.Series)
    assert len(importance[CONTROL_NAME]) == X.shape[1]


def test_explainer_auto_importance_handles_zero_importance():
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(100, 3))
    tau = np.zeros(100)

    explainer = Explainer(
        method="auto",
        control_name=CONTROL_NAME,
        X=X,
        tau=tau,
        classes={CONTROL_NAME: 0},
        model_tau=DecisionTreeRegressor(random_state=RANDOM_SEED),
    )

    importance = explainer.get_importance()[CONTROL_NAME]

    np.testing.assert_array_equal(
        importance.to_numpy(),
        np.zeros(X.shape[1]),
    )
    assert np.isfinite(importance.to_numpy()).all()


def test_BaseRLearner_ate_standard_error():
    np.random.seed(RANDOM_SEED)

    n = 500
    X = np.random.normal(size=(n, 3))
    treatment = np.random.binomial(1, 0.5, size=n)
    y = 2.0 * treatment + np.random.normal(size=n)

    learner = BaseRLearner(
        learner=LinearRegression(),
        effect_learner=LinearRegression(),
        cv_n_jobs=1,
    )

    ate, lb, ub = learner.estimate_ate(
        X=X,
        treatment=treatment,
        y=y,
        p=np.full(n, 0.5),
    )

    te = learner.predict(X, p=np.full(n, 0.5))
    group = learner.t_groups[0]
    prob_treatment = np.mean(treatment == group)

    expected_se = np.sqrt(
        (
            learner.vars_t[group] / prob_treatment
            + learner.vars_c[group] / (1 - prob_treatment)
            + te[:, 0].var()
        )
        / n
    )

    z = norm.ppf(1 - learner.ate_alpha / 2)
    expected_lb = ate[0] - expected_se * z
    expected_ub = ate[0] + expected_se * z

    np.testing.assert_allclose(lb[0], expected_lb)
    np.testing.assert_allclose(ub[0], expected_ub)


def _three_arm_trial(rng, n=900):
    X = rng.normal(size=(n, 3))
    treatment = rng.choice(["control", "a", "b"], size=n)
    y = X[:, 0] + (treatment != "control") + rng.normal(size=n)
    p = {"a": np.full(n, 0.5), "b": np.full(n, 0.5)}
    return X, treatment, y, p


def test_BaseRLearner_ate_se_ignores_other_treatments():
    X, treatment, y, p = _three_arm_trial(np.random.default_rng(RANDOM_SEED))
    learner = BaseRLearner(learner=LinearRegression(), control_name="control")
    ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=p)

    te = learner.predict(X)
    n_control = np.sum(treatment == "control")
    for i, group in enumerate(learner.t_groups):
        n_group = np.sum(treatment == group)
        mask = np.isin(treatment, ["control", group])
        expected_se = np.sqrt(
            learner.vars_t[group] / n_group
            + learner.vars_c[group] / n_control
            + te[mask, i].var() / (n_group + n_control)
        )
        se = (ub[i] - lb[i]) / (2 * norm.ppf(1 - learner.ate_alpha / 2))
        np.testing.assert_allclose(se, expected_se)


def test_BaseRLearner_ate_se_matches_spread_across_samples():
    estimates = []
    for seed in range(100):
        X, treatment, y, p = _three_arm_trial(np.random.default_rng(seed))
        learner = BaseRLearner(learner=LinearRegression(), control_name="control")
        estimates.append(learner.estimate_ate(X=X, treatment=treatment, y=y, p=p))
    ate, lb, ub = np.array(estimates).transpose(1, 0, 2)

    se = (ub - lb) / (2 * norm.ppf(0.975))
    # pool the arms' z-scores, which should have unit variance
    z = (ate - ate.mean(axis=0)) / se
    assert z.std() == pytest.approx(1, abs=0.1)


def test_BaseRLearner_without_p(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseRLearner(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_BaseRLearner_predict_return_components_different_size(
    generate_regression_data,
):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseRLearner(learner=LinearRegression())

    learner.fit(
        X=X[:200],
        treatment=treatment[:200],
        y=y[:200],
        verbose=False,
    )

    te, yhat, p = learner.predict(
        X=X[200:300],
        return_components=True,
    )

    assert te.shape == (100, len(learner.t_groups))
    assert yhat.shape == (100,)

    for g in learner.t_groups:
        assert p[g].shape == (100,)


def test_BaseRLearner_predict_without_propensity_model_raises(
    generate_regression_data,
):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseRLearner(learner=LinearRegression())

    learner.fit(
        X=X,
        treatment=treatment,
        y=y,
        p=e,
        verbose=False,
    )

    with pytest.raises(ValueError):
        learner.predict(
            X=X,
            return_components=True,
        )


def test_BaseRRegressor_without_p(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseRRegressor(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pre-train model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


def test_TMLELearner(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = TMLELearner(learner=XGBRegressor())

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, p=e, treatment=treatment, y=y)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD


@pytest.fixture
def tmle_constant_effect():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 2))
    treatment = rng.integers(0, 2, size=100)
    y = 100 + 20 * X[:, 0] + 2 * treatment
    return dict(X=X, treatment=treatment, y=y, p=np.full(100, 0.5))


@pytest.mark.parametrize(
    "cv", [None, KFold(5, shuffle=True, random_state=0), LeaveOneOut()]
)
def test_TMLELearner_valid_coverage(cv, tmle_constant_effect):
    learner = TMLELearner(learner=LinearRegression(), cv=cv)
    ate, _, _ = learner.estimate_ate(**tmle_constant_effect)
    np.testing.assert_allclose(ate, [2.0], atol=0.01)


@pytest.mark.parametrize(
    "cv",
    [
        ShuffleSplit(n_splits=5, test_size=0.2, random_state=0),
        TimeSeriesSplit(n_splits=4),
        RepeatedKFold(n_splits=5, n_repeats=2, random_state=0),
    ],
)
def test_TMLELearner_invalid_coverage(cv, tmle_constant_effect):
    learner = TMLELearner(learner=LinearRegression(), cv=cv)
    with pytest.raises(ValueError, match="exactly one validation fold"):
        learner.estimate_ate(**tmle_constant_effect)


def test_TMLELearner_coverage_per_group():
    class DuplicateInSecondGroup:
        def split(self, X, y):
            for train, val in KFold(2).split(X):
                if len(X) == 10 and val[0] == 0:
                    val = np.append(val, val[0])
                yield train, val

    treatment = np.repeat([0, 1, 2], [4, 4, 6])
    X = np.arange(len(treatment)).reshape(-1, 1)
    p = {group: np.full(len(treatment), 0.5) for group in (1, 2)}
    learner = TMLELearner(
        learner=DummyRegressor(strategy="constant", constant=0),
        cv=DuplicateInSecondGroup(),
    )
    with patch("causalml.inference.meta.tmle.simple_tmle", return_value=(0, 1)) as tmle:
        with pytest.raises(ValueError, match="exactly one validation fold"):
            learner.estimate_ate(X=X, treatment=treatment, y=X[:, 0], p=p)
        # The first comparison has valid zero predictions. Only it reaches TMLE.
        tmle.assert_called_once()
        np.testing.assert_array_equal(tmle.call_args.args[2], np.zeros(len(treatment)))


@pytest.mark.parametrize(
    "cv", [None, KFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)]
)
def test_TMLELearner_multi_treatment(cv):
    """Each treatment group is compared with the control group only.

    The rows of the other treatment groups must not be used as control rows.
    """
    np.random.seed(RANDOM_SEED)
    n = 3000
    X = np.random.randn(n, 3)
    treatment = np.tile([0, 1, 2], n // 3)
    tau = np.select([treatment == 1, treatment == 2], [1.0, 5.0], 0.0)
    y = X[:, 0] + tau + 0.5 * np.random.randn(n)
    segment = (X[:, 1] > 0).astype(int)
    # Within {group, control}, each treatment group has a propensity of 0.5.
    p = {1: np.full(n, 0.5), 2: np.full(n, 0.5)}

    learner = TMLELearner(learner=LinearRegression(), control_name=0, cv=cv)
    ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=p)
    np.testing.assert_allclose(ate, [1.0, 5.0], atol=0.1)
    assert np.all((lb <= ate) & (ate <= ub))

    ate_seg, _, _ = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=p, segment=segment
    )
    assert ate_seg.shape == (2, 2)
    np.testing.assert_allclose(ate_seg, [[1.0, 1.0], [5.0, 5.0]], atol=0.15)

    # A group's estimate does not depend on the outcomes of the other group.
    for i, group in enumerate([1, 2]):
        y_other = np.where((treatment == 0) | (treatment == group), y, y + 100)
        estimates = learner.estimate_ate(X=X, treatment=treatment, y=y_other, p=p)
        np.testing.assert_allclose(
            [estimate[i] for estimate in estimates], [ate[i], lb[i], ub[i]]
        )


def test_TMLELearner_stratified_folds_ignore_other_groups():
    """The outcomes of the other groups must not change the folds either."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = 600
    X = rng.normal(size=(n, 2))
    treatment = np.tile([0, 1, 2], n // 3)
    y = (X[:, 0] + treatment + rng.normal(size=n) > 1).astype(int)
    p = {1: np.full(n, 0.5), 2: np.full(n, 0.5)}
    y_other = np.where(treatment == 2, 1 - y, y)

    learner = TMLELearner(learner=LinearRegression(), cv=StratifiedKFold(n_splits=3))
    ate, _, _ = learner.estimate_ate(X=X, treatment=treatment, y=y, p=p)
    ate_other, _, _ = learner.estimate_ate(X=X, treatment=treatment, y=y_other, p=p)
    np.testing.assert_allclose(ate_other[0], ate[0])


@pytest.mark.parametrize(
    "cv", [None, KFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)]
)
def test_TMLELearner_multi_treatment_averages_over_all_rows(cv):
    """With confounding, the effects of all groups still belong to the same rows."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = 20000
    X = rng.normal(size=(n, 2))
    # Each group is more common where its effect is larger. Both effects are 1 on
    # average over all rows, and larger over the rows of the group and control.
    odds = np.column_stack((np.ones(n), np.exp(0.5 * X[:, 0]), np.exp(-0.5 * X[:, 0])))
    prob = odds / odds.sum(axis=1, keepdims=True)
    treatment = (rng.random(n)[:, None] > prob.cumsum(axis=1)).sum(axis=1)
    tau = np.column_stack((np.zeros(n), 1 + X[:, 0], 1 - X[:, 0]))
    y = X[:, 0] + tau[np.arange(n), treatment] + 0.5 * rng.normal(size=n)
    p = {k: prob[:, k] / (prob[:, k] + prob[:, 0]) for k in (1, 2)}
    segment = (X[:, 0] > 0).astype(int)

    learner = TMLELearner(learner=LinearRegression(), cv=cv)
    ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=p)
    expected = tau[:, 1:].mean(axis=0)
    np.testing.assert_allclose(ate, expected, atol=0.05)
    assert np.all((lb < expected) & (expected < ub))

    ate_seg, _, _ = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=p, segment=segment
    )
    expected = [tau[segment == s, 1:].mean(axis=0) for s in (0, 1)]
    np.testing.assert_allclose(ate_seg, np.transpose(expected), atol=0.1)


def test_joint_propensity():
    p = {
        "a": np.array([0.5, 0.75, 0.999, 1 - 1e-15, 1e-15]),
        "b": np.array([0.5, 0.5, 0.999, 1 - 1e-15, 0.5]),
    }
    p_control, p_treat = _joint_propensity(p, np.array(["a", "b"]))
    # The probability of control in the third row is 1 / 1999.
    np.testing.assert_allclose(p_control, [1 / 3, 0.2, 1e-3, 1e-3, 0.5])
    np.testing.assert_allclose(p_treat["a"], [1 / 3, 0.6, 999 / 1999, 0.5, 1e-3])
    np.testing.assert_allclose(p_treat["b"], [1 / 3, 0.2, 999 / 1999, 0.5, 0.5])

    # One treatment group needs no conversion.
    p_control, p_treat = _joint_propensity(p, np.array(["a"]))
    np.testing.assert_array_equal(p_control, 1 - p["a"])
    np.testing.assert_array_equal(p_treat["a"], p["a"])


@pytest.mark.parametrize("extreme", [0.999, 1 - 1e-8, 1 - 1e-15])
@pytest.mark.parametrize("n_groups", [2, 5])
def test_TMLELearner_multi_treatment_extreme_propensity(n_groups, extreme):
    """Control is almost absent for 5% of the rows, and one group is rare for 5%."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = 6000
    X = rng.normal(size=(n, 2))
    u = rng.random(n)
    p = {k: np.where(u < 0.05, extreme, 0.5) for k in range(1, n_groups + 1)}
    p[1] = np.where(u > 0.95, 1 - extreme, p[1])
    odds = np.column_stack([np.ones(n)] + [_p / (1 - _p) for _p in p.values()])
    prob = odds / odds.sum(axis=1, keepdims=True)
    treatment = (rng.random(n)[:, None] > prob.cumsum(axis=1)[:, :-1]).sum(axis=1)
    y = X[:, 0] + treatment + 0.5 * rng.normal(size=n)

    ate, lb, ub = TMLELearner(learner=LinearRegression()).estimate_ate(
        X=X, treatment=treatment, y=y, p=p
    )
    np.testing.assert_allclose(ate, np.arange(1, n_groups + 1), atol=0.15)
    assert np.all((lb < ate) & (ate < ub) & (ub - lb < 0.5))


def test_TMLELearner_segment_uses_all_rows():
    """Rows with the highest predicted outcomes are part of their segment."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = 4000
    X = rng.normal(size=(n, 2))
    treatment = rng.integers(0, 2, n)
    segment = (X[:, 0] > 0).astype(int)
    y = segment * (2 + 4 * treatment) + treatment + 0.5 * rng.normal(size=n)
    p = np.full(n, 0.5)

    # A small tree predicts the same highest outcome for many rows.
    learner = TMLELearner(learner=DecisionTreeRegressor(max_depth=2))
    ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=p)
    ate_one, lb_one, ub_one = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=p, segment=np.zeros(n, dtype=int)
    )
    np.testing.assert_allclose(ate_one[:, 0], ate)
    np.testing.assert_allclose(lb_one[:, 0], lb)
    np.testing.assert_allclose(ub_one[:, 0], ub)

    ate_seg, _, _ = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=p, segment=segment
    )
    np.testing.assert_allclose(ate_seg, [[1.0, 5.0]], atol=0.1)


@pytest.mark.parametrize("segmented", [False, True], ids=["all", "segments"])
@pytest.mark.parametrize("as_column", ["y", "treatment"])
@pytest.mark.parametrize("make_column", [np.vstack, pd.DataFrame])
def test_TMLELearner_accepts_single_columns(make_column, as_column, segmented):
    rng = np.random.RandomState(RANDOM_SEED)
    n = 300
    X = rng.normal(size=(n, 2))
    treatment = rng.binomial(1, 0.5, n)
    data = {
        "y": X[:, 0] + treatment * (1 + X[:, 1]) + rng.normal(size=n),
        "treatment": treatment,
    }
    kwargs = {
        "p": np.full(n, 0.5),
        "segment": np.arange(n) % 2 if segmented else None,
    }
    learner = TMLELearner(learner=LinearRegression())
    expected = learner.estimate_ate(X, **data, **kwargs)

    data[as_column] = make_column(data[as_column])
    assert data[as_column].shape == (n, 1)
    np.testing.assert_allclose(learner.estimate_ate(X, **data, **kwargs), expected)


def test_BaseSClassifier(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, x_names = generate_classification_data()

    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    uplift_model = BaseSClassifier(learner=XGBClassifier())

    uplift_model.fit(
        X=df_train[x_names].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
    )

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values, treatment=df_test["treatment_group_key"].values
    )

    auuc_metrics = pd.DataFrame(
        {
            "tau_pred": tau_pred.flatten(),
            "W": df_test["treatment_group_key"].values,
            CONVERSION: df_test[CONVERSION].values,
            "treatment_effect_col": df_test["treatment_effect"].values,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="W",
        treatment_effect_col="treatment_effect_col",
        normalize=True,
    )
    assert auuc["tau_pred"] > 0.5


def test_BaseTClassifier(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, x_names = generate_classification_data()

    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    uplift_model = BaseTClassifier(learner=LogisticRegression())

    uplift_model.fit(
        X=df_train[x_names].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
    )

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values, treatment=df_test["treatment_group_key"].values
    )

    auuc_metrics = pd.DataFrame(
        {
            "tau_pred": tau_pred.flatten(),
            "W": df_test["treatment_group_key"].values,
            CONVERSION: df_test[CONVERSION].values,
            "treatment_effect_col": df_test["treatment_effect"].values,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="W",
        treatment_effect_col="treatment_effect_col",
        normalize=True,
    )
    assert auuc["tau_pred"] > 0.5


def test_BaseXClassifier(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, x_names = generate_classification_data()

    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    propensity_model = LogisticRegression()
    propensity_model.fit(X=df[x_names].values, y=df["treatment_group_key"].values)
    df["propensity_score"] = propensity_model.predict_proba(df[x_names].values)[:, 1]

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    # specify all 4 learners
    uplift_model = BaseXClassifier(
        control_outcome_learner=XGBClassifier(),
        control_effect_learner=XGBRegressor(),
        treatment_outcome_learner=XGBClassifier(),
        treatment_effect_learner=XGBRegressor(),
    )

    uplift_model.fit(
        X=df_train[x_names].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
    )

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values, p=df_test["propensity_score"].values
    )

    # specify 2 learners
    uplift_model = BaseXClassifier(
        outcome_learner=XGBClassifier(), effect_learner=XGBRegressor()
    )

    uplift_model.fit(
        X=df_train[x_names].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
    )

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values, p=df_test["propensity_score"].values
    )

    # calculate metrics
    auuc_metrics = pd.DataFrame(
        {
            "tau_pred": tau_pred.flatten(),
            "W": df_test["treatment_group_key"].values,
            CONVERSION: df_test[CONVERSION].values,
            "treatment_effect_col": df_test["treatment_effect"].values,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="W",
        treatment_effect_col="treatment_effect_col",
        normalize=True,
    )
    assert auuc["tau_pred"] > 0.5


def test_BaseRClassifier(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, x_names = generate_classification_data()

    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    propensity_model = LogisticRegression()
    propensity_model.fit(X=df[x_names].values, y=df["treatment_group_key"].values)
    df["propensity_score"] = propensity_model.predict_proba(df[x_names].values)[:, 1]

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    uplift_model = BaseRClassifier(
        outcome_learner=XGBClassifier(), effect_learner=XGBRegressor()
    )

    uplift_model.fit(
        X=df_train[x_names].values,
        p=df_train["propensity_score"].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
    )

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values,
        p=df_test["propensity_score"].values,
    )

    te, yhat, p = uplift_model.predict(
        X=df_test[x_names].values,
        p=df_test["propensity_score"].values,
        return_components=True,
    )

    assert te.shape == tau_pred.shape
    assert yhat.shape == (len(df_test),)

    assert isinstance(p, dict)
    assert set(p.keys()) == set(uplift_model.t_groups)

    for g in uplift_model.t_groups:
        assert p[g].shape == (len(df_test),)

    auuc_metrics = pd.DataFrame(
        {
            "tau_pred": tau_pred.flatten(),
            "W": df_test["treatment_group_key"].values,
            CONVERSION: df_test[CONVERSION].values,
            "treatment_effect_col": df_test["treatment_effect"].values,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="W",
        treatment_effect_col="treatment_effect_col",
        normalize=True,
    )
    assert auuc["tau_pred"] > 0.5


def test_BaseRClassifier_handles_imbalanced_outcomes():
    n = 100
    X = np.arange(n, dtype=float).reshape(-1, 1)
    treatment = np.tile([0, 1], n // 2)

    # Put all positive outcomes in one KFold validation split.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    _, test_idx = next(cv.split(X))

    y = np.zeros(n, dtype=int)
    y[test_idx[:5]] = 1

    model = BaseRClassifier(
        outcome_learner=LogisticRegression(),
        effect_learner=LinearRegression(),
        n_fold=5,
        random_state=42,
    )

    model.fit(
        X=X,
        treatment=treatment,
        y=y,
        p=np.full(n, 0.5),
        verbose=False,
    )

    assert model.model_mu is not None


def test_BaseRClassifier_uses_same_folds_for_propensity_and_outcome(monkeypatch):
    n = 100
    rng = np.random.RandomState(42)

    X = rng.normal(size=(n, 2))
    treatment = np.tile([0, 1], n // 2)
    y = np.tile([0, 0, 1, 1], n // 4)

    captured = {}

    def capture_propensity_folds(self, X, treatment, cv=None, folds=None):
        captured["propensity_folds"] = folds
        self.propensity = {
            group: np.full(len(treatment), 0.5) for group in self.t_groups
        }

    original_cross_val_predict = rlearner.cross_val_predict

    def capture_outcome_folds(estimator, X, y, cv, **kwargs):
        outcome_splits = [(train.copy(), test.copy()) for train, test in cv]
        captured.setdefault("outcome_splits", []).append(outcome_splits)

        return original_cross_val_predict(estimator, X, y, cv=outcome_splits, **kwargs)

    monkeypatch.setattr(
        BaseRClassifier,
        "_set_crossfit_propensity",
        capture_propensity_folds,
    )
    monkeypatch.setattr(
        rlearner,
        "cross_val_predict",
        capture_outcome_folds,
    )

    model = BaseRClassifier(
        outcome_learner=LogisticRegression(),
        effect_learner=LinearRegression(),
        n_fold=5,
        random_state=42,
    )
    model.cv_n_jobs = 1

    model.fit(X=X, treatment=treatment, y=y, verbose=False)

    for i, group in enumerate(model.t_groups):
        rows = np.flatnonzero((treatment == group) | (treatment == model.control_name))

        propensity_splits = captured["propensity_folds"][group]
        outcome_splits = captured["outcome_splits"][i]

        assert len(propensity_splits) == len(outcome_splits)

        for (prop_train, prop_test), (out_train, out_test) in zip(
            propensity_splits, outcome_splits
        ):
            np.testing.assert_array_equal(prop_train, rows[out_train])
            np.testing.assert_array_equal(prop_test, rows[out_test])


def test_rclassifier_cv_falls_back_to_treatment_stratification():
    treatment = np.repeat([0, 1], 25)
    y = np.zeros(50, dtype=int)
    y[[0, 1, 2, 25, 26, 27]] = 1

    splits = rlearner._make_rclassifier_cv_splits(
        treatment=treatment,
        y=y,
        n_fold=5,
        random_state=42,
    )

    assert len(splits) == 5

    for train_idx, test_idx in splits:
        assert np.unique(treatment[train_idx]).size == 2
        assert np.unique(y[train_idx]).size == 2

        np.testing.assert_array_equal(
            np.bincount(treatment[test_idx], minlength=2),
            [5, 5],
        )


def test_rclassifier_cv_falls_back_to_kfold():
    treatment = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    y = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 1])

    splits = rlearner._make_rclassifier_cv_splits(
        treatment=treatment,
        y=y,
        n_fold=5,
        random_state=42,
    )

    expected_splits = list(
        KFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        ).split(np.zeros(len(y)))
    )

    assert len(splits) == 5

    for (train_idx, test_idx), (expected_train, expected_test) in zip(
        splits, expected_splits
    ):
        np.testing.assert_array_equal(train_idx, expected_train)
        np.testing.assert_array_equal(test_idx, expected_test)

        assert np.unique(treatment[train_idx]).size == 2
        assert np.unique(y[train_idx]).size == 2


def test_BaseRClassifier_with_sample_weights(generate_classification_data):
    rng = np.random.default_rng(RANDOM_SEED)

    df, x_names = generate_classification_data()

    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )
    df["sample_weights"] = rng.integers(low=1, high=3, size=df.shape[0])

    propensity_model = LogisticRegression()
    propensity_model.fit(X=df[x_names].values, y=df["treatment_group_key"].values)
    df["propensity_score"] = propensity_model.predict_proba(df[x_names].values)[:, 1]

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    uplift_model = BaseRClassifier(
        outcome_learner=XGBClassifier(),
        effect_learner=XGBRegressor(),
        random_state=RANDOM_SEED,
    )

    uplift_model.fit(
        X=df_train[x_names].values,
        p=df_train["propensity_score"].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
        sample_weight=df_train["sample_weights"],
    )

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values,
        p=df_test["propensity_score"].values,
    )

    auuc_metrics = pd.DataFrame(
        {
            "tau_pred": tau_pred.flatten(),
            "W": df_test["treatment_group_key"].values,
            CONVERSION: df_test[CONVERSION].values,
            "treatment_effect_col": df_test["treatment_effect"].values,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="W",
        treatment_effect_col="treatment_effect_col",
        normalize=True,
    )
    assert auuc["tau_pred"] > 0.5


def test_XGBRegressor_with_sample_weights(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    weights = np.random.rand(y.shape[0])

    # Check if XGBRRegressor successfully produces treatment effect estimation
    # when sample_weight is passed
    uplift_model = XGBRRegressor()
    uplift_model.fit(X=X, p=e, treatment=treatment, y=y, sample_weight=weights)
    tau_pred = uplift_model.predict(
        X=X,
    )

    te, yhat, p = uplift_model.predict(
        X=X,
        p=e,
        return_components=True,
    )

    assert te.shape == tau_pred.shape
    assert yhat.shape == (X.shape[0],)

    assert isinstance(p, dict)

    for g in uplift_model.t_groups:
        assert p[g].shape == (X.shape[0],)

    assert len(tau_pred) == len(weights)


@pytest.mark.parametrize("groups", [["control"], ["treatment1", "treatment2"], []])
@pytest.mark.parametrize(
    "learner_class, base_learners",
    [
        (BaseSRegressor, [LinearRegression()]),
        (BaseTRegressor, [LinearRegression()]),
        (BaseXRegressor, [LinearRegression()]),
        (BaseDRRegressor, [LinearRegression()]),
        (BaseSClassifier, [LogisticRegression()]),
        (BaseTClassifier, [LogisticRegression()]),
        (BaseXClassifier, [LogisticRegression(), LinearRegression()]),
    ],
)
def test_predict_with_outcomes_when_new_data_lacks_a_group(
    learner_class, base_learners, groups
):
    """treatment and y are only used to log metrics, so they cannot stop predict."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 300
    X = rng.normal(size=(n, 2))
    treatment = np.resize(["control", "treatment1", "treatment2"], n)
    y = (X[:, 0] + (treatment == "treatment1") + rng.normal(size=n) > 0).astype(int)
    learner = learner_class(*base_learners, control_name="control")
    learner.fit(X=X, treatment=treatment, y=y)

    new = np.isin(treatment, groups) if groups else np.arange(n) < 5
    treatment_new = treatment[new] if groups else np.full(5, "treatment3")
    np.testing.assert_array_equal(
        learner.predict(X[new], treatment=treatment_new, y=y[new]),
        learner.predict(X[new]),
    )


def test_pandas_input(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()
    # convert to pandas types
    y = pd.Series(y)
    X = pd.DataFrame(X)
    treatment = pd.Series(treatment)

    try:
        learner = BaseSLearner(learner=LinearRegression())
        ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    except AttributeError:
        assert False
    try:
        learner = BaseTLearner(learner=LinearRegression())
        ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
    except AttributeError:
        assert False
    try:
        learner = BaseXLearner(learner=LinearRegression())
        ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    except AttributeError:
        assert False
    try:
        learner = BaseRLearner(learner=LinearRegression())
        ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    except AttributeError:
        assert False
    try:
        learner = TMLELearner(learner=LinearRegression())
        ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    except AttributeError:
        assert False


def _mixed_dtype_data(n=600, n_treatments=2, seed=RANDOM_SEED):
    """A DataFrame with float, bool and category columns, plus treatment and outcome."""
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "is_member": rng.randint(0, 2, n).astype(bool),
            "city": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        }
    )
    treatment = rng.randint(0, n_treatments, n)
    y = (
        0.05 * X["age"].to_numpy()
        + treatment * (1.0 + X["is_member"].to_numpy())
        + rng.normal(scale=0.5, size=n)
    )
    return X, treatment, y


@pytest.mark.parametrize(
    "treatment, control_name",
    [
        (np.array([0, 1, np.nan]), 0),
        (pd.Series([0, 1, pd.NA], dtype="Int64"), 0),
        (pd.Series([False, True, pd.NA], dtype="boolean"), False),
        (np.array(["control", "a", None], dtype=object), "control"),
        (pd.Series(["control", "a", pd.NA], dtype="string"), "control"),
    ],
)
def test_check_treatment_vector_rejects_missing_values(treatment, control_name):
    with pytest.raises(ValueError, match="missing values"):
        check_treatment_vector(treatment, control_name)
    check_treatment_vector(treatment[:2], control_name)


def test_concat_treatment_col_and_prepend_column_keep_pandas_dtypes():
    X, treatment, _ = _mixed_dtype_data()
    X_before = X.copy()

    X_fit = concat_treatment_col(treatment, X)
    X_c = prepend_column(0.0, X)
    X_t = prepend_column(1.0, X)

    for X_new in (X_fit, X_c, X_t):
        assert isinstance(X_new, pd.DataFrame)
        assert list(X_new.columns) == ["_w"] + list(X.columns)
        assert X_new.dtypes.iloc[0] == np.float64
        pd.testing.assert_series_equal(X_new.dtypes.iloc[1:], X.dtypes)
        pd.testing.assert_index_equal(X_new.index, X.index)
        pd.testing.assert_frame_equal(X_new[X.columns], X)

    # fit and predict must agree on the names and dtypes seen by the learner
    pd.testing.assert_series_equal(X_fit.dtypes, X_c.dtypes)
    np.testing.assert_array_equal(X_fit["_w"].to_numpy(), treatment)
    assert (X_c["_w"] == 0).all() and (X_t["_w"] == 1).all()

    # the input is never modified, not even by changing the returned frame
    X_c.iloc[0, 1] = -1.0
    X_c["age"] = 0.0
    pd.testing.assert_frame_equal(X, X_before)


def test_concat_treatment_col_pandas_non_default_index():
    X, treatment, _ = _mixed_dtype_data(n=50)
    X.index = ["row{}".format(i) for i in np.random.RandomState(0).permutation(50)]

    X_new = concat_treatment_col(treatment, X)
    pd.testing.assert_index_equal(X_new.index, X.index)
    np.testing.assert_array_equal(X_new["_w"].to_numpy(), treatment)

    # a duplicated index must not misalign or fail either
    X.index = np.repeat(np.arange(25), 2)
    X_new = concat_treatment_col(treatment, X)
    np.testing.assert_array_equal(X_new["_w"].to_numpy(), treatment)
    pd.testing.assert_frame_equal(X_new[X.columns], X)


def test_pandas_treatment_column_name_avoids_collisions():
    X, treatment, _ = _mixed_dtype_data(n=20)

    X_clash = X.rename(columns={"age": "_w"})
    X_new = concat_treatment_col(treatment, X_clash)
    assert list(X_new.columns) == ["__w", "_w", "is_member", "city"]
    np.testing.assert_array_equal(X_new["__w"].to_numpy(), treatment)
    pd.testing.assert_frame_equal(X_new[X_clash.columns], X_clash)
    # the name is the same in predict
    assert list(prepend_column(1.0, X_clash).columns) == list(X_new.columns)

    # integer column labels (e.g. pd.DataFrame(ndarray)) stay all-integer
    X_int = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 3)))
    X_new = concat_treatment_col(treatment, X_int)
    assert list(X_new.columns) == [-1, 0, 1, 2]
    assert list(prepend_column(0.0, X_int).columns) == [-1, 0, 1, 2]


def test_concat_treatment_col_and_prepend_column_numpy_unchanged():
    X = np.random.RandomState(0).normal(size=(10, 3))
    w = np.array([0, 1] * 5)

    X_fit = concat_treatment_col(w, X)
    assert isinstance(X_fit, np.ndarray)
    np.testing.assert_array_equal(X_fit[:, 0], w)
    np.testing.assert_array_equal(X_fit[:, 1:], X)

    X_t = prepend_column(1.0, X)
    assert isinstance(X_t, np.ndarray)
    np.testing.assert_array_equal(X_t[:, 0], np.ones(10))
    np.testing.assert_array_equal(X_t[:, 1:], X)


def test_concat_treatment_col_and_prepend_column_polars_unchanged():
    pl = pytest.importorskip("polars")
    X = pl.DataFrame({"age": [1.0, 2.0, 3.0], "is_member": [True, False, True]})

    X_fit = concat_treatment_col(np.array([0, 1, 0]), X)
    assert X_fit.columns == ["_w", "age", "is_member"]
    assert X_fit.schema["is_member"] == pl.Boolean

    X_t = prepend_column(1.0, X)
    assert X_t.columns == ["_w", "age", "is_member"]
    assert X_t.schema["is_member"] == pl.Boolean
    assert X_t["_w"].to_list() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    "make_learner",
    [
        lambda: LGBMRegressor(n_estimators=20, verbose=-1, random_state=RANDOM_SEED),
        lambda: XGBRegressor(
            n_estimators=20, enable_categorical=True, random_state=RANDOM_SEED
        ),
    ],
    ids=["lightgbm", "xgboost"],
)
def test_BaseSRegressor_pandas_mixed_dtypes(make_learner):
    X, treatment, y = _mixed_dtype_data()

    with warnings.catch_warnings():
        # a feature-name mismatch between fit and predict warns in scikit-learn
        warnings.simplefilter("error", UserWarning)

        learner = BaseSRegressor(learner=make_learner())
        cate = learner.fit_predict(X=X, treatment=treatment, y=y)
        assert cate.shape == (X.shape[0], 1)
        assert np.isfinite(cate).all()

        # the base learner sees the original names and dtypes, plus the treatment
        model = learner.models[1]
        names = getattr(model, "feature_names_in_", None)
        if names is None:
            names = model.get_booster().feature_names
        assert list(names) == ["_w", "age", "is_member", "city"]

        ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
        assert lb[0] < ate[0] < ub[0]
        assert 0.5 < ate[0] < 2.0  # true ATE is 1.5

        # pretrain path and return_components
        te, yhat_cs, yhat_ts = learner.predict(X, return_components=True)
        np.testing.assert_allclose(te[:, 0], yhat_ts[1] - yhat_cs[1])
        ate_pre, _, _ = learner.estimate_ate(
            X=X, treatment=treatment, y=y, pretrain=True
        )
        np.testing.assert_allclose(ate_pre, ate)

        # bootstrap paths
        _, lb_b, ub_b = learner.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            return_ci=True,
            n_bootstraps=3,
            bootstrap_size=300,
        )
        assert (lb_b <= ub_b).all()
        ate_b, lb_ate, ub_ate = learner.estimate_ate(
            X=X,
            treatment=treatment,
            y=y,
            bootstrap_ci=True,
            n_bootstraps=3,
            bootstrap_size=300,
        )
        assert lb_ate[0] <= ub_ate[0]

    # close to the T-learner, which already accepts the same DataFrame
    cate_t = BaseTRegressor(learner=make_learner()).fit_predict(
        X=X, treatment=treatment, y=y
    )
    assert np.abs(cate.mean() - cate_t.mean()) < 0.5


def test_BaseSRegressor_pandas_matches_numpy_for_numeric_features(
    generate_regression_data,
):
    y, X, treatment, tau, b, e = generate_regression_data()
    X_df = pd.DataFrame(X).add_prefix("x")

    cate_np = BaseSRegressor(learner=LinearRegression()).fit_predict(
        X=X, treatment=treatment, y=y
    )
    cate_df = BaseSRegressor(learner=LinearRegression()).fit_predict(
        X=X_df, treatment=treatment, y=y
    )
    np.testing.assert_allclose(cate_df, cate_np)


def test_BaseSRegressor_pandas_non_default_index():
    X, treatment, y = _mixed_dtype_data()

    def fit_predict(X_in, treatment_in, y_in):
        learner = BaseSRegressor(
            learner=LGBMRegressor(
                n_estimators=20, verbose=-1, random_state=RANDOM_SEED, n_jobs=1
            )
        )
        return learner.fit_predict(X=X_in, treatment=treatment_in, y=y_in)

    cate = fit_predict(X, pd.Series(treatment), pd.Series(y))

    # the same rows under a shuffled, non-default index
    index = np.random.RandomState(0).permutation(len(X)) + 1000
    X_idx = X.set_axis(index, axis=0)
    cate_idx = fit_predict(
        X_idx, pd.Series(treatment, index=index), pd.Series(y, index=index)
    )
    np.testing.assert_allclose(cate_idx, cate)


def test_BaseSClassifier_pandas_mixed_dtypes():
    X, treatment, y = _mixed_dtype_data()
    y = (y > np.median(y)).astype(int)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        learner = BaseSClassifier(
            learner=LGBMClassifier(
                n_estimators=20, verbose=-1, random_state=RANDOM_SEED
            )
        )
        cate = learner.fit_predict(X=X, treatment=treatment, y=y)
        assert cate.shape == (X.shape[0], 1)
        assert np.isfinite(cate).all()

        ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
        assert lb[0] < ate[0] < ub[0]

    learner = BaseSClassifier(
        learner=XGBClassifier(
            n_estimators=20, enable_categorical=True, random_state=RANDOM_SEED
        )
    )
    cate = learner.fit_predict(X=X, treatment=treatment, y=y)
    assert np.isfinite(cate).all()


def test_BaseSRegressor_pandas_mixed_dtypes_multi_treatment():
    X, treatment, y = _mixed_dtype_data(n_treatments=3)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        learner = BaseSRegressor(
            learner=LGBMRegressor(n_estimators=20, verbose=-1, random_state=RANDOM_SEED)
        )
        cate = learner.fit_predict(X=X, treatment=treatment, y=y)
        assert cate.shape == (X.shape[0], 2)
        assert np.isfinite(cate).all()
        ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y)
        assert ate.shape == (2,)


def test_BaseDRLearner(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseDRLearner(
        learner=XGBRegressor(), treatment_effect_learner=LinearRegression()
    )

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check pretrain model
    ate_p_pt, lb_pt, ub_pt = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, pretrain=True
    )
    assert (ate_p_pt == ate_p) and (lb_pt == lb) and (ub_pt == ub)

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X, treatment=treatment, y=y, p=e, return_ci=True, n_bootstraps=10
    )

    auuc_metrics = pd.DataFrame(
        {
            "cate_p": cate_p.flatten(),
            "W": treatment,
            "y": y,
            "treatment_effect_col": tau,
        }
    )

    # Check if the normalized AUUC score of model's prediction is higher than random (0.5).
    auuc = auuc_score(
        auuc_metrics,
        outcome_col="y",
        treatment_col="W",
        treatment_effect_col="tau",
        normalize=True,
    )
    assert auuc["cate_p"] > 0.5


@pytest.mark.parametrize(
    ("learner_cls", "outcome_learner", "is_classifier"),
    [
        (BaseDRRegressor, LinearRegression(), False),
        (BaseDRClassifier, LogisticRegression(), True),
    ],
)
def test_drlearner_fit_predict_rejects_return_ci_with_components(
    learner_cls, outcome_learner, is_classifier
):
    rng = np.random.default_rng(RANDOM_SEED)
    n = 90

    X = rng.normal(size=(n, 3))
    treatment = rng.binomial(1, 0.5, size=n)

    if is_classifier:
        probabilities = 1 / (1 + np.exp(-X[:, 0] - treatment))
        y = rng.binomial(1, probabilities)
    else:
        y = X[:, 0] + 1.5 * treatment + rng.normal(size=n)

    learner = learner_cls(
        learner=outcome_learner,
        treatment_effect_learner=LinearRegression(),
    )

    with pytest.raises(
        ValueError,
        match="return_ci and return_components cannot both be True",
    ):
        learner.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            p=np.full(n, 0.5),
            return_ci=True,
            return_components=True,
            n_bootstraps=2,
            seed=RANDOM_SEED,
            verbose=False,
        )


def test_BaseDRLearner_estimate_ate_bootstrap(generate_regression_data):
    """Regression test for issue #857: estimate_ate with bootstrap_ci=True
    raised TypeError due to stray seed argument passed to bootstrap()."""
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseDRRegressor(learner=LinearRegression(), control_name=0)

    # This call raised TypeError before the fix
    ate, lb, ub = learner.estimate_ate(
        X=X,
        treatment=treatment,
        y=y,
        p=e,
        bootstrap_ci=True,
        n_bootstraps=10,
        bootstrap_size=200,
        seed=RANDOM_SEED,
    )

    # Verify results are valid
    assert np.all(np.isfinite(ate))
    assert np.all(np.isfinite(lb))
    assert np.all(np.isfinite(ub))

    # Verify same seed produces identical bootstrap CI bounds
    learner2 = BaseDRRegressor(learner=LinearRegression(), control_name=0)
    ate2, lb2, ub2 = learner2.estimate_ate(
        X=X,
        treatment=treatment,
        y=y,
        p=e,
        bootstrap_ci=True,
        n_bootstraps=10,
        bootstrap_size=200,
        seed=RANDOM_SEED,
    )
    np.testing.assert_array_equal(lb, lb2)
    np.testing.assert_array_equal(ub, ub2)

    # fit_predict() should also honor seed for bootstrap reproducibility.
    learner_fp1 = BaseDRRegressor(learner=LinearRegression(), control_name=0)
    _, te_lb1, te_ub1 = learner_fp1.fit_predict(
        X=X,
        treatment=treatment,
        y=y,
        p=e,
        return_ci=True,
        n_bootstraps=10,
        bootstrap_size=200,
        seed=RANDOM_SEED,
    )
    learner_fp2 = BaseDRRegressor(learner=LinearRegression(), control_name=0)
    _, te_lb2, te_ub2 = learner_fp2.fit_predict(
        X=X,
        treatment=treatment,
        y=y,
        p=e,
        return_ci=True,
        n_bootstraps=10,
        bootstrap_size=200,
        seed=RANDOM_SEED,
    )
    np.testing.assert_array_equal(te_lb1, te_lb2)
    np.testing.assert_array_equal(te_ub1, te_ub2)

    # Verify seed=None still returns valid results
    learner3 = BaseDRRegressor(learner=LinearRegression(), control_name=0)
    ate3, lb3, ub3 = learner3.estimate_ate(
        X=X,
        treatment=treatment,
        y=y,
        p=e,
        bootstrap_ci=True,
        n_bootstraps=10,
        bootstrap_size=200,
    )
    assert np.all(np.isfinite(ate3))
    assert np.all(np.isfinite(lb3))
    assert np.all(np.isfinite(ub3))

    # Verify global RNG state is not leaked by seeded bootstrap
    np.random.seed(99)
    _ = np.random.random()
    state_before = np.random.get_state()
    learner4 = BaseDRRegressor(learner=LinearRegression(), control_name=0)
    learner4.estimate_ate(
        X=X,
        treatment=treatment,
        y=y,
        p=e,
        bootstrap_ci=True,
        n_bootstraps=10,
        bootstrap_size=200,
        seed=RANDOM_SEED,
    )
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def _confounded_data(seed, n, strength=1.5):
    """Binary treatment whose propensity depends on X[:, 0]; true ATE is 1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    e = 1 / (1 + np.exp(-strength * X[:, 0]))
    treatment = rng.binomial(1, e)
    y = X[:, 0] + X[:, 1] + treatment + rng.normal(size=n)
    return X, treatment, y, e


def _dr_influence_function_se(y, w, p, yhat_c, yhat_t):
    psi = yhat_t - yhat_c + w * (y - yhat_t) / p - (1 - w) * (y - yhat_c) / (1 - p)
    return psi.std() / np.sqrt(y.shape[0])


def test_BaseDRLearner_estimate_ate_se_uses_propensity():
    """The ATE standard error is that of the DR influence function, whose
    residuals are weighted by the propensity score rather than the overall
    treated share."""
    X, treatment, y, e = _confounded_data(RANDOM_SEED, n=2000)
    learner = BaseDRRegressor(learner=LinearRegression())
    ate, lb, ub = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, seed=RANDOM_SEED
    )

    # The out-of-fold outcome predictions from fit() enter the influence function.
    yhat_c, yhat_ts = learner._out_of_fold_outcomes(X)
    yhat_t = yhat_ts[1]
    p = np.clip(e, *learner.p_clip_bounds)
    se = _dr_influence_function_se(y, treatment, p, yhat_c, yhat_t)
    z = norm.ppf(1 - learner.ate_alpha / 2)
    np.testing.assert_allclose(ub - ate, z * se, rtol=1e-8)
    np.testing.assert_allclose(ate - lb, z * se, rtol=1e-8)

    # Propensity scores fit() estimated are used, clipped, when p is not given.
    ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, seed=0)
    yhat_c, yhat_ts = learner._out_of_fold_outcomes(X)
    yhat_t = yhat_ts[1]
    p_hat = np.clip(learner.propensity[1], *learner.p_clip_bounds)
    se = _dr_influence_function_se(y, treatment, p_hat, yhat_c, yhat_t)
    np.testing.assert_allclose(ub - ate, z * se, rtol=1e-8)

    # pretrain=True on the same data gives the same interval.
    ate_pre, lb_pre, ub_pre = learner.estimate_ate(
        X=X, treatment=treatment, y=y, pretrain=True
    )
    np.testing.assert_allclose(ub_pre - ate_pre, ub - ate, rtol=1e-8)


def test_BaseDRLearner_estimate_ate_se_multiple_treatments():
    rng = np.random.default_rng(RANDOM_SEED)
    n = 3000
    X = rng.normal(size=(n, 2))
    logits = np.c_[np.zeros(n), X[:, 0], -X[:, 0]]
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    treatment = (rng.random(n)[:, None] > probs.cumsum(axis=1)).sum(axis=1)
    y = X[:, 0] + X[:, 1] + treatment + rng.normal(size=n)
    # Propensity of each group against the control, as fit() estimates it.
    p = {g: probs[:, g] / (probs[:, 0] + probs[:, g]) for g in (1, 2)}

    learner = BaseDRRegressor(learner=LinearRegression())
    ate, lb, ub = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=p, seed=RANDOM_SEED
    )
    assert ate.shape == lb.shape == ub.shape == (2,)

    z = norm.ppf(1 - learner.ate_alpha / 2)
    yhat_c, yhat_ts = learner._out_of_fold_outcomes(X)
    for i, g in enumerate((1, 2)):
        mask = (treatment == g) | (treatment == 0)
        se = _dr_influence_function_se(
            y[mask],
            (treatment[mask] == g).astype(int),
            p[g][mask],
            yhat_c[mask],
            yhat_ts[g][mask],
        )
        np.testing.assert_allclose(ub[i] - ate[i], z * se, rtol=1e-8)


def test_BaseDRLearner_estimate_ate_se_matches_spread_across_samples():
    """Under confounding, the reported standard error tracks the spread of the
    ATE estimate over repeated samples. It was about two thirds of it when the
    residual variances were divided by the overall treated share."""
    estimates, ses = [], []
    for seed in range(200):
        X, treatment, y, e = _confounded_data(seed, n=2000)
        ate, lb, ub = BaseDRRegressor(learner=LinearRegression()).estimate_ate(
            X=X, treatment=treatment, y=y, p=e, seed=seed
        )
        estimates.append(ate[0])
        ses.append((ub[0] - lb[0]) / 2 / norm.ppf(0.975))

    ratio = np.mean(ses) / np.std(estimates, ddof=1)
    assert 0.9 < ratio < 1.1


def test_BaseDRLearner_estimate_ate_se_with_overfitting_outcome_model():
    """With a random forest of single-sample leaves, the standard error from
    predict() outcomes, partly in-sample, was about 0.7 of the spread of the
    ATE estimate and the 95% interval covered the true ATE about 85% of the
    time. With the out-of-fold outcome predictions from fit() they are about
    0.9 and 90%."""
    estimates, ses = [], []
    for seed in range(100):
        X, treatment, y, e = _confounded_data(seed, n=1000)
        learner = BaseDRRegressor(
            learner=RandomForestRegressor(
                n_estimators=20, min_samples_leaf=1, n_jobs=1, random_state=seed
            )
        )
        ate, lb, ub = learner.estimate_ate(
            X=X, treatment=treatment, y=y, p=e, seed=seed
        )
        estimates.append(ate[0])
        ses.append((ub[0] - lb[0]) / 2 / norm.ppf(0.975))

    estimates, ses = np.array(estimates), np.array(ses)
    ratio = ses.mean() / estimates.std(ddof=1)
    coverage = np.mean(np.abs(estimates - 1) <= norm.ppf(0.975) * ses)
    assert ratio > 0.78
    assert coverage >= 0.88


def test_BaseDRLearner_estimated_propensity_does_not_dominate_ate():
    """On a randomized trial, estimated propensities at the 1e-3 clip of the
    propensity model used to move the ATE by more than its true value."""
    for seed in (0, 2, 3):
        np.random.seed(seed)
        y, X, treatment, tau, _, _ = synthetic_data(mode=2, n=4000, p=5, sigma=0.5)
        ate, _, _ = BaseDRRegressor(LinearRegression()).estimate_ate(
            X=X, treatment=treatment, y=y, seed=seed
        )
        assert abs(ate[0] - tau.mean()) < 0.3


@pytest.mark.parametrize("kind", ["categorical", "nullable", "sparse"])
def test_BaseDRLearner_accepts_X_the_outcome_learner_accepts(kind):
    from scipy import sparse

    from causalml.inference.meta.drlearner import _data_fingerprint

    rng = np.random.default_rng(RANDOM_SEED)
    n = 600
    if kind == "sparse":
        X = sparse.random(n, 5, density=0.3, format="csr", random_state=RANDOM_SEED)
        X_other = X.copy()
        X_other.data = X_other.data + 1
    else:
        X = pd.DataFrame(
            {
                "age": rng.normal(40, 10, n),
                "city": pd.Categorical(rng.choice(["NY", "SF", "LA"], n)),
            }
        )
        if kind == "nullable":
            X["city"] = X["city"].cat.codes.astype("Int64")
            X.loc[0, "city"] = pd.NA
        X_other = X.iloc[::-1].reset_index(drop=True)
    treatment = rng.integers(0, 2, n)
    y = rng.normal(size=n) + treatment
    p = np.full(n, 0.5)

    learner = BaseDRRegressor(LGBMRegressor(n_estimators=20, verbose=-1))
    ate, lb, ub = learner.estimate_ate(X=X, treatment=treatment, y=y, p=p, seed=1)
    assert np.isfinite([ate[0], lb[0], ub[0]]).all()
    assert learner._fit_data == _data_fingerprint(X, treatment)
    assert learner._fit_data != _data_fingerprint(X_other, treatment)

    order = rng.permutation(n)
    X_new = X[order] if kind == "sparse" else X.iloc[order].reset_index(drop=True)
    reordered = learner.estimate_ate(
        X=X_new, treatment=treatment[order], y=y[order], p=p[order], pretrain=True
    )
    np.testing.assert_allclose(reordered, (ate, lb, ub))


@pytest.mark.parametrize("storage", ["explicit zero", "duplicates", "unsorted"])
@pytest.mark.parametrize("known_p", [False, True])
def test_BaseDRLearner_recognizes_equal_sparse_X(storage, known_p):
    """The same matrix can be stored in several ways, which must not look like new data."""
    from scipy import sparse

    rng = np.random.default_rng(RANDOM_SEED)
    n = 600
    X = sparse.random(n, 5, density=0.6, format="csr", random_state=RANDOM_SEED)
    if storage == "explicit zero":
        entries = X.tocoo()
        row, col = np.argwhere(X.toarray() == 0)[0]
        X_same = sparse.coo_matrix(
            (
                np.r_[entries.data, 0.0],
                (np.r_[entries.row, row], np.r_[entries.col, col]),
            ),
            shape=X.shape,
        ).tocsr()
    elif storage == "duplicates":
        X_same = sparse.csr_matrix(
            (np.repeat(X.data / 2, 2), np.repeat(X.indices, 2), 2 * X.indptr),
            shape=X.shape,
        )
    else:
        reverse = np.concatenate(
            [np.arange(a, b)[::-1] for a, b in zip(X.indptr, X.indptr[1:])]
        )
        X_same = sparse.csr_matrix(
            (X.data[reverse], X.indices[reverse], X.indptr), shape=X.shape
        )
    stored = X_same.data.copy(), X_same.indices.copy(), X_same.indptr.copy()
    np.testing.assert_array_equal(X_same.toarray(), X.toarray())

    treatment = rng.integers(0, 2, n)
    y = rng.normal(size=n) + treatment
    p = np.full(n, 0.5) if known_p else None
    learner = BaseDRRegressor(LinearRegression())
    learner.fit(X=X, treatment=treatment, y=y, p=p, seed=RANDOM_SEED)
    expected = learner.estimate_ate(X=X, treatment=treatment, y=y, p=p, pretrain=True)
    actual = learner.estimate_ate(
        X=X_same, treatment=treatment, y=y, p=p, pretrain=True
    )
    np.testing.assert_allclose(actual, expected)
    for before, after in zip(stored, (X_same.data, X_same.indices, X_same.indptr)):
        np.testing.assert_array_equal(before, after)


def test_BaseDRLearner_clips_user_supplied_propensity():
    X, treatment, y, e = _confounded_data(RANDOM_SEED, n=2000)
    p = e.copy()
    p[:20], p[20:40] = 1e-4, 1 - 1e-4

    def estimate(p, **kwargs):
        learner = BaseDRRegressor(LinearRegression(), **kwargs)
        return np.ravel(
            learner.estimate_ate(X=X, treatment=treatment, y=y, p=p, seed=RANDOM_SEED)
        )

    np.testing.assert_allclose(estimate(p), estimate(np.clip(p, 0.02, 0.98)))
    np.testing.assert_allclose(
        estimate(p, p_clip_bounds=(0.1, 0.9)), estimate(np.clip(p, 0.1, 0.9))
    )


@pytest.mark.parametrize("p_clip_bounds", [(0, 0.98), (0.9, 0.1), (0.02, 1), None])
def test_BaseDRLearner_rejects_invalid_p_clip_bounds(p_clip_bounds):
    X, treatment, y, e = _confounded_data(RANDOM_SEED, n=100)
    learner = BaseDRRegressor(LinearRegression(), p_clip_bounds=p_clip_bounds)
    with pytest.raises(ValueError, match="clip_bounds must"):
        learner.fit(X=X, treatment=treatment, y=y, p=e)


def test_dr_ate_preserves_out_of_fold_interval_after_row_swap():
    """Swapping two rows used to switch all 600 predictions to fold averages (#1364)."""
    rng = np.random.default_rng(31)
    X = rng.normal(size=(600, 3))
    w = rng.integers(0, 2, len(X))
    y = rng.normal(size=len(X))
    p = np.full(len(X), 0.5)
    learner = BaseDRRegressor(
        learner=DecisionTreeRegressor(random_state=0),
        treatment_effect_learner=DummyRegressor(),
    )
    learner.fit(X=X, treatment=w, y=y, p=p, seed=RANDOM_SEED)
    expected = learner.estimate_ate(X=X, treatment=w, y=y, p=p, pretrain=True)
    mu0, mu1 = learner._out_of_fold_outcomes(X)
    se = _dr_influence_function_se(y, w, p, mu0, mu1[1])
    np.testing.assert_allclose(expected[2] - expected[0], norm.ppf(0.975) * se)

    order = np.arange(len(X))
    order[:2] = [1, 0]
    actual = learner.estimate_ate(
        X=X[order], treatment=w[order], y=y[order], p=p[order], pretrain=True
    )
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("bootstrap", ["ate", "cate"])
def test_dr_ate_reordered_duplicate_rows_after_bootstrap(bootstrap):
    # Repeated features and labels, with different outcomes and propensity scores.
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.integers(0, 3, size=(600, 2))
    w = rng.integers(0, 3, len(X))
    y = rng.integers(0, 2, len(X))
    p = {g: rng.uniform(0.2, 0.8, len(X)) for g in (1, 2)}
    learner = BaseDRClassifier(
        learner=DecisionTreeClassifier(random_state=RANDOM_SEED),
        treatment_effect_learner=DummyRegressor(),
    )
    data = dict(X=X, treatment=w, y=y, p=p, seed=RANDOM_SEED)
    expected = learner.estimate_ate(**data)
    if bootstrap == "ate":
        learner.estimate_ate(**data, bootstrap_ci=True, n_bootstraps=2)
    else:
        learner.fit_predict(**data, return_ci=True, n_bootstraps=2)

    order = rng.permutation(len(X))
    actual = learner.estimate_ate(
        X=X[order],
        treatment=w[order],
        y=y[order],
        p={g: scores[order] for g, scores in p.items()},
        pretrain=True,
    )
    np.testing.assert_allclose(actual, expected)


def test_dr_ate_unseen_rows_use_fold_averages():
    X, w, y, p = _confounded_data(RANDOM_SEED, n=300)
    learner = BaseDRRegressor(DecisionTreeRegressor(random_state=0))
    learner.fit(X=X, treatment=w, y=y, p=p, seed=RANDOM_SEED)
    X_new = X + 1
    ate, _, ub = learner.estimate_ate(X=X_new, treatment=w, y=y, p=p, pretrain=True)
    _, mu0, mu1 = learner.predict(X_new, return_components=True)
    se = _dr_influence_function_se(
        y, w, np.clip(p, *learner.p_clip_bounds), mu0[1], mu1[1]
    )
    np.testing.assert_allclose(ub - ate, norm.ppf(0.975) * se)


def test_BaseDRLearner_estimate_ate_pretrain_needs_propensity_for_new_rows():
    X, treatment, y, e = _confounded_data(RANDOM_SEED, n=1000)
    learner = BaseDRRegressor(learner=LinearRegression())
    learner.fit(X=X, treatment=treatment, y=y, seed=RANDOM_SEED)

    with pytest.raises(ValueError, match="No propensity scores"):
        learner.estimate_ate(
            X=X[:500], treatment=treatment[:500], y=y[:500], pretrain=True
        )

    ate, lb, ub = learner.estimate_ate(
        X=X[:500], treatment=treatment[:500], y=y[:500], p=e[:500], pretrain=True
    )
    assert np.all(np.isfinite(ate)) and np.all(lb < ate) and np.all(ate < ub)


def test_BaseDRLearner_estimate_ate_pretrain_rejects_same_size_other_rows():
    """Rows of the same size as the fitting data but in another order, or other
    rows, cannot reuse the propensities estimated in fit()."""
    X, treatment, y, e = _confounded_data(RANDOM_SEED, n=1000)
    learner = BaseDRRegressor(learner=LinearRegression())
    learner.fit(X=X, treatment=treatment, y=y, seed=RANDOM_SEED)

    # the data fit() estimated propensities on is accepted
    expected = learner.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True)

    order = np.random.default_rng(RANDOM_SEED).permutation(len(y))
    reordered = learner.estimate_ate(
        X=X[order],
        treatment=treatment[order],
        y=y[order],
        p=learner.propensity[1][order],
        pretrain=True,
    )
    np.testing.assert_allclose(reordered, expected)

    X_other, treatment_other, y_other, _ = _confounded_data(RANDOM_SEED + 1, n=1000)
    for X_new, treatment_new, y_new in [
        (X[order], treatment[order], y[order]),
        (X_other, treatment_other, y_other),
    ]:
        with pytest.raises(ValueError, match="No propensity scores"):
            learner.estimate_ate(
                X=X_new, treatment=treatment_new, y=y_new, pretrain=True
            )


def test_BaseDRLearner_estimate_ate_pretrain_after_refit_with_p():
    """A refit with explicit p discards the propensities of an earlier fit
    without p."""
    X, treatment, y, e = _confounded_data(RANDOM_SEED, n=1000)
    learner = BaseDRRegressor(learner=LinearRegression())
    learner.fit(X=X, treatment=treatment, y=y, seed=RANDOM_SEED)
    learner.fit(X=X, treatment=treatment, y=y, p=e, seed=RANDOM_SEED)

    with pytest.raises(ValueError, match="No propensity scores"):
        learner.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True)

    ate, lb, ub = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, pretrain=True
    )
    assert np.all(np.isfinite(ate)) and np.all(lb < ate) and np.all(ate < ub)


def _x_learner_and_data(kind, seed, n=1000, strength=1.5):
    X, treatment, y, e = _confounded_data(seed, n=n, strength=strength)
    if kind == "regressor":
        learner = BaseXRegressor(learner=LinearRegression())
    else:
        learner = BaseXClassifier(
            outcome_learner=LogisticRegression(), effect_learner=LinearRegression()
        )
        y = (y > np.median(y)).astype(int)
    return learner, X, treatment, y, e


def _bootstrap_ate(learner, X, treatment, y, p=None):
    return learner.estimate_ate(
        X=X,
        treatment=treatment,
        y=y,
        p=p,
        pretrain=True,
        bootstrap_ci=True,
        n_bootstraps=5,
    )


@pytest.mark.parametrize("n_eval", [600, 1000, 1500])
def test_BaseRLearner_pretrain_bootstrap_uses_propensities_for_evaluation_rows(n_eval):
    X, treatment, y, _ = _confounded_data(RANDOM_SEED, n=1000)
    X_eval, treatment_eval, y_eval, _ = _confounded_data(RANDOM_SEED + 1, n=n_eval)
    learner = BaseRRegressor(learner=LinearRegression(), random_state=RANDOM_SEED)
    learner.fit(X=X, treatment=treatment, y=y)

    p = learner.propensity_model[1].predict(X_eval)
    actual = _bootstrap_ate(learner, X_eval, treatment_eval, y_eval)
    expected = _bootstrap_ate(learner, X_eval, treatment_eval, y_eval, p=p)
    np.testing.assert_allclose(actual, expected)


def test_BaseRLearner_pretrain_bootstrap_keeps_out_of_fold_propensities():
    X, treatment, y, _ = _confounded_data(RANDOM_SEED, n=1000)
    learner = BaseRRegressor(learner=LinearRegression(), random_state=RANDOM_SEED)
    learner.fit(X=X, treatment=treatment, y=y)

    actual = _bootstrap_ate(learner, X, treatment, y)
    expected = _bootstrap_ate(learner, X, treatment, y, p=learner.propensity)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("kind", ["regressor", "classifier"])
def test_BaseXLearner_pretrain_uses_propensities_for_evaluation_rows(kind):
    learner, X, treatment, y, _ = _x_learner_and_data(kind, RANDOM_SEED)
    # Use different effect models so the propensity affects their weighted average.
    learner.control_effect_learner = DecisionTreeRegressor(max_depth=1, random_state=42)
    learner.fit(X=X, treatment=treatment, y=y)

    for rows in (slice(None, None, -1), slice(None, None, 2)):
        args = dict(X=X[rows], treatment=treatment[rows], y=y[rows], pretrain=True)
        expected = learner.estimate_ate(**args, p=learner.propensity[1][rows])
        actual = learner.estimate_ate(**args)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(actual[0], learner.predict(X[rows]).mean(axis=0))


@pytest.mark.parametrize("kind", ["regressor", "classifier"])
def test_BaseXLearner_predict_after_fit_with_p_needs_p(kind):
    """After fit() with p there is no propensity model, so predict() and
    estimate_ate(pretrain=True) without p raise a ValueError."""
    learner, X, treatment, y, e = _x_learner_and_data(kind, RANDOM_SEED)
    learner.fit(X=X, treatment=treatment, y=y, p=e)

    with pytest.raises(ValueError, match="No propensity model"):
        learner.predict(X=X)
    with pytest.raises(ValueError, match="No propensity score"):
        learner.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True)

    te = learner.predict(X=X, p=e)
    assert te.shape == (X.shape[0], 1) and np.all(np.isfinite(te))
    ate, lb, ub = learner.estimate_ate(
        X=X, treatment=treatment, y=y, p=e, pretrain=True
    )
    assert np.all(np.isfinite(ate)) and np.all(lb < ate) and np.all(ate < ub)


def _r_learner_and_data(kind, seed, strength):
    X, treatment, y, e = _confounded_data(seed, n=1000, strength=strength)
    if kind == "classifier":
        learner = BaseRClassifier(
            outcome_learner=LogisticRegression(),
            effect_learner=LinearRegression(),
            random_state=RANDOM_SEED,
        )
        y = (y > np.median(y)).astype(int)
    elif kind == "xgboost":
        learner = XGBRRegressor(effect_learner_n_estimators=5)
    else:
        learner = BaseRRegressor(learner=LinearRegression(), random_state=RANDOM_SEED)
    return learner, X, treatment, y, e


@pytest.mark.parametrize("kind", ["regressor", "classifier", "xgboost"])
def test_BaseRLearner_refit_with_p_discards_propensity(kind):
    """A refit with explicit p discards the propensity models and scores of an
    earlier fit without p, which were estimated on other data."""
    learner, X_a, treatment_a, y_a, _ = _r_learner_and_data(kind, RANDOM_SEED, 0.0)
    _, X_b, treatment_b, y_b, e_b = _r_learner_and_data(kind, RANDOM_SEED + 1, 3.0)
    learner.fit(X=X_a, treatment=treatment_a, y=y_a)
    assert learner.propensity_model is not None and learner.propensity

    learner.fit(X=X_b, treatment=treatment_b, y=y_b, p=e_b)

    with pytest.raises(ValueError, match="No propensity model"):
        learner.predict(X=X_b, return_components=True)
    with pytest.raises(ValueError, match="No propensity score"):
        learner.estimate_ate(
            X=X_b, treatment=treatment_b, y=y_b, pretrain=True, bootstrap_ci=True
        )
    # Scores given to predict() are returned as they are.
    _, _, p = learner.predict(X=X_b, p=e_b, return_components=True)
    np.testing.assert_array_equal(p[1], e_b)


@pytest.mark.parametrize("kind", ["regressor", "classifier"])
def test_BaseRLearner_predict_returns_scores_of_a_classifier_propensity_learner(kind):
    learner, X, treatment, y, _ = _r_learner_and_data(kind, RANDOM_SEED, 1.5)
    learner.propensity_learner = LogisticRegression()
    learner.fit(X=X, treatment=treatment, y=y)

    _, _, p = learner.predict(X=X, return_components=True)

    expected = learner.propensity_model[1].predict_proba(X)[:, 1]
    np.testing.assert_allclose(p[1], np.clip(expected, 1e-3, 1 - 1e-3))
    assert len(np.unique(p[1])) > 2


def test_BaseRLearner_predict_keeps_the_clip_bounds_of_the_propensity_model():
    learner, X, treatment, y, _ = _r_learner_and_data("regressor", RANDOM_SEED, 1.5)
    learner.propensity_learner = ElasticNetPropensityModel(clip_bounds=(1e-5, 0.9999))
    learner.fit(X=X, treatment=treatment, y=y)

    _, _, p = learner.predict(X=X, return_components=True)

    assert p[1].min() == 1e-5
    np.testing.assert_array_equal(p[1], learner.propensity_model[1].predict(X))


def test_BaseRLearner_bootstrap_keeps_propensity():
    """The bootstrap refits with p, which must not discard the propensity
    models of the fit without p."""
    learner, X, treatment, y, _ = _r_learner_and_data("regressor", RANDOM_SEED, 1.5)
    kwargs = dict(X=X, treatment=treatment, y=y, n_bootstraps=2, bootstrap_size=500)
    learner.fit(X=X, treatment=treatment, y=y)
    _, _, expected = learner.predict(X=X, return_components=True)

    learner.fit_predict(return_ci=True, **kwargs)
    _, _, p = learner.predict(X=X, return_components=True)
    np.testing.assert_allclose(p[1], expected[1])

    learner.estimate_ate(bootstrap_ci=True, **kwargs)
    _, _, p = learner.predict(X=X, return_components=True)
    np.testing.assert_allclose(p[1], expected[1])


@pytest.mark.parametrize("kind", ["regressor", "classifier"])
def test_BaseXLearner_refit_with_p_discards_propensity(kind):
    """A refit with explicit p discards the propensity models and scores of an
    earlier fit without p, which were estimated on other data."""
    learner, X_a, treatment_a, y_a, _ = _x_learner_and_data(
        kind, RANDOM_SEED, strength=0.0
    )
    _, X_b, treatment_b, y_b, e_b = _x_learner_and_data(
        kind, RANDOM_SEED + 1, strength=3.0
    )
    learner.fit(X=X_a, treatment=treatment_a, y=y_a)
    assert learner.propensity_model is not None and learner.propensity

    learner.fit(X=X_b, treatment=treatment_b, y=y_b, p=e_b)
    assert learner.propensity_model is None
    assert learner.propensity == {}

    with pytest.raises(ValueError, match="No propensity model"):
        learner.predict(X=X_b)
    with pytest.raises(ValueError, match="No propensity score"):
        learner.estimate_ate(X=X_b, treatment=treatment_b, y=y_b, pretrain=True)

    # same CATE as a fresh learner fit on the second data set
    fresh, _, _, _, _ = _x_learner_and_data(kind, RANDOM_SEED)
    fresh.fit(X=X_b, treatment=treatment_b, y=y_b, p=e_b)
    np.testing.assert_allclose(
        learner.predict(X=X_b, p=e_b), fresh.predict(X=X_b, p=e_b)
    )


def test_BaseXLearner_refit_with_p_discards_propensity_multi_treatment():
    rng = np.random.default_rng(RANDOM_SEED)
    n = 1500
    X = rng.normal(size=(n, 2))
    treatment = rng.choice(["control", "t1", "t2"], size=n)
    y = X[:, 0] + X[:, 1] + (treatment != "control") + rng.normal(size=n)
    p = {"t1": np.full(n, 0.5), "t2": np.full(n, 0.5)}

    learner = BaseXRegressor(learner=LinearRegression(), control_name="control")
    learner.fit(X=X, treatment=treatment, y=y)
    assert set(learner.propensity_model) == {"t1", "t2"}

    learner.fit(X=X, treatment=treatment, y=y, p=p)
    assert learner.propensity_model is None
    assert learner.propensity == {}
    with pytest.raises(ValueError, match="No propensity model"):
        learner.predict(X=X)

    te = learner.predict(X=X, p=p)
    assert te.shape == (n, 2) and np.all(np.isfinite(te))


@pytest.mark.parametrize("estimate_ate", [False, True])
def test_BaseXLearner_bootstrap_restores_shared_control_model(estimate_ate):
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(120, 3))
    treatment = np.tile([0, 1, 2], 40)
    y = X[:, 0] + treatment + rng.normal(size=len(X))
    p = {group: np.full(len(X), 0.5) for group in (1, 2)}
    learner = BaseXRegressor(learner=LinearRegression(), random_state=RANDOM_SEED)
    kwargs = dict(X=X, treatment=treatment, y=y, p=p, n_bootstraps=3, bootstrap_size=90)

    if estimate_ate:
        learner.estimate_ate(bootstrap_ci=True, **kwargs)
    else:
        learner.fit_predict(return_ci=True, **kwargs)

    control = treatment == 0
    expected = LinearRegression().fit(X[control], y[control])
    np.testing.assert_allclose(learner.model_mu_c.predict(X), expected.predict(X))
    for group in (1, 2):
        assert learner.models_mu_c[group] is learner.model_mu_c


def test_BaseXLearner_bootstrap_keeps_propensity_of_fit():
    """The bootstrap refits with p; fit_predict(return_ci=True) and
    estimate_ate(bootstrap_ci=True) keep the propensity models of the main fit."""
    X, treatment, y, _ = _confounded_data(RANDOM_SEED, n=1000)
    learner = BaseXRegressor(learner=LinearRegression(), random_state=RANDOM_SEED)

    learner.fit_predict(
        X=X,
        treatment=treatment,
        y=y,
        return_ci=True,
        n_bootstraps=3,
        bootstrap_size=300,
    )
    propensity_model = learner.propensity_model
    propensity = learner.propensity[1].copy()
    assert propensity_model is not None
    te = learner.predict(X=X)
    assert np.all(np.isfinite(te))

    learner.estimate_ate(
        X=X,
        treatment=treatment,
        y=y,
        bootstrap_ci=True,
        n_bootstraps=3,
        bootstrap_size=300,
    )
    assert learner.propensity_model is not None
    assert set(learner.propensity) == {1}
    learner.predict(X=X)
    learner.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True)

    learner.fit_predict(
        X=X,
        treatment=treatment,
        y=y,
        return_ci=True,
        n_bootstraps=3,
        bootstrap_size=300,
    )
    np.testing.assert_allclose(learner.propensity[1], propensity)


def test_BaseDRClassifier(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, X_names = generate_classification_data()

    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    # Extract features and outcome
    y = df[CONVERSION].values
    X = df[X_names].values
    treatment = df["treatment_group_key"].values

    learner = BaseDRClassifier(
        learner=LogisticRegression(), treatment_effect_learner=LinearRegression()
    )

    # Test fit and predict
    te = learner.fit_predict(X=X, treatment=treatment, y=y)

    # Check that treatment effects are returned
    assert te.shape[0] == X.shape[0]
    assert te.shape[1] == len(np.unique(treatment[treatment != 0]))

    # Test with return_components
    te, yhat_cs, yhat_ts = learner.fit_predict(
        X=X, treatment=treatment, y=y, return_components=True
    )

    # Check that components are returned as probabilities
    for group in learner.t_groups:
        assert np.all((yhat_cs[group] >= 0) & (yhat_cs[group] <= 1))
        assert np.all((yhat_ts[group] >= 0) & (yhat_ts[group] <= 1))

    # Test separate outcome and effect learners
    learner_separate = BaseDRClassifier(
        control_outcome_learner=LogisticRegression(),
        treatment_outcome_learner=LogisticRegression(),
        treatment_effect_learner=LinearRegression(),
    )

    te_separate = learner_separate.fit_predict(X=X, treatment=treatment, y=y)
    assert te_separate.shape == te.shape


def test_BaseDRClassifier_fits_effect_on_outcome_probabilities():
    class ProbaLogisticRegression(LogisticRegression):
        def predict(self, X):
            return self.predict_proba(X)[:, 1]

    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(1000, 2))
    treatment = rng.binomial(1, 0.5, size=1000)
    y = rng.binomial(1, 1 / (1 + np.exp(1 - X[:, 0] - treatment)))
    p = np.full(1000, 0.5)

    te = BaseDRClassifier(
        learner=LogisticRegression(), treatment_effect_learner=LinearRegression()
    ).fit_predict(X=X, treatment=treatment, y=y, p=p, seed=RANDOM_SEED)
    expected = BaseDRRegressor(
        learner=ProbaLogisticRegression(), treatment_effect_learner=LinearRegression()
    ).fit_predict(X=X, treatment=treatment, y=y, p=p, seed=RANDOM_SEED)

    np.testing.assert_allclose(te, expected)


@pytest.mark.parametrize(
    "meta_learner", [BaseTClassifier, BaseXClassifier, BaseDRClassifier]
)
@pytest.mark.parametrize(
    "outcome_learner",
    [
        DecisionTreeClassifier(max_depth=2, random_state=0),
        LGBMClassifier(n_estimators=10, verbosity=-1, n_jobs=2, random_state=0),
    ],
    ids=["tree", "lightgbm"],
)
@pytest.mark.parametrize("arm", [0, 1], ids=["control", "treated"])
@pytest.mark.parametrize("outcome", [0, 1])
def test_classifier_single_outcome_arm(meta_learner, outcome_learner, arm, outcome):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 2))
    treatment = rng.permutation(np.repeat([0, 1], 300))
    y = rng.binomial(1, 0.3, size=len(X))
    constant = treatment == arm
    y[constant] = outcome
    p = np.full(len(X), 0.5)

    if meta_learner is BaseTClassifier:
        learner = meta_learner(learner=outcome_learner)
    elif meta_learner is BaseXClassifier:
        learner = meta_learner(
            outcome_learner=outcome_learner, effect_learner=LinearRegression()
        )
    else:
        learner = meta_learner(
            learner=outcome_learner, treatment_effect_learner=LinearRegression()
        )

    fit_kwargs = {"seed": 0} if meta_learner is BaseDRClassifier else {}
    learner.fit(X, treatment=treatment, y=y, p=p, **fit_kwargs)
    if meta_learner is BaseDRClassifier:
        effects, control_proba, treated_proba = learner.predict(
            X, p=p, return_components=True
        )
        np.testing.assert_array_equal((control_proba, treated_proba)[arm][1], outcome)
    else:
        effects = learner.predict(X, p=p)
    effects = effects[:, 0]

    if meta_learner is BaseTClassifier:
        mixed_model = clone(outcome_learner).fit(X[~constant], y[~constant])
        mixed_proba = mixed_model.predict_proba(X)[:, 1]
        expected = (2 * arm - 1) * (outcome - mixed_proba)
        np.testing.assert_allclose(effects, expected)
    else:
        expected = y[treatment == 1].mean() - y[treatment == 0].mean()
        assert effects.mean() == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize(
    "outcome_learner",
    [
        DecisionTreeClassifier(max_depth=2, random_state=0),
        LGBMClassifier(n_estimators=10, verbosity=-1, n_jobs=2, random_state=0),
    ],
    ids=["tree", "lightgbm"],
)
@pytest.mark.parametrize("outcome", [0, 1])
def test_BaseSClassifier_single_outcome_pair(outcome_learner, outcome):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 2))
    treatment = np.tile([0, 1, 2], 200)
    y = np.where(treatment == 2, rng.binomial(1, 0.3, size=600), outcome)

    learner = BaseSClassifier(learner=outcome_learner)
    effects, control_proba, treated_proba = learner.fit_predict(
        X, treatment=treatment, y=y, return_components=True
    )

    np.testing.assert_allclose(control_proba[1], outcome, atol=1e-9)
    np.testing.assert_allclose(treated_proba[1], outcome, atol=1e-9)
    np.testing.assert_array_equal(effects[:, 0], 0)

    # The other pair has both outcomes and keeps the probabilities of its model.
    mixed_model = learner.models[2]
    expected = (
        mixed_model.predict_proba(prepend_column(1.0, X))[:, 1]
        - mixed_model.predict_proba(prepend_column(0.0, X))[:, 1]
    )
    np.testing.assert_array_equal(effects[:, 1], expected)


def test_BaseXClassifier_logs_probabilities_of_single_outcome_arm(monkeypatch):
    logged = {}
    monkeypatch.setattr(
        "causalml.inference.meta.xlearner.classification_metrics",
        lambda y, p, w: logged.update(p=p, w=w),
    )
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    treatment = np.tile([0, 1], 100)
    y = np.where(treatment == 1, 1, rng.binomial(1, 0.3, size=200))
    p = np.full(200, 0.5)

    learner = BaseXClassifier(
        outcome_learner=DecisionTreeClassifier(max_depth=2, random_state=0),
        effect_learner=LinearRegression(),
    )
    learner.fit(X, treatment=treatment, y=y, p=p)
    learner.predict(X, treatment=treatment, y=y, p=p)

    expected = learner.model_mu_c.predict_proba(X)[:, 1]
    np.testing.assert_allclose(logged["p"], np.where(logged["w"], 1.0, expected))


def test_predict_positive_proba_without_classes():
    class CustomClassifier:
        def predict_proba(self, X):
            return X

    proba = np.array([[0.75, 0.25], [0.25, 0.75]])
    np.testing.assert_array_equal(
        predict_positive_proba(CustomClassifier(), proba), proba[:, 1]
    )


def test_BaseTLearner_predict_return_ci(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    learner = BaseTRegressor(learner=LinearRegression(), control_name=0)

    # Test 1: store_bootstraps=True then predict with return_ci=True
    learner.fit(
        X=X,
        treatment=treatment,
        y=y,
        store_bootstraps=True,
        n_bootstraps=50,
        bootstrap_size=500,
        random_state=RANDOM_SEED,
    )
    tau_pred, lb, ub = learner.predict(X, return_ci=True)

    assert tau_pred.shape == (X.shape[0], len(learner.t_groups))
    assert lb.shape == tau_pred.shape
    assert ub.shape == tau_pred.shape
    assert (lb <= ub).all()

    # Test 2: ValueError without store_bootstraps
    learner2 = BaseTRegressor(learner=LinearRegression(), control_name=0)
    learner2.fit(X=X, treatment=treatment, y=y)
    with pytest.raises(ValueError):
        learner2.predict(X, return_ci=True)

    # Test 3: ValueError when return_ci and return_components both True
    with pytest.raises(ValueError):
        learner.predict(X, return_ci=True, return_components=True)

    # Test 4: old API unchanged
    tau_plain = learner.predict(X)
    assert tau_plain.shape == (X.shape[0], len(learner.t_groups))

    # Test 5: reproducibility via random_state
    learner3 = BaseTRegressor(learner=LinearRegression(), control_name=0)
    learner3.fit(
        X=X,
        treatment=treatment,
        y=y,
        store_bootstraps=True,
        n_bootstraps=50,
        bootstrap_size=500,
        random_state=RANDOM_SEED,
    )
    tau2, lb2, ub2 = learner3.predict(X, return_ci=True)
    np.testing.assert_array_equal(lb, lb2)
    np.testing.assert_array_equal(ub, ub2)

    # Test 6: parallel execution (n_jobs=2) produces same result as serial
    learner_parallel = BaseTRegressor(learner=LinearRegression(), control_name=0)
    learner_parallel.fit(
        X=X,
        treatment=treatment,
        y=y,
        store_bootstraps=True,
        n_bootstraps=50,
        bootstrap_size=500,
        random_state=RANDOM_SEED,
        n_jobs=2,
    )
    tau_p, lb_p, ub_p = learner_parallel.predict(X, return_ci=True)
    assert tau_p.shape == (X.shape[0], len(learner_parallel.t_groups))
    assert (lb_p <= ub_p).all()

    # Test 7: different random_state produces different bounds
    learner_diff = BaseTRegressor(learner=LinearRegression(), control_name=0)
    learner_diff.fit(
        X=X,
        treatment=treatment,
        y=y,
        store_bootstraps=True,
        n_bootstraps=50,
        bootstrap_size=500,
        random_state=RANDOM_SEED + 1,
    )
    _, lb_diff, ub_diff = learner_diff.predict(X, return_ci=True)
    assert not np.array_equal(
        lb, lb_diff
    ), "Different seeds should produce different bounds"


def test_multi_treatment_learners():
    """Comprehensive multi-treatment (N=3) contract test for all meta-learners.

    Verifies three classes of invariants:
      1. Common API contracts — return types and shapes for every public method.
      2. Structural post-fit invariants — shared-reference dicts, attribute presence.
      3. Optimisation correctness — control models trained once and shared.

    Covers: BaseTLearner, BaseXLearner, BaseSLearner, BaseDRLearner, BaseRLearner.

    Shared return-type contracts (regression learners below):
      - ``fit(...)`` → ``self`` (sklearn convention; enables method chaining)
      - ``predict(...)`` → ``np.ndarray`` of shape ``(n_samples, n_treatment_groups)``
      - ``predict(..., return_components=True)`` → ``tuple`` of length 3 ``(te, comp_a, comp_b)``
        (not implemented for R-learner; its ``predict`` only returns CATE).
      - ``fit_predict(..., return_ci=False)`` → CATE ``np.ndarray`` only (not a tuple)
      - ``fit_predict(..., return_ci=True)`` → ``tuple`` ``(te, lb, ub)`` of three ndarrays
      - ``estimate_ate(...)`` → ``tuple`` ``(ate, lb, ub)`` with each vector of shape
        ``(n_treatment_groups,)`` for all meta-learners.
    """
    np.random.seed(RANDOM_SEED)
    n, p, n_groups = 600, 5, 3
    X = np.random.randn(n, p)
    # Three treatment groups (1, 2, 3) plus control (0), ~150 obs each.
    treatment = np.tile([0, 1, 2, 3], n // 4)
    tau = np.where(
        treatment == 1,
        1.0,
        np.where(treatment == 2, 2.0, np.where(treatment == 3, 3.0, 0.0)),
    )
    y = X[:, 0] + tau + 0.1 * np.random.randn(n)
    # Flat propensity scores for learners that require them (X, R).
    p_scores = {g: np.full(n, 1.0 / (n_groups + 1)) for g in [1, 2, 3]}

    # ── Shared assertion helpers ───────────────────────────────────────────────

    def _assert_fit_attrs(lrn, name):
        """t_groups must be a sorted ndarray; _classes must map each group to 0..N-1."""
        assert hasattr(lrn, "t_groups"), f"{name}: missing t_groups after fit"
        assert isinstance(lrn.t_groups, np.ndarray), f"{name}: t_groups must be ndarray"
        assert lrn.t_groups.shape == (
            n_groups,
        ), f"{name}: t_groups shape {lrn.t_groups.shape}"
        np.testing.assert_array_equal(
            lrn.t_groups,
            np.sort(lrn.t_groups),
            err_msg=f"{name}: t_groups must be sorted",
        )
        assert hasattr(lrn, "_classes") and isinstance(lrn._classes, dict)
        assert set(lrn._classes.keys()) == set(lrn.t_groups)
        assert set(lrn._classes.values()) == set(range(n_groups))

    def _assert_te(te, name, method):
        """te must be ndarray (n, n_groups) of finite values."""
        assert isinstance(te, np.ndarray), f"{name}.{method}: te must be ndarray"
        assert te.shape == (n, n_groups), f"{name}.{method}: te.shape={te.shape}"
        assert np.all(np.isfinite(te)), f"{name}.{method}: te has non-finite values"

    def _assert_components(yhat_cs, yhat_ts, t_groups, name):
        """yhat_cs and yhat_ts must be dicts of finite (n,) arrays covering all groups."""
        for label, d in [("yhat_cs", yhat_cs), ("yhat_ts", yhat_ts)]:
            assert isinstance(d, dict), f"{name}: {label} must be dict, got {type(d)}"
            assert set(d.keys()) == set(t_groups), f"{name}: {label} keys != t_groups"
            for g in t_groups:
                assert isinstance(d[g], np.ndarray) and d[g].shape == (n,)
                assert np.all(np.isfinite(d[g])), f"{name}: {label}[{g}] has non-finite"

    def _assert_ate(result, name):
        """estimate_ate must return (ate, lb, ub) — finite ndarrays of shape (n_groups,), lb<=ub."""
        assert (
            isinstance(result, tuple) and len(result) == 3
        ), f"{name}.estimate_ate: expected 3-tuple, got {type(result)}"
        ate, lb, ub = result
        for arr, label in [(ate, "ate"), (lb, "lb"), (ub, "ub")]:
            assert isinstance(
                arr, np.ndarray
            ), f"{name}.estimate_ate {label} must be ndarray"
            assert arr.shape == (
                n_groups,
            ), f"{name}.estimate_ate {label}.shape={arr.shape}"
            assert np.all(
                np.isfinite(arr)
            ), f"{name}.estimate_ate {label} has non-finite"
        assert np.all(lb <= ub), f"{name}.estimate_ate: lb > ub"

    def _assert_ci_triple(result, name, method):
        """fit_predict(return_ci=True) must return (te, lb, ub), each (n, n_groups)."""
        assert isinstance(result, tuple) and len(result) == 3
        for arr, label in zip(result, ["te", "lb", "ub"]):
            _assert_te(arr, name, f"{method}[{label}]")

    def _assert_shared_ref_dict(d, single_obj, keys, name, attr):
        """Every value in d must be the same Python object as single_obj."""
        assert isinstance(d, dict), f"{name}: {attr} must be dict"
        assert set(d.keys()) == set(keys), f"{name}: {attr} keys mismatch"
        assert all(
            d[g] is single_obj for g in keys
        ), f"{name}: all {attr} values must be shared refs to the single fitted model"

    def _assert_fit_returns_self(result, learner, name):
        """fit() must return self (sklearn convention enabling method chaining)."""
        assert result is learner, f"{name}.fit(): expected self, got {type(result)}"

    def _assert_plain_fit_predict(result, name):
        """fit_predict(return_ci=False) must return a single ndarray (CATE), not a tuple."""
        assert isinstance(
            result, np.ndarray
        ), f"{name}.fit_predict(return_ci=False): expected ndarray, got {type(result)}"

    # ── T-Learner ─────────────────────────────────────────────────────────────
    name = "BaseTLearner"
    tl = BaseTLearner(learner=LinearRegression())
    _assert_fit_returns_self(tl.fit(X=X, treatment=treatment, y=y), tl, name)

    _assert_fit_attrs(tl, name)
    assert hasattr(tl, "model_c"), f"{name}: missing model_c"
    _assert_shared_ref_dict(tl.models_c, tl.model_c, tl.t_groups, name, "models_c")
    assert hasattr(tl, "models_t") and isinstance(tl.models_t, dict)
    assert set(tl.models_t.keys()) == set(tl.t_groups)
    # Treatment models must be distinct objects (trained on different per-group data).
    assert all(
        tl.models_t[g1] is not tl.models_t[g2]
        for g1, g2 in zip(tl.t_groups[:-1], tl.t_groups[1:])
    ), f"{name}: models_t must be distinct objects per group"

    te = tl.predict(X=X)
    _assert_te(te, name, "predict()")

    out_pc = tl.predict(X=X, return_components=True)
    assert (
        isinstance(out_pc, tuple) and len(out_pc) == 3
    ), f"{name}.predict(return_components=True) must return (te, yhat_cs, yhat_ts)"
    te2, yhat_cs, yhat_ts = out_pc
    np.testing.assert_array_equal(te, te2, err_msg=f"{name}: predict inconsistency")
    _assert_components(yhat_cs, yhat_ts, tl.t_groups, name)
    assert all(
        yhat_cs[g] is yhat_cs[tl.t_groups[0]] for g in tl.t_groups
    ), f"{name}: yhat_cs values must share the same underlying array"

    fp_plain = tl.fit_predict(X=X, treatment=treatment, y=y)
    _assert_plain_fit_predict(fp_plain, name)
    _assert_te(fp_plain, name, "fit_predict()")
    _assert_ci_triple(
        tl.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            return_ci=True,
            n_bootstraps=5,
            bootstrap_size=150,
        ),
        name,
        "fit_predict",
    )
    _assert_ate(tl.estimate_ate(X=X, treatment=treatment, y=y), name)
    _assert_ate(tl.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True), name)

    # ── X-Learner ─────────────────────────────────────────────────────────────
    name = "BaseXLearner"
    xl = BaseXLearner(learner=LinearRegression())
    _assert_fit_returns_self(
        xl.fit(X=X, treatment=treatment, y=y, p=p_scores), xl, name
    )

    _assert_fit_attrs(xl, name)
    assert hasattr(xl, "model_mu_c"), f"{name}: missing model_mu_c"
    _assert_shared_ref_dict(
        xl.models_mu_c, xl.model_mu_c, xl.t_groups, name, "models_mu_c"
    )
    assert (
        hasattr(xl, "var_c") and np.isscalar(xl.var_c) and np.isfinite(xl.var_c)
    ), f"{name}: var_c must be a finite scalar"
    assert hasattr(xl, "vars_c") and isinstance(xl.vars_c, dict)
    assert all(
        xl.vars_c[g] == xl.var_c for g in xl.t_groups
    ), f"{name}: vars_c values must all equal var_c"
    for attr in ("models_mu_t", "models_tau_c", "models_tau_t", "vars_t"):
        assert hasattr(xl, attr) and isinstance(
            getattr(xl, attr), dict
        ), f"{name}: missing {attr}"
        assert set(getattr(xl, attr).keys()) == set(
            xl.t_groups
        ), f"{name}: {attr} keys mismatch"

    te = xl.predict(X=X, p=p_scores)
    _assert_te(te, name, "predict()")

    out_pc = xl.predict(X=X, p=p_scores, return_components=True)
    assert (
        isinstance(out_pc, tuple) and len(out_pc) == 3
    ), f"{name}.predict(return_components=True) must return (te, dhat_cs, dhat_ts)"
    te2, dhat_cs, dhat_ts = out_pc
    np.testing.assert_array_equal(te, te2, err_msg=f"{name}: predict inconsistency")
    for label, d in [("dhat_cs", dhat_cs), ("dhat_ts", dhat_ts)]:
        assert isinstance(d, dict) and set(d.keys()) == set(
            xl.t_groups
        ), f"{name}: {label} mismatch"

    fp_plain_x = xl.fit_predict(X=X, treatment=treatment, y=y, p=p_scores)
    _assert_plain_fit_predict(fp_plain_x, name)
    _assert_te(fp_plain_x, name, "fit_predict()")
    _assert_ci_triple(
        xl.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            p=p_scores,
            return_ci=True,
            n_bootstraps=5,
            bootstrap_size=150,
        ),
        name,
        "fit_predict",
    )
    _assert_ate(xl.estimate_ate(X=X, treatment=treatment, y=y, p=p_scores), name)
    _assert_ate(
        xl.estimate_ate(X=X, treatment=treatment, y=y, p=p_scores, pretrain=True), name
    )

    # ── S-Learner ─────────────────────────────────────────────────────────────
    name = "BaseSLearner"
    sl = BaseSLearner(learner=LinearRegression())
    _assert_fit_returns_self(sl.fit(X=X, treatment=treatment, y=y), sl, name)

    _assert_fit_attrs(sl, name)
    assert hasattr(sl, "models") and isinstance(
        sl.models, dict
    ), f"{name}: missing models dict"
    assert set(sl.models.keys()) == set(sl.t_groups)
    # Each group's model is trained on different data so must be a distinct object.
    assert all(
        sl.models[g1] is not sl.models[g2]
        for g1, g2 in zip(sl.t_groups[:-1], sl.t_groups[1:])
    ), f"{name}: models must be distinct per group"

    te = sl.predict(X=X)
    _assert_te(te, name, "predict()")

    out_pc = sl.predict(X=X, return_components=True)
    assert isinstance(out_pc, tuple) and len(out_pc) == 3
    te2, yhat_cs, yhat_ts = out_pc
    np.testing.assert_array_equal(te, te2, err_msg=f"{name}: predict inconsistency")
    _assert_components(yhat_cs, yhat_ts, sl.t_groups, name)

    fp_plain_s = sl.fit_predict(X=X, treatment=treatment, y=y)
    _assert_plain_fit_predict(fp_plain_s, name)
    _assert_te(fp_plain_s, name, "fit_predict()")
    _assert_ci_triple(
        sl.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            return_ci=True,
            n_bootstraps=5,
            bootstrap_size=150,
        ),
        name,
        "fit_predict",
    )

    _assert_ate(sl.estimate_ate(X=X, treatment=treatment, y=y), name)
    _assert_ate(
        sl.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True),
        name,
    )

    # ── DR-Learner ────────────────────────────────────────────────────────────
    name = "BaseDRLearner"
    dr = BaseDRLearner(
        learner=LinearRegression(), treatment_effect_learner=LinearRegression()
    )
    _assert_fit_returns_self(dr.fit(X=X, treatment=treatment, y=y), dr, name)

    _assert_fit_attrs(dr, name)
    # models_mu_c: list of 3 fold models (fold-specific, NOT per-group).
    assert hasattr(dr, "models_mu_c") and isinstance(
        dr.models_mu_c, list
    ), f"{name}: models_mu_c must be a list"
    assert len(dr.models_mu_c) == 3, f"{name}: models_mu_c must have 3 fold models"
    # Per-group outcome and effect models: each a list of 3 fold models.
    for attr in ("models_mu_t", "models_tau"):
        assert hasattr(dr, attr) and isinstance(getattr(dr, attr), dict)
        assert set(getattr(dr, attr).keys()) == set(dr.t_groups)
        for g in dr.t_groups:
            val = getattr(dr, attr)[g]
            assert (
                isinstance(val, list) and len(val) == 3
            ), f"{name}: {attr}[{g}] must be list of 3 fold models"

    te = dr.predict(X=X)
    _assert_te(te, name, "predict()")

    out_pc = dr.predict(X=X, return_components=True)
    assert isinstance(out_pc, tuple) and len(out_pc) == 3
    te2, yhat_cs, yhat_ts = out_pc
    np.testing.assert_array_equal(te, te2, err_msg=f"{name}: predict inconsistency")
    _assert_components(yhat_cs, yhat_ts, dr.t_groups, name)
    # yhat_cs must be a shared-reference dict (one fold-averaged control prediction).
    assert all(
        yhat_cs[g] is yhat_cs[dr.t_groups[0]] for g in dr.t_groups
    ), f"{name}: yhat_cs values must share the same underlying array"

    fp_plain_dr = dr.fit_predict(X=X, treatment=treatment, y=y)
    _assert_plain_fit_predict(fp_plain_dr, name)
    _assert_te(fp_plain_dr, name, "fit_predict()")
    _assert_ci_triple(
        dr.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            return_ci=True,
            n_bootstraps=5,
            bootstrap_size=150,
        ),
        name,
        "fit_predict",
    )
    _assert_ate(dr.estimate_ate(X=X, treatment=treatment, y=y), name)
    _assert_ate(dr.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True), name)

    # ── R-Learner ─────────────────────────────────────────────────────────────
    name = "BaseRLearner"
    rl = BaseRLearner(
        learner=LinearRegression(),
        effect_learner=LinearRegression(),
        cv_n_jobs=1,
    )
    _assert_fit_returns_self(
        rl.fit(X=X, treatment=treatment, y=y, p=p_scores, verbose=False), rl, name
    )

    _assert_fit_attrs(rl, name)
    # R-learner: single shared outcome model fitted once via cross-validation.
    assert hasattr(rl, "model_mu"), f"{name}: missing model_mu"
    assert hasattr(rl, "models_tau") and isinstance(rl.models_tau, dict)
    assert set(rl.models_tau.keys()) == set(rl.t_groups)
    assert all(
        rl.models_tau[g1] is not rl.models_tau[g2]
        for g1, g2 in zip(rl.t_groups[:-1], rl.t_groups[1:])
    ), f"{name}: models_tau must be distinct per group"
    for attr in ("vars_c", "vars_t"):
        assert hasattr(rl, attr) and isinstance(getattr(rl, attr), dict)
        assert set(getattr(rl, attr).keys()) == set(rl.t_groups)

    # R-learner: predict(return_components=True) returns
    # (te, yhat, propensity) where yhat and propensity are
    # the nuisance components used by the R-learner.
    te = rl.predict(X=X, p=p_scores)
    _assert_te(te, name, "predict()")

    out_pc = rl.predict(X=X, p=p_scores, return_components=True)
    assert isinstance(out_pc, tuple) and len(out_pc) == 3

    te2, yhat, p = out_pc

    np.testing.assert_array_equal(
        te,
        te2,
        err_msg=f"{name}: predict inconsistency",
    )

    assert isinstance(yhat, np.ndarray)
    assert yhat.shape == (n,)
    assert np.all(np.isfinite(yhat))

    assert isinstance(p, dict)
    assert set(p.keys()) == set(rl.t_groups)

    for g in rl.t_groups:
        assert isinstance(p[g], np.ndarray)
        assert p[g].shape == (n,)
        assert np.all(np.isfinite(p[g]))

    fp_plain_r = rl.fit_predict(
        X=X,
        treatment=treatment,
        y=y,
        p=p_scores,
        verbose=False,
    )

    _assert_plain_fit_predict(fp_plain_r, name)
    _assert_te(fp_plain_r, name, "fit_predict()")

    fp_components = rl.fit_predict(
        X=X,
        treatment=treatment,
        y=y,
        p=p_scores,
        return_components=True,
        verbose=False,
    )

    assert isinstance(fp_components, tuple)
    assert len(fp_components) == 3

    te_fp, yhat_fp, p_fp = fp_components

    _assert_te(te_fp, name, "fit_predict(return_components=True)")

    assert isinstance(yhat_fp, np.ndarray)
    assert yhat_fp.shape == (n,)
    assert np.all(np.isfinite(yhat_fp))

    assert isinstance(p_fp, dict)
    assert set(p_fp.keys()) == set(rl.t_groups)

    for g in rl.t_groups:
        assert isinstance(p_fp[g], np.ndarray)
        assert p_fp[g].shape == (n,)
        assert np.all(np.isfinite(p_fp[g]))
    with pytest.raises(ValueError):
        rl.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            p=p_scores,
            return_ci=True,
            return_components=True,
            verbose=False,
        )
    _assert_ci_triple(
        rl.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            p=p_scores,
            return_ci=True,
            n_bootstraps=5,
            bootstrap_size=150,
            verbose=False,
        ),
        name,
        "fit_predict",
    )
    _assert_ate(rl.estimate_ate(X=X, treatment=treatment, y=y, p=p_scores), name)
    _assert_ate(
        rl.estimate_ate(X=X, treatment=treatment, y=y, p=p_scores, pretrain=True), name
    )


def test_BaseTClassifier_predict_return_ci(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, x_names = generate_classification_data()
    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    X = df[x_names].values
    treatment = df["treatment_group_key"].values
    y = df[CONVERSION].values

    learner = BaseTClassifier(learner=LogisticRegression(), control_name=0)

    # Test 1: return_ci=True returns (te, lb, ub)
    learner.fit(
        X=X,
        treatment=treatment,
        y=y,
        store_bootstraps=True,
        n_bootstraps=50,
        bootstrap_size=500,
        random_state=RANDOM_SEED,
    )
    tau, lb, ub = learner.predict(X, return_ci=True)
    assert tau.shape == (X.shape[0], len(learner.t_groups))
    assert lb.shape == tau.shape
    assert ub.shape == tau.shape
    assert (lb <= ub).all()

    # Test 2: ValueError without store_bootstraps
    learner2 = BaseTClassifier(learner=LogisticRegression(), control_name=0)
    learner2.fit(X=X, treatment=treatment, y=y)
    with pytest.raises(ValueError):
        learner2.predict(X, return_ci=True)

    # Test 3: return_ci + return_components raises ValueError
    with pytest.raises(ValueError):
        learner.predict(X, return_ci=True, return_components=True)

    # Test 4: old API unchanged
    tau_plain = learner.predict(X)
    assert tau_plain.shape == (X.shape[0], len(learner.t_groups))


# =============================================================================
# sklearn compliance tests — issue #911
# =============================================================================

# Fixed-seed data (independent of conftest fixtures so tests are self-contained)
_RNG = np.random.RandomState(42)
_N = 400
_X = _RNG.randn(_N, 5)
_TREATMENT = _RNG.choice([0, 1], _N)
_Y_CONT = _X[:, 0] + _TREATMENT * 0.5 + _RNG.randn(_N) * 0.1
_Y_BIN = (_Y_CONT > 0).astype(int)
_DT_REG = DecisionTreeRegressor(random_state=0, max_depth=3)
_DT_CLF = DecisionTreeClassifier(random_state=0, max_depth=3)


def _sklearn_fit(learner, y=None):
    """Fit with the right outcome type; returns whatever fit() returns."""
    if y is None:
        y = _Y_BIN if "Classifier" in type(learner).__name__ else _Y_CONT
    return learner.fit(X=_X, treatment=_TREATMENT, y=y)


def _sklearn_predict(learner, **kw):
    """Call predict(), omitting verbose for R-learners which don't accept it."""
    from causalml.inference.meta.rlearner import BaseRLearner

    if isinstance(learner, BaseRLearner):
        return learner.predict(_X, **kw)
    return learner.predict(_X, verbose=False, **kw)


def _params_repr_equal(p1, p2):
    """Compare get_params() dicts via repr() — safe for numpy arrays and estimators."""
    if p1.keys() != p2.keys():
        return False
    return all(repr(p1[k]) == repr(p2[k]) for k in p1)


_REGRESSOR_CONFIGS = [
    (BaseSRegressor, {"learner": _DT_REG}),
    (BaseTRegressor, {"learner": _DT_REG}),
    (BaseXRegressor, {"learner": _DT_REG}),
    (BaseDRRegressor, {"learner": _DT_REG}),
    (BaseRRegressor, {"learner": _DT_REG}),
    (XGBTRegressor, {"n_estimators": 5}),
    (MLPTRegressor, {"hidden_layer_sizes": (5, 5)}),
    (XGBDRRegressor, {"n_estimators": 5}),
]

_CLASSIFIER_CONFIGS = [
    (BaseSClassifier, {"learner": _DT_CLF}),
    (BaseTClassifier, {"learner": _DT_CLF}),
    (BaseXClassifier, {"outcome_learner": _DT_CLF, "effect_learner": _DT_REG}),
    (XGBTClassifier, {"xgb_kwargs": {"n_estimators": 5}}),
    (XGBRClassifier, {"outcome_xgb_kwargs": {"n_estimators": 5}}),
]


@pytest.mark.parametrize("Cls,kwargs", _REGRESSOR_CONFIGS)
def test_clone_get_params_regressor(Cls, kwargs):
    """clone() / get_params() round-trip — all regressors."""
    m = Cls(**kwargs)
    params = m.get_params()
    assert isinstance(params, dict)
    m2 = clone(m)
    assert type(m2) is type(m)
    assert _params_repr_equal(
        m2.get_params(), params
    ), f"{Cls.__name__}: clone params mismatch"
    assert not hasattr(m2, "t_groups"), "clone() must return an unfitted estimator"


@pytest.mark.parametrize("Cls,kwargs", _CLASSIFIER_CONFIGS)
def test_clone_get_params_classifier(Cls, kwargs):
    """clone() / get_params() round-trip — all classifiers (botched-merge check)."""
    m = Cls(**kwargs)
    params = m.get_params()
    assert isinstance(params, dict)
    m2 = clone(m)
    assert type(m2) is type(m)
    assert _params_repr_equal(m2.get_params(), params)
    assert not hasattr(m2, "t_groups")


@pytest.mark.parametrize("Cls,kwargs", _REGRESSOR_CONFIGS)
def test_fit_returns_self_regressor(Cls, kwargs):
    """fit() returns self for all regressors (Pipeline / GridSearchCV requirement)."""
    m = Cls(**kwargs)
    assert _sklearn_fit(m) is m, f"{Cls.__name__}.fit() must return self"


@pytest.mark.parametrize("Cls,kwargs", _CLASSIFIER_CONFIGS)
def test_fit_returns_self_classifier(Cls, kwargs):
    """fit() returns self for all classifiers."""
    m = Cls(**kwargs)
    assert _sklearn_fit(m) is m, f"{Cls.__name__}.fit() must return self"


@pytest.mark.parametrize(
    "Cls,kwargs",
    [
        (BaseSRegressor, {"learner": _DT_REG}),
        (BaseSClassifier, {"learner": _DT_CLF}),
        (BaseTRegressor, {"learner": _DT_REG}),
        (BaseTClassifier, {"learner": _DT_CLF}),
        (BaseXRegressor, {"learner": _DT_REG}),
        (BaseXClassifier, {"outcome_learner": _DT_CLF, "effect_learner": _DT_REG}),
        (BaseDRRegressor, {"learner": _DT_REG}),
        (BaseDRClassifier, {"learner": _DT_CLF, "treatment_effect_learner": _DT_REG}),
    ],
)
def test_fit_predict_verbose(Cls, kwargs, caplog):
    """fit_predict() logs the error metrics by default but not with verbose=False."""
    y = _Y_BIN if "Classifier" in Cls.__name__ else _Y_CONT
    data = dict(X=_X, treatment=_TREATMENT, y=y, p=np.full(_N, 0.5))
    learner = Cls(**kwargs)
    with caplog.at_level("INFO", logger="causalml"):
        learner.fit_predict(**data, verbose=False)
        assert "Error metrics" not in caplog.text
        learner.fit_predict(**data)
        assert "Error metrics" in caplog.text


def test_xgb_rregressor_clone_no_kwargs():
    """XGBRRegressor() (no extra kwargs) clones cleanly; xgb_kwargs stored verbatim."""
    r = XGBRRegressor()
    params = r.get_params()
    assert "xgb_kwargs" in params and params["xgb_kwargs"] is None
    r2 = clone(r)
    assert r2.xgb_kwargs is None
    assert _params_repr_equal(r2.get_params(), r.get_params())


def test_xgb_rregressor_clone_with_kwargs():
    """XGBRRegressor(xgb_kwargs={...}) round-trips through clone / get_params."""
    r = XGBRRegressor(xgb_kwargs={"max_depth": 3, "learning_rate": 0.05})
    assert r.get_params()["xgb_kwargs"] == {"max_depth": 3, "learning_rate": 0.05}
    r2 = clone(r)
    assert r2.xgb_kwargs == {"max_depth": 3, "learning_rate": 0.05}
    assert _params_repr_equal(r2.get_params(), r.get_params())


def test_xgb_tregressor_forwards_kwargs_to_clones():
    learner = XGBTRegressor(n_estimators=5).set_params(max_depth=2)
    assert repr(learner) == "XGBTRegressor(max_depth=2, n_estimators=5)"

    learner.fit(
        X=_X,
        treatment=_TREATMENT,
        y=_Y_CONT,
        store_bootstraps=True,
        n_bootstraps=2,
        bootstrap_size=100,
    )
    for model in learner.bootstrap_models_:
        assert model.model_c.n_estimators == 5
        assert model.model_c.max_depth == 2


def test_tlearner_keeps_stored_bootstraps_after_bootstrap_ate():
    data = dict(X=_X, treatment=_TREATMENT, y=_Y_CONT)
    learner = BaseTRegressor(LinearRegression(), random_state=RANDOM_SEED)
    learner.fit(**data, store_bootstraps=True, n_bootstraps=5, bootstrap_size=100)
    before = learner.predict(_X, return_ci=True)

    learner.estimate_ate(
        **data, pretrain=True, bootstrap_ci=True, n_bootstraps=2, bootstrap_size=100
    )

    np.testing.assert_allclose(learner.predict(_X, return_ci=True), before)


def test_XGBTClassifier(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, x_names = generate_classification_data()
    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    uplift_model = XGBTClassifier(xgb_kwargs={"n_estimators": 50})
    uplift_model.fit(
        X=df_train[x_names].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
    )

    # The outcome models are XGBClassifiers built in fit(), with xgb_kwargs forwarded.
    assert isinstance(uplift_model.model_c, XGBClassifier)
    assert uplift_model.model_c.n_estimators == 50
    for g in uplift_model.t_groups:
        assert isinstance(uplift_model.models_t[g], XGBClassifier)

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values, treatment=df_test["treatment_group_key"].values
    )

    auuc_metrics = pd.DataFrame(
        {
            "tau_pred": tau_pred.flatten(),
            "W": df_test["treatment_group_key"].values,
            CONVERSION: df_test[CONVERSION].values,
            "treatment_effect_col": df_test["treatment_effect"].values,
        }
    )
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="W",
        treatment_effect_col="treatment_effect_col",
        normalize=True,
    )
    assert auuc["tau_pred"] > 0.5


def test_XGBRClassifier(generate_classification_data):
    np.random.seed(RANDOM_SEED)

    df, x_names = generate_classification_data()
    df["treatment_group_key"] = np.where(
        df["treatment_group_key"] == CONTROL_NAME, 0, 1
    )

    propensity_model = LogisticRegression()
    propensity_model.fit(X=df[x_names].values, y=df["treatment_group_key"].values)
    df["propensity_score"] = propensity_model.predict_proba(df[x_names].values)[:, 1]

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    uplift_model = XGBRClassifier(
        outcome_xgb_kwargs={"n_estimators": 50},
        effect_xgb_kwargs={"n_estimators": 50},
    )
    uplift_model.fit(
        X=df_train[x_names].values,
        p=df_train["propensity_score"].values,
        treatment=df_train["treatment_group_key"].values,
        y=df_train[CONVERSION].values,
    )

    # Outcome model is an XGBClassifier, effect model an XGBRegressor; kwargs forwarded.
    assert isinstance(uplift_model.model_mu, XGBClassifier)
    assert isinstance(uplift_model.model_tau, XGBRegressor)
    assert uplift_model.model_mu.n_estimators == 50
    assert uplift_model.model_tau.n_estimators == 50

    tau_pred = uplift_model.predict(
        X=df_test[x_names].values, p=df_test["propensity_score"].values
    )

    auuc_metrics = pd.DataFrame(
        {
            "tau_pred": tau_pred.flatten(),
            "W": df_test["treatment_group_key"].values,
            CONVERSION: df_test[CONVERSION].values,
            "treatment_effect_col": df_test["treatment_effect"].values,
        }
    )
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="W",
        treatment_effect_col="treatment_effect_col",
        normalize=True,
    )
    assert auuc["tau_pred"] > 0.5


def test_xgbt_classifier_clone():
    """XGBTClassifier round-trips through clone() / get_params() (unfitted)."""
    m = XGBTClassifier(xgb_kwargs={"max_depth": 3, "n_estimators": 5})
    assert m.get_params()["xgb_kwargs"] == {"max_depth": 3, "n_estimators": 5}
    m2 = clone(m)
    assert type(m2) is XGBTClassifier
    assert m2.xgb_kwargs == {"max_depth": 3, "n_estimators": 5}
    assert _params_repr_equal(m2.get_params(), m.get_params())
    assert not hasattr(m2, "t_groups")


def test_xgbr_classifier_clone():
    """XGBRClassifier round-trips through clone() / get_params() (unfitted)."""
    m = XGBRClassifier(
        outcome_xgb_kwargs={"max_depth": 3},
        effect_xgb_kwargs={"n_estimators": 5},
    )
    params = m.get_params()
    assert params["outcome_xgb_kwargs"] == {"max_depth": 3}
    assert params["effect_xgb_kwargs"] == {"n_estimators": 5}
    m2 = clone(m)
    assert type(m2) is XGBRClassifier
    assert m2.outcome_xgb_kwargs == {"max_depth": 3}
    assert m2.effect_xgb_kwargs == {"n_estimators": 5}
    assert _params_repr_equal(m2.get_params(), m.get_params())
    assert not hasattr(m2, "t_groups")


def test_xgb_rregressor_fit_predict_return_ci():
    """XGBRRegressor.fit_predict(return_ci=True) exercises clone(self) in bootstrap.

    Before the BaseEstimator refactor, clone(self, safe=False) silently deepcopied
    a fitted model on every bootstrap iteration.
    """
    r = XGBRRegressor(effect_learner_n_estimators=20, random_state=0)
    te, lo, hi = r.fit_predict(
        X=_X,
        treatment=_TREATMENT,
        y=_Y_CONT,
        return_ci=True,
        n_bootstraps=5,
        bootstrap_size=200,
    )
    assert te.shape == lo.shape == hi.shape == (_N, 1)
    assert np.all(lo <= hi), "CI lower bound must be <= upper bound"


@pytest.mark.parametrize(
    "Cls,kwargs",
    [
        (BaseSRegressor, {"learner": _DT_REG}),
        (BaseTRegressor, {"learner": _DT_REG}),
        (BaseXRegressor, {"learner": _DT_REG}),
    ],
)
def test_bit_identical_predict(Cls, kwargs):
    """Two independently fitted clones produce identical predictions (deterministic learners)."""
    m1 = Cls(**kwargs)
    _sklearn_fit(m1)
    te1 = _sklearn_predict(m1)
    m2 = clone(m1)
    _sklearn_fit(m2)
    te2 = _sklearn_predict(m2)
    np.testing.assert_array_equal(
        te1,
        te2,
        err_msg=f"{Cls.__name__}: predict not bit-identical across clone+refit",
    )


@pytest.mark.parametrize(
    "Cls,kwargs",
    [(BaseDRRegressor, {"learner": _DT_REG}), (BaseRRegressor, {"learner": _DT_REG})],
)
def test_finite_predict_stochastic(Cls, kwargs):
    """DR and R learners (internal shuffle-splits) produce finite predictions."""
    m1 = Cls(**kwargs)
    _sklearn_fit(m1)
    te1 = _sklearn_predict(m1)
    m2 = clone(m1)
    _sklearn_fit(m2)
    te2 = _sklearn_predict(m2)
    assert te1.shape == te2.shape
    assert np.isfinite(te1).all() and np.isfinite(te2).all()


def test_bit_identical_estimate_ate_s():
    """S-learner estimate_ate() CI triple is bit-identical across clone+refit."""
    m1 = BaseSRegressor(learner=_DT_REG)
    ate1, lb1, ub1 = m1.estimate_ate(X=_X, treatment=_TREATMENT, y=_Y_CONT)
    m2 = clone(m1)
    ate2, lb2, ub2 = m2.estimate_ate(X=_X, treatment=_TREATMENT, y=_Y_CONT)
    np.testing.assert_array_equal(ate1, ate2)
    np.testing.assert_array_equal(lb1, lb2)
    np.testing.assert_array_equal(ub1, ub2)


def test_r_learner_estimate_ate_pretrain_without_treatment():
    y, X, treatment, _, _, _ = synthetic_data(mode=1, n=N_SAMPLE, p=8, sigma=0.1)

    learner = BaseRRegressor(learner=LinearRegression())
    learner.fit(X, y=y, treatment=treatment)

    with pytest.raises(
        ValueError,
        match="treatment must be provided when pretrain=True",
    ):
        learner.estimate_ate(X=X, pretrain=True)


def test_t_regressor_return_ci_bit_identical():
    """TLearner stored bootstrap ensemble is reproducible with fixed random_state."""
    kw = dict(store_bootstraps=True, n_bootstraps=10, random_state=7)
    m1 = BaseTRegressor(learner=_DT_REG)
    m1.fit(X=_X, treatment=_TREATMENT, y=_Y_CONT, **kw)
    te1, lo1, hi1 = m1.predict(_X, return_ci=True, verbose=False)
    m2 = BaseTRegressor(learner=_DT_REG)
    m2.fit(X=_X, treatment=_TREATMENT, y=_Y_CONT, **kw)
    te2, lo2, hi2 = m2.predict(_X, return_ci=True, verbose=False)
    np.testing.assert_array_equal(te1, te2)
    np.testing.assert_array_equal(lo1, lo2)
    np.testing.assert_array_equal(hi1, hi2)


def test_t_classifier_clone_fit_predict():
    """BaseTClassifier clone round-trip and fit/predict smoke test."""
    m = BaseTClassifier(learner=_DT_CLF)
    m2 = clone(m)
    assert _params_repr_equal(m2.get_params(), m.get_params())
    _sklearn_fit(m2)
    assert _sklearn_predict(m2).shape == (_N, 1)


def test_x_classifier_verbatim_store_clone():
    """BaseXClassifier stores outcome/effect learner verbatim (not pre-resolved)."""
    m = BaseXClassifier(outcome_learner=_DT_CLF, effect_learner=_DT_REG)
    params = m.get_params()
    assert params["outcome_learner"] is _DT_CLF
    assert params["control_outcome_learner"] is None  # verbatim, not resolved
    m2 = clone(m)
    assert type(m2.outcome_learner) is type(_DT_CLF)
    assert m2.outcome_learner is not _DT_CLF  # cloned copy
    assert m2.control_outcome_learner is None
    _sklearn_fit(m2)
    assert _sklearn_predict(m2).shape == (_N, 1)


def test_t_classifier_fail_fast_return_ci_and_components():
    """BaseTClassifier.predict raises before any computation when both flags set."""
    m = BaseTClassifier(learner=_DT_CLF)
    _sklearn_fit(m)
    with pytest.raises(ValueError, match="cannot both be True"):
        m.predict(_X, return_ci=True, return_components=True, verbose=False)


def test_x_learner_pretrain_before_fit_raises():
    """BaseXRegressor.estimate_ate(pretrain=True) before fit() raises ValueError."""
    with pytest.raises(ValueError):
        BaseXRegressor(learner=_DT_REG).estimate_ate(
            X=_X, treatment=_TREATMENT, y=_Y_CONT, pretrain=True
        )


def test_dr_learner_pretrain_before_fit_raises():
    """BaseDRRegressor.estimate_ate(pretrain=True) before fit() raises ValueError.

    self.propensity = {} sentinel in __init__ (consistent with BaseXLearner) ensures
    a clean ValueError rather than an AttributeError on missing t_groups.
    """
    with pytest.raises(ValueError):
        BaseDRRegressor(learner=_DT_REG).estimate_ate(
            X=_X, treatment=_TREATMENT, y=_Y_CONT, pretrain=True
        )


@pytest.mark.parametrize("estimate", ["ate", "cate"])
def test_rlearner_bootstrap_resamples_sample_weight(estimate):
    n = 80
    treatment = np.arange(n) % 2
    tau = np.where(np.arange(n) < 60, 2.0, -2.0)
    weights = np.where(tau > 0, 1.0, 9.0)
    # With m(X) = 0 and p = 0.5, the effect target is tau and the R-loss
    # weights are constant, so each refit predicts the weighted mean of tau.
    learner = BaseRLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        effect_learner=DummyRegressor(),
        n_fold=2,
        random_state=RANDOM_SEED,
        cv_n_jobs=1,
    )
    args = dict(
        X=np.zeros((n, 1)),
        treatment=treatment,
        y=(treatment - 0.5) * tau,
        p=np.full(n, 0.5),
        sample_weight=pd.Series(weights, index=np.arange(n) + n),
        n_bootstraps=10,
        bootstrap_size=60,
    )
    if estimate == "ate":
        point, lower, upper = learner.estimate_ate(**args, bootstrap_ci=True)
    else:
        point, lower, upper = learner.fit_predict(**args, return_ci=True)

    rng = np.random.RandomState(RANDOM_SEED)
    rows = rng.choice(n, size=(args["n_bootstraps"], args["bootstrap_size"]))
    draws = np.average(tau[rows], weights=weights[rows], axis=1)
    lb, ub = np.percentile(draws, [2.5, 97.5])
    np.testing.assert_allclose(point, np.average(tau, weights=weights))
    np.testing.assert_allclose(lower, lb)
    np.testing.assert_allclose(upper, ub)


def test_base_rlearner_bootstrap_reproducibility(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    np.random.seed(RANDOM_SEED)
    learner1 = BaseRRegressor(learner=LinearRegression(), random_state=42)
    ate1, lb1_ate, ub1_ate = learner1.estimate_ate(
        X, treatment=treatment, y=y, bootstrap_ci=True, n_bootstraps=5
    )
    te1, lb1_te, ub1_te = learner1.fit_predict(
        X, treatment=treatment, y=y, return_ci=True, n_bootstraps=5
    )

    np.random.rand(100)

    learner2 = BaseRRegressor(learner=LinearRegression(), random_state=42)
    ate2, lb2_ate, ub2_ate = learner2.estimate_ate(
        X, treatment=treatment, y=y, bootstrap_ci=True, n_bootstraps=5
    )
    te2, lb2_te, ub2_te = learner2.fit_predict(
        X, treatment=treatment, y=y, return_ci=True, n_bootstraps=5
    )

    learner3 = BaseRRegressor(
        learner=LinearRegression(), random_state=np.random.RandomState(42)
    )
    ate3, lb3_ate, ub3_ate = learner3.estimate_ate(
        X, treatment=treatment, y=y, bootstrap_ci=True, n_bootstraps=5
    )
    te3, lb3_te, ub3_te = learner3.fit_predict(
        X, treatment=treatment, y=y, return_ci=True, n_bootstraps=5
    )

    np.random.rand(100)

    learner4 = BaseRRegressor(
        learner=LinearRegression(), random_state=np.random.RandomState(42)
    )
    ate4, lb4_ate, ub4_ate = learner4.estimate_ate(
        X, treatment=treatment, y=y, bootstrap_ci=True, n_bootstraps=5
    )
    te4, lb4_te, ub4_te = learner4.fit_predict(
        X, treatment=treatment, y=y, return_ci=True, n_bootstraps=5
    )

    np.testing.assert_array_equal(lb1_ate, lb2_ate)
    np.testing.assert_array_equal(ub1_ate, ub2_ate)
    np.testing.assert_array_equal(lb1_te, lb2_te)
    np.testing.assert_array_equal(ub1_te, ub2_te)

    np.testing.assert_array_equal(lb3_ate, lb4_ate)
    np.testing.assert_array_equal(ub3_ate, ub4_ate)
    np.testing.assert_array_equal(lb3_te, lb4_te)
    np.testing.assert_array_equal(ub3_te, ub4_te)


@pytest.mark.parametrize(
    "make_learner, binary_outcome",
    [
        (
            lambda: BaseRClassifier(
                outcome_learner=LogisticRegression(),
                effect_learner=LinearRegression(),
                random_state=RANDOM_SEED,
            ),
            True,
        ),
        (lambda: XGBRRegressor(random_state=RANDOM_SEED), False),
    ],
    ids=["BaseRClassifier", "XGBRRegressor"],
)
def test_r_learner_cross_val_predict_respects_cv_n_jobs(make_learner, binary_outcome):
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(100, 3))
    treatment = rng.integers(0, 2, size=100)
    y = rng.integers(0, 2, size=100) if binary_outcome else rng.normal(size=100)

    model = make_learner()
    model.cv_n_jobs = 1
    with patch.object(
        rlearner, "cross_val_predict", wraps=rlearner.cross_val_predict
    ) as cross_val_predict:
        model.fit(X, treatment=treatment, y=y, p=np.full(100, 0.5), verbose=False)

    assert cross_val_predict.call_count == 1
    assert cross_val_predict.call_args.kwargs["n_jobs"] == 1


@pytest.mark.parametrize(
    "learner_cls, outcome_cls",
    [(BaseRRegressor, LinearRegression), (BaseRClassifier, LogisticRegression)],
)
def test_rlearner_copies_supplied_models_on_each_fit(learner_cls, outcome_cls):
    from causalml.propensity import ElasticNetPropensityModel

    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(120, 3))
    treatment = rng.integers(0, 2, size=len(X))
    y = rng.integers(0, 2, size=len(X))
    outcome = outcome_cls()
    effect = LinearRegression()
    propensity = ElasticNetPropensityModel()
    learner = learner_cls(
        outcome_learner=outcome,
        effect_learner=effect,
        propensity_learner=propensity,
        random_state=RANDOM_SEED,
    )

    p = np.full(len(X), 0.5)
    learner.fit(X=X, treatment=treatment, y=y, p=p)
    assert hasattr(learner.model_mu, "coef_")
    assert not hasattr(outcome, "coef_")
    assert learner.model_tau is not effect
    assert learner.model_p is not propensity

    mu, tau, prop = learner.model_mu, learner.model_tau, learner.model_p
    learner.fit(X=X, treatment=treatment, y=y, p=p)
    assert learner.model_mu is not mu
    assert learner.model_tau is not tau
    assert learner.model_p is not prop


def test_rlearner_does_not_share_propensity_model(generate_regression_data):
    y, X, treatment, _, _, _ = generate_regression_data()
    treatment = np.where(treatment == 1, np.random.choice(["a", "b"], len(y)), "c")
    a = BaseRRegressor(learner=LinearRegression(), control_name="c")
    b = BaseRRegressor(learner=LinearRegression(), control_name="c")
    a.fit(X=X, treatment=treatment, y=y)
    b.fit(X=X, treatment=treatment, y=y)

    assert a.propensity_learner is None
    assert a.model_p is not b.model_p
    assert a.propensity_model["a"] is not a.propensity_model["b"]
    assert a.propensity_model["a"] is not b.propensity_model["a"]


@pytest.mark.parametrize(
    "learner",
    [
        BaseRRegressor(learner=LinearRegression()),
        BaseRClassifier(
            outcome_learner=LogisticRegression(), effect_learner=LinearRegression()
        ),
        XGBRRegressor(),
    ],
)
def test_rlearner_propensity_is_out_of_fold(learner):
    # 1-NN memorizes the treatment in-sample, but predicts it at chance out of fold.
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(500, 3))
    treatment = rng.integers(0, 2, size=500)
    y = rng.integers(0, 2, size=500)
    learner.propensity_learner = KNeighborsClassifier(n_neighbors=1)
    learner.fit(X=X, treatment=treatment, y=y, verbose=False)

    assert abs(np.corrcoef(learner.propensity[1], treatment)[0, 1]) < 0.2


@pytest.mark.parametrize(
    "n_arms, seed",
    [
        (1, None),
        (2, 0),
        (2, "rng"),
    ],
)
def test_rlearner_nuisance_models_share_folds(n_arms, seed):
    random_state = np.random.RandomState(0) if seed == "rng" else seed
    rng = np.random.default_rng(0)
    counts = [30, 27, 25][: n_arms + 1]
    treatment = rng.permutation(np.repeat(np.arange(n_arms + 1), counts))
    X = np.arange(len(treatment)).reshape(-1, 1)
    y = rng.integers(0, 2, len(X))
    seen = {"outcome": {}, "propensity": {}}

    class Recorder(BaseEstimator):
        def __init__(self, role):
            self.role = role

        def fit(self, X, y):
            self.rows_ = tuple(X[:, 0])
            self.arm_ = treatment[X[:, 0]].max()
            self.mean_ = y.mean()
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            for row in X[:, 0]:
                seen[self.role][self.arm_, row] = self.rows_
            return np.full(len(X), self.mean_)

        def predict_proba(self, X):
            positive = self.predict(X)
            return np.column_stack((1 - positive, positive))

    learner = BaseRRegressor(
        outcome_learner=Recorder("outcome"),
        effect_learner=LinearRegression(),
        random_state=random_state,
    )
    learner.propensity_learner = Recorder("propensity")
    learner.cv_n_jobs = 1
    state = np.random.get_state()
    try:
        np.random.seed(0)
        learner.fit(X, treatment=treatment, y=y, verbose=False)
        expected_seed = np.random.RandomState(0) if seed == "rng" else 0
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=expected_seed)
        for arm in range(1, n_arms + 1):
            pair = (treatment == 0) | (treatment == arm)
            rows = np.flatnonzero(pair)
            w = treatment == arm
            yhat = np.empty(len(X))
            p = np.full(len(X), w[rows].mean())
            for train, test in cv.split(X[pair], w[pair]):
                train_rows, test_rows = rows[train], rows[test]
                expected_rows = tuple(train_rows)
                for row in test_rows:
                    assert seen["propensity"][arm, row] == expected_rows
                    assert seen["outcome"][arm, row] == expected_rows
                yhat[test_rows] = y[train_rows].mean()
                p[test_rows] = w[train_rows].mean()
            for row in np.flatnonzero(~pair):
                assert seen["propensity"][arm, row] == tuple(rows)
            np.testing.assert_array_equal(learner.propensity[arm], p)

        if n_arms == 1:
            residual = treatment - p
            expected = LinearRegression().fit(
                X, (y - yhat) / residual, sample_weight=residual**2
            )
            np.testing.assert_allclose(learner.predict(X)[:, 0], expected.predict(X))
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("ci_method", ["fit_predict", "estimate_ate"])
@pytest.mark.parametrize(
    "learner_class", [BaseXRegressor, BaseRRegressor, BaseDRRegressor]
)
def test_bootstrap_ci_keeps_the_state_of_fit(learner_class, ci_method):
    np.random.seed(RANDOM_SEED)
    y, X, treatment, _, _, _ = synthetic_data(mode=1, n=600)
    learner = learner_class(LinearRegression())
    ci_flag = {"fit_predict": "return_ci", "estimate_ate": "bootstrap_ci"}[ci_method]

    # A fit without the bootstrap, from the same random state, is the reference.
    np.random.seed(RANDOM_SEED)
    getattr(learner, ci_method)(X=X, treatment=treatment, y=y)
    expected = learner.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True)

    np.random.seed(RANDOM_SEED)
    getattr(learner, ci_method)(
        X=X,
        treatment=treatment,
        y=y,
        n_bootstraps=2,
        bootstrap_size=200,
        **{ci_flag: True},
    )
    actual = learner.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True)

    np.testing.assert_allclose(actual, expected)


def test_get_importance_permutation_accepts_any_estimator():
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(300, 3))
    treatment = rng.binomial(1, 0.5, size=300)
    tau = 2 * X[:, 0]
    y = tau * treatment
    learner = BaseTRegressor(LinearRegression()).fit(X=X, treatment=treatment, y=y)

    # LinearRegression has no feature_importances_
    kwargs = dict(X=X, tau=tau, model_tau_feature=LinearRegression())
    importance = learner.get_importance(
        method="permutation", random_state=RANDOM_SEED, **kwargs
    )[1]
    assert importance.index[0] == "Feature_000"
    assert importance.iloc[0] > 1
    np.testing.assert_allclose(importance.iloc[1:], 0, atol=1e-8)

    # method="auto" still needs them
    with pytest.raises(AssertionError, match="feature_importances_"):
        learner.get_importance(method="auto", **kwargs)


@pytest.mark.parametrize(
    "make_learner, binary_outcome",
    [
        (
            lambda: BaseRRegressor(
                learner=LinearRegression(),
                control_name="control",
                random_state=RANDOM_SEED,
            ),
            False,
        ),
        (
            lambda: BaseRClassifier(
                outcome_learner=LogisticRegression(),
                effect_learner=LinearRegression(),
                control_name="control",
                random_state=RANDOM_SEED,
            ),
            True,
        ),
        (
            lambda: XGBRRegressor(
                early_stopping=False,
                effect_learner_n_estimators=10,
                control_name="control",
                random_state=RANDOM_SEED,
                xgb_kwargs={"max_depth": 2},
            ),
            False,
        ),
    ],
    ids=["BaseRRegressor", "BaseRClassifier", "XGBRRegressor"],
)
def test_rlearner_multi_arm_outcome_cv_isolates_other_treatments(
    make_learner, binary_outcome
):
    rng = np.random.default_rng(RANDOM_SEED)
    n = 300
    X = rng.normal(size=(n, 3))
    treatment = rng.choice(["control", "a", "b"], size=n)
    p = {"a": np.full(n, 0.5), "b": np.full(n, 0.5)}

    if binary_outcome:
        y1 = rng.integers(0, 2, size=n)
        y2 = y1.copy()
        y2[treatment == "b"] = 1
    else:
        y1 = X[:, 0] + (treatment == "a").astype(float) + rng.normal(size=n)
        y2 = y1.copy()
        y2[treatment == "b"] += 50.0

    m1 = make_learner()
    ate1, lb1, ub1 = m1.estimate_ate(X=X, treatment=treatment, y=y1, p=p)
    te1, yhat1, _ = m1.predict(X, p=p, return_components=True)

    m2 = make_learner()
    ate2, lb2, ub2 = m2.estimate_ate(X=X, treatment=treatment, y=y2, p=p)
    te2 = m2.predict(X)

    np.testing.assert_allclose(ate1[0], ate2[0], atol=1e-12)
    np.testing.assert_allclose(lb1[0], lb2[0], atol=1e-12)
    np.testing.assert_allclose(ub1[0], ub2[0], atol=1e-12)
    np.testing.assert_allclose(te1[:, 0], te2[:, 0], atol=1e-12)
    assert yhat1.shape == (n,)


@pytest.mark.parametrize(
    "make_learner",
    [
        lambda: BaseXRegressor(LinearRegression()),
        lambda: BaseRRegressor(LinearRegression(), random_state=RANDOM_SEED),
        lambda: BaseDRRegressor(LinearRegression()),
        lambda: TMLELearner(LinearRegression()),
    ],
    ids=["X", "R", "DR", "TMLE"],
)
def test_meta_learners_reject_column_vector_propensity(make_learner):
    X, treatment, y, e = _confounded_data(RANDOM_SEED, n=300)
    with pytest.raises(ValueError, match="one-dimensional"):
        make_learner().estimate_ate(X=X, treatment=treatment, y=y, p=e.reshape(-1, 1))
    # The same scores as a 1-D array still work.
    make_learner().estimate_ate(X=X, treatment=treatment, y=y, p=e)
