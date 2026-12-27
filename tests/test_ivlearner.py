import pandas as pd
import pytest
import numpy as np
from scipy.stats import norm
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from causalml.inference.iv import BaseDRIVLearner
from causalml.metrics import ape, auuc_score

from .const import RANDOM_SEED, ERROR_THRESHOLD


def test_drivlearner():
    np.random.seed(RANDOM_SEED)
    n = 4000
    p = 8
    sigma = 1.0

    X = np.random.uniform(size=n * p).reshape((n, -1))
    b = (
        np.sin(np.pi * X[:, 0] * X[:, 1])
        + 2 * (X[:, 2] - 0.5) ** 2
        + X[:, 3]
        + 0.5 * X[:, 4]
    )
    assignment = (np.random.uniform(size=n) > 0.5).astype(int)
    eta = 0.1
    e_raw = np.maximum(
        np.repeat(eta, n),
        np.minimum(np.sin(np.pi * X[:, 0] * X[:, 1]), np.repeat(1 - eta, n)),
    )
    e = e_raw.copy()
    e[assignment == 0] = 0
    tau = (X[:, 0] + X[:, 1]) / 2

    w = np.random.binomial(1, e, size=n)
    treatment = w
    y = b + (w - 0.5) * tau + sigma * np.random.normal(size=n)

    learner = BaseDRIVLearner(
        learner=XGBRegressor(), treatment_effect_learner=LinearRegression()
    )

    # check the accuracy of the ATE estimation
    ate_p, lb, ub = learner.estimate_ate(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=(np.ones(n) * 1e-6, e_raw),
    )
    assert (ate_p >= lb) and (ate_p <= ub)
    assert ape(tau.mean(), ate_p) < ERROR_THRESHOLD

    # check the accuracy of the CATE estimation with the bootstrap CI
    cate_p, _, _ = learner.fit_predict(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=(np.ones(n) * 1e-6, e_raw),
        return_ci=True,
        n_bootstraps=10,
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


def _driv_data(n=1000, p=8, sigma=1.0):
    """Compliance design with a known effect, matching `test_drivlearner`."""
    np.random.seed(RANDOM_SEED)
    X = np.random.uniform(size=n * p).reshape((n, -1))
    b = (
        np.sin(np.pi * X[:, 0] * X[:, 1])
        + 2 * (X[:, 2] - 0.5) ** 2
        + X[:, 3]
        + 0.5 * X[:, 4]
    )
    assignment = (np.random.uniform(size=n) > 0.5).astype(int)
    eta = 0.1
    e_raw = np.maximum(
        np.repeat(eta, n),
        np.minimum(np.sin(np.pi * X[:, 0] * X[:, 1]), np.repeat(1 - eta, n)),
    )
    e = e_raw.copy()
    e[assignment == 0] = 0
    tau = (X[:, 0] + X[:, 1]) / 2
    treatment = np.random.binomial(1, e, size=n)
    y = b + (treatment - 0.5) * tau + sigma * np.random.normal(size=n)
    return X, assignment, treatment, y, (np.ones(n) * 1e-6, e_raw)


def test_drivlearner_estimate_ate_pretrain():
    """`pretrain=True` estimates from the fitted models instead of refitting.

    The propensity has to be passed: the one `fit` stored is indexed by the rows it
    was fit on, and the standard error indexes `p` by the rows passed here, so
    reusing it on held-out rows would silently read the wrong values.
    """
    X, assignment, treatment, y, p = _driv_data()
    learner = BaseDRIVLearner(
        learner=XGBRegressor(), treatment_effect_learner=LinearRegression()
    )

    refit = learner.estimate_ate(
        X=X, assignment=assignment, treatment=treatment, y=y, p=p
    )
    pretrained = learner.estimate_ate(
        X=X, assignment=assignment, treatment=treatment, y=y, p=p, pretrain=True
    )

    assert all(np.allclose(a, b) for a, b in zip(refit, pretrained))

    with pytest.raises(ValueError, match="requires p"):
        learner.estimate_ate(
            X=X, assignment=assignment, treatment=treatment, y=y, pretrain=True
        )

    with pytest.raises(ValueError, match="No fitted model found"):
        BaseDRIVLearner(
            learner=XGBRegressor(), treatment_effect_learner=LinearRegression()
        ).estimate_ate(
            X=X, assignment=assignment, treatment=treatment, y=y, p=p, pretrain=True
        )


def _confounded_iv_data(seed, n=1500):
    """A true effect of 1; `u` drives both the treatment and the outcome."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    u = rng.uniform(size=n)
    assignment = rng.integers(0, 2, size=n)
    # 20% always-takers, 60% compliers, 20% never-takers
    treatment = np.where(u < 0.2, 1, np.where(u < 0.8, assignment, 0))
    y = X[:, 0] + treatment + 4 * (u - 0.5) + rng.normal(size=n)
    return X, assignment, treatment, y, (np.full(n, 0.2), np.full(n, 0.8))


def _driv_learner(learner=LinearRegression(), **kwargs):
    return BaseDRIVLearner(
        learner=learner,
        treatment_effect_learner=LinearRegression(),
        **kwargs,
    )


@pytest.mark.parametrize(
    "learner", [LinearRegression(), DecisionTreeRegressor(random_state=0)]
)
def test_drivlearner_ate_with_hidden_confounding(learner):
    estimates = []
    for seed in range(30):
        X, assignment, treatment, y, p = _confounded_iv_data(seed)
        np.random.seed(seed)
        estimates.append(
            _driv_learner(learner).estimate_ate(
                X=X, assignment=assignment, treatment=treatment, y=y, p=p
            )
        )
    ate, lb, ub = np.array(estimates)[:, :, 0].T

    assert ate.mean() == pytest.approx(1, abs=0.1)
    # the standard error matches the spread of the estimates across datasets
    se = (ub - lb) / (2 * norm.ppf(0.975))
    assert se.mean() == pytest.approx(ate.std(), rel=0.35)


@pytest.mark.parametrize("shift", [2, 10])
def test_drivlearner_ate_interval_with_biased_outcome_model(shift):
    """The outcome model predicts 0 for outcomes around `shift`."""
    estimates = []
    for seed in range(20):
        X, assignment, treatment, y, p = _confounded_iv_data(seed)
        np.random.seed(seed)
        learner = _driv_learner(DummyRegressor(strategy="constant", constant=0))
        estimates.append(
            learner.estimate_ate(
                X=X, assignment=assignment, treatment=treatment, y=y + shift, p=p
            )
        )
    ate, lb, ub = np.array(estimates)[:, :, 0].T

    se = (ub - lb) / (2 * norm.ppf(0.975))
    assert se.mean() == pytest.approx(ate.std(), rel=0.35)


def test_drivlearner_estimates_propensity_with_hidden_confounding():
    X, assignment, treatment, y, _ = _confounded_iv_data(RANDOM_SEED, n=5000)
    np.random.seed(RANDOM_SEED)
    ate, lb, ub = _driv_learner().estimate_ate(
        X=X, assignment=assignment, treatment=treatment, y=y
    )
    assert ate[0] == pytest.approx(1, abs=0.3)
    assert lb[0] < 1 < ub[0]


def test_drivlearner_ate_with_string_treatment():
    X, assignment, treatment, y, p = _confounded_iv_data(RANDOM_SEED)
    results = []
    for control_name, labels in [
        (0, treatment),
        ("c", np.array(["c", "t"])[treatment]),
    ]:
        np.random.seed(RANDOM_SEED)
        results.append(
            _driv_learner(control_name=control_name).estimate_ate(
                X=X, assignment=assignment, treatment=labels, y=y, p=p
            )
        )
    np.testing.assert_allclose(results[0], results[1])


def test_drivlearner_bootstrap_ate_interval_per_treatment():
    rng = np.random.default_rng(RANDOM_SEED)
    n = 2000
    X = rng.normal(size=(n, 2))
    assignment = rng.integers(0, 2, size=n)
    treated = (assignment == 1) & (rng.random(n) < 0.8)
    treatment = np.where(treated, rng.choice(["a", "b"], size=n), "control")
    y = X[:, 0] + (treatment == "a") + 5 * (treatment == "b") + rng.normal(size=n)
    p = tuple({"a": np.full(n, e), "b": np.full(n, e)} for e in (1e-3, 0.4))
    data = dict(
        X=X, assignment=assignment, treatment=treatment, y=y, p=p, pZ=np.full(n, 0.5)
    )

    np.random.seed(RANDOM_SEED)
    learner = _driv_learner(control_name="control")
    learner.fit(**data)
    ate, lb, ub = learner.estimate_ate(
        **data, pretrain=True, bootstrap_ci=True, n_bootstraps=20, bootstrap_size=n
    )

    # Each arm has its own interval, around its own estimate
    assert ate.shape == lb.shape == ub.shape == (2,)
    assert (lb < ate).all() and (ate < ub).all()
    assert ub[0] < lb[1]


def test_drivlearner_pretrain_interval_unchanged_by_bootstrap():
    X, assignment, treatment, y, p = _confounded_iv_data(RANDOM_SEED, n=600)
    data = dict(X=X, assignment=assignment, treatment=treatment, y=y, p=p)
    learner = _driv_learner(DecisionTreeRegressor(random_state=0))
    before = learner.estimate_ate(**data)
    learner.estimate_ate(
        **data,
        pZ=np.full(len(y), 0.5),
        pretrain=True,
        bootstrap_ci=True,
        n_bootstraps=2,
        bootstrap_size=600,
    )
    np.testing.assert_allclose(learner.estimate_ate(**data, pretrain=True), before)
