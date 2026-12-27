from unittest.mock import Mock
import pandas as pd
import pytest
import numpy as np
from scipy.stats import norm
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from causalml.inference.iv import BaseDRIVLearner
from causalml.inference.iv.drivlearner import _initial_effect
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
        seed=1,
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
        seed=1,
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


def _heterogeneous_iv_data(reverse_on_left, n=6000):
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.choice([-1.0, 1.0], size=(n, 1))
    left = X[:, 0] < 0
    assignment = rng.integers(0, 2, size=n)
    reverse = left & reverse_on_left
    p0 = np.where(reverse, 0.8, 0.2)
    p1 = np.where(reverse, 0.2, 0.8)
    u = rng.uniform(size=n)
    treatment = (u < np.where(assignment, p1, p0)).astype(int)
    tau = np.where(left, 1.0, 3.0)
    y = X[:, 0] + tau * treatment + 2 * (u - 0.5) + rng.normal(scale=0.5, size=n)
    return X, assignment, treatment, y, (p0, p1)


def test_drivlearner_cate_with_mixed_compliance_signs():
    X, assignment, treatment, y, p = _heterogeneous_iv_data(reverse_on_left=True)
    learner = _driv_learner()
    learner.fit(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p,
        pZ=np.full(len(y), 0.5),
        seed=RANDOM_SEED,
    )

    cate = learner.predict(np.array([[-1.0], [1.0]])).ravel()
    np.testing.assert_allclose(cate, [1.0, 3.0], rtol=0, atol=0.1)


def test_initial_effect_when_signed_compliance_cancels():
    # Equal numbers of rows with compliance 0.5 and -0.5 and dr_w = 1 make
    # sum(compliance * dr_w) exactly 0.
    compliance = np.array([0.5, 0.5, -0.5, -0.5])
    dr_w = np.ones(4)
    dr_y = np.array([1.0, 2.0, -1.0, -2.0])
    assert _initial_effect(compliance, dr_y, dr_w) == pytest.approx(3.0)

    positive = np.array([0.2, 0.4, 0.6])
    dr_y, dr_w = np.array([1.0, 2.0, 4.0]), np.array([0.5, 1.0, 1.5])
    assert _initial_effect(positive, dr_y, dr_w) == pytest.approx(
        np.average(dr_y, weights=positive) / np.average(dr_w, weights=positive)
    )


def test_drivlearner_cate_unchanged_with_positive_compliance():
    X, assignment, treatment, y, p = _heterogeneous_iv_data(reverse_on_left=False)
    learner = _driv_learner()
    learner.fit(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p,
        pZ=np.full(len(y), 0.5),
        seed=RANDOM_SEED,
    )

    # Reference predictions from the ratio of weighted averages before sign clipping.
    cate = learner.predict(np.array([[-1.0], [1.0]])).ravel()
    np.testing.assert_allclose(
        cate, [0.9211636781236742, 3.0677474277628605], rtol=0, atol=1e-9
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
                X=X,
                assignment=assignment,
                treatment=treatment,
                y=y,
                p=p,
                seed=1,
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


def test_drivlearner_fit_predict_forwards_fit_arguments():
    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=LinearRegression(),
    )

    learner.fit = Mock()
    learner.predict = Mock(return_value=np.zeros((6, 1)))
    learner.t_groups = np.array([1])

    X = np.zeros((6, 2))
    assignment = np.array([0, 1, 0, 1, 0, 1])
    treatment = np.array([0, 1, 0, 1, 0, 1])
    y = np.zeros(6)
    p = (np.full(6, 0.2), np.full(6, 0.8))
    pZ = np.full(6, 0.5)

    learner.fit_predict(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p,
        pZ=pZ,
        seed=42,
        calibrate=False,
    )

    learner.fit.assert_called_once()

    args, kwargs = learner.fit.call_args

    assert len(args) == 4
    assert np.array_equal(args[0], X)
    assert np.array_equal(args[1], assignment)
    assert np.array_equal(args[2], treatment)
    assert np.array_equal(args[3], y)

    assert np.array_equal(kwargs["p"][0], p[0])
    assert np.array_equal(kwargs["p"][1], p[1])
    assert np.array_equal(kwargs["pZ"], pZ)
    assert kwargs["seed"] == 42
    assert kwargs["calibrate"] is False


def test_drivlearner_estimate_ate_forwards_pZ_to_bootstrap():
    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=LinearRegression(),
    )

    n = 6
    X = np.zeros((n, 2))
    assignment = np.array([0, 1, 0, 1, 0, 1])
    treatment = np.array([0, 1, 0, 1, 0, 1])
    y = np.arange(n, dtype=float)

    p = (np.full(n, 0.2), np.full(n, 0.8))
    pZ = np.full(n, 0.5)

    learner.t_groups = np.array([1])
    learner._classes = {1: 0}
    learner.models_mu_c = {}
    learner.models_mu_t = {}
    learner.models_tau = {}

    learner._cv_seed = None
    learner._fit_data = None

    te = np.ones((n, 1))
    yhat_cs = {1: np.zeros(n)}
    yhat_ts = {1: np.ones(n)}

    learner.fit_predict = Mock(return_value=(te, yhat_cs, yhat_ts))
    learner.bootstrap = Mock(return_value=np.ones((n, 1)))

    learner.estimate_ate(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p,
        pZ=pZ,
        bootstrap_ci=True,
        n_bootstraps=1,
        bootstrap_size=n,
    )

    assert learner.fit_predict.call_args.kwargs["pZ"] is pZ
    assert learner.bootstrap.call_args.args[5] is pZ


def test_drivlearner_estimate_ate_bootstrap_uses_default_pZ():
    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=LinearRegression(),
    )

    n = 6
    X = np.zeros((n, 2))
    assignment = np.array([0, 1, 0, 1, 0, 1])
    treatment = np.array([0, 1, 0, 1, 0, 1])
    y = np.arange(n, dtype=float)

    p = (np.full(n, 0.2), np.full(n, 0.8))
    learner.propensity_assign = np.full(n, 0.5)

    learner.t_groups = np.array([1])
    learner._classes = {1: 0}
    learner.models_mu_c = {}
    learner.models_mu_t = {}
    learner.models_tau = {}
    learner._cv_seed = None
    learner._fit_data = None

    te = np.ones((n, 1))
    yhat_cs = {1: np.zeros(n)}
    yhat_ts = {1: np.ones(n)}

    learner.fit_predict = Mock(return_value=(te, yhat_cs, yhat_ts))
    learner.bootstrap = Mock(return_value=np.ones((n, 1)))

    learner.estimate_ate(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p,
        bootstrap_ci=True,
        n_bootstraps=1,
        bootstrap_size=n,
    )

    bootstrap_pZ = learner.bootstrap.call_args.args[5]
    assert np.array_equal(bootstrap_pZ, learner.propensity_assign)


def test_drivlearner_estimate_ate_bootstrap_without_pZ():
    X, assignment, treatment, y, p = _driv_data(n=600)

    np.random.seed(RANDOM_SEED)
    learner = _driv_learner(LinearRegression())

    ate, lb, ub = learner.estimate_ate(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p,
        bootstrap_ci=True,
        n_bootstraps=2,
        bootstrap_size=600,
        seed=RANDOM_SEED,
    )

    assert ate.shape == (1,)
    assert lb.shape == (1,)
    assert ub.shape == (1,)
    assert np.isfinite(ate).all()
    assert np.isfinite(lb).all()
    assert np.isfinite(ub).all()
    assert lb[0] <= ub[0]


def test_drivlearner_accepts_zero_unassigned_propensity():
    X, assignment, treatment, y, p = _driv_data(n=600)

    p = (np.zeros(600), p[1])
    pZ = np.full(600, 0.5)

    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=LinearRegression(),
    )

    te = learner.fit_predict(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p,
        pZ=pZ,
        seed=RANDOM_SEED,
    )

    assert te.shape == (600, 1)
    assert np.isfinite(te).all()
