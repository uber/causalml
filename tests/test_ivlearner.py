from copy import deepcopy
from unittest.mock import Mock
import pandas as pd
import pytest
import numpy as np
from scipy.stats import norm
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from causalml.inference.iv import BaseDRIVLearner, XGBDRIVRegressor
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

    The propensities have to be passed: the ones `fit` stored are indexed by the rows
    it was fit on, and the estimate indexes them by the rows passed here, so
    reusing them on held-out rows would silently read the wrong values.
    """
    X, assignment, treatment, y, p = _driv_data()
    data = dict(X=X, assignment=assignment, treatment=treatment, y=y, p=p)
    data["pZ"] = np.full(len(y), 0.5)
    learner = BaseDRIVLearner(
        learner=XGBRegressor(), treatment_effect_learner=LinearRegression()
    )

    refit = learner.estimate_ate(**data)
    pretrained = learner.estimate_ate(**data, pretrain=True)

    assert all(np.allclose(a, b) for a, b in zip(refit, pretrained))

    for name in ("assignment", "p", "pZ"):
        with pytest.raises(ValueError, match=f"requires {name} of the rows"):
            learner.estimate_ate(**{**data, name: None}, pretrain=True)

    with pytest.raises(ValueError, match="No fitted model found"):
        BaseDRIVLearner(
            learner=XGBRegressor(), treatment_effect_learner=LinearRegression()
        ).estimate_ate(**data, pretrain=True)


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


@pytest.mark.parametrize("kind", ["supplied", "estimated", "two treatments"])
def test_drivlearner_pretrain_reordered_rows(kind):
    X, assignment, treatment, y, p = _driv_data(n=600)
    rng = np.random.default_rng(RANDOM_SEED)
    pZ = np.where(X[:, 0] < 0.5, 0.4123, 0.6123)
    order = rng.permutation(len(y))
    learner = _driv_learner(DecisionTreeRegressor(random_state=0))

    if kind == "estimated":
        X = pd.DataFrame(X)
        assignment, treatment, y = map(pd.Series, (assignment, treatment, y))
        p = pZ = None
    elif kind == "two treatments":
        treatment[(treatment == 1) & (X[:, 0] < 0.5)] = 2
        p = tuple({1: scores / 2, 2: scores / 2} for scores in p)
    learner.fit(
        X, assignment=assignment, treatment=treatment, y=y, p=p, pZ=pZ, seed=RANDOM_SEED
    )
    if kind == "estimated":
        p = (learner.propensity_0, learner.propensity_1)
        pZ = learner.propensity_assign

    def estimate(indices):
        def take(values):
            return values.iloc[indices] if hasattr(values, "iloc") else values[indices]

        scores = tuple(
            (
                {g: take(v) for g, v in reversed(list(side.items()))}
                if isinstance(side, dict)
                else take(side)
            )
            for side in p
        )
        return learner.estimate_ate(
            take(X),
            assignment=take(assignment),
            treatment=take(treatment),
            y=take(y),
            p=scores,
            pZ=take(pZ),
            pretrain=True,
        )

    np.testing.assert_allclose(estimate(order), estimate(np.arange(len(y))))


def test_drivlearner_pretrain_reordered_duplicates_after_bootstrap():
    X, assignment, treatment, y, p = _driv_data(n=600)
    pZ = np.full(len(y), 0.5)
    # Each pair has the same X, treatment and y and differs in an IV input.
    X[1::2], treatment[1::2], y[1::2] = X[::2], treatment[::2], y[::2]
    assignment[1::2] = assignment[::2]
    p[1][1::2] = p[1][::2]
    assignment[1::8] = 1 - assignment[::8]
    pZ[::8] = np.where(assignment[::8] == 1, 0.4, 0.6)
    pZ[3::8] = 0.6
    p[0][5::8] = 0.04
    p[1][7::8] *= 0.8
    data = dict(X=X, assignment=assignment, treatment=treatment, y=y, p=p, pZ=pZ)
    learner = _driv_learner(DecisionTreeRegressor(random_state=0))
    learner.fit(**data, seed=RANDOM_SEED)
    expected = learner.estimate_ate(**data, pretrain=True)
    learner.estimate_ate(
        **data, pretrain=True, bootstrap_ci=True, n_bootstraps=2, seed=RANDOM_SEED
    )
    order = np.arange(len(y)).reshape(-1, 2)[:, ::-1].ravel()
    actual = learner.estimate_ate(
        X[order],
        assignment=assignment[order],
        treatment=treatment[order],
        y=y[order],
        p=tuple(scores[order] for scores in p),
        pZ=pZ[order],
        pretrain=True,
    )
    np.testing.assert_allclose(actual, expected)

    # Other propensity scores do not change the folds in the order of fit().
    data["pZ"] = 1 - pZ
    folds = learner._out_of_fold_outcomes(X)
    scores = learner._validate_p(p)
    expected, _ = learner._late(assignment, treatment, y, scores, 1 - pZ, *folds)
    actual, _, _ = learner.estimate_ate(**data, pretrain=True)
    np.testing.assert_allclose(actual, expected)


def test_drivlearner_pretrain_new_rows_use_fold_averages():
    X, assignment, treatment, y, p = _driv_data(n=600)
    pZ = np.full(len(y), 0.5)
    data = dict(X=X, assignment=assignment, treatment=treatment, y=y, p=p, pZ=pZ)
    learner = _driv_learner(DecisionTreeRegressor(random_state=0))
    learner.fit(**data, seed=RANDOM_SEED)
    learner._out_of_fold_outcomes = Mock(side_effect=AssertionError("new rows"))
    learner.estimate_ate(**{**data, "X": X + 0.01}, pretrain=True)
    learner.estimate_ate(
        X[:-1],
        assignment=assignment[:-1],
        treatment=treatment[:-1],
        y=y[:-1],
        p=tuple(scores[:-1] for scores in p),
        pZ=pZ[:-1],
        pretrain=True,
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


def test_drivlearner_preliminary_effect_reduces_compliance_error_bias():
    # True compliance is 0.6, but the propensities passed say 0.8. The error of the
    # initial effect is then scaled by 1 - 0.6 / 0.8 = 0.25.
    X, assignment, treatment, y, _ = _heterogeneous_iv_data(
        reverse_on_left=False, n=20000
    )
    n = len(y)
    errors = {}
    for preliminary in (None, LinearRegression()):
        learner = _driv_learner(preliminary_effect_learner=preliminary)
        learner.fit(
            X=X,
            assignment=assignment,
            treatment=treatment,
            y=y,
            p=(np.full(n, 0.1), np.full(n, 0.9)),
            pZ=np.full(n, 0.5),
            seed=RANDOM_SEED,
        )
        left, right = learner.predict(np.array([[-1.0], [1.0]])).ravel()
        # The true difference between the two effects is 2.
        errors[preliminary is None] = abs(right - left - 2)

    assert errors[True] > 0.35
    assert errors[False] < 0.2


class _RecordingRegressor(LinearRegression):
    """Keeps the data of every fit, also through deepcopy."""

    calls = []

    def fit(self, X, y, sample_weight=None):
        self.calls.append((X, sample_weight))
        return super().fit(X, y, sample_weight)


@pytest.mark.parametrize("known_p", [True, False])
def test_drivlearner_preliminary_effect_is_cross_fitted(known_p):
    class Preliminary(_RecordingRegressor):
        calls = []

    class Final(_RecordingRegressor):
        calls = []

    X, assignment, treatment, y, p = _confounded_iv_data(RANDOM_SEED)
    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=Final(),
        preliminary_effect_learner=Preliminary(),
    )
    te = learner.fit_predict(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p if known_p else None,
        seed=RANDOM_SEED,
    )

    assert np.isfinite(te).all()
    assert te.mean() == pytest.approx(1, abs=0.4)
    assert len(Preliminary.calls) == len(Final.calls) == 3
    for (X_preliminary, _), (X_final, _) in zip(Preliminary.calls, Final.calls):
        assert not set(X_preliminary[:, 0]) & set(X_final[:, 0])


@pytest.mark.parametrize("known_p", [True, False])
def test_drivlearner_effect_model_options_with_two_treatments(known_p):
    class Preliminary(_RecordingRegressor):
        calls = []

    class Final(_RecordingRegressor):
        calls = []

    # The assignment raises the share of both treatments, by different amounts.
    n = 3000
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(n, 2))
    pZ = np.where(X[:, 0] < 0, 0.5, 0.2)
    assignment = rng.binomial(1, pZ)
    u = rng.uniform(size=n)
    treatment = np.where(
        assignment == 1,
        np.where(u < 0.4, 1, np.where(u < 0.7, 2, 0)),
        np.where(u < 0.1, 1, np.where(u < 0.2, 2, 0)),
    )
    y = X[:, 1] + treatment + rng.normal(size=n)
    # Shares of a treatment among the rows with that treatment or the control
    p = (
        {1: np.full(n, 0.1 / 0.9), 2: np.full(n, 0.1 / 0.9)},
        {1: np.full(n, 0.4 / 0.7), 2: np.full(n, 0.3 / 0.6)},
    )
    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=Final(),
        preliminary_effect_learner=Preliminary(),
    )
    te = learner.fit_predict(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=p if known_p else None,
        pZ=pZ if known_p else None,
        seed=RANDOM_SEED,
    )
    assert te.shape == (n, 2)
    assert np.isfinite(te).all()

    p_0, p_1 = p if known_p else (learner.propensity_0, learner.propensity_1)
    overlap = learner.propensity_assign * (1 - learner.propensity_assign)
    row = {value: i for i, value in enumerate(X[:, 0])}
    groups = [1, 2] * 3
    assert len(Preliminary.calls) == len(Final.calls) == len(groups)
    for group, preliminary, final in zip(groups, Preliminary.calls, Final.calls):
        rows_preliminary = [row[value] for value in preliminary[0][:, 0]]
        rows = [row[value] for value in final[0][:, 0]]
        assert not set(rows_preliminary) & set(rows)
        assert set(treatment[rows_preliminary]) == set(treatment[rows]) == {0, group}

        compliance = np.abs(p_1[group] - p_0[group])[rows].clip(1e-3)
        weight = (overlap[rows] / overlap[rows].mean() * compliance) ** 2
        np.testing.assert_allclose(final[1], weight)


@pytest.mark.parametrize("opt_reweighted, expected", [(True, 1.23), (False, 2.0)])
def test_drivlearner_weights_with_varying_assignment_probability(
    opt_reweighted, expected
):
    # The effect is 1 where pZ is 0.5 and 3 where pZ is 0.1. A constant effect model
    # returns their average, weighted by (pZ * (1 - pZ) * compliance)**2 or equally:
    # (0.25**2 * 1 + 0.09**2 * 3) / (0.25**2 + 0.09**2) = 1.23, or 2.
    n = 60000
    rng = np.random.default_rng(RANDOM_SEED)
    X = np.resize([[-1.0], [1.0]], (n, 1))
    pZ = np.where(X[:, 0] < 0, 0.5, 0.1)
    assignment = rng.binomial(1, pZ)
    treatment = rng.binomial(1, np.where(assignment, 0.8, 0.2))
    y = X[:, 0] + (2 + X[:, 0]) * treatment + rng.normal(scale=0.5, size=n)

    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=DummyRegressor(),
        opt_reweighted=opt_reweighted,
    )
    learner.fit(
        X=X,
        assignment=assignment,
        treatment=treatment,
        y=y,
        p=(np.full(n, 0.2), np.full(n, 0.8)),
        pZ=pZ,
        seed=RANDOM_SEED,
    )
    assert learner.predict(X[:1])[0, 0] == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize("as_dict", [False, True])
def test_drivlearner_propensity_series_match_rows_by_position(as_dict):
    X, assignment, treatment, y, p = _heterogeneous_iv_data(reverse_on_left=True, n=900)
    pZ = np.where(X[:, 0] < 0, 0.4, 0.5)
    index = np.random.default_rng(RANDOM_SEED).permutation(len(y))

    def estimate(convert):
        np.random.seed(RANDOM_SEED)
        propensity = [convert(p_z) for p_z in p]
        if as_dict:
            propensity = [{1: p_z} for p_z in propensity]
        return _driv_learner().fit_predict(
            X=X,
            assignment=assignment,
            treatment=treatment,
            y=y,
            p=tuple(propensity),
            pZ=convert(pZ),
            return_ci=True,
            n_bootstraps=2,
            bootstrap_size=900,
            seed=RANDOM_SEED,
        )

    expected = estimate(np.asarray)
    for shuffled in (index, index + 10000):
        result = estimate(lambda values: pd.Series(values, index=shuffled))
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("kind", ["polars", "array and dict", "dict and array"])
def test_drivlearner_accepts_propensity_types(kind):
    X, assignment, treatment, y, p = _heterogeneous_iv_data(reverse_on_left=True, n=900)
    data = dict(X=X, assignment=assignment, treatment=treatment, y=y)
    data["pZ"] = np.where(X[:, 0] < 0, 0.4, 0.5)
    if kind == "polars":
        pl = pytest.importorskip("polars", reason="polars is not installed")
        other = tuple(pl.Series(p_z) for p_z in p)
    else:
        other = (p[0], {1: p[1]}) if kind == "array and dict" else ({1: p[0]}, p[1])

    def estimate(p):
        learner = _driv_learner()
        tau = learner.fit_predict(**data, p=p, seed=RANDOM_SEED)
        ate = learner.estimate_ate(**data, p=p, pretrain=True)
        bootstrapped = _driv_learner().bootstrap(**data, p=p, seed=RANDOM_SEED)
        return tau, np.ravel(ate), bootstrapped

    for actual, expected in zip(estimate(other), estimate(p)):
        np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("p", [([0.1] * 900, [0.5] * 900), (0.1, 0.5)])
def test_drivlearner_rejects_unsupported_propensity_types(p):
    X, assignment, treatment, y, _ = _heterogeneous_iv_data(reverse_on_left=True, n=900)
    with pytest.raises(AssertionError, match="p must be an np.ndarray"):
        _driv_learner().fit(X=X, assignment=assignment, treatment=treatment, y=y, p=p)


def test_xgbdrivregressor_forwards_effect_model_options():
    preliminary = LinearRegression()
    learner = XGBDRIVRegressor(
        preliminary_effect_learner=preliminary, opt_reweighted=False, n_estimators=5
    )
    assert learner.model_tau_init is preliminary
    assert learner.opt_reweighted is False
    assert learner.model_tau.get_params()["n_estimators"] == 5


def test_drivlearner_without_reweighting_passes_no_sample_weight():
    class Final(_RecordingRegressor):
        calls = []

    X, assignment, treatment, y, p = _confounded_iv_data(RANDOM_SEED)
    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=Final(),
        opt_reweighted=False,
    )
    learner.fit(X=X, assignment=assignment, treatment=treatment, y=y, p=p)
    assert [weight for _, weight in Final.calls] == [None] * 3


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


def _varying_compliance_data(seed, n=1500):
    """Units with a larger effect comply more often, so LATE is above the average effect of 1."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    u = rng.uniform(size=n)
    assignment = rng.integers(0, 2, size=n)
    compliance = 0.1 + 0.4 * (X[:, 0] + 1)
    always = 0.1 * (1 - compliance)
    treatment = np.where(
        u < always, 1, np.where(u < always + compliance, assignment, 0)
    )
    y = X[:, 0] + (1 + X[:, 0]) * treatment + 4 * (u - 0.5) + rng.normal(size=n)
    data = dict(X=X, assignment=assignment, treatment=treatment, y=y)
    return dict(data, p=(always, always + compliance), pZ=np.full(n, 0.5))


# E[(1 + x) * compliance(x)] / E[compliance(x)] for x uniform on [-1, 1]
_VARYING_COMPLIANCE_LATE = 1 + (0.4 / 3) / 0.5


@pytest.mark.parametrize(
    "learner", [LinearRegression(), DecisionTreeRegressor(random_state=0)]
)
def test_drivlearner_ate_is_late_when_effect_varies_with_compliance(learner):
    estimates, cate_means = [], []
    for seed in range(60):
        data = _varying_compliance_data(seed)
        model = _driv_learner(learner)
        estimates.append(model.estimate_ate(**data, seed=1))
        cate_means.append(model.predict(data["X"]).mean())
    ate, lb, ub = np.array(estimates)[:, :, 0].T

    assert ate.mean() == pytest.approx(_VARYING_COMPLIANCE_LATE, abs=0.08)
    assert np.mean(cate_means) == pytest.approx(1, abs=0.12)
    se = (ub - lb) / (2 * norm.ppf(0.975))
    assert se.mean() == pytest.approx(ate.std(), rel=0.25)


def test_drivlearner_ate_bootstrap_interval_is_for_late():
    n = 6000
    data = _varying_compliance_data(RANDOM_SEED, n=n)
    np.random.seed(RANDOM_SEED)
    learner = _driv_learner()
    ate, lb, ub = learner.estimate_ate(**data)
    _, boot_lb, boot_ub = learner.estimate_ate(
        **data, pretrain=True, bootstrap_ci=True, n_bootstraps=100, bootstrap_size=n
    )
    assert (boot_lb + boot_ub) / 2 == pytest.approx(ate, abs=0.05)
    assert boot_ub - boot_lb == pytest.approx(ub - lb, rel=0.35)


@pytest.mark.parametrize("reverse", [False, True])
def test_drivlearner_ate_without_covariates_is_the_wald_estimate(reverse):
    """With constant models the score reduces to the ratio of two differences in means."""
    X, z, w, y, p = _confounded_iv_data(RANDOM_SEED)
    if reverse:  # the assignment makes the treatment less likely
        z, p = 1 - z, p[::-1]
    n, n1 = len(y), z.sum()
    ate, lb, ub = _driv_learner(
        DummyRegressor(strategy="constant", constant=0)
    ).estimate_ate(X=X, assignment=z, treatment=w, y=y, p=p, pZ=np.full(n, z.mean()))

    effect_w = w[z == 1].mean() - w[z == 0].mean()
    wald = (y[z == 1].mean() - y[z == 0].mean()) / effect_w
    assert ate[0] == pytest.approx(wald)
    assert lb[0] < ate[0] < ub[0]

    # Var(dr_y - LATE * dr_w) / (n * E[dr_w]**2), with the constant models written out
    residual = y - wald * (w - np.where(z == 1, p[1], p[0]))
    score = np.where(z == 1, residual * n / n1, -residual * n / (n - n1))
    score = score - wald * (p[1] - p[0])
    se = np.sqrt(score.var() / n) / abs(effect_w)
    assert (ub[0] - lb[0]) / (2 * norm.ppf(0.975)) == pytest.approx(se)


@pytest.mark.parametrize("shift", [2, 10])
def test_drivlearner_ate_interval_with_biased_outcome_model(shift):
    """The outcome model predicts 0 for outcomes around `shift`.

    `pZ` is known: the standard error does not account for estimating it, which makes
    the estimate more precise when the outcome model is biased.
    """
    estimates = []
    for seed in range(20):
        X, assignment, treatment, y, p = _confounded_iv_data(seed)
        np.random.seed(seed)
        learner = _driv_learner(DummyRegressor(strategy="constant", constant=0))
        estimates.append(
            learner.estimate_ate(
                X=X,
                assignment=assignment,
                treatment=treatment,
                y=y + shift,
                p=p,
                pZ=np.full(len(y), 0.5),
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


@pytest.mark.parametrize("legacy", [False, True])
def test_drivlearner_pretrain_interval_unchanged_by_bootstrap(legacy, tmp_path):
    X, assignment, treatment, y, p = _confounded_iv_data(RANDOM_SEED, n=600)
    data = dict(X=X, assignment=assignment, treatment=treatment, y=y, p=p)
    data["pZ"] = np.full(len(y), 0.5)
    learner = _driv_learner(DecisionTreeRegressor(random_state=0))
    before = learner.estimate_ate(**data)
    if legacy:
        del learner._fit_folds
        path = tmp_path / "learner.causalml"
        learner.save(path)
        learner = BaseDRIVLearner.load(path)
    learner.estimate_ate(
        **data,
        pretrain=True,
        bootstrap_ci=True,
        n_bootstraps=2,
        bootstrap_size=600,
    )
    np.testing.assert_allclose(learner.estimate_ate(**data, pretrain=True), before)


def test_drivlearner_fit_predict_forwards_arguments():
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
        verbose=False,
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
    assert learner.predict.call_args.kwargs["verbose"] is False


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
    learner._bootstrap_late = Mock(return_value=np.ones(1))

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
    assert learner._bootstrap_late.call_args.args[5] is pZ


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
    learner._bootstrap_late = Mock(return_value=np.ones(1))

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

    bootstrap_pZ = learner._bootstrap_late.call_args.args[5]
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


def test_drivlearner_bootstrap_matches_series_by_position():
    X, assignment, treatment, y, p = _driv_data(n=600)
    index = np.random.RandomState(0).permutation(len(y))
    learner = BaseDRIVLearner(
        learner=LinearRegression(),
        treatment_effect_learner=LinearRegression(),
    )

    def bootstrap(wrap):
        np.random.seed(RANDOM_SEED)
        return learner.bootstrap(
            X,
            assignment=wrap(assignment),
            treatment=wrap(treatment),
            y=wrap(y),
            p=({1: wrap(p[0])}, {1: wrap(p[1])}),
            pZ=wrap(np.full(len(y), 0.5)),
            size=len(y),
            seed=RANDOM_SEED,
        )

    np.testing.assert_allclose(
        bootstrap(lambda values: pd.Series(values, index=index)),
        bootstrap(np.asarray),
    )


@pytest.mark.parametrize("method", ["estimate_ate", "fit_predict"])
def test_drivlearner_bootstrap_keeps_fitted_state(method):
    """After the bootstrap the learner is the one fit on the data, also if a resample fails."""
    X, assignment, treatment, y, p = _driv_data(n=600)
    names = ("propensity_assign", "propensity_1", "propensity_0", "_cv_seed")
    ci = {"bootstrap_ci" if method == "estimate_ate" else "return_ci": True}

    def state(learner):
        return [deepcopy(getattr(learner, name)) for name in names]

    def run(learner, **kwargs):
        return getattr(learner, method)(
            X,
            assignment=assignment,
            treatment=treatment,
            y=y,
            seed=RANDOM_SEED,
            **kwargs,
        )

    plain = _driv_learner(LinearRegression())
    run(plain)

    learner = _driv_learner(LinearRegression())
    run(learner, n_bootstraps=2, bootstrap_size=400, **ci)
    np.testing.assert_equal(state(learner), state(plain))
    np.testing.assert_array_equal(learner.predict(X), plain.predict(X))

    learner = _driv_learner(LinearRegression())
    fit_sample = learner._fit_bootstrap_sample

    def fail_after_fit(*args, **kwargs):
        fit_sample(*args, **kwargs)
        raise RuntimeError("stop")

    learner._fit_bootstrap_sample = fail_after_fit
    with pytest.raises(RuntimeError, match="stop"):
        run(learner, n_bootstraps=2, bootstrap_size=400, **ci)
    np.testing.assert_equal(state(learner), state(plain))


def _balanced_iv_data(n_repeat=30):
    """Every combination of assignment, treatment and outcome equally often: no compliance."""
    cells = np.array([(z, w, v) for z in (0, 1) for w in (0, 1) for v in (0, 1)])
    z, w, y = np.tile(cells, (n_repeat, 1)).T
    n = len(z)
    return np.zeros((n, 1)), z, w, y.astype(float), (np.full(n, 0.5), np.full(n, 0.5))


def test_drivlearner_ate_without_compliance_raises():
    X, assignment, treatment, y, p = _balanced_iv_data()
    learner = _driv_learner(DummyRegressor())
    with pytest.raises(
        ValueError, match="assignment on the treatment is 0 for \\[1\\]"
    ):
        learner.estimate_ate(
            X,
            assignment=assignment,
            treatment=treatment,
            y=y,
            p=p,
            pZ=np.full(len(y), 0.5),
            seed=0,
        )


def test_drivlearner_ate_bootstrap_leaves_out_samples_without_compliance(caplog):
    X, assignment, treatment, y, p = _balanced_iv_data()
    pZ = np.full(len(y), 0.5)
    shifted = treatment.copy()
    shifted[np.flatnonzero((assignment == 1) & (treatment == 0))[:20]] = 1
    learner = _driv_learner(DummyRegressor())
    fit_sample = learner._fit_bootstrap_sample
    calls = []

    def fit_second_without_compliance(X, assignment, w, y, p, pZ, size, seed):
        calls.append(seed)
        if len(calls) == 2:
            learner.fit(
                X,
                assignment=assignment,
                treatment=treatment,
                y=y,
                p=p,
                pZ=pZ,
                seed=seed,
            )
            return X, assignment, treatment, y, ({1: p[0][1]}, {1: p[1][1]}), pZ
        return fit_sample(X, assignment, w, y, p, pZ, size, seed)

    learner._fit_bootstrap_sample = fit_second_without_compliance
    with caplog.at_level("WARNING", logger="causalml"):
        ate, lb, ub = learner.estimate_ate(
            X,
            assignment=assignment,
            treatment=shifted,
            y=y,
            p=p,
            pZ=pZ,
            bootstrap_ci=True,
            n_bootstraps=5,
            bootstrap_size=len(y),
            seed=0,
        )
    assert np.isfinite([ate, lb, ub]).all()
    assert "undefined in 1 of 5 bootstrap samples" in caplog.text
    assert len(set(calls)) == 5  # each sample gets its own cross-fitting split


def test_drivlearner_bootstrap_accepts_dataframe():
    X, assignment, treatment, y, p = _driv_data(n=600)
    pZ = np.full(len(y), 0.5)
    index = np.random.RandomState(0).permutation(len(y))
    results = []
    for wrap in (
        np.asarray,
        lambda v: (pd.DataFrame if v.ndim == 2 else pd.Series)(v, index=index),
    ):
        data = dict(
            X=wrap(X), assignment=wrap(assignment), treatment=wrap(treatment), y=wrap(y)
        )
        learner = _driv_learner(LinearRegression())
        learner.fit(**data, p=p, pZ=pZ, seed=0)
        late = learner._bootstrap_late(**data, p=p, pZ=pZ, size=600, seed=0)
        results.append((late, learner.bootstrap(**data, p=p, pZ=pZ, size=600, seed=0)))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-6)
    np.testing.assert_allclose(results[0][1], results[1][1], rtol=1e-6)


@pytest.mark.parametrize("method", ["estimate_ate", "fit_predict"])
def test_drivlearner_bootstrap_size_defaults_to_input_rows(method):
    X, assignment, treatment, y, p = _driv_data(n=600)
    ci = {"bootstrap_ci" if method == "estimate_ate" else "return_ci": True}

    def interval(**size):
        return getattr(_driv_learner(LinearRegression()), method)(
            X,
            assignment=assignment,
            treatment=treatment,
            y=y,
            p=p,
            pZ=np.full(len(y), 0.5),
            seed=0,
            n_bootstraps=3,
            **size,
            **ci,
        )

    np.testing.assert_array_equal(interval(), interval(bootstrap_size=len(y)))


@pytest.mark.parametrize("method", ["estimate_ate", "fit_predict"])
def test_drivlearner_seed_fixes_bootstrap_samples(method):
    """With a seed the interval does not depend on the global NumPy state, nor change it."""
    X, assignment, treatment, y, p = _driv_data(n=600)
    ci = {"bootstrap_ci" if method == "estimate_ate" else "return_ci": True}

    def interval(seed, global_seed):
        np.random.seed(global_seed)
        before = np.random.get_state()[1].copy()
        result = getattr(_driv_learner(LinearRegression()), method)(
            X,
            assignment=assignment,
            treatment=treatment,
            y=y,
            p=p,
            pZ=np.full(len(y), 0.5),
            seed=seed,
            n_bootstraps=3,
            bootstrap_size=400,
            **ci,
        )
        np.testing.assert_array_equal(np.random.get_state()[1], before)
        return np.stack(result)

    np.testing.assert_array_equal(interval(0, 1), interval(0, 2))
    assert not np.allclose(interval(0, 1)[1:], interval(1, 1)[1:])


@pytest.mark.parametrize("name", ["y", "mu", "p_1", "pZ"])
def test_drivlearner_late_reports_non_finite_score(name):
    """NaN or infinite values are not reported as zero compliance."""
    X, assignment, treatment, y, p = _driv_data(n=600)
    pZ = np.full(len(y), 0.5)
    learner = _driv_learner(LinearRegression())
    learner.fit(
        X, assignment=assignment, treatment=treatment, y=y, p=p, pZ=pZ, seed=RANDOM_SEED
    )
    y, p_1, pZ = y.astype(float).copy(), p[1].copy(), pZ.copy()
    row = np.flatnonzero(assignment == 1)[0]
    mu = np.zeros(len(y))
    if name == "y":
        y[row] = np.nan
    elif name == "mu":
        mu[row] = np.inf
    elif name == "p_1":
        p_1[row] = np.nan
    else:
        pZ[row] = 0
    with pytest.raises(ValueError, match="NaN or infinite"), np.errstate(all="ignore"):
        learner._late(
            assignment, treatment, y, ({1: p[0]}, {1: p_1}), pZ, {1: mu}, {1: mu}
        )
