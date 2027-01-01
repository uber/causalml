import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from causalml.inference.meta import TMLELearner, BaseRLearner, BaseSLearner
from causalml.metrics.sensitivity import Sensitivity, SensitivityPlaceboTreatment


@pytest.mark.parametrize("control, treated", [(0, 1), ("control", "treated"), (7, 2)])
def test_placebo_propensity_matches_randomized_assignment(
    monkeypatch, control, treated
):
    class RecordingLearner:
        control_name = control

        def fit_predict(self, X, p, treatment, y):
            self.original = (p.copy(), treatment.copy())
            return np.full(len(y), 2.0)

        def estimate_ate(self, X, p, treatment, y, return_ci=False):
            assert return_ci
            self.placebo = (p.copy(), treatment.copy())
            return np.array([0.0]), np.array([-1.0]), np.array([1.0])

    treatment = np.array([control, treated, control, control, treated])
    permuted = treatment[[1, 2, 3, 4, 0]]
    p = np.array([0.1, 0.8, 0.2, 0.4, 0.9])
    df = pd.DataFrame({"x": np.arange(5), "p": p, "w": treatment, "y": np.arange(5)})
    original = df.copy(deep=True)
    learner = RecordingLearner()
    monkeypatch.setattr(np.random, "permutation", lambda values: permuted.copy())
    summary = Sensitivity(
        df=df,
        inference_features=["x"],
        p_col="p",
        treatment_col="w",
        outcome_col="y",
        learner=learner,
    ).sensitivity_analysis(methods=["Placebo Treatment"])
    np.testing.assert_array_equal(learner.original[0], p)
    np.testing.assert_array_equal(learner.original[1], treatment)
    np.testing.assert_array_equal(learner.placebo[1], permuted)
    np.testing.assert_array_equal(learner.placebo[0], np.full(len(p), 2 / 5))
    np.testing.assert_array_equal(
        summary[["ATE", "New ATE", "New ATE LB", "New ATE UB"]].to_numpy(dtype=float),
        [[2.0, 0.0, -1.0, 1.0]],
    )
    pd.testing.assert_frame_equal(df, original)


def test_placebo_tmle_matches_randomization_propensity(monkeypatch):
    # Confounded observational assignment; the placebo is a fixed uniform permutation.
    rng = np.random.default_rng(123)
    x = rng.integers(0, 2, 3000)
    p = np.where(x == 1, 0.9, 0.1)
    treatment = rng.binomial(1, p)
    y = 50.0 * x + 2.0 * treatment + rng.normal(size=len(x))
    permuted = rng.permutation(treatment)
    df = pd.DataFrame({"x": x, "p": p, "w": treatment, "y": y})
    monkeypatch.setattr(np.random, "permutation", lambda values: permuted.copy())
    # An intercept-only model purposely relies on correct propensity adjustment.
    learner = TMLELearner(DummyRegressor())
    placebo = SensitivityPlaceboTreatment(
        df=df,
        inference_features=["x"],
        p_col="p",
        treatment_col="w",
        outcome_col="y",
        learner=learner,
    )
    expected = TMLELearner(DummyRegressor()).estimate_ate(
        X=x[:, None],
        treatment=permuted,
        y=y,
        p=np.full(len(x), permuted.mean()),
        return_ci=True,
    )
    np.testing.assert_allclose(
        placebo.sensitivity_estimate(),
        [part[0] for part in expected],
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("treatment", [[0, 1] * 6, [0, 1, 2] * 4])
def test_placebo_unchanged_for_learner_ignoring_propensity(monkeypatch, treatment):
    treatment = np.array(treatment)
    rng = np.random.default_rng(42)
    permuted = rng.permutation(treatment)
    x = rng.normal(size=len(treatment))
    y = x + treatment
    p = np.linspace(0.1, 0.9, len(treatment))
    df = pd.DataFrame({"x": x, "p": p, "w": treatment, "y": y})
    monkeypatch.setattr(np.random, "permutation", lambda values: permuted.copy())
    placebo = SensitivityPlaceboTreatment(
        df=df,
        inference_features=["x"],
        p_col="p",
        treatment_col="w",
        outcome_col="y",
        learner=BaseSLearner(LinearRegression()),
    )
    expected = BaseSLearner(LinearRegression()).estimate_ate(
        X=x[:, None], treatment=permuted, y=y, p=p
    )
    np.testing.assert_allclose(
        placebo.sensitivity_estimate(), [part[0] for part in expected]
    )


def test_placebo_rlearner_summary_matches_randomization_propensity(monkeypatch):
    rng = np.random.default_rng(312)
    x = rng.integers(0, 2, 300)
    p = np.where(x == 1, 0.9, 0.1)
    treatment = rng.binomial(1, p)
    y = 15 * x + 2 * treatment + rng.normal(size=len(x))
    permuted = rng.permutation(treatment)
    df = pd.DataFrame({"x": x, "p": p, "w": treatment, "y": y})
    monkeypatch.setattr(np.random, "permutation", lambda values: permuted.copy())

    def learner():
        return BaseRLearner(LinearRegression(), n_fold=3, random_state=42, cv_n_jobs=1)

    expected_original = (
        learner().fit_predict(X=x[:, None], p=p, treatment=treatment, y=y).mean()
    )
    expected = learner().estimate_ate(
        X=x[:, None], p=np.full(len(x), permuted.mean()), treatment=permuted, y=y
    )
    summary = Sensitivity(
        df=df,
        inference_features=["x"],
        p_col="p",
        treatment_col="w",
        outcome_col="y",
        learner=learner(),
    ).sensitivity_analysis(methods=["Placebo Treatment"])
    np.testing.assert_allclose(float(summary["ATE"].iloc[0]), expected_original)
    np.testing.assert_allclose(
        summary[["New ATE", "New ATE LB", "New ATE UB"]].to_numpy(dtype=float)[0],
        [part[0] for part in expected],
        rtol=1e-10,
        atol=1e-10,
    )


def test_placebo_balanced_constant_propensity_is_unchanged(monkeypatch):
    x = np.arange(8, dtype=float)
    treatment = np.array([0, 1] * 4)
    permuted = treatment[[1, 0, 3, 2, 5, 4, 7, 6]]
    y = x + treatment
    p = np.full(len(x), 0.5)
    df = pd.DataFrame({"x": x, "p": p, "w": treatment, "y": y})
    monkeypatch.setattr(np.random, "permutation", lambda values: permuted.copy())
    placebo = SensitivityPlaceboTreatment(
        df=df,
        inference_features=["x"],
        p_col="p",
        treatment_col="w",
        outcome_col="y",
        learner=TMLELearner(DummyRegressor()),
    )
    expected = TMLELearner(DummyRegressor()).estimate_ate(
        X=x[:, None], treatment=permuted, y=y, p=p, return_ci=True
    )
    np.testing.assert_allclose(
        placebo.sensitivity_estimate(), [part[0] for part in expected]
    )
