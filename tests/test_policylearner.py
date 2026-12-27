import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

from causalml.optimize.policylearner import PolicyLearner

from tests.const import RANDOM_SEED


class FixedPolicyLearner:
    def fit(self, X, y, sample_weight=None):
        return self

    def predict_proba(self, X):
        return np.tile([0.25, 0.75], (len(X), 1))


@pytest.mark.parametrize(
    "dhat, expected_classes, treat_column",
    [
        ([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], 2),
        ([1.0] * 6, [1.0], 0),
        ([-1.0] * 6, [-1.0], None),
        ([-1.0, 1.0] * 3, [-1.0, 1.0], 1),
    ],
)
def test_predict_proba_returns_probability_of_treat_class(
    dhat, expected_classes, treat_column
):
    X = np.arange(12).reshape(6, 2)
    treatment = np.array([0, 1] * 3)
    y = np.zeros(6)
    learner = PolicyLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        policy_learner=DecisionTreeClassifier(random_state=RANDOM_SEED),
        random_state=RANDOM_SEED,
    )

    learner.fit(
        X,
        treatment=treatment,
        y=y,
        p=np.full(6, 0.5),
        dhat=np.asarray(dhat),
    )

    np.testing.assert_array_equal(learner.model_pi.classes_, expected_classes)
    probabilities = learner.model_pi.predict_proba(X)
    expected = (
        probabilities[:, treat_column] if treat_column is not None else np.zeros(6)
    )
    result = learner.predict_proba(X)

    np.testing.assert_array_equal(result, expected)
    treat_rows = np.asarray(dhat) == 1
    np.testing.assert_array_equal(result[treat_rows], 1.0)
    if np.any(~treat_rows):
        np.testing.assert_array_equal(result[~treat_rows], 0.0)


def test_predict_proba_without_classes_returns_second_column():
    X = np.arange(12).reshape(6, 2)
    treatment = np.array([0, 1] * 3)
    y = np.zeros(6)
    learner = PolicyLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        policy_learner=FixedPolicyLearner(),
        random_state=RANDOM_SEED,
    )

    learner.fit(
        X,
        treatment=treatment,
        y=y,
        p=np.full(6, 0.5),
        dhat=np.ones(6),
    )

    np.testing.assert_array_equal(learner.predict_proba(X), np.full(6, 0.75))


class FixedPropensityModel:
    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.tile([0.8, 0.2], (len(X), 1))


def test_fit_uses_given_treatment_learner():
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(100, 2))
    treatment = np.array([0, 1] * 50)
    y = rng.normal(size=100)
    learner = PolicyLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        treatment_learner=FixedPropensityModel(),
        random_state=RANDOM_SEED,
    )

    learner.fit(X, treatment=treatment, y=y)

    np.testing.assert_allclose(learner._w_pred, 0.2)


@pytest.mark.parametrize("lower", [1e-6, 0.1])
def test_fit_clips_estimated_propensity_to_clip_bounds(lower):
    class ExtremePropensityModel(FixedPropensityModel):
        def predict_proba(self, X):
            return np.tile([1.0, 0.0], (len(X), 1))

    rng = np.random.default_rng(RANDOM_SEED)
    learner = PolicyLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        treatment_learner=ExtremePropensityModel(),
        clip_bounds=(lower, 1 - lower),
        random_state=RANDOM_SEED,
    )

    learner.fit(
        rng.normal(size=(100, 2)), treatment=np.array([0, 1] * 50), y=np.ones(100)
    )

    np.testing.assert_allclose(learner._w_pred, lower)


def test_default_models_are_not_shared_between_learners():
    # The defaults used to be created once in the signature, so fitting a second
    # learner replaced the policy of the first.
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(200, 2))
    treatment = np.array([0, 1] * 100)
    y = treatment * X[:, 0]
    p = np.full(200, 0.5)

    first = PolicyLearner(random_state=RANDOM_SEED).fit(
        X, treatment=treatment, y=y, p=p
    )
    policy = first.predict(X)
    second = PolicyLearner(random_state=RANDOM_SEED).fit(
        X, treatment=treatment, y=-y, p=p
    )

    assert first.model_mu is not second.model_mu
    np.testing.assert_array_equal(first.predict(X), policy)


@pytest.mark.parametrize("given", [[], ["p"], ["p", "dhat"]])
def test_pandas_input_matches_arrays(given):
    rng = np.random.RandomState(RANDOM_SEED)
    df = pd.DataFrame(rng.randn(600, 2), columns=["x0", "x1"])
    df["treatment"] = rng.randint(0, 2, len(df))
    df["y"] = df["x1"] + df["x0"] * df["treatment"] + rng.randn(len(df))
    df["p"], df["dhat"] = 0.5, df["x0"]
    # Shuffling and dropping rows leaves an index that does not match positions.
    df = df.sample(frac=0.8, random_state=RANDOM_SEED)

    probas = []
    for convert in (lambda data: data, np.asarray):
        learner = PolicyLearner(
            outcome_learner=LinearRegression(),
            policy_learner=DecisionTreeClassifier(
                max_depth=2, random_state=RANDOM_SEED
            ),
            random_state=RANDOM_SEED,
        )
        X = convert(df[["x0", "x1"]])
        columns = {name: convert(df[name]) for name in ["treatment", "y", *given]}
        probas.append(learner.fit(X=X, **columns).predict_proba(X))

    np.testing.assert_allclose(probas[0], probas[1])
