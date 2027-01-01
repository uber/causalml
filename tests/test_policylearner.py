import numpy as np
import pandas as pd
import pytest

from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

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
        ([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0], [-1.0, 1.0], 1),
        ([0.0, 1.0] * 3, [1.0], 0),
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
    np.testing.assert_array_equal(result[np.asarray(dhat) == -1], 0.0)


def test_fit_rejects_column_propensity():
    with pytest.raises(ValueError, match=r"Pass p\.ravel\(\) instead"):
        PolicyLearner().fit(
            np.arange(6).reshape(-1, 1),
            treatment=np.array([0, 1] * 3),
            y=np.ones(6),
            p=np.full((6, 1), 0.5),
        )


@pytest.mark.parametrize(
    "treatment",
    [[1, 2] * 3, [-1, 1] * 3, [0, 1, 2] * 2, [0, 1, 0, 1, 0, np.nan]],
    ids=["one-two", "minus-one-one", "third-arm", "missing"],
)
def test_fit_rejects_invalid_treatment_before_fitting(treatment):
    class OutcomeLearner:
        def fit(self, X, y):
            raise AssertionError("Outcome model fit before treatment validation.")

    learner = PolicyLearner(outcome_learner=OutcomeLearner())
    with pytest.raises(ValueError, match=r"treatment must contain only 0 or 1\."):
        learner.fit(
            np.arange(6).reshape(-1, 1),
            treatment=np.asarray(treatment),
            y=np.ones(6),
            p=np.full(6, 0.5),
        )


@pytest.mark.parametrize("dtype", [bool, float, "Int64", "boolean"])
def test_fit_binary_treatment_dtypes_match_integer_predictions(dtype):
    X = np.arange(6).reshape(-1, 1)
    treatment = np.array([0, 1] * 3)
    y = np.ones(6)
    p = np.full(6, 0.5)
    predictions = []
    for w in (treatment, pd.Series(treatment, dtype=dtype)):
        learner = PolicyLearner(
            outcome_learner=DummyRegressor(strategy="constant", constant=0),
            random_state=RANDOM_SEED,
        ).fit(X, treatment=w, y=y, p=p)
        predictions.append(learner.predict(X))

    np.testing.assert_array_equal(*predictions)


@pytest.mark.parametrize("column", ["treatment", "y", "dhat"])
def test_fit_single_column_matches_vector(column):
    X = np.arange(6).reshape(-1, 1)
    inputs = dict(
        treatment=np.array([0, 1] * 3),
        y=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0]),
        p=np.linspace(0.2, 0.8, 6),
        dhat=np.linspace(-1, 1, 6),
    )

    def fit():
        return PolicyLearner(
            outcome_learner=DummyRegressor(strategy="constant", constant=0),
            random_state=RANDOM_SEED,
        ).fit(X, **inputs)

    expected = fit()
    inputs[column] = inputs[column][:, None]
    actual = fit()
    np.testing.assert_allclose(actual._dr_score, expected._dr_score)
    np.testing.assert_array_equal(actual.predict(X), expected.predict(X))


@pytest.mark.parametrize("name", ["p", "dhat"])
@pytest.mark.parametrize("shape", [(6, 2), (1, 6), (1,)])
def test_fit_rejects_invalid_policy_vectors(name, shape):
    X = np.arange(6).reshape(-1, 1)
    inputs = dict(treatment=np.array([0, 1] * 3), y=np.ones(6), p=np.full(6, 0.5))
    inputs[name] = np.ones(shape)
    with pytest.raises(ValueError, match="1d array|inconsistent numbers"):
        PolicyLearner().fit(X, **inputs)


def test_fit_rejects_all_zero_scores():
    learner = PolicyLearner(outcome_learner=DummyRegressor())
    with pytest.raises(ValueError, match="all.*zero"):
        learner.fit(
            np.arange(12).reshape(6, 2),
            treatment=np.array([0, 1] * 3),
            y=np.zeros(6),
            p=np.full(6, 0.5),
        )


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


def test_fit_uses_fresh_models_across_folds_and_refits():
    class FitOnce:
        def fit(self, X, y, **kwargs):
            assert not hasattr(self, "fitted_")
            self.fitted_ = True
            return super().fit(X, y, **kwargs)

    class Outcome(FitOnce, DummyRegressor):
        pass

    class Propensity(FitOnce, FixedPropensityModel):
        pass

    class Policy(FitOnce, DecisionTreeClassifier):
        pass

    outcome, propensity, policy = Outcome(), Propensity(), Policy()
    learner = PolicyLearner(
        outcome_learner=outcome,
        treatment_learner=propensity,
        policy_learner=policy,
        n_fold=2,
        random_state=RANDOM_SEED,
    )
    X = np.arange(24).reshape(12, 2)
    for _ in range(2):
        learner.fit(X, treatment=np.array([0, 1] * 6), y=np.arange(12))

    for model in (outcome, propensity, policy):
        assert not hasattr(model, "fitted_")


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


@pytest.mark.parametrize("clip_bounds", [(0.8, 0.2), (0, 1)])
def test_fit_rejects_invalid_clip_bounds_with_supplied_propensity(clip_bounds):
    learner = PolicyLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        clip_bounds=clip_bounds,
        random_state=RANDOM_SEED,
    )

    with pytest.raises(ValueError, match="clip_bounds must"):
        learner.fit(
            np.arange(12).reshape(6, 2),
            treatment=np.array([0, 1] * 3),
            y=np.ones(6),
            p=np.full(6, 0.5),
        )


def test_fit_clips_supplied_propensity_to_clip_bounds():
    clip_bounds = [0.2, 0.8]
    learner = PolicyLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        clip_bounds=clip_bounds,
        random_state=RANDOM_SEED,
    )

    learner.fit(
        np.arange(12).reshape(6, 2),
        treatment=np.array([0, 1] * 3),
        y=np.ones(6),
        p=np.array([0.0, 0.1, 0.4, 0.6, 0.9, 1.0]),
    )

    np.testing.assert_array_equal(learner._w_pred, [0.2, 0.2, 0.4, 0.6, 0.8, 0.8])
    assert learner.clip_bounds is clip_bounds


def test_fit_clips_float32_propensity_below_one():
    # The upper bound rounds to 1 in float32, making the DR score undefined.
    upper = np.float64(1 - 1e-9)
    learner = PolicyLearner(
        outcome_learner=DummyRegressor(strategy="constant", constant=0),
        clip_bounds=(np.float64(1e-9), upper),
        random_state=RANDOM_SEED,
    )
    learner.fit(
        np.arange(12).reshape(6, 2),
        treatment=np.array([0, 1] * 3),
        y=np.ones(6),
        p=np.array([0.5, 1.0] * 3, dtype=np.float32),
    )
    np.testing.assert_array_equal(learner._w_pred[1::2], np.full(3, upper))
    assert np.isfinite(learner._dr_score).all()


@pytest.mark.parametrize("seed", [RANDOM_SEED, np.random.RandomState])
def test_random_state_makes_default_models_reproducible(seed):
    rng = np.random.RandomState(RANDOM_SEED)
    n = 300
    X = rng.normal(size=(n, 3))
    treatment = rng.binomial(1, 0.5, n)
    y = X[:, 0] + treatment * X[:, 1] + rng.normal(size=n)

    learners = []
    for global_seed in range(3):
        np.random.seed(global_seed)
        random_state = seed(RANDOM_SEED) if callable(seed) else seed
        learner = PolicyLearner(random_state=random_state)
        learners.append(learner.fit(X, treatment=treatment, y=y, p=np.full(n, 0.5)))

    X_new = rng.normal(size=(1000, 3))
    for learner in learners[1:]:
        np.testing.assert_array_equal(learner._dr_score, learners[0]._dr_score)
        np.testing.assert_array_equal(
            learner.predict(X_new), learners[0].predict(X_new)
        )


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


def test_dataframe_keeps_column_names_and_dtypes_for_the_models():
    rng = np.random.RandomState(RANDOM_SEED)
    n = 600
    X = pd.DataFrame(
        {
            "x0": rng.randn(n),
            "segment": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            "_w": np.zeros(n),  # The treatment column must get another name.
        },
        index=rng.permutation(n),
    )
    treatment = rng.randint(0, 2, n)
    treat = (X["segment"] == "b").to_numpy()
    y = X["x0"].to_numpy() + treatment * np.where(treat, 2.0, -2.0)

    encode_segment = make_column_transformer(
        (OneHotEncoder(), ["segment"]), remainder="passthrough"
    )
    learner = PolicyLearner(
        outcome_learner=make_pipeline(
            encode_segment, DecisionTreeRegressor(random_state=RANDOM_SEED)
        ),
        treatment_learner=make_pipeline(encode_segment, LogisticRegression()),
        policy_learner=HistGradientBoostingClassifier(
            categorical_features="from_dtype", random_state=RANDOM_SEED
        ),
        random_state=RANDOM_SEED,
    )
    learner.fit(X=X, treatment=treatment, y=y)

    np.testing.assert_array_equal(learner.model_pi.feature_names_in_, X.columns)
    np.testing.assert_array_equal(learner.predict(X), np.where(treat, 1, -1))
    np.testing.assert_array_equal(learner.predict_proba(X) > 0.5, treat)


def test_outcome_model_gets_the_same_dtypes_in_fit_and_predict():
    seen = []

    class RecordingRegressor(LinearRegression):
        def fit(self, X, y):
            seen.append(X.dtypes.tolist())
            return super().fit(X, y)

        def predict(self, X):
            seen.append(X.dtypes.tolist())
            return super().predict(X)

    X = pd.DataFrame({"x0": np.arange(20.0)})
    PolicyLearner(outcome_learner=RecordingRegressor(), n_fold=2).fit(
        X=X, treatment=np.tile([0, 1], 10), y=np.arange(20.0), p=np.full(20, 0.5)
    )

    assert len(seen) == 8
    assert all(dtypes == seen[0] for dtypes in seen)


@pytest.mark.parametrize(
    "columns",
    [["x0", 1], ["x0", "x0"], ["x0", np.str_("x1")], [np.str_("x0"), np.str_("x1")]],
)
def test_dataframe_with_irregular_column_labels_matches_array(columns):
    rng = np.random.RandomState(RANDOM_SEED)
    X = pd.DataFrame(rng.randn(600, 2), columns=pd.Index(columns, dtype=object))
    treatment = rng.randint(0, 2, len(X))
    y = X.iloc[:, 0].to_numpy() * treatment + rng.randn(len(X))

    predictions = [
        PolicyLearner(
            outcome_learner=LinearRegression(),
            policy_learner=DecisionTreeClassifier(
                max_depth=2, random_state=RANDOM_SEED
            ),
            random_state=RANDOM_SEED,
        )
        .fit(X=features, treatment=treatment, y=y)
        .predict(features)
        for features in (X, X.to_numpy())
    ]

    np.testing.assert_array_equal(*predictions)


@pytest.mark.parametrize("seed", [None, RANDOM_SEED, "rng"])
def test_fit_nuisance_models_share_folds(seed):
    random_state = np.random.RandomState(RANDOM_SEED) if seed == "rng" else seed
    rng = np.random.default_rng(RANDOM_SEED)
    n = 100
    X = np.arange(n, dtype=float).reshape(-1, 1)
    treatment = rng.permutation(np.repeat([0, 1], n // 2))
    y = rng.normal(size=n)
    seen = {"outcome": {}, "propensity": {}}

    class OutcomeRecorder:
        def fit(self, X_w, y_train):
            self.rows_ = tuple(int(v) for v in X_w[:, 0])
            self.mean_ = float(np.mean(y_train))
            return self

        def predict(self, X_w):
            for row in X_w[:, 0]:
                seen["outcome"][int(row)] = self.rows_
            # Return treatment-dependent values so tau_pred is non-zero.
            return self.mean_ + X_w[:, 1]

    class PropensityRecorder:
        def fit(self, X_train, w_train):
            self.rows_ = tuple(int(v) for v in X_train[:, 0])
            self.rate_ = float(np.mean(w_train))
            return self

        def predict_proba(self, X_test):
            for row in X_test[:, 0]:
                seen["propensity"][int(row)] = self.rows_
            return np.column_stack(
                (
                    np.full(len(X_test), 1.0 - self.rate_),
                    np.full(len(X_test), self.rate_),
                )
            )

    learner = PolicyLearner(
        outcome_learner=OutcomeRecorder(),
        treatment_learner=PropensityRecorder(),
        n_fold=5,
        random_state=random_state,
    )
    learner.fit(X, treatment=treatment, y=y)

    assert len(seen["outcome"]) == n
    assert len(seen["propensity"]) == n
    for row in range(n):
        assert row not in seen["outcome"][row]
        assert seen["outcome"][row] == seen["propensity"][row]
