import numpy as np
import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from causalml.metrics.cate_scoring import (
    compute_dr_pseudo_outcomes,
    dr_score,
    plug_in_t_score,
    rlearner_score,
)
from causalml.propensity import compute_r_residuals
from causalml.metrics.rate import rate_score

try:
    from tests.const import RANDOM_SEED
except ImportError:
    RANDOM_SEED = 42


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(RANDOM_SEED)
    n, p = 2000, 5
    X = rng.normal(0, 1, (n, p))
    tau = 1.0 + X[:, 0]
    e = np.clip(0.5 + 0.1 * X[:, 1], 0.1, 0.9)
    w = rng.binomial(1, e)
    mu0 = X[:, 2]
    y = mu0 + w * tau + rng.normal(0, 0.5, n)

    perfect_model = tau
    noisy_model = tau + rng.normal(0, 1.0, n)
    bad_model = rng.normal(0, 1, n)

    df = pd.DataFrame(
        {
            "y": y,
            "w": w,
            "perfect_model": perfect_model,
            "noisy_model": noisy_model,
            "bad_model": bad_model,
        }
    )
    return df, X


def test_compute_dr_pseudo_outcomes_shape(synthetic_data):
    df, X = synthetic_data
    phi = compute_dr_pseudo_outcomes(
        X,
        df["w"],
        df["y"],
        learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )
    assert phi.shape == (len(df),)
    assert np.isfinite(phi).all()


@pytest.mark.parametrize(
    "bounds", [(0.9, 0.1), (0.5, 0.5), (0, 0.9), (0.1, 1), (0.1, np.nan), (0.1,)]
)
def test_compute_dr_pseudo_outcomes_rejects_invalid_clip_bounds(bounds):
    with pytest.raises(ValueError, match="clip_bounds must"):
        compute_dr_pseudo_outcomes(
            X=np.arange(4)[:, None],
            treatment=[0, 0, 1, 1],
            y=[0, 1, 2, 3],
            p=np.full(4, 0.5),
            learner=LinearRegression(),
            n_folds=2,
            p_clip_bounds=bounds,
        )


@pytest.mark.parametrize("invalid", [2, -1, np.nan])
def test_binary_cate_scores_reject_invalid_treatment(invalid):
    w = np.tile([0, 1, invalid], 4)
    X = np.arange(len(w))[:, None]
    df = pd.DataFrame({"w": w, "y": np.tile([0, 1, 10], 4), "model": 1.0})
    p = np.full(len(w), 0.5)
    kwargs = dict(learner=LinearRegression(), n_folds=2, random_state=RANDOM_SEED)

    with pytest.raises(ValueError, match="treatment.*0 or 1"):
        compute_dr_pseudo_outcomes(X, w, df["y"], p=p, **kwargs)
    with pytest.raises(ValueError, match="treatment.*0 or 1"):
        dr_score(df, X=X, p=p, **kwargs)
    with pytest.raises(ValueError, match="treatment.*0 or 1"):
        plug_in_t_score(df, X=X, **kwargs)
    with pytest.raises(ValueError, match="treatment.*0 or 1"):
        rlearner_score(
            df,
            X=X,
            outcome_learner=LinearRegression(),
            propensity_learner=DummyClassifier(),
            n_folds=2,
            random_state=RANDOM_SEED,
        )


def test_binary_cate_scores_accept_boolean_treatment():
    w = np.tile([False, True], 4)
    X = np.arange(len(w))[:, None]
    df = pd.DataFrame({"w": w, "y": w.astype(float), "model": 1.0})
    kwargs = dict(learner=LinearRegression(), n_folds=2, random_state=RANDOM_SEED)
    scores = dr_score(df, X=X, p=np.full(len(w), 0.5), **kwargs)
    assert scores["model"] == pytest.approx(0)
    assert plug_in_t_score(df, X=X, **kwargs)["model"] == pytest.approx(0)
    scores = rlearner_score(
        df,
        X=np.zeros((len(w), 1)),
        outcome_learner=LinearRegression(),
        propensity_learner=DummyClassifier(),
        n_folds=2,
        random_state=RANDOM_SEED,
    )
    assert scores["model"] == pytest.approx(0)


def test_rlearner_score_ignores_treatment_with_precomputed_residuals():
    df = pd.DataFrame({"w": [0, 1, 2], "model": 1.0, "yr": 2.0, "wr": 0.5})
    scores = rlearner_score(df, y_residual_col="yr", w_residual_col="wr")
    assert scores["model"] == pytest.approx(2.25)


def test_dr_score_keeps_repeated_users_out_of_training_folds():
    class CheckHeldOutUsers(LinearRegression):
        def fit(self, X, y):
            self.training_users = set(X[:, 0])
            return super().fit(X, y)

        def predict(self, X):
            assert self.training_users.isdisjoint(X[:, 0])
            return super().predict(X)

    users = np.tile(np.arange(24), 3)
    treatment = users % 2
    df = pd.DataFrame({"w": treatment, "y": treatment, "unit_effect": 1.0})
    scores = dr_score(
        df,
        X=users[:, None],
        p=np.full(len(df), 0.5),
        learner=CheckHeldOutUsers(),
        groups=users,
        n_folds=3,
        random_state=RANDOM_SEED,
    )
    assert scores["unit_effect"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "groups, message",
    [
        ([0, 0, 0, 0], "at least n_folds groups"),
        ([0, 0, 1, 1], "both treatment arms"),
        ([0, 1, 2], "one non-missing ID per row"),
    ],
)
def test_compute_dr_pseudo_outcomes_rejects_invalid_groups(groups, message):
    with pytest.raises(ValueError, match=message):
        compute_dr_pseudo_outcomes(
            np.arange(4)[:, None],
            treatment=[0, 0, 1, 1],
            y=[0, 1, 2, 3],
            p=np.full(4, 0.5),
            groups=groups,
            n_folds=2,
        )


@pytest.mark.parametrize("shape", [(9,), (7,), (8, 1), (1, 8), (8, 2), (1,), ()])
def test_dr_pseudo_outcomes_reject_invalid_propensity_shape(shape):
    X = np.arange(8.0)[:, None]
    df = pd.DataFrame({"w": np.tile([0, 1], 4), "y": np.arange(8.0), "model": 1.0})
    p = np.full(shape, 0.5)
    options = {"p": p, "learner": LinearRegression(), "n_folds": 2}

    with pytest.raises(ValueError, match=r"p must have shape \(8,\)") as error:
        compute_dr_pseudo_outcomes(X, df["w"], df["y"], **options)
    assert f"had shape {shape}" in str(error.value)
    assert ("p.ravel()" in str(error.value)) == (shape == (8, 1))

    with pytest.raises(ValueError, match="p must have shape"):
        dr_score(df, X=X, **options)

    # p is unused, and so not validated, with precomputed pseudo-outcomes.
    assert dr_score(df.assign(phi=1.0), pseudo_outcome_col="phi", p=p)["model"] == 0


@pytest.mark.parametrize(
    "convert", [list, lambda p: pd.Series(p, index=np.arange(8)[::-1])]
)
def test_dr_pseudo_outcomes_match_propensity_by_position(convert):
    p = np.linspace(0.2, 0.8, 8)
    kwargs = {
        "X": np.arange(8.0)[:, None],
        "treatment": np.tile([0, 1], 4),
        "y": np.arange(8.0) ** 2,
        "learner": LinearRegression(),
        "n_folds": 2,
        "random_state": RANDOM_SEED,
    }
    np.testing.assert_array_equal(
        compute_dr_pseudo_outcomes(p=convert(p), **kwargs),
        compute_dr_pseudo_outcomes(p=p, **kwargs),
    )


@pytest.mark.parametrize(
    "y",
    [np.arange(7.0), np.arange(9.0), pd.Series(np.arange(9.0)), np.ones((8, 1))],
    ids=["short", "long", "long_series", "column"],
)
def test_dr_pseudo_outcomes_reject_invalid_outcome_shape(y):
    class FailOnFit(LinearRegression):
        def fit(self, X, y):
            pytest.fail("a learner was fitted before y was validated")

    with pytest.raises(ValueError, match=r"y must have shape \(8,\)") as error:
        compute_dr_pseudo_outcomes(
            np.arange(8.0)[:, None],
            treatment=np.tile([0, 1], 4),
            y=y,
            p=np.full(8, 0.5),
            learner=FailOnFit(),
            n_folds=2,
        )
    assert f"had shape {y.shape}" in str(error.value)
    assert ("y.ravel()" in str(error.value)) == (y.shape == (8, 1))


def test_compute_dr_pseudo_outcomes_recovers_ate(synthetic_data):
    df, X = synthetic_data
    phi = compute_dr_pseudo_outcomes(
        X,
        df["w"],
        df["y"],
        learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )
    # With a well-specified outcome model the DR pseudo-outcome mean should
    # recover the true ATE. Tolerance is loose (not ~0.05) because AIPW is a
    # high-variance functional: a handful of cross-fitted, near-boundary
    # propensities inflate the mean even after p_clip_bounds trimming.
    true_ate = (1.0 + X[:, 0]).mean()
    assert abs(phi.mean() - true_ate) < 0.75


def test_dr_score_returns_series(synthetic_data):
    df, X = synthetic_data
    scores = dr_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert isinstance(scores, pd.Series)
    assert set(scores.index) == {"perfect_model", "noisy_model", "bad_model"}


def test_dr_score_ranks_perfect_model_lowest(synthetic_data):
    df, X = synthetic_data
    scores = dr_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert scores["perfect_model"] < scores["noisy_model"] < scores["bad_model"]


def test_dr_score_with_precomputed_pseudo_outcomes(synthetic_data):
    df, X = synthetic_data
    phi = compute_dr_pseudo_outcomes(
        X,
        df["w"],
        df["y"],
        learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )
    df_with_phi = df.assign(dr_pseudo_outcome=phi)
    scores = dr_score(
        df_with_phi, pseudo_outcome_col="dr_pseudo_outcome", random_state=RANDOM_SEED
    )
    assert scores["perfect_model"] < scores["bad_model"]


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_dr_score_integer_pseudo_outcomes_do_not_overflow(dtype):
    df = pd.DataFrame({"proxy": [0, 16], "near": [1, 15], "far": [16, 0]}, dtype=dtype)

    loss = dr_score(df, pseudo_outcome_col="proxy")

    assert loss["near"] == 1
    assert loss["far"] == 256


def test_dr_score_shares_pseudo_outcomes_with_rate_score(synthetic_data):
    # The same pseudo-outcomes should be usable both for dr_score() and as
    # rate_score()'s treatment_effect_col, without re-fitting nuisances twice.
    df, X = synthetic_data
    phi = compute_dr_pseudo_outcomes(
        X,
        df["w"],
        df["y"],
        learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )
    df_with_phi = df.assign(tau=phi)
    rate = rate_score(df_with_phi.drop(columns=["w"]), treatment_effect_col="tau")
    dr = dr_score(
        df_with_phi.rename(columns={"tau": "dr_pseudo_outcome"}),
        pseudo_outcome_col="dr_pseudo_outcome",
    )
    assert rate["perfect_model"] > 0
    assert dr["perfect_model"] < dr["bad_model"]


def test_dr_score_missing_X_and_pseudo_outcome_raises(synthetic_data):
    df, _ = synthetic_data
    with pytest.raises(ValueError):
        dr_score(df, treatment_col="w", outcome_col="y")


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_bootstrap": 1}, "n_bootstrap"),
        ({"alpha": 0}, "alpha"),
        ({"alpha": 1}, "alpha"),
    ],
)
def test_dr_score_rejects_invalid_bootstrap_args_only_for_ci(kwargs, message):
    df = pd.DataFrame({"proxy": [0, 1, 0, 1], "model": [0, 1, 1, 0]})
    with pytest.raises(ValueError, match=message):
        dr_score(df, pseudo_outcome_col="proxy", return_ci=True, **kwargs)

    loss = dr_score(df, pseudo_outcome_col="proxy", **kwargs)
    assert loss["model"] == 0.5


def test_dr_score_return_ci_returns_dataframe(synthetic_data):
    df, X = synthetic_data
    result = dr_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"dr_loss", "se", "ci_lower", "ci_upper"}


def test_dr_score_ci_bounds_ordered(synthetic_data):
    df, X = synthetic_data
    result = dr_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert (result["ci_lower"] < result["dr_loss"]).all()
    assert (result["ci_upper"] > result["dr_loss"]).all()


def test_plug_in_t_score_returns_series(synthetic_data):
    df, X = synthetic_data
    scores = plug_in_t_score(
        df,
        X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert isinstance(scores, pd.Series)
    assert set(scores.index) == {"perfect_model", "noisy_model", "bad_model"}


def test_plug_in_t_score_ranks_perfect_model_lowest(synthetic_data):
    df, X = synthetic_data
    scores = plug_in_t_score(
        df,
        X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert scores["perfect_model"] < scores["noisy_model"] < scores["bad_model"]


def test_plug_in_t_score_return_ci_returns_dataframe(synthetic_data):
    df, X = synthetic_data
    result = plug_in_t_score(
        df,
        X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {
        "plug_in_t_loss",
        "se",
        "ci_lower",
        "ci_upper",
    }


def test_plug_in_t_score_missing_columns_raises(synthetic_data):
    df, X = synthetic_data
    with pytest.raises(ValueError):
        plug_in_t_score(df.drop(columns=["w"]), X, treatment_col="w", outcome_col="y")


def test_compute_dr_pseudo_outcomes_handles_imbalanced_treatment():
    rng = np.random.default_rng(RANDOM_SEED)

    n, p = 200, 5
    X = rng.normal(size=(n, p))

    w = np.zeros(n, dtype=int)
    w[rng.choice(n, 10, replace=False)] = 1

    y = rng.normal(size=n)

    phi = compute_dr_pseudo_outcomes(
        X,
        w,
        y,
        learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )

    assert phi.shape == (n,)
    assert np.isfinite(phi).all()


def test_plug_in_t_score_handles_imbalanced_treatment():
    rng = np.random.default_rng(RANDOM_SEED)

    n, p = 200, 5
    X = rng.normal(size=(n, p))

    w = np.zeros(n, dtype=int)
    w[rng.choice(n, 10, replace=False)] = 1

    y = rng.normal(size=n)

    df = pd.DataFrame(
        {
            "y": y,
            "w": w,
            "model_1": rng.normal(size=n),
            "model_2": rng.normal(size=n),
        }
    )

    scores = plug_in_t_score(
        df,
        X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )

    assert isinstance(scores, pd.Series)
    assert np.isfinite(scores.values).all()


def test_dr_score_and_plug_in_t_score_all_finite(synthetic_data):
    df, X = synthetic_data
    dr = dr_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    t = plug_in_t_score(
        df,
        X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert np.isfinite(dr.values).all()
    assert np.isfinite(t.values).all()


def test_compute_r_residuals_shape(synthetic_data):
    df, X = synthetic_data
    y_residual, w_residual = compute_r_residuals(
        X,
        df["w"],
        df["y"],
        outcome_learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )
    assert y_residual.shape == (len(df),)
    assert w_residual.shape == (len(df),)
    assert np.isfinite(y_residual).all()
    assert np.isfinite(w_residual).all()


@pytest.mark.parametrize("score", [dr_score, plug_in_t_score])
def test_cate_score_keeps_dataframe_columns(score):
    X = pd.DataFrame({"age": np.arange(20)}, index=np.arange(100, 120))
    w = np.tile([0, 1], 10)
    df = pd.DataFrame({"w": w, "y": X["age"].to_numpy() + w, "model": 1.0})
    learner = make_pipeline(
        make_column_transformer(("passthrough", ["age"])), LinearRegression()
    )
    kwargs = {"p": np.full(len(X), 0.5)} if score is dr_score else {}

    scores = score(df, X=X, learner=learner, random_state=RANDOM_SEED, **kwargs)

    assert scores["model"] == pytest.approx(0.0)


def test_compute_r_residuals_keeps_dataframe_columns(synthetic_data):
    df, X = synthetic_data
    X = pd.DataFrame(X).add_prefix("x")
    X["city"] = pd.Categorical(np.where(X["x0"] > 0, "a", "b"))
    encode = make_column_transformer(
        (OneHotEncoder(), ["city"]), remainder="passthrough"
    )

    y_residual, w_residual = compute_r_residuals(
        X,
        df["w"],
        df["y"],
        outcome_learner=make_pipeline(encode, LinearRegression()),
        propensity_learner=make_pipeline(encode, LogisticRegression()),
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    assert np.isfinite(y_residual).all()
    assert np.isfinite(w_residual).all()


def test_rlearner_score_returns_series(synthetic_data):
    df, X = synthetic_data
    scores = rlearner_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        outcome_learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert isinstance(scores, pd.Series)
    assert set(scores.index) == {"perfect_model", "noisy_model", "bad_model"}


def test_rlearner_score_ranks_perfect_model_lowest(synthetic_data):
    df, X = synthetic_data
    scores = rlearner_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        outcome_learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert scores["perfect_model"] < scores["noisy_model"] < scores["bad_model"]


def test_rlearner_score_with_precomputed_residuals(synthetic_data):
    df, X = synthetic_data
    y_residual, w_residual = compute_r_residuals(
        X,
        df["w"],
        df["y"],
        outcome_learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )
    df_with_residuals = df.assign(y_resid=y_residual, w_resid=w_residual)
    scores = rlearner_score(
        df_with_residuals,
        y_residual_col="y_resid",
        w_residual_col="w_resid",
        random_state=RANDOM_SEED,
    )
    assert scores["perfect_model"] < scores["bad_model"]


def test_rlearner_score_avoids_overflow_with_integer_residuals():
    df = pd.DataFrame(
        {"near": [1, 1], "far": [16, 16], "ry": [0, 0], "rw": [1, -1]},
        dtype=np.int8,
    )

    scores = rlearner_score(df, y_residual_col="ry", w_residual_col="rw")

    assert scores["near"] == 1
    assert scores["far"] == 256


def test_rlearner_score_missing_X_and_residuals_raises(synthetic_data):
    df, _ = synthetic_data
    with pytest.raises(ValueError):
        rlearner_score(df, treatment_col="w", outcome_col="y")


def test_rlearner_score_return_ci_returns_dataframe(synthetic_data):
    df, X = synthetic_data
    result = rlearner_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        outcome_learner=LinearRegression(),
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"r_loss", "se", "ci_lower", "ci_upper"}


def test_rlearner_score_ci_bounds_ordered(synthetic_data):
    df, X = synthetic_data
    result = rlearner_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        outcome_learner=LinearRegression(),
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert (result["ci_lower"] < result["r_loss"]).all()
    assert (result["ci_upper"] > result["r_loss"]).all()


def test_compute_r_residuals_handles_imbalanced_treatment():
    rng = np.random.default_rng(RANDOM_SEED)

    n, p = 200, 5
    X = rng.normal(size=(n, p))

    w = np.zeros(n, dtype=int)
    w[rng.choice(n, 10, replace=False)] = 1

    y = rng.normal(size=n)

    y_residual, w_residual = compute_r_residuals(
        X,
        w,
        y,
        outcome_learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )

    assert y_residual.shape == (n,)
    assert w_residual.shape == (n,)
    assert np.isfinite(y_residual).all()
    assert np.isfinite(w_residual).all()


def test_rlearner_score_handles_imbalanced_treatment():
    rng = np.random.default_rng(RANDOM_SEED)

    n, p = 200, 5
    X = rng.normal(size=(n, p))

    w = np.zeros(n, dtype=int)
    w[rng.choice(n, 10, replace=False)] = 1

    y = rng.normal(size=n)

    df = pd.DataFrame(
        {
            "y": y,
            "w": w,
            "model_1": rng.normal(size=n),
            "model_2": rng.normal(size=n),
        }
    )

    scores = rlearner_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        outcome_learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
    )

    assert isinstance(scores, pd.Series)
    assert np.isfinite(scores.values).all()


def test_dr_plug_in_t_and_rlearner_score_all_finite(synthetic_data):
    df, X = synthetic_data
    dr = dr_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    t = plug_in_t_score(
        df,
        X,
        treatment_col="w",
        outcome_col="y",
        learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    r = rlearner_score(
        df,
        X=X,
        treatment_col="w",
        outcome_col="y",
        outcome_learner=LinearRegression(),
        random_state=RANDOM_SEED,
    )
    assert np.isfinite(dr.values).all()
    assert np.isfinite(t.values).all()
    assert np.isfinite(r.values).all()


def test_compute_r_residuals_skips_propensity_when_w_residual_not_needed(
    synthetic_data,
):
    df, X = synthetic_data
    y_residual, w_residual = compute_r_residuals(
        X,
        df["w"],
        df["y"],
        outcome_learner=LinearRegression(),
        n_folds=5,
        random_state=RANDOM_SEED,
        compute_w_residual=False,
    )
    assert y_residual.shape == (len(df),)
    assert np.isfinite(y_residual).all()
    assert w_residual is None


def test_compute_r_residuals_accepts_split_iterator():
    fit_rows = []

    class RecordingClassifier(DummyClassifier):
        def fit(self, X, y):
            fit_rows.append(X[:, 0].tolist())
            return super().fit(X, y)

    first, second = np.arange(4), np.arange(4, 8)
    treatment = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    _, w_residual = compute_r_residuals(
        np.arange(8.0)[:, None],
        treatment=treatment,
        y=np.arange(8.0),
        outcome_learner=LinearRegression(),
        propensity_learner=RecordingClassifier(),
        n_jobs=1,
        splits=iter([(first, second), (second, first)]),
    )

    assert fit_rows == [first.tolist(), second.tolist()]
    # The treated share is 1/4 in the first half and 3/4 in the second.
    np.testing.assert_allclose(w_residual, treatment - np.repeat([0.75, 0.25], 4))


@pytest.mark.parametrize("splits", [2, KFold(2)])
@pytest.mark.parametrize(
    "kwargs", [{"p": np.full(8, 0.5)}, {"compute_w_residual": False}]
)
def test_compute_r_residuals_accepts_cv_without_a_propensity_fit(splits, kwargs):
    X = np.arange(8.0)[:, None]
    residuals = [
        compute_r_residuals(
            X,
            treatment=np.tile([0, 1], 4),
            y=X[:, 0] ** 2,
            outcome_learner=LinearRegression(),
            propensity_learner=None,
            splits=s,
            **kwargs,
        )
        for s in (splits, list(KFold(2).split(X)))
    ]
    np.testing.assert_equal(residuals[0], residuals[1])


@pytest.mark.parametrize(
    "shape, valid",
    [
        ((6,), True),
        ((6, 1), False),
        ((), False),
        ((1,), False),
        ((5,), False),
        ((1, 1), False),
        ((1, 6), False),
        ((5, 1), False),
        ((6, 2), False),
        ((6, 6), False),
        ((6, 1, 1), False),
    ],
)
def test_compute_r_residuals_validates_propensity_shape(shape, valid):
    treatment = np.tile([0, 1], 3)
    p = np.linspace(0.2, 0.7, int(np.prod(shape))).reshape(shape)
    kwargs = {
        "X": np.arange(6.0)[:, None],
        "treatment": treatment,
        "y": np.arange(6.0),
        "outcome_learner": LinearRegression(),
        "p": p,
        "n_folds": 2,
        "random_state": RANDOM_SEED,
    }

    if valid:
        _, w_residual = compute_r_residuals(**kwargs)
        np.testing.assert_array_equal(w_residual, treatment - p.ravel())
    else:
        with pytest.raises(ValueError, match="p must have shape"):
            compute_r_residuals(**kwargs)

    # p is unused, and so not validated, when only y_residual is requested.
    y_residual, w_residual = compute_r_residuals(compute_w_residual=False, **kwargs)
    assert y_residual.shape == (6,)
    assert w_residual is None


@pytest.mark.parametrize("prediction", ["vector", "column", "proba"])
@pytest.mark.parametrize("y_shape", [(6,), (6, 1)])
@pytest.mark.parametrize("treatment_shape", [(6,), (6, 1)])
def test_compute_r_residuals_accepts_single_columns(
    treatment_shape, y_shape, prediction
):
    class PredictX(DummyClassifier):
        def predict(self, X):
            return X if prediction == "column" else X[:, 0]

        def predict_proba(self, X):
            return np.hstack([1 - X, X])

    X = np.linspace(0.1, 0.6, 6)[:, None]
    # With y equal to treatment, every stratified training fold has both classes.
    treatment = y = np.tile([0, 1], 3)

    y_residual, w_residual = compute_r_residuals(
        X,
        treatment=treatment.reshape(treatment_shape),
        y=y.reshape(y_shape),
        outcome_learner=PredictX(),
        p=np.full(6, 0.5),
        method="predict_proba" if prediction == "proba" else "predict",
        n_folds=2,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    # Both are vectors, so the R-loss pairs them row by row.
    np.testing.assert_array_equal(y_residual, y - X[:, 0])
    np.testing.assert_array_equal(w_residual, treatment - 0.5)


@pytest.mark.parametrize("n_outputs", [1, 2])
def test_compute_r_residuals_preserves_regression_target_shape(n_outputs):
    X = np.arange(12.0)[:, None]
    treatment = np.tile([0, 1], 6)
    y = np.hstack([X, 2 * X])[:, :n_outputs]
    residual, _ = compute_r_residuals(
        X,
        treatment=treatment,
        y=y,
        outcome_learner=MultiOutputRegressor(LinearRegression()),
        p=np.full(len(X), 0.5),
        n_folds=2,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    expected = np.zeros(len(X)) if n_outputs == 1 else np.zeros_like(y)
    np.testing.assert_allclose(residual, expected, atol=1e-12)


def test_compute_dr_pseudo_outcomes_without_learner(synthetic_data):
    df, X = synthetic_data
    result = compute_dr_pseudo_outcomes(
        X,
        treatment=df["w"],
        y=df["y"],
        random_state=RANDOM_SEED,
    )
    assert result is not None
    assert np.isfinite(result).all()


def test_dr_score_without_learner(synthetic_data):
    df, X = synthetic_data
    result = dr_score(
        df,
        X=X,
        outcome_col="y",
        treatment_col="w",
        random_state=RANDOM_SEED,
    )
    assert result is not None
    assert result["perfect_model"] < result["noisy_model"] < result["bad_model"]


def test_plug_in_t_score_without_learner(synthetic_data):
    df, X = synthetic_data
    result = plug_in_t_score(
        df,
        X=X,
        outcome_col="y",
        treatment_col="w",
        random_state=RANDOM_SEED,
    )
    assert result is not None
    assert result["perfect_model"] < result["noisy_model"] < result["bad_model"]


def test_rlearner_score_without_learner(synthetic_data):
    df, X = synthetic_data
    result = rlearner_score(
        df,
        X=X,
        outcome_col="y",
        treatment_col="w",
        random_state=RANDOM_SEED,
    )
    assert result is not None
    assert result["perfect_model"] < result["noisy_model"] < result["bad_model"]


def test_dr_score_missing_one_learner(synthetic_data):
    df, X = synthetic_data
    with pytest.raises(
        ValueError,
        match=".*Specify both `control_outcome_learner` and `treatment_outcome_learner`, or neither.*",
    ):
        dr_score(
            df,
            X=X,
            outcome_col="y",
            treatment_col="w",
            control_outcome_learner=LinearRegression(),
            random_state=RANDOM_SEED,
        )


@pytest.mark.parametrize("return_ci", [False, True])
def test_cate_scores_reject_missing_predictions(return_ci):
    df = pd.DataFrame({"complete": [0.9] * 4, "partial": [1.0, 1.0, 1.0, np.nan]})
    options = dict(return_ci=return_ci, n_bootstrap=10, random_state=RANDOM_SEED)

    with pytest.raises(ValueError, match="missing"):
        dr_score(df.assign(phi=1.0), pseudo_outcome_col="phi", **options)

    with pytest.raises(ValueError, match="missing"):
        plug_in_t_score(
            df.assign(w=[0, 1, 0, 1], y=[0, 1, 0, 1]),
            X=np.zeros((4, 1)),
            learner=LinearRegression(),
            n_folds=2,
            **options,
        )

    with pytest.raises(ValueError, match="missing"):
        rlearner_score(
            df.assign(yr=0.5, wr=0.5),
            y_residual_col="yr",
            w_residual_col="wr",
            **options,
        )


@pytest.mark.parametrize("method", ["predict_prob", "invalid"])
def test_compute_r_residuals_rejects_invalid_method(synthetic_data, method):
    df, X = synthetic_data

    with pytest.raises(
        ValueError,
        match="method must be either 'predict' or 'predict_proba'",
    ):
        compute_r_residuals(
            X,
            df["w"],
            df["y"],
            outcome_learner=LinearRegression(),
            method=method,
            n_folds=5,
            random_state=RANDOM_SEED,
            compute_w_residual=False,
        )
