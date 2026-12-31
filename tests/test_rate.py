from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pytest

from causalml.metrics.rate import get_toc, rate_score, plot_toc

# Use project-wide constant instead of hardcoded seed
try:
    from tests.const import RANDOM_SEED
except ImportError:
    RANDOM_SEED = 42


@pytest.fixture
def synthetic_df():
    rng = np.random.default_rng(RANDOM_SEED)
    n = 500
    tau = rng.normal(1.0, 0.5, n)
    return pd.DataFrame(
        {
            "y": rng.normal(0, 1, n),
            "w": rng.integers(0, 2, n),
            "tau": tau,
            "perfect_model": tau,
            "random_model": rng.normal(0, 1, n),
        }
    )


@pytest.fixture
def rct_df():
    rng = np.random.default_rng(RANDOM_SEED)
    n = 2000
    tau = rng.uniform(0, 2, n)
    w = rng.integers(0, 2, n)
    y = tau * w + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "y": y,
            "w": w,
            "score": tau + rng.normal(0, 0.1, n),
        }
    )


def test_get_toc_errors_on_nan():
    df = pd.DataFrame(
        [[0, np.nan, 0.5], [1, np.nan, 0.1], [1, 1, 0.4], [0, 1, 0.3], [1, 1, 0.2]],
        columns=["w", "y", "pred"],
    )

    with pytest.raises(AssertionError):
        get_toc(df)


def test_get_toc_returns_dataframe(synthetic_df):
    toc = get_toc(synthetic_df, treatment_effect_col="tau")
    assert isinstance(toc, pd.DataFrame)


def test_get_toc_index_bounds(synthetic_df):
    toc = get_toc(synthetic_df, treatment_effect_col="tau")
    assert toc.index[0] == 0.0
    assert toc.index[-1] == 1.0


def test_get_toc_starts_at_zero(synthetic_df):
    toc = get_toc(synthetic_df, treatment_effect_col="tau")
    assert np.allclose(toc.iloc[0].values, 0.0)


def test_get_toc_ends_at_zero(synthetic_df):
    # TOC(1) = 0 by definition: subset ATE over full population equals overall ATE
    toc = get_toc(synthetic_df, treatment_effect_col="tau")
    assert np.allclose(toc.iloc[-1].values, 0.0, atol=1e-10)


def test_get_toc_model_cols_present(synthetic_df):
    toc = get_toc(synthetic_df, treatment_effect_col="tau")
    assert "perfect_model" in toc.columns
    assert "random_model" in toc.columns


def test_get_toc_perfect_model_positive_at_low_q(synthetic_df):
    toc = get_toc(synthetic_df, treatment_effect_col="tau")
    assert toc.loc[toc.index <= 0.15, "perfect_model"].mean() > 0


def test_get_toc_normalize_no_inf_or_nan(synthetic_df):
    # normalize=True previously divided by TOC(1) which is always zero —
    # now uses max(|TOC|) to avoid inf/NaN
    toc = get_toc(synthetic_df, treatment_effect_col="tau", normalize=True)
    assert not toc.isnull().any().any()
    assert np.isfinite(toc.values).all()


def test_get_toc_normalize_max_abs_is_one(synthetic_df):
    toc = get_toc(synthetic_df, treatment_effect_col="tau", normalize=True)
    assert np.allclose(toc.abs().max(), 1.0)


@pytest.mark.parametrize(
    "data",
    [
        {"tau": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)},
        {"tau": [1, 0, 0, 0, 0, 0, 0]},
        {"y": [0.1, 0.7, 0.2, 0.9, 0.4, 0.3, 0.8], "w": [0, 1, 1, 0, 1, 0, 1]},
    ],
    ids=["float32_tau", "integer_tau", "observed_outcomes"],
)
@pytest.mark.parametrize("normalize", [False, True])
def test_get_toc_of_a_constant_model_is_exactly_zero(data, normalize):
    # The subset and overall ATEs can differ by rounding error, which
    # normalize=True would scale up to a curve that reaches 1 or -1.
    toc = get_toc(pd.DataFrame(data).assign(const=0.5), normalize=normalize)

    assert (toc["const"] == 0).all()


@pytest.mark.parametrize("normalize", [False, True])
def test_get_toc_of_a_constant_effect_is_exactly_zero(normalize):
    df = pd.DataFrame({"tau": 0.1, "model": range(7), "const": 0.5})
    toc = get_toc(df, normalize=normalize)

    assert (toc == 0).all(axis=None)


def test_get_toc_normalize_keeps_small_differences_between_effects():
    df = pd.DataFrame({"tau": [0.1 + 1e-9, 0.1, 0.1, 0.1], "model": [4, 3, 2, 1]})
    toc = get_toc(df, normalize=True)

    assert np.allclose(toc["model"], [0, 1, 1 / 3, 1 / 9, 0])


def test_get_toc_normalize_keeps_small_effects_and_partial_ties():
    df = pd.DataFrame({"tau": [3e-12, 1e-12, 0.0, 0.0], "model": [2, 2, 1, 1]})
    toc = get_toc(df, normalize=True)

    assert np.allclose(toc["model"], [0, 1, 1, 1 / 3, 0])


def test_get_toc_observed_outcomes(rct_df):
    toc = get_toc(rct_df, outcome_col="y", treatment_col="w")
    assert isinstance(toc, pd.DataFrame)
    assert "score" in toc.columns


def test_rate_score_returns_series(synthetic_df):
    result = rate_score(synthetic_df, treatment_effect_col="tau")
    assert isinstance(result, pd.Series)


def test_rate_score_autoc_perfect_model_positive(synthetic_df):
    scores = rate_score(synthetic_df, treatment_effect_col="tau", weighting="autoc")
    assert scores["perfect_model"] > 0


def test_rate_score_qini_perfect_model_positive(synthetic_df):
    scores = rate_score(synthetic_df, treatment_effect_col="tau", weighting="qini")
    assert scores["perfect_model"] > 0


def test_rate_score_perfect_beats_random(synthetic_df):
    scores = rate_score(synthetic_df, treatment_effect_col="tau", weighting="autoc")
    assert scores["perfect_model"] > scores["random_model"]


def test_rate_score_invalid_weighting_raises(synthetic_df):
    with pytest.raises(AssertionError):
        rate_score(synthetic_df, treatment_effect_col="tau", weighting="invalid")


def test_rate_score_constant_tau_near_zero():
    rng = np.random.default_rng(RANDOM_SEED)
    n = 2000
    df = pd.DataFrame(
        {
            "tau": np.ones(n),
            "random_score": rng.normal(0, 1, n),
        }
    )
    scores = rate_score(df, treatment_effect_col="tau", weighting="autoc")
    assert abs(scores["random_score"]) < 0.2


def test_rate_score_all_finite(synthetic_df):
    scores = rate_score(synthetic_df, treatment_effect_col="tau")
    assert np.isfinite(scores.values).all()


def test_rate_score_observed_outcomes(rct_df):
    scores = rate_score(rct_df, outcome_col="y", treatment_col="w")
    assert isinstance(scores, pd.Series)
    assert np.isfinite(scores.values).all()


def test_plot_toc(synthetic_df, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    ax = plot_toc(synthetic_df, treatment_effect_col="tau")
    assert isinstance(ax, plt.Axes)


def test_rate_score_return_ci_returns_dataframe(synthetic_df):
    result = rate_score(
        synthetic_df,
        treatment_effect_col="tau",
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"rate", "se", "ci_lower", "ci_upper", "p_value"}


def test_rate_score_ci_bounds_ordered(synthetic_df):
    result = rate_score(
        synthetic_df,
        treatment_effect_col="tau",
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert (result["ci_lower"] < result["rate"]).all()
    assert (result["ci_upper"] > result["rate"]).all()


def test_rate_score_p_value_range(synthetic_df):
    result = rate_score(
        synthetic_df,
        treatment_effect_col="tau",
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert (result["p_value"] >= 0).all()
    assert (result["p_value"] <= 1).all()


def test_rate_score_ci_qini_weighting(synthetic_df):
    result = rate_score(
        synthetic_df,
        treatment_effect_col="tau",
        weighting="qini",
        return_ci=True,
        n_bootstrap=50,
        random_state=RANDOM_SEED,
    )
    assert isinstance(result, pd.DataFrame)
    assert not result["se"].isnull().any()


@pytest.mark.parametrize("with_tau", [False, True])
def test_rate_score_of_a_constant_model_is_zero(with_tau):
    # Rows are stored with the largest treatment effect first; a constant score
    # must not pick that order up as a ranking.
    rng = np.random.default_rng(0)
    n = 2000
    tau = np.sort(rng.normal(1, 1, n))[::-1]
    w = rng.integers(0, 2, n)
    df = pd.DataFrame(
        {"y": rng.normal(0, 1, n) + w * tau, "w": w, "const": np.zeros(n)}
    )
    if with_tau:
        df = df.assign(tau=tau)[["tau", "const"]]

    assert rate_score(df)["const"] == pytest.approx(0, abs=1e-9)
