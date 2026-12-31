from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.tree import DecisionTreeRegressor

from causalml.metrics.visualize import (
    RANDOM_COL,
    auuc_score,
    get_cumgain,
    get_cumlift,
    get_qini,
    get_tmlegain,
    get_tmleqini,
    plot,
    plot_tmlegain,
    plot_tmleqini,
    qini_score,
)
from causalml.inference.meta import LRSRegressor

from .const import RANDOM_SEED


def test_visualize_get_cumlift_errors_on_nan():
    df = pd.DataFrame(
        [[0, np.nan, 0.5], [1, np.nan, 0.1], [1, 1, 0.4], [0, 1, 0.3], [1, 1, 0.2]],
        columns=["w", "y", "pred"],
    )

    with pytest.raises(Exception):
        get_cumlift(df)


@pytest.mark.parametrize("curve", [get_cumlift, get_cumgain, get_qini])
@pytest.mark.parametrize("tau", [np.nan, [1, np.nan, 1, 1]])
def test_incomplete_treatment_effects_use_observed_data(curve, tau):
    df = pd.DataFrame({"y": [1, 0, 1, 0], "w": [1, 0, 1, 0], "model": [4, 3, 2, 1]})
    pd.testing.assert_frame_equal(curve(df.assign(tau=tau)), curve(df))


@pytest.mark.parametrize("column", ["y", "tau"])
def test_qini_preserves_column_named_cumsum_tr(column):
    df = pd.DataFrame({"w": [0, 1, 0, 1], column: [1, 0, 1, 0], "model": [4, 3, 2, 1]})
    renamed = df.rename(columns={column: "cumsum_tr"})
    key = "outcome_col" if column == "y" else "treatment_effect_col"
    kwargs = {key: "cumsum_tr", "normalize": False}

    pd.testing.assert_frame_equal(
        get_qini(renamed, **kwargs), get_qini(df, normalize=False)
    )
    pd.testing.assert_series_equal(
        qini_score(renamed, **kwargs), qini_score(df, normalize=False)
    )


def _zero_endpoint_data():
    n = 20
    tau = np.r_[np.ones(10), -np.ones(10)]

    return pd.DataFrame(
        {
            "y": np.tile([0, 1], n // 2),
            "w": np.tile([1, 0], n // 2),
            "tau": tau,
            "model": tau.copy(),
        }
    )


@pytest.mark.parametrize("curve", [get_cumgain, get_qini])
def test_normalization_rejects_zero_endpoint(curve):
    df = _zero_endpoint_data()

    with pytest.raises(ValueError, match="normalization scale is zero"):
        curve(df, normalize=True)


@pytest.mark.parametrize("score", [auuc_score, qini_score])
def test_uplift_scores_reject_zero_normalization_endpoint(score):
    df = _zero_endpoint_data()

    with pytest.raises(ValueError, match="normalization scale is zero"):
        score(df)


@pytest.mark.parametrize("score", [auuc_score, qini_score])
@pytest.mark.parametrize("scale, shift", [(1, 0), (1e-9, 0), (1, 1e6)])
@pytest.mark.parametrize("oracle", [False, True])
def test_uplift_scores_reject_endpoint_that_rounds_to_nonzero(
    score, scale, shift, oracle
):
    # Both arms have the same outcomes in another order, so the effect is 0, but the
    # two sums usually differ in the last digits.
    for seed in range(20):
        rng = np.random.RandomState(seed)
        y = rng.rand(50).round(2) * scale
        df = pd.DataFrame({"w": np.repeat([1, 0], 50), "model": rng.rand(100)})
        if oracle:
            df["tau"] = np.r_[y, -rng.permutation(y)]
        df["y"] = np.r_[y, rng.permutation(y)] + shift

        with pytest.raises(ValueError, match="normalization scale is zero"):
            score(df)


@pytest.mark.parametrize("score", [auuc_score, qini_score])
@pytest.mark.parametrize("column", ["y", "tau"])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_uplift_scores_reject_endpoint_that_is_not_finite(score, column, value):
    rng = np.random.RandomState(RANDOM_SEED)
    df = pd.DataFrame({"w": rng.randint(0, 2, 100), "model": rng.rand(100)})
    df["y"] = rng.rand(100) + df["w"]
    if column == "tau":
        df["tau"] = 1.0
    df.loc[5, column] = value

    with pytest.raises(ValueError, match="normalization scale is not finite"):
        score(df)


@pytest.mark.parametrize("score", [auuc_score, qini_score])
def test_uplift_scores_normalize_small_effects(score):
    rng = np.random.RandomState(RANDOM_SEED)
    df = pd.DataFrame({"w": rng.randint(0, 2, 1000), "model": rng.rand(1000)})
    expected = score(df.assign(y=1.0 + df["w"]))
    result = score(df.assign(y=1.0 + 1e-9 * df["w"]))
    np.testing.assert_allclose(result, expected, atol=1e-3)


@pytest.mark.parametrize("curve", [get_tmlegain, get_tmleqini])
def test_tmle_normalization_rejects_zero_ate(curve):
    n = 100
    df = pd.DataFrame(
        {
            "x": np.linspace(-2, 2, n),
            "y": np.zeros(n),
            "w": np.tile([0, 1], n // 2),
            "p": 0.5,
            "model": np.linspace(-2, 2, n),
        }
    )

    with pytest.raises(ValueError, match="normalization scale is zero"):
        curve(
            df,
            inference_col=["x"],
            learner=LinearRegression(),
            cv=KFold(n_splits=2),
            normalize=True,
        )


def test_plot_tmlegain(generate_regression_data, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    y, X, treatment, tau, b, e = generate_regression_data()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        e_train,
        e_test,
        treatment_train,
        treatment_test,
        tau_train,
        tau_test,
        b_train,
        b_test,
    ) = train_test_split(X, y, e, treatment, tau, b, test_size=0.5, random_state=42)

    learner = LRSRegressor()
    learner.fit(X=X_train, treatment=treatment_train, y=y_train)
    cate_test = learner.predict(X=X_test, treatment=treatment_test).flatten()

    df = pd.DataFrame(
        {
            "y": y_test,
            "w": treatment_test,
            "p": e_test,
            "S-Learner": cate_test,
            "Actual": tau_test,
        }
    )

    inference_cols = []
    for i in range(X_test.shape[1]):
        col = "col_" + str(i)
        df[col] = X_test[:, i]
        inference_cols.append(col)

    n_fold = 3
    kf = KFold(n_splits=n_fold)

    plot_tmlegain(
        df,
        inference_col=inference_cols,
        outcome_col="y",
        treatment_col="w",
        p_col="p",
        n_segment=5,
        cv=kf,
        ci=False,
    )


def test_get_std_diffs_skips_non_numeric_covariates():
    """A string covariate has no mean, so it belongs in the dropped set.

    Before, any column with enough distinct values was classified as
    continuous whatever its dtype, and the diagnostic died inside numpy with
    "ufunc 'divide' not supported for the input types" rather than reporting
    the balance of the columns it could measure.
    """
    from causalml.metrics.visualize import _get_numeric_vars, get_std_diffs

    rng = np.random.RandomState(42)
    n = 50
    X = pd.DataFrame(
        {
            "age": rng.normal(size=n),
            "group": rng.choice(list("abcdef"), size=n),
            "flag": rng.randint(0, 2, size=n),
        }
    )
    w = pd.Series(rng.randint(0, 2, size=n))

    cont_cols, prop_cols = _get_numeric_vars(X)
    assert cont_cols == ["age"]
    assert prop_cols == ["flag"]

    std_diffs = get_std_diffs(X, w)
    assert list(std_diffs.index) == ["age", "flag"]
    assert np.isfinite(std_diffs.values).all()


def test_get_std_diffs_errors_when_no_covariate_is_usable():
    from causalml.metrics.visualize import get_std_diffs

    rng = np.random.RandomState(42)
    n = 20
    X = pd.DataFrame({"group": rng.choice(list("abcdef"), size=n)})
    w = pd.Series(rng.randint(0, 2, size=n))

    with pytest.raises(ValueError):
        get_std_diffs(X, w)


def test_get_std_diffs_keeps_a_numeric_categorical_covariate():
    """A two-level categorical of numbers is still a usable binary covariate.

    Its dtype is "category" rather than a numeric one, so testing the column
    dtype on its own would drop a column that has a perfectly good mean. The
    numbers are on the categories.
    """
    from causalml.metrics.visualize import _get_numeric_vars, get_std_diffs

    rng = np.random.RandomState(42)
    n = 60
    flag = rng.randint(0, 2, size=n)
    X = pd.DataFrame({"age": rng.normal(size=n), "flag": pd.Categorical(flag)})
    w = pd.Series(rng.randint(0, 2, size=n))

    assert _get_numeric_vars(X) == (["age"], ["flag"])

    std_diffs = get_std_diffs(X, w)
    assert list(std_diffs.index) == ["age", "flag"]
    np.testing.assert_allclose(std_diffs.values, get_std_diffs(X.assign(flag=flag), w))

    # the categories decide it, so a two-level categorical of strings, which
    # has no mean, still drops out
    X_str = X.assign(flag=pd.Categorical(rng.choice(["a", "b"], size=n)))
    assert _get_numeric_vars(X_str) == (["age"], [])
    assert list(get_std_diffs(X_str, w).index) == ["age"]


def test_get_std_diffs_is_invariant_to_binary_coding():
    """The p(1-p) formula assumed 0/1 coding, so other binary codings gave
    NaN or a wrong value."""
    from causalml.metrics.visualize import get_std_diffs, get_simple_iptw

    rng = np.random.default_rng(0)
    n = 200
    w = pd.Series(rng.integers(0, 2, n))
    binary = rng.integers(0, 2, n)
    X = pd.DataFrame(
        {
            "b01": binary,
            "b12": binary + 1,
            "bm11": 2 * binary - 1,
            "bcat12": pd.Categorical(binary + 1),
            "bfloat": 0.2 + 0.1 * binary,
        }
    )
    weights = get_simple_iptw(w, rng.uniform(0.2, 0.8, n))

    for kwargs in ({}, {"weight": weights, "weighted": True}):
        std_diffs = get_std_diffs(X, w, **kwargs)[0]
        assert np.isfinite(std_diffs).all()
        np.testing.assert_allclose(
            std_diffs[["b12", "bm11", "bcat12", "bfloat"]], std_diffs["b01"]
        )


@pytest.mark.parametrize("threshold", [1, 2, 5])
def test_get_std_diffs_classifies_binary_covariates_once(threshold):
    from causalml.metrics.visualize import get_std_diffs

    X = pd.DataFrame({"flag": [0, 1, 1, 1, 0, 0, 0, 1], "continuous": np.arange(8)})
    w = pd.Series([1, 1, 1, 1, 0, 0, 0, 0])

    result = get_std_diffs(X, w, numeric_threshold=threshold)

    assert list(result.index) == ["continuous", "flag"]
    assert result.loc["flag", 0] == pytest.approx(0.5 / np.sqrt(0.1875))


def test_get_std_diffs_ignores_missing_values():
    from causalml.metrics.visualize import get_std_diffs, get_simple_iptw

    rng = np.random.default_rng(0)
    n = 200
    w = pd.Series(rng.integers(0, 2, n))
    p = pd.Series(rng.uniform(0.2, 0.8, n))
    weights = get_simple_iptw(w, p)
    cont = rng.normal(10.0, 1.0, n)
    binary = rng.integers(0, 2, n).astype(float)

    cont_missing = cont.copy()
    cont_missing[:40] = np.nan
    binary_missing = binary.copy()
    binary_missing[40:80] = np.nan

    X = pd.DataFrame({"cont": cont_missing, "binary": binary_missing})
    unw = get_std_diffs(X, w)[0]
    w_series = get_std_diffs(X, w, weight=weights, weighted=True)[0]
    w_array = get_std_diffs(X, w, weight=weights.to_numpy(), weighted=True)[0]

    for col, vals, keep in (
        ("cont", cont, np.arange(40, n)),
        ("binary", binary, np.r_[np.arange(0, 40), np.arange(80, n)]),
    ):
        X_sub = pd.DataFrame({col: vals[keep]})
        w_sub = w.iloc[keep].reset_index(drop=True)
        wt_sub = weights.iloc[keep].reset_index(drop=True)
        np.testing.assert_allclose(unw[col], get_std_diffs(X_sub, w_sub).loc[col, 0])
        np.testing.assert_allclose(
            w_series[col],
            get_std_diffs(X_sub, w_sub, weight=wt_sub, weighted=True).loc[col, 0],
        )
    np.testing.assert_allclose(w_array, w_series)

    all_nan_treat = cont.copy()
    all_nan_treat[w == 1] = np.nan
    X_all_nan = pd.DataFrame({"cont": all_nan_treat})
    assert np.isnan(get_std_diffs(X_all_nan, w).loc["cont", 0])
    assert np.isnan(
        get_std_diffs(X_all_nan, w, weight=weights, weighted=True).loc["cont", 0]
    )


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
@pytest.mark.parametrize("weighted, x_diff", [(False, 3.575277), (True, 3.031089)])
def test_get_std_diffs_accepts_nullable_covariates(dtype, weighted, x_diff):
    """A nullable column with pd.NA raised TypeError next to any other column."""
    from causalml.metrics.visualize import get_std_diffs

    X = pd.DataFrame(
        {
            "x": [1, 2, 3, np.nan, 4, 5, 6, 7],
            "flag": [0, 1, np.nan, 0, 1, 1, 0, 1],
            "plain": np.arange(8) ** 2,
            "cat": pd.Categorical([1, 2, 2, 2, 1, 1, 2, 1]),
        },
        index=list("abcdefgh"),
    )
    w = np.repeat([0, 1], 4)
    kwargs = {"weight": np.ones(8), "weighted": weighted}

    expected = get_std_diffs(X, w, **kwargs)
    assert expected.loc["x", 0] == pytest.approx(x_diff)
    nullable = X.astype({"x": dtype, "flag": "boolean"})
    pd.testing.assert_frame_equal(get_std_diffs(nullable, w, **kwargs), expected)


@pytest.mark.parametrize("labels", [[30, 10, 60, 20, 50, 40], list("cafbed")])
def test_get_std_diffs_matches_weight_series_by_label(labels):
    """A weight Series in another order gave each row the weight of another row."""
    from causalml.metrics.visualize import get_std_diffs

    X = pd.DataFrame(
        {"continuous": [2, 8, 3, 6, 9, 1], "binary": [1, 1, 0, 0, 1, 0]}, index=labels
    )
    w = np.array([1, 0, 1, 0, 1, 0])
    weights = np.array([1.0, 4.0, 2.0, 6.0, 3.0, 5.0])

    means, variances = [], []
    for arm in (1, 0):
        values = X.to_numpy()[w == arm]
        arm_weights = weights[w == arm]
        mean = np.average(values, axis=0, weights=arm_weights)
        variance = np.average((values[:, 0] - mean[0]) ** 2, weights=arm_weights)
        variance /= 1 - np.sum((arm_weights / arm_weights.sum()) ** 2)
        means.append(mean)
        variances.append([variance, mean[1] * (1 - mean[1])])
    expected = (means[0] - means[1]) / np.sqrt(np.mean(variances, axis=0))

    W = pd.Series(w, index=X.index)
    weight = pd.Series(weights, index=X.index)
    for series in (weight, weight.sort_index()):
        result = get_std_diffs(X, W, series, weighted=True)
        np.testing.assert_allclose(result[0], expected)

    # Arrays and repeated labels work as before.
    for args in ((w, weights), (W, weights), (w, weight)):
        result = get_std_diffs(X, *args, weighted=True)
        np.testing.assert_allclose(result[0], expected)
    repeated = [1, 2, 1, 2, 1, 2]
    result = get_std_diffs(
        *(part.set_axis(repeated) for part in (X, W, weight)), weighted=True
    )
    np.testing.assert_allclose(result[0], expected)

    # So does an index with a missing label: the weights keep their order.
    missing = pd.Index([None, *range(5)], dtype="Int64")
    X, W, weight = (part.set_axis(missing) for part in (X, W, weight))
    result = get_std_diffs(X, W, weight[::-1], weighted=True)
    by_position = np.empty(6)
    for arm in (0, 1):
        by_position[w == arm] = weights[w == arm][::-1]
    reference = get_std_diffs(X, w, by_position, weighted=True)
    np.testing.assert_allclose(result[0], reference[0])


@pytest.mark.parametrize("plot_fn", [plot_tmlegain, plot_tmleqini])
def test_plot_tmle_default_p_col(plot_fn, generate_regression_data, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    y, X, treatment, tau, b, e = generate_regression_data()
    df = pd.DataFrame({"y": y, "w": treatment, "p": e, "model": tau})
    inference_cols = []
    for i in range(X.shape[1]):
        df[f"col_{i}"] = X[:, i]
        inference_cols.append(f"col_{i}")

    plot_fn(df, inference_col=inference_cols, learner=LinearRegression(), cv=KFold(3))

    labels = plt.gca().get_legend_handles_labels()[1]
    assert "model" in labels and "p" not in labels
    plt.close("all")


def _tmle_frame(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()
    df = pd.DataFrame({"y": y, "w": treatment, "p": e, "model": tau})
    inference_cols = []
    for i in range(X.shape[1]):
        df[f"col_{i}"] = X[:, i]
        inference_cols.append(f"col_{i}")
    return df, inference_cols


def test_get_tmleqini_ci_last_row_uses_the_ate_bounds(generate_regression_data):
    df, inference_cols = _tmle_frame(generate_regression_data)

    qini = get_tmleqini(
        df, inference_col=inference_cols, learner=LinearRegression(), ci=True
    )

    last = qini.iloc[-1]
    assert last["model LB"] < last["model"] < last["model UB"]


def test_get_tmleqini_normalize(generate_regression_data):
    df, inference_cols = _tmle_frame(generate_regression_data)
    kwargs = dict(inference_col=inference_cols, learner=LinearRegression(), ci=True)

    qini = get_tmleqini(df, **kwargs)
    normalized = get_tmleqini(df, normalize=True, **kwargs)

    assert normalized["model"].iloc[-1] == pytest.approx(1.0)
    pd.testing.assert_frame_equal(normalized, qini / np.abs(qini["model"].iloc[-1]))


def test_qini_score_tmle_applies_normalize(generate_regression_data):
    df, inference_cols = _tmle_frame(generate_regression_data)
    kwargs = dict(inference_col=inference_cols, learner=LinearRegression())

    raw = qini_score(df, tmle=True, normalize=False, **kwargs)
    normalized = qini_score(df, tmle=True, normalize=True, **kwargs)

    # The normalized Qini curve is the raw one divided by its end point, so the
    # two scores differ by exactly that factor.
    scale = np.abs(get_tmleqini(df, **kwargs)["model"].iloc[-1])
    assert scale != pytest.approx(1.0)
    assert normalized["model"] == pytest.approx(raw["model"] / scale)
    # normalize defaults to True, as it does without tmle
    assert qini_score(df, tmle=True, **kwargs)["model"] == pytest.approx(
        normalized["model"]
    )


def _effect_ordered_data(n=2000):
    # Rows are stored with the largest treatment effect first, so any result
    # that depends on the row order of tied scores is visibly wrong.
    rng = np.random.default_rng(0)
    tau = np.sort(rng.normal(1, 1, n))[::-1]
    w = rng.integers(0, 2, n)
    y = rng.normal(0, 1, n) + w * tau
    return pd.DataFrame({"y": y, "w": w, "tau": tau, "const": np.zeros(n)})


@pytest.mark.parametrize("with_tau", [False, True])
def test_uplift_scores_of_a_constant_model_are_random(with_tau):
    df = _effect_ordered_data()
    if not with_tau:
        df = df.drop(columns="tau")
    shuffled = df.sample(frac=1, random_state=1)

    # A constant score ranks no unit above another, so it is no better than random.
    auuc = auuc_score(df, normalize=True)["const"]
    qini = qini_score(df, normalize=True)["const"]
    assert auuc == pytest.approx(0.5)
    assert qini == pytest.approx(0, abs=1e-9)
    assert auuc_score(shuffled, normalize=True)["const"] == pytest.approx(auuc)
    assert qini_score(shuffled, normalize=True)["const"] == pytest.approx(qini)


def _tmle_tied_scores_frame():
    # Balanced treatment assignment and deterministic heterogeneous effects,
    # including different effects within the middle tied score.
    x = np.repeat(np.arange(4), 10)
    w = np.tile([0, 1], 20)
    return pd.DataFrame(
        {
            "x": x,
            "w": w,
            "y": 2 + x + w * (1 + 2 * x),
            "p": 0.5,
            "constant": 0.5,
            "partial": np.repeat([0, 1, 1, 2], 10),
        }
    )


@pytest.mark.parametrize("score, chance", [(auuc_score, 0.5), (qini_score, 0.0)])
@pytest.mark.parametrize("n_segment", [2, 5, 7])
def test_tmle_constant_prediction_has_no_ranking_signal(score, chance, n_segment):
    x = np.repeat([0, 1], 20)
    w = np.tile([0, 1], 20)
    df = pd.DataFrame(
        {
            "x": x,
            "w": w,
            "y": 2 + x + w * (1 + 4 * x),
            "p": 0.5,
            "constant": 0.5,
            "stable": np.r_[np.arange(0, 40, 2), np.arange(1, 40, 2)],
        }
    )
    kwargs = dict(
        tmle=True,
        inference_col=["x"],
        learner=DecisionTreeRegressor(max_depth=3, random_state=0),
        n_segment=n_segment,
        normalize=True,
    )
    # Original issue #1355: merely reversing rows used to move a constant
    # predictor above/below chance without changing any data values.
    original = score(df, **kwargs)
    assert original["constant"] == pytest.approx(chance, abs=1e-10)
    for data in (df.iloc[::-1], df.sample(frac=1, random_state=42)):
        pd.testing.assert_series_equal(
            original, score(data, **kwargs), atol=1e-8, rtol=1e-8
        )


@pytest.mark.parametrize("curve", [get_tmlegain, get_tmleqini])
@pytest.mark.parametrize("normalize", [False, True])
def test_tmle_partial_ties_are_order_invariant_and_interpolated(curve, normalize):
    df = _tmle_tied_scores_frame()
    kwargs = dict(
        inference_col=["x"],
        learner=DecisionTreeRegressor(max_depth=4, random_state=0),
        n_segment=4,
        normalize=normalize,
        ci=True,
    )
    original = curve(df, **kwargs)
    for shuffled in (df.iloc[::-1], df.sample(frac=1, random_state=42)):
        pd.testing.assert_frame_equal(
            original, curve(shuffled, **kwargs), atol=1e-8, rtol=1e-8
        )
    # The middle score contains half of the population, including units with
    # different treatment effects. The 50% point is the halfway interpolation
    # within that score block, also for the reported interval.
    np.testing.assert_allclose(
        original.iloc[2][["partial", "partial LB", "partial UB"]],
        (
            original.iloc[1][["partial", "partial LB", "partial UB"]]
            + original.iloc[3][["partial", "partial LB", "partial UB"]]
        )
        / 2,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        original["constant"],
        np.linspace(0, original["constant"].iloc[-1], len(original)),
        atol=1e-10,
    )


@pytest.mark.parametrize("curve", [get_tmlegain, get_tmleqini])
def test_tmle_tied_groups_spanning_multiple_quantiles(curve):
    df = _tmle_tied_scores_frame()
    kwargs = dict(
        inference_col=["x"],
        learner=DecisionTreeRegressor(max_depth=4, random_state=0),
        n_segment=7,
        normalize=True,
        ci=True,
    )
    result = curve(df, **kwargs)
    # Several requested cuts fall inside the same score block; the fixed
    # number of curve points is retained, without empty segment estimates.
    assert result.shape == (8, 6)
    assert np.isfinite(result.to_numpy()).all()
    pd.testing.assert_frame_equal(
        result, curve(df.iloc[::-1], **kwargs), atol=1e-8, rtol=1e-8
    )


@pytest.mark.parametrize("curve", [get_tmlegain, get_tmleqini])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("n_missing", [2, 12])
def test_tmle_missing_scores_are_tied_below_present_scores(curve, tied, n_missing):
    df = _tmle_tied_scores_frame().drop(columns="constant")
    df["model"] = (
        df.pop("partial").astype(float) if tied else np.arange(len(df), dtype=float)
    )
    df.loc[: n_missing - 1, "model"] = np.nan
    df.loc[n_missing, "model"] = -1
    filled = df.assign(model=df["model"].fillna(-2))
    with_neg_inf = df.copy()
    with_neg_inf.loc[n_missing, "model"] = -np.inf
    kwargs = dict(inference_col=["x"], learner=LinearRegression(), n_segment=4, ci=True)

    expected = curve(filled, **kwargs)
    nullable = df.astype({"model": "Int64"})
    for data in (df, df.sample(frac=1, random_state=42), with_neg_inf, nullable):
        pd.testing.assert_frame_equal(
            curve(data, **kwargs), expected, atol=1e-8, rtol=1e-8
        )


@pytest.mark.parametrize("curve", [get_tmlegain, get_tmleqini])
@pytest.mark.parametrize("ties_within_bins", [False, True])
def test_tmle_scores_without_crossing_ties_preserve_previous_calculation(
    curve, ties_within_bins
):
    from causalml.inference.meta import TMLELearner

    # Unequal bin sizes exercise the existing unaltered quantile calculation.
    df = _tmle_tied_scores_frame().drop(columns=["constant", "partial"])
    df["model"] = np.arange(len(df))
    n_segment = 3
    if ties_within_bins:
        # Every tie stays inside the original quantile boundaries.
        df["model"] = pd.qcut(df["model"], n_segment, labels=False)
    kwargs = dict(
        inference_col=["x"],
        learner=DecisionTreeRegressor(max_depth=4, random_state=0),
        n_segment=n_segment,
        ci=True,
    )
    actual = curve(df, **kwargs)
    segments = pd.qcut(df["model"].rank(method="first"), n_segment, labels=False)
    tmle = TMLELearner(DecisionTreeRegressor(max_depth=4, random_state=0))
    data = dict(X=df[["x"]], treatment=df["w"], y=df["y"], p=df["p"])
    overall = tmle.estimate_ate(**data)
    by_segment = tmle.estimate_ate(**data, segment=segments)
    weights = (
        np.full(n_segment, 1 / n_segment)
        if curve == get_tmlegain
        else np.array([df.loc[segments == i, "w"].sum() for i in range(n_segment)])
    )
    scale = 1 if curve == get_tmlegain else df["w"].sum()
    expected, variance = [0.0], [0.0]
    for i in range(n_segment - 1, 0, -1):
        margin = (by_segment[2][0][i] - by_segment[0][0][i]) * weights[i]
        expected.append(expected[-1] + by_segment[0][0][i] * weights[i])
        variance.append(variance[-1] + margin**2)
    expected.append(overall[0][0] * scale)
    variance.append(((overall[2][0] - overall[0][0]) * scale) ** 2)
    margins = np.sqrt(variance)
    np.testing.assert_allclose(actual["model"], expected, atol=1e-10)
    np.testing.assert_allclose(actual["model LB"], expected - margins, atol=1e-10)
    np.testing.assert_allclose(actual["model UB"], expected + margins, atol=1e-10)


@pytest.mark.parametrize("curve", [get_tmlegain, get_tmleqini])
@pytest.mark.parametrize("ties", [False, True])
def test_tmle_intervals_are_as_wide_as_those_of_a_direct_estimate(curve, ties):
    from causalml.inference.meta import TMLELearner

    rng = np.random.default_rng(0)
    n = 5000
    x = rng.normal(size=n)
    w = rng.integers(0, 2, n)
    y = x + w * (1 + x) + rng.normal(size=n)
    df = pd.DataFrame({"x": x, "w": w, "y": y, "p": 0.5, "model": x})
    if ties:
        df["model"] = np.floor(3 * x)
    result = curve(
        df, inference_col=["x"], learner=LinearRegression(), n_segment=10, ci=True
    )
    margin = (result["model UB"] - result["model LB"]).to_numpy() / 2

    # One TMLE estimate for all rows of the top part, instead of one per segment.
    rank = df["model"].rank(method="first", ascending=False)
    for i in range(1, 10):
        top = rank <= n * i / 10
        _, lb, ub = TMLELearner(LinearRegression()).estimate_ate(
            X=df[["x"]], treatment=w, y=y, p=df["p"], segment=top.to_numpy()
        )
        size = i / 10 if curve == get_tmlegain else w[top].sum()
        direct = (ub[0][1] - lb[0][1]) / 2 * size
        assert margin[i] == pytest.approx(direct, rel=0.15)


@pytest.mark.parametrize("kind", ["gain", "qini"])
def test_plot_tmle_ci_labels_each_model(generate_regression_data, kind):
    df, inference_cols = _tmle_frame(generate_regression_data)
    df = df.rename(columns={"model": "model_b"})
    df["model_a"] = -df["model_b"]

    ax = plot(
        df,
        kind=kind,
        tmle=True,
        ci=True,
        inference_col=inference_cols,
        learner=LinearRegression(),
    )

    # One entry per model in column order, as without ci, then the chance level.
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["model_b", "model_a", "Random"]


def test_auuc_score_tmle_applies_normalize(generate_regression_data):
    df, inference_cols = _tmle_frame(generate_regression_data)
    kwargs = dict(inference_col=inference_cols, learner=LinearRegression())

    raw = auuc_score(df, tmle=True, normalize=False, **kwargs)
    normalized = auuc_score(df, tmle=True, normalize=True, **kwargs)

    # The normalized gain curve is the raw one divided by its end point.
    scale = np.abs(get_tmlegain(df, **kwargs)["model"].iloc[-1])
    assert scale != pytest.approx(1.0)
    assert normalized["model"] == pytest.approx(raw["model"] / scale)
    # normalize defaults to True, as it does without tmle
    assert auuc_score(df, tmle=True, **kwargs)["model"] == pytest.approx(
        normalized["model"]
    )


def test_get_tmlegain_normalize_keeps_the_bounds_on_one_scale(
    generate_regression_data,
):
    df, inference_cols = _tmle_frame(generate_regression_data)
    kwargs = dict(inference_col=inference_cols, learner=LinearRegression(), ci=True)

    gain = get_tmlegain(df, **kwargs)
    normalized = get_tmlegain(df, normalize=True, **kwargs)

    assert np.abs(normalized["model"].iloc[-1]) == pytest.approx(1.0)
    pd.testing.assert_frame_equal(normalized, gain / np.abs(gain["model"].iloc[-1]))


@pytest.mark.parametrize("kind", ["lift", "gain", "qini"])
def test_plot_chance_level_matches_random_targeting(kind):
    df = _effect_ordered_data().drop(columns="tau")

    ax = plot(df, kind=kind)
    (random_line,) = [l for l in ax.get_lines() if l.get_label() == RANDOM_COL]
    model_line = next(l for l in ax.get_lines() if l.get_label() == "const")
    plt.close("all")

    end = model_line.get_ydata()[-1]
    # Lift is an average over the targeted units, gain and Qini are totals.
    start = end if kind == "lift" else 0
    np.testing.assert_allclose(random_line.get_ydata(), [start, end])
