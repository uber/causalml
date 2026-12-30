import pandas as pd
import pytest
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from causalml.dataset import synthetic_data
from causalml.inference.meta import (
    BaseSLearner,
    BaseTLearner,
    BaseDRLearner,
    XGBTRegressor,
    BaseXLearner,
    BaseRLearner,
)
from causalml.metrics.sensitivity import Sensitivity
from causalml.metrics.sensitivity import (
    SensitivityPlaceboTreatment,
    SensitivityRandomCause,
)
from causalml.metrics.sensitivity import (
    SensitivityRandomReplace,
    SensitivitySelectionBias,
    SensitivityMSM,
    msm_propensity_bounds,
)
from causalml.metrics.sensitivity import (
    one_sided,
    alignment,
    one_sided_att,
    alignment_att,
)

from .const import (
    TREATMENT_COL,
    SCORE_COL,
    OUTCOME_COL,
    NUM_FEATURES,
    RANDOM_SEED,
)


@pytest.mark.parametrize(
    "learner",
    [
        BaseSLearner(LinearRegression()),
        BaseTLearner(LinearRegression()),
        XGBTRegressor(),
        BaseXLearner(LinearRegression()),
        BaseRLearner(LinearRegression()),
    ],
)
def test_Sensitivity(learner):
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )

    # generate the dataset format for sensitivity analysis
    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    # calling the Base XLearner class and return the sensitivity analysis summary report
    sens = Sensitivity(
        df=df,
        inference_features=INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
    )

    # check the sensitivity summary report
    sens_summary = sens.sensitivity_analysis(
        methods=[
            "Placebo Treatment",
            "Random Cause",
            "Subset Data",
            "Random Replace",
            "Selection Bias",
        ],
        sample_size=0.5,
    )

    print(sens_summary)


def test_SensitivityPlaceboTreatment():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )

    # generate the dataset format for sensitivity analysis
    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    # calling the Base XLearner class and return the sensitivity analysis summary report
    learner = BaseXLearner(LinearRegression())
    sens = SensitivityPlaceboTreatment(
        df=df,
        inference_features=INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
    )

    sens_summary = sens.summary(method="Random Cause")
    print(sens_summary)


def test_SensitivityPlaceboTreatment_string_labels():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )

    # Convert binary treatment to string labels
    treatment_str = np.where(treatment == 1, "treatment1", "control")

    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment_str
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    learner = BaseXLearner(LinearRegression(), control_name="control")
    sens = SensitivityPlaceboTreatment(
        df=df,
        inference_features=INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
    )

    sens_summary = sens.summary(method="Placebo Treatment")
    print(sens_summary)


def test_SensitivityRandomCause():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )

    # generate the dataset format for sensitivity analysis
    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    # calling the Base XLearner class and return the sensitivity analysis summary report
    learner = BaseXLearner(LinearRegression())
    sens = SensitivityRandomCause(
        df=df,
        inference_features=INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
    )

    sens_summary = sens.summary(method="Random Cause")
    print(sens_summary)


def test_SensitivityRandomReplace():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )

    # generate the dataset format for sensitivity analysis
    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    # calling the Base XLearner class and return the sensitivity analysis summary report
    learner = BaseXLearner(LinearRegression())
    sens = SensitivityRandomReplace(
        df=df,
        inference_features=INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
        sample_size=0.9,
        replaced_feature="feature_0",
    )

    sens_summary = sens.summary(method="Random Replace")
    print(sens_summary)


def test_SensitivityRandomReplace_rejects_feature_not_in_inference_features():
    df = pd.DataFrame(
        {
            "feature_1": [1.0, 2.0, 3.0],
            "propensity": [0.5, 0.5, 0.5],
            "treatment": [0, 1, 0],
            "outcome": [1.0, 2.0, 1.5],
        }
    )

    with pytest.raises(ValueError, match="replaced_feature.*inference_features"):
        SensitivityRandomReplace(
            df=df,
            inference_features=["feature_1"],
            p_col="propensity",
            treatment_col="treatment",
            outcome_col="outcome",
            learner=None,
            replaced_feature="not_a_model_feature",
        )


def test_SensitivitySelectionBias():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )

    # generate the dataset format for sensitivity analysis
    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    # calling the Base XLearner class and return the sensitivity analysis summary report
    learner = BaseXLearner(LinearRegression())
    sens = SensitivitySelectionBias(
        df,
        INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
        confound="alignment",
        alpha_range=None,
    )

    lls_bias_alignment, partial_rsqs_bias_alignment = sens.causalsens()
    print(lls_bias_alignment, partial_rsqs_bias_alignment)

    # Plot the results by confounding vector and plot Confidence Intervals for ATE
    sens.plot(lls_bias_alignment, ci=True)


def test_SensitivitySelectionBias_summary_ate():
    # summary() used to assign the alpha == 0 "New ATE" as a Series, so pandas
    # aligned it on index and every row other than alpha == 0 came back NaN.
    np.random.seed(RANDOM_SEED)

    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )

    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    learner = BaseXLearner(LinearRegression())
    sens = SensitivitySelectionBias(
        df,
        INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
        confound="alignment",
        alpha_range=None,
    )

    summary = sens.summary()

    assert not summary["ATE"].isna().any()

    # summary() drops the alpha column, but Method carries the alpha it was
    # built from, so the alpha == 0 row is still identifiable.
    alphas = (
        summary["Method"]
        .str.extract(r"alpha@(-?[\d.eE+-]+),", expand=False)
        .astype(float)
    )
    baseline = summary.loc[alphas == 0, "New ATE"]
    assert len(baseline) == 1

    assert np.allclose(summary["ATE"], baseline.values[0])


def test_SensitivitySelectionBias_alpha_range_without_zero():
    # summary() used to read the baseline ATE off the alpha == 0 row, so an
    # alpha_range without 0 raised IndexError.
    np.random.seed(RANDOM_SEED)

    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=1000, p=NUM_FEATURES, sigma=1.0
    )

    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    learner = BaseXLearner(LinearRegression())
    expected_ate = learner.estimate_ate(X=X, treatment=treatment, y=y, p=e)[0][0]
    args = (df, INFERENCE_FEATURES, SCORE_COL, TREATMENT_COL, OUTCOME_COL, learner)

    summary = SensitivitySelectionBias(
        *args, alpha_range=np.array([0.5, 1.0])
    ).summary()

    # Only the requested alphas are reported, each next to the unadjusted ATE.
    assert len(summary) == 2
    assert np.allclose(summary["ATE"], expected_ate)
    assert not np.isclose(summary["New ATE"], expected_ate).any()

    # sensitivity_analysis() forwards alpha_range to the same code.
    analysis = Sensitivity(*args).sensitivity_analysis(
        methods=["Selection Bias"], alpha_range=np.array([0.5, 1.0])
    )
    assert np.allclose(analysis["ATE"], expected_ate)


@pytest.mark.parametrize("writeable", [True, False])
@pytest.mark.parametrize("entry_point", ["constructor", "sensitivity_analysis"])
def test_alpha_range_is_sorted_without_changing_the_input(
    entry_point, writeable, monkeypatch
):
    df = pd.DataFrame({"x": [1], "p": [0.5], "w": [0], "y": [1]})
    args = (df, ["x"], "p", "w", "y", None)
    alpha_range = np.array([1.0, 0.0, -1.0])
    alpha_range.flags.writeable = writeable

    if entry_point == "constructor":
        used = SensitivitySelectionBias(*args, alpha_range=alpha_range).alpha_range
    else:
        received = []

        class RecordAlphaRange:
            def __init__(self, *args, alpha_range, **kwargs):
                received.append(alpha_range)

            def summary(self, method):
                return pd.DataFrame([[method, 0, 0, 0, 0]])

        sens = Sensitivity(*args)
        monkeypatch.setattr(sens, "get_class_object", lambda method: RecordAlphaRange)
        sens.sensitivity_analysis(methods=["Selection Bias"], alpha_range=alpha_range)
        (used,) = received

    np.testing.assert_array_equal(used, [-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(alpha_range, [1.0, 0.0, -1.0])


@pytest.mark.parametrize("dtype", [bool, "boolean"])
@pytest.mark.parametrize("alpha_range", [None, np.array([0.0, 0.5])])
def test_boolean_outcome_matches_integer_outcome(dtype, alpha_range):
    df = pd.DataFrame(
        {
            "x": [0.1, 0.7, 0.3, 0.9, 0.2, 0.8, 0.4, 0.6],
            TREATMENT_COL: [0, 1] * 4,
            SCORE_COL: 0.5,
            OUTCOME_COL: [0, 1, 0, 1, 1, 0, 0, 1],
        }
    )

    def analyze(df):
        args = (df, ["x"], SCORE_COL, TREATMENT_COL, OUTCOME_COL)
        args += (BaseTLearner(LinearRegression()),)
        bias = SensitivitySelectionBias(*args, alpha_range=alpha_range)
        summary = Sensitivity(*args).sensitivity_analysis(
            methods=["Selection Bias"], alpha_range=alpha_range
        )
        return bias.alpha_range, bias.summary(), summary

    df_bool = df.astype({OUTCOME_COL: dtype})
    original = df_bool.copy()
    expected_range, *expected = analyze(df)
    actual_range, *actual = analyze(df_bool)

    np.testing.assert_allclose(actual_range, expected_range)
    for actual_df, expected_df in zip(actual, expected):
        pd.testing.assert_frame_equal(actual_df, expected_df)
    pd.testing.assert_frame_equal(df_bool, original)


@pytest.mark.parametrize("plot_type", ["raw", "r.squared"])
@pytest.mark.parametrize("ci", [False, True])
@pytest.mark.parametrize(
    "alpha, ate",
    [
        ([-1.0, 0.0, 1.0], [-3.0, -2.0, -1.0]),
        ([-1.0, 0.0, 1.0], [1.0, 2.0, 3.0]),
        ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]),
        ([-4e-5, 0.0, 6e-5], [-4e-5, 0.0, 6e-5]),
    ],
    ids=["negative", "positive", "crossing-zero", "small-magnitude"],
)
def test_SensitivitySelectionBias_plot_limits_contain_data(plot_type, ci, alpha, ate):
    alpha = np.asarray(alpha)
    ate = np.asarray(ate)
    sens_df = pd.DataFrame(
        {
            "alpha": alpha,
            "rsqs": np.abs(alpha),
            "New ATE": ate,
            "New ATE LB": ate - 1e-6,
            "New ATE UB": ate + 1e-6,
        }
    )
    partial_rsqs_df = pd.DataFrame({"partial_rsqs": [0.01]})

    SensitivitySelectionBias.plot(
        sens_df,
        partial_rsqs_df=partial_rsqs_df,
        partial_rsqs=True,
        type=plot_type,
        ci=ci,
    )
    ax = plt.gca()
    try:
        x_data = sens_df["alpha"] if plot_type == "raw" else sens_df["rsqs"]
        y_data = [sens_df["New ATE"]]
        if ci:
            y_data.extend([sens_df["New ATE LB"], sens_df["New ATE UB"]])
        y_data = pd.concat(y_data)

        assert ax.get_xlim()[0] <= x_data.min()
        assert ax.get_xlim()[1] >= x_data.max()
        assert ax.get_ylim()[0] <= y_data.min()
        assert ax.get_ylim()[1] >= y_data.max()

    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("ci", [False, True])
@pytest.mark.parametrize("zero_rows", [0, 1, 2])
def test_SensitivitySelectionBias_plot_partial_rsqs_baseline(ci, zero_rows, caplog):
    alpha = np.array([0.0] * zero_rows + [0.5, 1.0])
    ate = 2.0 - alpha
    sens_df = pd.DataFrame(
        {
            "alpha": alpha,
            "rsqs": alpha**2,
            "New ATE": ate,
            "New ATE LB": ate - 0.2,
            "New ATE UB": ate + 0.2,
        }
    )
    partial_rsqs_df = pd.DataFrame(
        {"feature": ["x1", "x2"], "partial_rsqs": [0.1, 0.3]}
    )

    try:
        SensitivitySelectionBias.plot(
            sens_df, partial_rsqs_df, type="r.squared", ci=ci, partial_rsqs=True
        )
        ax = plt.gca()
        (curve,) = ax.lines
        np.testing.assert_array_equal(curve.get_xdata(), sens_df["rsqs"])
        np.testing.assert_array_equal(curve.get_ydata(), ate)
        assert len(ax.collections) == int(ci) + int(zero_rows > 0)
        if zero_rows:
            np.testing.assert_array_equal(
                ax.collections[-1].get_offsets(), [[0.1, 2.0], [0.3, 2.0]]
            )
            assert not caplog.records
        else:
            assert "alpha == 0" in caplog.text
    finally:
        plt.close(plt.gcf())


@pytest.mark.parametrize("plot_type", ["unknown", None])
def test_SensitivitySelectionBias_plot_rejects_unknown_type(plot_type):
    sens_df = pd.DataFrame(
        {
            "alpha": [-1.0, 0.0, 1.0],
            "rsqs": [0.2, 0.0, 0.3],
            "New ATE": [1.0, 1.5, 2.0],
            "New ATE LB": [0.8, 1.3, 1.8],
            "New ATE UB": [1.2, 1.7, 2.2],
        }
    )

    with pytest.raises(ValueError, match=rf"raw.*r.squared.*{plot_type!r}"):
        SensitivitySelectionBias.plot(sens_df, type=plot_type)


def test_one_sided():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )
    alpha = np.quantile(y, 0.25)
    adj = one_sided(alpha, e, treatment)

    assert y.shape == adj.shape


def test_alignment():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )
    alpha = np.quantile(y, 0.25)
    adj = alignment(alpha, e, treatment)

    assert y.shape == adj.shape


def test_one_sided_att():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )
    alpha = np.quantile(y, 0.25)
    adj = one_sided_att(alpha, e, treatment)

    assert y.shape == adj.shape


def test_att_confounding_functions_follow_their_definitions():
    # Blackwell (2014): one-sided bias is q(t, x) = alpha * (2t - 1) and
    # alignment bias is q(t, x) = alpha. For the ATT only the control units are
    # adjusted, by q(0, x), so the two functions differ in sign.
    alpha = 2.0
    treatment = np.array([1, 1, 0, 0])
    p = np.full(4, 0.5)

    np.testing.assert_array_equal(
        one_sided_att(alpha, p, treatment), [0, 0, -alpha, -alpha]
    )
    np.testing.assert_array_equal(
        alignment_att(alpha, p, treatment), [0, 0, alpha, alpha]
    )
    # Same sign for the control units as the ATE version of one-sided bias.
    assert np.all(
        np.sign(one_sided_att(alpha, p, treatment)[treatment == 0])
        == np.sign(one_sided(alpha, p, treatment)[treatment == 0])
    )


def test_alignment_att():
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )
    alpha = np.quantile(y, 0.25)
    adj = alignment_att(alpha, e, treatment)

    assert y.shape == adj.shape


@pytest.mark.parametrize(
    "learner",
    [
        BaseSLearner(LinearRegression()),
        BaseTLearner(LinearRegression()),
        BaseDRLearner(LinearRegression()),
        XGBTRegressor(),
    ],
)
def test_SensitivityMSM(learner):
    np.random.seed(RANDOM_SEED)
    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )
    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    sens = SensitivityMSM(
        df=df,
        inference_features=INFERENCE_FEATURES,
        p_col=SCORE_COL,
        treatment_col=TREATMENT_COL,
        outcome_col=OUTCOME_COL,
        learner=learner,
    )

    bounds_df = sens.get_msm_bounds(gamma=[1.0, 1.5, 2.0, 3.0])
    assert list(bounds_df.columns) == ["gamma", "ate_lower", "ate_upper"]

    # Gamma=1 should collapse to a (near-)point estimate, and that point
    # estimate should be close to the true ATE (tau.mean()) — catches
    # cases where mu0_hat/mu1_hat are misread and AIPW silently degenerates
    # to something else that happens to still look plausible.
    row1 = bounds_df[bounds_df.gamma == 1.0].iloc[0]
    assert abs(row1.ate_upper - row1.ate_lower) < 1e-6
    assert abs(row1.ate_lower - tau.mean()) < 0.05

    # bounds should widen monotonically with Gamma
    widths = (bounds_df.ate_upper - bounds_df.ate_lower).values
    assert np.all(np.diff(widths) >= -1e-9)


@pytest.mark.parametrize("learner_cls", [BaseSLearner, BaseTLearner, BaseDRLearner])
def test_msm_uses_held_out_outcomes(learner_cls):
    # With unique outcomes, a 1-NN model can only reproduce a row's outcome
    # exactly if that row was in its training set.
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(120, 3))
    treatment = np.tile(["control", "treated"], 60)
    y = rng.normal(size=len(X))
    p = np.full(len(X), 0.5)
    learner = learner_cls(KNeighborsRegressor(n_neighbors=1), control_name="control")
    df = pd.DataFrame(X).assign(w=treatment, y=y, p=p)
    sens = SensitivityMSM(df, [0, 1, 2], "p", "w", "y", learner)

    mu1, mu0 = sens.get_potential_outcome_predictions(
        X=X, p=p, treatment=treatment, y=y
    )

    if isinstance(learner, BaseDRLearner):
        control, treated = learner._out_of_fold_outcomes(X)
        np.testing.assert_array_equal(mu0, control)
        np.testing.assert_array_equal(mu1, treated["treated"])
    else:
        factual = np.where(treatment == "treated", mu1, mu0)
        assert np.all(factual != y)


def test_msm_cross_fits_small_groups_by_position():
    df = pd.DataFrame(
        {"x": [0, 1, 2, 3], "w": [0, 1, 0, 1], "y": [1, 2, 3, 4], "p": 0.5},
        index=[5, 3, 7, 1],
    )
    learner = BaseTLearner(KNeighborsRegressor(n_neighbors=1))
    sens = SensitivityMSM(df, ["x"], "p", "w", "y", learner)
    mu1, mu0 = sens.get_potential_outcome_predictions(
        X=df[["x"]], p=df.p, treatment=df.w, y=df.y
    )
    np.testing.assert_array_equal(mu1[[1, 3]], [4, 2])
    np.testing.assert_array_equal(mu0[[0, 2]], [3, 1])

    with pytest.raises(ValueError, match="at least two rows"):
        sens.get_potential_outcome_predictions(
            X=df[["x"]].iloc[:3],
            p=df.p.iloc[:3],
            treatment=df.w.iloc[:3],
            y=df.y.iloc[:3],
        )


@pytest.mark.parametrize(
    "dtype, largest",
    [("float16", 1 - 2**-11), ("float32", 1 - 2**-24), ("Float32", 1 - 2**-24)],
)
def test_msm_bounds_match_float64_for_narrow_floats(dtype, largest):
    # largest is the largest score below 1 in this dtype. For gamma=4, its upper
    # bound is so close to 1 that the dtype rounds it to 1.
    df = pd.DataFrame(
        {
            "x": [0, 1, 2, 3],
            "w": [0, 1, 1, 0],
            "y": [1, 3, 4, 2],
            "p": [0.2, 0.6, 0.4, largest],
        },
        index=[5, 3, 7, 1],
    ).astype({"p": dtype})
    df_float64 = df.astype({"p": float})

    lower, upper = msm_propensity_bounds(df["p"], 4.0)
    expected_lower, expected_upper = msm_propensity_bounds(df_float64["p"], 4.0)
    assert upper.max() < 1
    pd.testing.assert_series_equal(lower, expected_lower, check_exact=True)
    pd.testing.assert_series_equal(upper, expected_upper, check_exact=True)

    ate_bounds, expected_ate_bounds = (
        SensitivityMSM(
            data, ["x"], "p", "w", "y", BaseTLearner(LinearRegression())
        ).get_msm_bounds(gamma=[1.0, 4.0])
        for data in (df, df_float64)
    )
    pd.testing.assert_frame_equal(ate_bounds, expected_ate_bounds)


def test_SensitivityMSM_unsupported_learner():
    np.random.seed(RANDOM_SEED)

    y, X, treatment, tau, b, e = synthetic_data(
        mode=1, n=100000, p=NUM_FEATURES, sigma=1.0
    )
    INFERENCE_FEATURES = ["feature_" + str(i) for i in range(NUM_FEATURES)]
    df = pd.DataFrame(X, columns=INFERENCE_FEATURES)
    df[TREATMENT_COL] = treatment
    df[OUTCOME_COL] = y
    df[SCORE_COL] = e

    for learner in (BaseXLearner(LinearRegression()), BaseRLearner(LinearRegression())):
        sens = SensitivityMSM(
            df=df,
            inference_features=INFERENCE_FEATURES,
            p_col=SCORE_COL,
            treatment_col=TREATMENT_COL,
            outcome_col=OUTCOME_COL,
            learner=learner,
        )
        with pytest.raises(NotImplementedError):
            sens.get_msm_bounds(gamma=[1.0, 2.0])


def test_partial_rsqs_confounding():
    sens_df = pd.DataFrame(
        {"alpha": [-1.0, 0.0, 1.0], "rsqs": [0.5, 0.0, 0.5]},
    )
    bounds = SensitivitySelectionBias.partial_rsqs_confounding(sens_df, "x1", 0.5)
    assert bounds == [-1.0, 1.0]


def test_partial_rsqs_confounding_no_match_logs_message(caplog):
    sens_df = pd.DataFrame(
        {"alpha": [-1.0, 0.0, 1.0], "rsqs": [0.5, 0.0, 0.5]},
    )
    with caplog.at_level("INFO", logger="sensitivity"):
        bounds = SensitivitySelectionBias.partial_rsqs_confounding(sens_df, "x1", 0.9)

    assert bounds is None
    # getMessage() raises TypeError if the log call has arguments without
    # matching format placeholders.
    messages = [record.getMessage() for record in caplog.records]
    assert any("Cannot find corresponding rsquare value" in m for m in messages)


def _selection_bias_with_known_variances(shift=0.0, learner=None):
    # y has a residual variance of 1 given the treatment and the features. The
    # features explain a variance of 9, 1 and 0 of y.
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(20000, 3))
    treatment = rng.binomial(1, 0.5, size=len(X))
    y = shift + 3 * X[:, 0] + X[:, 1] + 2 * treatment + rng.normal(size=len(X))

    features = ["x0", "x1", "x2"]
    df = pd.DataFrame(X, columns=features).assign(w=treatment, y=y, p=0.5)
    return SensitivitySelectionBias(
        df,
        features,
        p_col="p",
        treatment_col="w",
        outcome_col="y",
        learner=learner or BaseTLearner(LinearRegression()),
        alpha_range=np.array([0.0, 1.0]),
    ).causalsens()


@pytest.mark.parametrize("learner_class", [BaseTLearner, BaseXLearner])
def test_SensitivitySelectionBias_rsqs_use_the_outcome_residual(learner_class):
    sens_df, partial_rsqs_df = _selection_bias_with_known_variances(
        learner=learner_class(LinearRegression())
    )

    # alpha^2 * var(treatment) / residual variance = 0.25 at alpha = 1
    np.testing.assert_allclose(sens_df["rsqs"], [0.0, 0.25], atol=0.02)
    np.testing.assert_allclose(
        partial_rsqs_df["partial_rsqs"].astype(float), [9, 1, 0], atol=0.4
    )


def test_SensitivitySelectionBias_partial_rsqs_ignore_the_outcome_level():
    _, partial_rsqs_df = _selection_bias_with_known_variances()
    _, shifted_df = _selection_bias_with_known_variances(shift=100.0)

    np.testing.assert_allclose(
        shifted_df["partial_rsqs"].astype(float),
        partial_rsqs_df["partial_rsqs"].astype(float),
        atol=1e-8,
    )


def test_SensitivitySelectionBias_accepts_missing_feature_values():
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(500, 2))
    treatment = rng.binomial(1, 0.5, size=len(X))
    y = X[:, 0] + treatment + rng.normal(size=len(X))
    X[:20, 0] = np.nan
    df = pd.DataFrame(X, columns=["x0", "x1"]).assign(w=treatment, y=y, p=0.5)

    sens_df, partial_rsqs_df = SensitivitySelectionBias(
        df,
        ["x0", "x1"],
        p_col="p",
        treatment_col="w",
        outcome_col="y",
        learner=BaseTLearner(HistGradientBoostingRegressor(max_iter=5)),
        alpha_range=np.array([0.0, 1.0]),
    ).causalsens()

    assert sens_df["rsqs"].notna().all()
    assert partial_rsqs_df["partial_rsqs"].notna().all()


@pytest.mark.parametrize("gamma", [[1.5, 2.0], np.array([1.5, 2.0])])
def test_msm_per_unit_gamma(gamma):
    lower, upper = msm_propensity_bounds(np.array([0.2, 0.5]), gamma)
    np.testing.assert_allclose(lower, [1 / 7, 1 / 3])
    np.testing.assert_allclose(upper, [3 / 11, 2 / 3])


@pytest.mark.parametrize("gamma", [np.nan, np.inf, 0.5])
def test_msm_invalid_gamma(gamma):
    with pytest.raises(ValueError, match=rf"gamma.*{gamma!r}"):
        msm_propensity_bounds(np.array([0.5]), gamma)
    df = pd.DataFrame(
        {"x": [0, 1, 2, 3], "w": [0, 1, 0, 1], "y": [1, 2, 3, 4], "p": 0.5}
    )
    sens = SensitivityMSM(df, ["x"], "p", "w", "y", BaseTLearner(LinearRegression()))
    with pytest.raises(ValueError, match=rf"gamma.*{gamma!r}"):
        sens.get_msm_bounds(gamma=[1.0, gamma])
