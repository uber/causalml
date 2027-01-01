import numpy as np
import pandas as pd
import pytest

from causalml.feature_selection.filters import FilterSelect

from .const import RANDOM_SEED, CONVERSION


def test_filter_f(generate_classification_data):
    # generate uplift classification data
    np.random.seed(RANDOM_SEED)
    df, X_names = generate_classification_data()
    y_name = CONVERSION

    # test F filter
    method = "F"
    filter_f = FilterSelect()
    f_imp = filter_f.get_importance(
        df, X_names, y_name, method, treatment_group="treatment1"
    )

    # each row represents the rank and importance score of each feature
    # and spot check if it's sorted properly
    assert f_imp.shape[0] == len(X_names)
    assert f_imp["rank"].values[0] == 1
    assert f_imp["score"].values[0] >= f_imp["score"].values[1]


def test_filter_lr(generate_classification_data):
    # generate uplift classification data
    np.random.seed(RANDOM_SEED)
    df, X_names = generate_classification_data()
    y_name = CONVERSION

    # test LR filter
    method = "LR"
    filter_obj = FilterSelect()
    imp = filter_obj.get_importance(
        df, X_names, y_name, method, treatment_group="treatment1"
    )

    # each row represents the rank and importance score of each feature
    # and spot check if it's sorted properly
    assert imp.shape[0] == len(X_names)
    assert imp["rank"].values[0] == 1
    assert imp["score"].values[0] >= imp["score"].values[1]


def test_filter_lr_keeps_small_p_values():
    rng = np.random.default_rng(RANDOM_SEED)
    n = 4000
    treatment = rng.integers(0, 2, n)
    x = rng.normal(size=n)
    # the sign of the effect of x depends on the treatment
    p = 1 / (1 + np.exp(-(2 * treatment - 1) * x))
    df = pd.DataFrame({"t": treatment, "x": x, "y": rng.binomial(1, p)})
    imp = FilterSelect().filter_LR(df, "t", ["x"], "y", disp=False)
    assert imp["score"].iloc[0] > 100
    assert 0 < imp["p_value"].iloc[0] < 1e-20


def test_filter_kl(generate_classification_data):
    # generate uplift classification data
    np.random.seed(RANDOM_SEED)
    df, X_names = generate_classification_data()
    y_name = CONVERSION

    # test KL filter
    method = "KL"
    filter_obj = FilterSelect()
    imp = filter_obj.get_importance(
        df, X_names, y_name, method, treatment_group="treatment1"
    )

    # each row represents the rank and importance score of each feature
    # and spot check if it's sorted properly
    assert imp.shape[0] == len(X_names)
    assert imp["rank"].values[0] == 1
    assert imp["score"].values[0] >= imp["score"].values[1]


@pytest.mark.parametrize("method", ["KL", "ED", "Chi"])
def test_filter_d_null_impute_leaves_input_unchanged(
    generate_classification_data, method
):
    np.random.seed(RANDOM_SEED)
    df, X_names = generate_classification_data()
    df.loc[df.index[:10], X_names[0]] = np.nan
    original = df.copy()

    imp = FilterSelect().get_importance(
        df,
        X_names,
        CONVERSION,
        method,
        treatment_group="treatment1",
        null_impute="mean",
    )

    assert imp.shape[0] == len(X_names)
    # The imputation is only used for binning: the caller's NaNs are kept
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("method", ["LR", "KL", "ED", "Chi"])
def test_filter_rejects_non_binary_outcome(generate_classification_data, method):
    """Regression test for uber/causalml#349.

    The likelihood-ratio (``LR``) and divergence-based (``KL``/``ED``/``Chi``)
    filters model a binary outcome. A multi-class (or continuous) outcome
    previously produced meaningless statistics silently; it should now raise a
    clear ``ValueError``.
    """
    np.random.seed(RANDOM_SEED)
    df, X_names = generate_classification_data()
    df = df.copy()
    # Turn the binary conversion outcome into a 4-class outcome.
    df[CONVERSION] = np.random.randint(0, 4, size=df.shape[0])

    filter_obj = FilterSelect()
    with pytest.raises(ValueError, match="binary"):
        filter_obj.get_importance(
            df, X_names, CONVERSION, method, treatment_group="treatment1"
        )


def test_filter_f_accepts_continuous_outcome(generate_classification_data):
    """``filter_F`` (OLS F-test) tolerates a continuous outcome (uber/causalml#349)."""
    np.random.seed(RANDOM_SEED)
    df, X_names = generate_classification_data()
    df = df.copy()
    df[CONVERSION] = np.random.normal(size=df.shape[0])

    filter_obj = FilterSelect()
    f_imp = filter_obj.get_importance(
        df, X_names, CONVERSION, "F", treatment_group="treatment1"
    )
    assert f_imp.shape[0] == len(X_names)


def test_filter_kl_bin_with_no_conversions():
    """A bin where nobody converted must not turn the whole score into NaN.

    ``_kl_divergence`` clamps the control probability away from 0 and 1 but not
    the treatment one, so ``pk = 0`` gives ``0 * log(0 / qk)`` -> NaN, and the
    NaN then propagates through the bin sum to the feature's score and rank.
    """
    n = 400
    x = np.arange(n) % 20 * 1.0
    df = pd.DataFrame(
        {
            "x": x,
            "treatment_group_key": np.where(
                np.arange(n) % 2 == 0, "control", "treatment"
            ),
            # conversions only happen in the upper half of x, so the lower bins
            # have no converters in either arm
            CONVERSION: ((x >= 10) & (np.arange(n) % 3 == 0)).astype(int),
        }
    )

    imp = FilterSelect().filter_D(
        data=df, features=["x"], y_name=CONVERSION, n_bins=5, method="KL"
    )

    assert np.isfinite(imp["score"].values[0])
    assert imp["rank"].values[0] == 1


@pytest.mark.parametrize(
    "pk, qk",
    [(0.0, 0.5), (1.0, 0.5), (0.0, 0.001), (1.0, 0.001), (0.0, 0.999)],
)
def test_kl_divergence_at_the_limits(pk, qk):
    """``pk`` at 0 or 1 must give the limit, not an epsilon-shifted approximation.

    Clamping ``pk`` keeps the result finite but biased low, by ~0.8% at
    ``qk = 0.001``. ``_kl_divergence`` in
    ``causalml/inference/tree/_uplift/_criterion.pyx`` already takes the limits
    directly; this keeps the two implementations agreeing.

    These pairs cover direct callers of the scalar. ``filter_D`` cannot emit a
    degenerate ``pk`` against a non-degenerate ``qk``; see
    ``test_kl_divergence_identical_arms`` for the pairs it does reach.
    """
    expected = -np.log(1 - qk) if pk == 0 else -np.log(qk)

    assert FilterSelect._kl_divergence(pk, qk) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("value", [0.0, 1.0, 0.3])
def test_kl_divergence_identical_arms(value):
    """Two arms that behaved the same have no divergence between them.

    ``_GetNodeSummary`` smooths a missing count to 1, so ``pk`` only reaches 0
    or 1 when the whole bin is degenerate, which puts ``qk`` at the same value.
    (0, 0) and (1, 1) are therefore the degenerate pairs ``filter_D`` actually
    produces, and clamping ``qk`` away from ``pk`` before comparing them would
    report a difference of about 1e-6 between identical arms.
    """
    assert FilterSelect._kl_divergence(value, value) == 0.0


def test_filter_kl_bin_where_everyone_converted():
    """``pk = 1`` is the other NaN trigger: a bin in which every unit converted."""
    n = 400
    x = np.arange(n) % 20 * 1.0
    df = pd.DataFrame(
        {
            "x": x,
            "treatment_group_key": np.where(
                np.arange(n) % 2 == 0, "control", "treatment"
            ),
            # the upper bins convert in both arms, so their treatment probability
            # is exactly 1
            CONVERSION: (x >= 10).astype(int),
        }
    )

    imp = FilterSelect().filter_D(
        data=df, features=["x"], y_name=CONVERSION, n_bins=5, method="KL"
    )

    # every bin is identical across the two arms, so there is no divergence
    # for the feature to report
    assert imp["score"].values[0] == 0
    assert imp["rank"].values[0] == 1


@pytest.mark.parametrize("method", ["kl", "bogus"])
def test_get_importance_rejects_unknown_method(generate_classification_data, method):
    df, X_names = generate_classification_data()

    with pytest.raises(ValueError, match="method must be one of"):
        FilterSelect().get_importance(
            df, X_names, CONVERSION, method, treatment_group="treatment1"
        )


@pytest.mark.parametrize("method", ["F", "LR", "bogus"])
def test_filter_d_rejects_non_divergence_method(generate_classification_data, method):
    df, X_names = generate_classification_data()

    with pytest.raises(ValueError, match="method must be one of"):
        FilterSelect().filter_D(df, X_names, CONVERSION, method=method)


@pytest.mark.parametrize("method", ["KL", "ED", "Chi"])
@pytest.mark.parametrize(
    "groups, expected_error",
    [
        (
            ["treatment"] * 20,
            "Control group 'control' not found",
        ),
        (
            ["control"] * 20,
            "At least one treatment group besides 'control' is required",
        ),
    ],
)
def test_filter_d_requires_control_and_treatment_groups(method, groups, expected_error):
    df = pd.DataFrame(
        {
            "feature_1": np.arange(20, dtype=float),
            "treatment_group_key": groups,
            CONVERSION: np.tile([0, 1], 10),
        }
    )

    with pytest.raises(ValueError, match=expected_error):
        FilterSelect().filter_D(
            data=df,
            features=["feature_1"],
            y_name=CONVERSION,
            method=method,
        )


@pytest.mark.parametrize("method", ["KL", "ED", "Chi"])
def test_filter_d_gives_a_discrete_feature_one_bin_per_value(method):
    df = pd.DataFrame(
        [
            (level, group, i % 10 < converted)
            for level, group, converted in [
                (0, "control", 2),
                (0, "treatment", 2),
                (1, "control", 2),
                (1, "treatment", 8),
                (2, "control", 2),
                (2, "treatment", 2),
            ]
            for i in range(50)
        ],
        columns=["level", "treatment_group_key", CONVERSION],
    ).astype({CONVERSION: int})
    # Only level 1 responds to the treatment.
    df["responds"] = (df["level"] == 1).astype(int)
    df["constant"] = 1

    scores = (
        FilterSelect()
        .filter_D(df, ["level", "responds", "constant"], CONVERSION, method=method)
        .set_index("feature")["score"]
    )

    assert scores["responds"] > 0.01
    # The levels without an effect must not be pooled with the one that has it.
    assert scores["level"] == pytest.approx(scores["responds"])
    assert scores["constant"] == pytest.approx(0)


def _interaction_data():
    """An outcome where the treatment only works when a 0/1 feature is 1."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    w = rng.randint(0, 2, n)
    df = pd.DataFrame(
        {
            "binary": rng.randint(0, 2, n),
            "noise": rng.normal(size=n),
            "constant": 3.0,
            "group": np.where(w == 1, "treatment", "control"),
        }
    )
    df["y"] = (rng.uniform(size=n) < 0.3 + 0.3 * df["binary"] * w).astype(int)
    return df


def _importance(df, features, method, order):
    imp = FilterSelect().get_importance(
        df,
        features,
        "y",
        method,
        experiment_group_column="group",
        treatment_group="treatment",
        order=order,
    )
    return imp.set_index("feature")


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("method", ["F", "LR"])
def test_filter_binary_feature_scores_the_same_for_every_order(method, order):
    """The powers of a 0/1 feature repeat it, so they add nothing to order 1."""
    df = _interaction_data()
    linear = _importance(df, ["noise", "binary"], method, order=1)
    imp = _importance(df, ["noise", "binary"], method, order=order)

    assert linear.loc["binary", "p_value"] < 1e-6
    assert imp.loc["binary", "score"] == pytest.approx(linear.loc["binary", "score"])
    assert imp["rank"].idxmin() == "binary"


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("method", ["F", "LR"])
def test_filter_scores_a_constant_feature_zero(method, order):
    imp = _importance(_interaction_data(), ["constant", "binary"], method, order)

    assert imp.loc["constant", "score"] == 0
    assert imp.loc["constant", "p_value"] == 1
    assert imp["rank"].idxmin() == "binary"


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "int32"])
@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("method", ["F", "LR"])
def test_filter_powers_do_not_overflow_the_feature_dtype(method, order, dtype):
    """An integer feature scores the same as its float copy (90**2 wraps in int8)."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    w = rng.randint(0, 2, n)
    age = rng.randint(18, 91, n)
    if dtype == "int32":
        age = age * 1000
    effect = 0.3 * ((age - age.mean()) / (age.max() - age.mean())) ** 2
    df = pd.DataFrame(
        {
            "age": age.astype(float),
            "noise": rng.normal(size=n),
            "group": np.where(w == 1, "treatment", "control"),
            "y": (rng.uniform(size=n) < 0.3 + effect * w).astype(int),
        }
    )
    expected = _importance(df, ["age", "noise"], method, order)
    actual = _importance(df.astype({"age": dtype}), ["age", "noise"], method, order)

    assert expected.loc["age", "p_value"] < 1e-6
    assert actual.loc["age", "score"] == pytest.approx(expected.loc["age", "score"])


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64", "UInt8"])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_filter_lr_does_not_depend_on_the_outcome_dtype(order, dtype):
    """Unsigned outcomes used to give negative, infinite or NaN scores."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = 2000
    w = rng.integers(0, 2, n)
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x": x,
            "noise": rng.normal(size=n),
            "group": np.where(w == 1, "treatment", "control"),
            "y": (rng.uniform(size=n) < 0.3 + 0.2 * w * (x > 0)).astype(int),
        }
    )

    expected = _importance(df, ["x", "noise"], "LR", order)
    actual = _importance(df.astype({"y": dtype}), ["x", "noise"], "LR", order)
    pd.testing.assert_frame_equal(actual, expected)
    assert expected["score"].idxmax() == "x"


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("method", ["F", "LR"])
def test_filter_scores_do_not_depend_on_the_units_of_a_feature(method, order):
    """A linear change of a feature leaves the polynomial model the same."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    w = rng.randint(0, 2, n)
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "standard": x,
            "area": 1800 + 500 * x,
            "rate": 0.003 + 0.0005 * x,
            "timestamp": 1.65e9 + 3e7 * x,
            "group": np.where(w == 1, "treatment", "control"),
            "y": (rng.uniform(size=n) < 0.3 + 0.12 * w * np.clip(x, -2, 2)).astype(int),
        }
    )
    imp = _importance(df, ["standard", "area", "rate", "timestamp"], method, order)

    assert imp.loc["standard", "p_value"] < 1e-6
    assert imp["score"].to_numpy() == pytest.approx(imp.loc["standard", "score"])
    assert imp["p_value"].to_numpy() == pytest.approx(imp.loc["standard", "p_value"])


@pytest.mark.parametrize("method", ["F", "LR"])
def test_filter_order_3_scores_four_values_the_same_for_any_spacing(method):
    """A cubic fits any four values exactly, so an outlying one changes nothing."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    w = rng.randint(0, 2, n)
    level = rng.randint(0, 4, n)
    df = pd.DataFrame(
        {
            "level": level,
            "outlier": np.where(level == 3, 5000, level),
            "group": np.where(w == 1, "treatment", "control"),
            "y": (rng.uniform(size=n) < 0.3 + 0.2 * w * (level == 1)).astype(int),
        }
    )
    imp = _importance(df, ["level", "outlier"], method, order=3)

    assert imp.loc["outlier", "score"] == pytest.approx(imp.loc["level", "score"])


@pytest.mark.parametrize("method", ["KL", "ED", "Chi"])
@pytest.mark.parametrize("column", [CONVERSION, "treatment_group_key"])
def test_filter_d_leaves_out_rows_without_an_outcome_or_a_group(method, column):
    """Such rows are in no arm of a bin, so they must not count towards its weight."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    w = rng.randint(0, 2, n)
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x": x,
            "noise": rng.normal(size=n),
            "treatment_group_key": np.where(w == 1, "treatment", "control"),
            CONVERSION: (rng.uniform(size=n) < 0.2 + w * (0.2 + 0.2 * (x > 0))) * 1.0,
        }
    )
    missing = rng.uniform(size=n) < 0.3
    df[column] = df[column].mask(missing)
    original = df.copy()

    def scores(data):
        return (
            FilterSelect()
            .filter_D(data, ["x", "noise"], CONVERSION, method=method)
            .set_index("feature")["score"]
        )

    actual = scores(df)

    assert actual["x"] > actual["noise"] > 0
    pd.testing.assert_series_equal(actual, scores(df[~missing]))
    pd.testing.assert_frame_equal(df, original)


def test_filter_d_requires_outcomes_in_the_control_group():
    df = pd.DataFrame(
        {
            "x": np.arange(20, dtype=float),
            "treatment_group_key": ["control", "treatment"] * 10,
            CONVERSION: [np.nan, 0, np.nan, 1] * 5,
        }
    )

    with pytest.raises(ValueError, match="Control group 'control' not found"):
        FilterSelect().filter_D(df, ["x"], CONVERSION)


@pytest.mark.parametrize("method", ["F", "LR"])
def test_filter_preserves_treatment_indicator_column(method):
    x = np.tile([-1, 1, -1, 1], 16)
    w = np.tile([0, 0, 1, 1], 16)
    y = (w * x > 0).astype(int)
    y[::5] = 1 - y[::5]
    data = pd.DataFrame({"x": x, "w": w, "y": y})

    def score(frame, group):
        return FilterSelect().get_importance(
            frame,
            ["x"],
            "y",
            method,
            experiment_group_column=group,
            control_group=0,
            treatment_group=1,
        )

    renamed = data.rename(columns={"w": "treatment_indicator"})
    expected = score(data, "w")
    assert expected.score.iloc[0] > 0
    pd.testing.assert_frame_equal(score(renamed, "treatment_indicator"), expected)
    np.testing.assert_array_equal(renamed["treatment_indicator"], w)
