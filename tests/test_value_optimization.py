import numpy as np
import pytest
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from causalml.dataset import make_uplift_classification
from causalml.inference.meta import BaseTClassifier
from causalml.optimize.value_optimization import CounterfactualValueEstimator
from causalml.optimize.utils import get_treatment_costs
from causalml.optimize.utils import get_actual_value, get_uplift_best


from tests.const import RANDOM_SEED


def test_counterfactual_value_optimization():
    df, X_names = make_uplift_classification(
        n_samples=2000, treatment_name=["control", "treatment1", "treatment2"]
    )
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    train_idx = df_train.index
    test_idx = df_test.index

    conversion_cost_dict = {"control": 0, "treatment1": 2.5, "treatment2": 5}
    impression_cost_dict = {"control": 0, "treatment1": 0, "treatment2": 0.02}

    cc_array, ic_array, conditions = get_treatment_costs(
        treatment=df["treatment_group_key"],
        control_name="control",
        cc_dict=conversion_cost_dict,
        ic_dict=impression_cost_dict,
    )
    conversion_value_array = np.full(df.shape[0], 20)

    actual_value = get_actual_value(
        treatment=df["treatment_group_key"],
        observed_outcome=df["conversion"],
        conversion_value=conversion_value_array,
        conditions=conditions,
        conversion_cost=cc_array,
        impression_cost=ic_array,
    )

    random_allocation_value = actual_value.loc[test_idx].mean()

    tm = BaseTClassifier(learner=LogisticRegression(), control_name="control")
    tm.fit(
        X=df_train[X_names].values,
        treatment=df_train["treatment_group_key"],
        y=df_train["conversion"],
    )
    tm_pred = tm.predict(df_test[X_names].values)

    proba_model = LogisticRegression()

    W_dummies = pd.get_dummies(df["treatment_group_key"])
    XW = np.c_[df[X_names], W_dummies]
    proba_model.fit(XW[train_idx], df_train["conversion"])
    y_proba = proba_model.predict_proba(XW[test_idx])[:, 1]

    cve = CounterfactualValueEstimator(
        treatment=df_test["treatment_group_key"],
        control_name="control",
        treatment_names=conditions[1:],
        y_proba=y_proba,
        cate=tm_pred,
        value=conversion_value_array[test_idx],
        conversion_cost=cc_array[test_idx],
        impression_cost=ic_array[test_idx],
    )

    cve_best_idx = cve.predict_best()
    cve_best = [conditions[idx] for idx in cve_best_idx]
    actual_is_cve_best = df.loc[test_idx, "treatment_group_key"] == cve_best
    cve_value = actual_value.loc[test_idx][actual_is_cve_best].mean()

    assert cve_value > random_allocation_value


def test_get_treatment_costs_column_order_matches_conditions():
    # The returned cost columns are read positionally against the returned
    # conditions list, so the same costs written in a different dict order must
    # still charge each unit its own treatment's cost.
    treatment = pd.Series(["control", "treatment1", "treatment2"] * 2)
    outcome = pd.Series(np.ones(6))
    value = np.full(6, 100.0)
    costs = {"treatment1": 2.0, "treatment2": 7.0, "control": 0.0}

    cc_array, ic_array, conditions = get_treatment_costs(
        treatment=treatment,
        control_name="control",
        cc_dict=costs,
        ic_dict={key: 0.0 for key in costs},
    )
    actual_value = get_actual_value(
        treatment=treatment,
        observed_outcome=outcome,
        conversion_value=value,
        conditions=conditions,
        conversion_cost=cc_array,
        impression_cost=ic_array,
    )

    expected = np.array([100.0 - costs[group] for group in treatment])
    np.testing.assert_allclose(np.asarray(actual_value), expected)


@pytest.mark.parametrize(
    "treatment, conditions",
    [
        # A single match used to be broadcast to every unit.
        (["a", "unknown"], ["control", "a"]),
        (["a", np.nan], ["control", "a"]),
        # Comparing with pd.NA gives pd.NA, not False.
        (["a", pd.NA], ["control", "a"]),
        (["a", "unknown"], ["control", "a", pd.NA]),
        # The repeated label gives as many matches as there are units.
        (["a", "unknown"], ["control", "a", "a"]),
    ],
)
def test_treatment_must_match_exactly_one_condition(treatment, conditions):
    n = len(treatment)
    costs = np.zeros((n, len(conditions)))

    with pytest.raises(ValueError, match="exactly one condition"):
        get_actual_value(
            treatment=treatment,
            observed_outcome=np.ones(n),
            conversion_value=np.ones(n),
            conditions=conditions,
            conversion_cost=costs,
            impression_cost=costs,
        )

    estimator = CounterfactualValueEstimator(
        treatment=treatment,
        control_name=conditions[0],
        treatment_names=conditions[1:],
        y_proba=np.ones(n),
        cate=costs[:, 1:],
        value=np.ones(n),
        conversion_cost=costs,
        impression_cost=costs,
    )
    with pytest.raises(ValueError, match="exactly one condition"):
        estimator.predict_best()


def test_get_actual_value_allows_conditions_without_units():
    actual = get_actual_value(
        treatment=np.array(["b", "control"]),
        observed_outcome=np.ones(2),
        conversion_value=np.full(2, 10.0),
        conditions=["control", "unused", "b"],
        conversion_cost=np.array([[0, 1, 2], [3, 4, 5]]),
        impression_cost=np.zeros((2, 3)),
    )
    np.testing.assert_array_equal(actual, [8, 7])


@pytest.mark.parametrize("name", ["observed_outcome", "conversion_value"])
@pytest.mark.parametrize("n", [1, 2])
def test_get_actual_value_rejects_columns(name, n):
    # A column used to be broadcast to an (n, n) matrix of values.
    kwargs = {
        "observed_outcome": np.ones(n),
        "conversion_value": np.full(n, 10.0),
        name: np.ones((n, 1)),
    }

    with pytest.raises(ValueError, match=f"{name} must be one-dimensional"):
        get_actual_value(
            treatment=np.full(n, "a"),
            conditions=["control", "a"],
            conversion_cost=np.zeros((n, 2)),
            impression_cost=np.zeros((n, 2)),
            **kwargs,
        )


@pytest.mark.parametrize("conversion_value", [10, np.array([10])])
def test_get_actual_value_accepts_one_conversion_value_for_all_units(conversion_value):
    actual = get_actual_value(
        treatment=np.array(["a", "control"]),
        observed_outcome=np.array([1, 0]),
        conversion_value=conversion_value,
        conditions=["control", "a"],
        conversion_cost=np.array([[0, 3], [0, 3]]),
        impression_cost=np.zeros((2, 2)),
    )
    np.testing.assert_array_equal(actual, [7, 0])


@pytest.mark.parametrize("name", ["y_proba", "value"])
def test_counterfactual_value_estimator_rejects_columns(name):
    kwargs = {"y_proba": np.ones(2), "value": np.ones(2), name: np.ones((2, 1))}

    with pytest.raises(ValueError, match=f"{name} must be one-dimensional"):
        CounterfactualValueEstimator(
            treatment=np.array(["control", "a"]),
            control_name="control",
            treatment_names=["a"],
            cate=np.zeros((2, 1)),
            conversion_cost=np.zeros((2, 2)),
            impression_cost=np.zeros((2, 2)),
            **kwargs,
        ).predict_best()


def test_counterfactual_value_estimator_accepts_pandas_series():
    # y_proba and value are often columns of a DataFrame. They must give the
    # same result as the equivalent NumPy arrays, whatever their index.
    treatment = pd.Series(["control", "treatment1", "treatment2", "control"])
    conditions = ["control", "treatment1", "treatment2"]
    y_proba = np.array([0.2, 0.5, 0.4, 0.3])
    cate = np.array([[0.1, -0.05], [0.0, 0.2], [0.3, 0.1], [-0.1, -0.2]])
    value = np.array([10.0, 20.0, 5.0, 8.0])
    conversion_cost = np.tile([0.0, 1.0, 2.0], (4, 1))
    impression_cost = np.tile([0.0, 0.1, 0.2], (4, 1))

    def estimate(y_proba, value):
        cve = CounterfactualValueEstimator(
            treatment=treatment,
            control_name="control",
            treatment_names=conditions[1:],
            y_proba=y_proba,
            cate=cate,
            value=value,
            conversion_cost=conversion_cost,
            impression_cost=impression_cost,
        )
        return cve.predict_best(), cve.predict_counterfactuals()

    expected_best, expected_values = estimate(y_proba, value)
    index = [10, 11, 12, 13]
    best, values = estimate(
        pd.Series(y_proba, index=index), pd.Series(value, index=index)
    )

    np.testing.assert_array_equal(best, expected_best)
    np.testing.assert_allclose(values, expected_values)


def test_counterfactual_value_estimator_keeps_masked_arrays():
    # Only pandas Series are converted: a masked value array keeps its mask.
    treatment = pd.Series(["control", "treatment1", "treatment2", "control"])
    value = np.ma.masked_array([10.0, 20.0, 5.0, 8.0], mask=[True, False, False, False])
    cve = CounterfactualValueEstimator(
        treatment=treatment,
        control_name="control",
        treatment_names=["treatment1", "treatment2"],
        y_proba=np.array([0.2, 0.5, 0.4, 0.3]),
        cate=np.array([[0.1, -0.05], [0.0, 0.2], [0.3, 0.1], [-0.1, -0.2]]),
        value=value,
        conversion_cost=np.tile([0.0, 1.0, 2.0], (4, 1)),
        impression_cost=np.tile([0.0, 0.1, 0.2], (4, 1)),
    )

    best = cve.predict_best()
    values = cve.predict_counterfactuals()

    assert np.ma.getmaskarray(values)[0].all()
    np.testing.assert_array_equal(best, [0, 2, 1, 0])


@pytest.mark.parametrize("effect", [np.nan, np.inf, -np.inf])
def test_predict_best_rejects_nonfinite_expected_values(effect):
    estimator = CounterfactualValueEstimator(
        treatment=np.array(["control", "coupon"]),
        control_name="control",
        treatment_names=["coupon"],
        y_proba=np.array([0.5, 0.5]),
        cate=np.array([[effect], [0.1]]),
        value=np.ones(2),
        conversion_cost=np.zeros((2, 2)),
        impression_cost=np.zeros((2, 2)),
    )

    # Values remain available for inspection, but cannot be ranked.
    assert not np.isfinite(estimator.predict_counterfactuals()[0, 1])
    with pytest.raises(ValueError, match="expected values must be finite"):
        estimator.predict_best()


def test_unsigned_costs_keep_negative_campaign_values():
    treatment = np.array(["control", "coupon"])
    value = np.array([4, 4], dtype=np.uint8)
    conversion_cost = np.array([[0, 6], [0, 6]], dtype=np.uint8)
    impression_cost = np.array([[0, 1], [0, 1]], dtype=np.uint8)

    actual = get_actual_value(
        treatment=treatment,
        observed_outcome=np.array([0, 1], dtype=np.uint8),
        conversion_value=value,
        conditions=["control", "coupon"],
        conversion_cost=conversion_cost,
        impression_cost=impression_cost,
    )
    np.testing.assert_array_equal(actual, [0, -3])

    estimator = CounterfactualValueEstimator(
        treatment=treatment,
        control_name="control",
        treatment_names=["coupon"],
        y_proba=np.array([0.5, 0.75]),
        cate=np.full((2, 1), 0.25),
        value=value,
        conversion_cost=conversion_cost,
        impression_cost=impression_cost,
    )
    np.testing.assert_allclose(estimator.predict_counterfactuals(), [[2, -2.5]] * 2)
    np.testing.assert_array_equal(estimator.predict_best(), [0, 0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_get_uplift_best_nonfinite(bad):
    with pytest.raises(ValueError, match="finite"):
        get_uplift_best(np.array([[0.2, bad]]), ["control", "a", "b"])


def test_get_uplift_best_includes_control():
    assert get_uplift_best(np.array([0.2, -0.1]), ["control", "a"]) == ["a", "control"]


@pytest.mark.parametrize(
    "cate, conditions",
    [
        (np.array([0.2]), ["control", "a", "b"]),
        (np.array([[0.1, 0.3]]), ["control", "a"]),
        (np.array([[0.3, 0.1]]), ["control", "a"]),
    ],
)
def test_get_uplift_best_requires_one_effect_per_treatment(cate, conditions):
    with pytest.raises(ValueError, match="conditions"):
        get_uplift_best(cate, conditions)


@pytest.mark.parametrize("cate", [np.array(0.2), np.zeros((2, 1, 1))])
def test_get_uplift_best_rejects_invalid_dimensions(cate):
    with pytest.raises(ValueError, match="cate"):
        get_uplift_best(cate, ["control", "a"])


def test_get_uplift_best_multiple_treatments():
    cate = np.array([[0.1, 0.3], [-0.2, -0.1], [0.4, 0.2]])
    assert get_uplift_best(cate, ["control", "a", "b"]) == ["b", "control", "a"]
