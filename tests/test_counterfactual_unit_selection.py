import numpy as np
import pandas as pd
import pytest

from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.tree import DecisionTreeClassifier

from causalml.dataset import make_uplift_classification
from causalml.optimize.unit_selection import CounterfactualUnitSelector
from causalml.optimize.utils import get_treatment_costs
from causalml.optimize.utils import get_actual_value

from tests.const import RANDOM_SEED


def _make_unbalanced_unit_selection_data():
    return pd.DataFrame(
        {
            "feature": np.ones(1000),
            "treatment": np.r_[np.ones(200), np.zeros(800)],
            "outcome": np.r_[
                np.ones(120),
                np.zeros(80),
                np.ones(200),
                np.zeros(600),
            ],
        }
    )


def test_counterfactual_unit_selection_exact_benefit_uses_arm_probabilities():
    data = _make_unbalanced_unit_selection_data()
    treatment_probability = 0.6
    control_probability = 0.25

    for theta, gamma, beta, delta in [
        (3, 5, 8, 0),
        (0, -2.5, 17.5, -20),
    ]:
        cus = CounterfactualUnitSelector(
            learner=LogisticRegression(tol=1e-12),
            nevertaker_payoff=theta,
            alwaystaker_payoff=gamma,
            complier_payoff=beta,
            defier_payoff=delta,
        )
        cus.fit(data=data, treatment="treatment", outcome="outcome")

        payoff = cus.predict(data=data, treatment="treatment", outcome="outcome")
        expected = (
            (beta - theta) * treatment_probability
            + (gamma - beta) * control_probability
            + theta
        )

        assert payoff.shape == (data.shape[0], 1)
        np.testing.assert_allclose(payoff, expected, atol=1e-8)


def test_counterfactual_unit_selection_exact_benefit_is_continuous_with_bounds():
    data = _make_unbalanced_unit_selection_data()
    common_kwargs = {
        "learner": LogisticRegression(tol=1e-12),
        "nevertaker_payoff": 0,
        "alwaystaker_payoff": -2.5,
        "complier_payoff": 17.5,
    }
    exact_cus = CounterfactualUnitSelector(defier_payoff=-20, **common_kwargs)
    bounds_cus = CounterfactualUnitSelector(defier_payoff=-20 + 1e-9, **common_kwargs)
    exact_cus.fit(data=data, treatment="treatment", outcome="outcome")
    bounds_cus.fit(data=data, treatment="treatment", outcome="outcome")

    exact_payoff = exact_cus.predict(
        data=data, treatment="treatment", outcome="outcome"
    )
    bounds_payoff = bounds_cus.predict(
        data=data, treatment="treatment", outcome="outcome"
    )

    assert exact_payoff.shape == (data.shape[0], 1)
    np.testing.assert_allclose(exact_payoff.ravel(), bounds_payoff, atol=1e-8)


@pytest.mark.parametrize(
    "arm, outcome, learner",
    [
        (0, 0, DummyClassifier(strategy="prior")),
        (0, 1, DummyClassifier(strategy="prior")),
        (1, 0, DummyClassifier(strategy="prior")),
        (1, 1, DummyClassifier(strategy="prior")),
        (1, 1, LGBMClassifier(n_estimators=1, n_jobs=1, verbosity=-1)),
    ],
)
@pytest.mark.parametrize("exact", [True, False], ids=["exact", "bounds"])
def test_counterfactual_unit_selection_with_one_class_in_an_arm(
    arm, outcome, learner, exact
):
    data = _make_unbalanced_unit_selection_data()
    data.loc[data["treatment"] == arm, "outcome"] = outcome
    treatment_probability = outcome if arm == 1 else 0.6
    control_probability = outcome if arm == 0 else 0.25

    theta, gamma, beta = 3, 5, 8
    delta = 0 if exact else 2
    cus = CounterfactualUnitSelector(
        learner=learner,
        nevertaker_payoff=theta,
        alwaystaker_payoff=gamma,
        complier_payoff=beta,
        defier_payoff=delta,
        organic_conversion=control_probability,
    )
    cus.fit(data=data, treatment="treatment", outcome="outcome")
    payoff = cus.predict(data=data, treatment="treatment", outcome="outcome")

    # With one constant arm, the smaller conversion rate is the always-taker share.
    always = min(treatment_probability, control_probability)
    expected = (
        theta * (1 - max(treatment_probability, control_probability))
        + gamma * always
        + beta * (treatment_probability - always)
        + delta * (control_probability - always)
    )
    assert payoff.shape == ((len(data), 1) if exact else (len(data),))
    np.testing.assert_allclose(payoff, expected, atol=1e-8)


def test_counterfactual_unit_selection_with_one_class_in_both_arms():
    data = _make_unbalanced_unit_selection_data()
    data["feature"] = np.arange(len(data)) % 7
    data["outcome"] = data["treatment"]

    # All rows are compliers, although the segment model cannot tell this from the
    # feature. The learner still has to check the features.
    learner = DecisionTreeClassifier(max_depth=1)
    for delta in (0, 2):
        cus = CounterfactualUnitSelector(learner, 3, 5, 8, delta)
        cus.fit(data=data, treatment="treatment", outcome="outcome")
        payoff = cus.predict(data=data, treatment="treatment", outcome="outcome")
        np.testing.assert_allclose(payoff, 8)

        with pytest.raises(ValueError):
            cus.predict(
                data=data.drop(columns="feature"),
                treatment="treatment",
                outcome="outcome",
            )


def test_counterfactual_unit_selection():
    df, X_names = make_uplift_classification(
        n_samples=2000, treatment_name=["control", "treatment"]
    )
    df["treatment_numeric"] = df["treatment_group_key"].replace(
        {"control": 0, "treatment": 1}
    )
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    train_idx = df_train.index
    test_idx = df_test.index

    conversion_cost_dict = {"control": 0, "treatment": 2.5}
    impression_cost_dict = {"control": 0, "treatment": 0}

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

    nevertaker_payoff = 0
    alwaystaker_payoff = -2.5
    complier_payoff = 17.5
    defier_payoff = -20

    cus = CounterfactualUnitSelector(
        learner=LogisticRegressionCV(),
        nevertaker_payoff=nevertaker_payoff,
        alwaystaker_payoff=alwaystaker_payoff,
        complier_payoff=complier_payoff,
        defier_payoff=defier_payoff,
    )

    cus.fit(
        data=df_train.drop("treatment_group_key", axis=1),
        treatment="treatment_numeric",
        outcome="conversion",
    )

    cus_pred = cus.predict(
        data=df_test.drop("treatment_group_key", axis=1),
        treatment="treatment_numeric",
        outcome="conversion",
    )

    best_cus = np.where(cus_pred > 0, 1, 0)
    actual_is_cus = df_test["treatment_numeric"] == best_cus.ravel()
    cus_value = actual_value.loc[test_idx][actual_is_cus].mean()

    assert cus_value > random_allocation_value


def test_counterfactual_unit_selection_bounds_with_zero_sigma():
    # Payoffs where gain equality holds but the two sums are not float-equal:
    # 1.30 + 9.26 and 7.93 + 2.63 differ in the last bit, so _gain_equality_check
    # sends predict() down the bounds path, where beta - gamma - theta + delta
    # evaluates to exactly 0.0 and neither bound branch used to be taken.
    df, X_names = make_uplift_classification(
        n_samples=500, treatment_name=["control", "treatment"]
    )
    df["treatment_numeric"] = df["treatment_group_key"].replace(
        {"control": 0, "treatment": 1}
    )
    data = df.drop("treatment_group_key", axis=1)

    cus = CounterfactualUnitSelector(
        learner=LogisticRegressionCV(),
        nevertaker_payoff=2.63,
        alwaystaker_payoff=7.93,
        complier_payoff=1.30,
        defier_payoff=9.26,
        organic_conversion=0.3,
    )
    cus.fit(data=data, treatment="treatment_numeric", outcome="conversion")
    payoff = cus.predict(data=data, treatment="treatment_numeric", outcome="conversion")

    assert payoff.shape[0] == data.shape[0]
    assert np.isfinite(payoff).all()


def test_counterfactual_unit_selection_array_organic_conversion():
    data = _make_unbalanced_unit_selection_data()
    subset = data.iloc[:4]
    rates = np.array([0.05, 0.25, 0.65, 0.95])
    common_kwargs = {
        "learner": LogisticRegression(tol=1e-12),
        "nevertaker_payoff": 0,
        "alwaystaker_payoff": -2.5,
        "complier_payoff": 17.5,
    }

    for defier_payoff in (-25, -15):
        expected = []
        for i, rate in enumerate(rates):
            cus = CounterfactualUnitSelector(
                defier_payoff=defier_payoff,
                organic_conversion=rate,
                **common_kwargs,
            )
            cus.fit(data=data, treatment="treatment", outcome="outcome")
            expected.append(
                cus.predict(
                    data=subset.iloc[[i]], treatment="treatment", outcome="outcome"
                )[0]
            )
        expected = np.array(expected)

        for organic_conversion in (
            rates,
            pd.Series(rates, index=[10, 20, 30, 40]),
            rates.reshape(-1, 1),
        ):
            cus = CounterfactualUnitSelector(
                defier_payoff=defier_payoff,
                organic_conversion=organic_conversion,
                **common_kwargs,
            )
            cus.fit(data=data, treatment="treatment", outcome="outcome")
            pred = cus.predict(data=subset, treatment="treatment", outcome="outcome")
            assert pred.shape == (len(subset),)
            np.testing.assert_allclose(pred, expected, atol=1e-12)

    for bad_rates in (np.array([0.1, 0.2]), rates.reshape(1, -1)):
        cus = CounterfactualUnitSelector(
            defier_payoff=-25,
            organic_conversion=bad_rates,
            **common_kwargs,
        )
        cus.fit(data=data, treatment="treatment", outcome="outcome")
        with pytest.raises(ValueError, match="organic_conversion"):
            cus.predict(data=subset, treatment="treatment", outcome="outcome")
