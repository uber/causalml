import random

import pandas as pd
import pytest

from causalml.dataset import (
    simulate_nuisance_and_easy_treatment,
    simulate_hidden_confounder,
    simulate_randomized_trial,
)
from causalml.dataset import (
    get_synthetic_preds,
    get_synthetic_summary,
    get_synthetic_auuc,
    make_uplift_classification_logistic,
)
from causalml.dataset import get_synthetic_preds_holdout, get_synthetic_summary_holdout
from causalml.inference.meta import LRSRegressor, XGBTRegressor


@pytest.mark.parametrize(
    "synthetic_data_func",
    [
        simulate_nuisance_and_easy_treatment,
        simulate_hidden_confounder,
        simulate_randomized_trial,
    ],
)
def test_get_synthetic_preds(synthetic_data_func):
    preds_dict = get_synthetic_preds(
        synthetic_data_func=synthetic_data_func,
        n=1000,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    assert (
        preds_dict["S Learner (LR)"].shape[0] == preds_dict["T Learner (XGB)"].shape[0]
    )


def test_get_synthetic_summary():
    summary = get_synthetic_summary(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    print(summary)


def test_get_synthetic_preds_holdout():
    preds_train, preds_valid = get_synthetic_preds_holdout(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        n=1000,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    assert (
        preds_train["S Learner (LR)"].shape[0]
        == preds_train["T Learner (XGB)"].shape[0]
    )
    assert (
        preds_valid["S Learner (LR)"].shape[0]
        == preds_valid["T Learner (XGB)"].shape[0]
    )


def test_get_synthetic_summary_holdout():
    summary = get_synthetic_summary_holdout(
        synthetic_data_func=simulate_nuisance_and_easy_treatment
    )

    print(summary)


def test_get_synthetic_auuc():
    preds_dict = get_synthetic_preds(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        n=1000,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    auuc_df = get_synthetic_auuc(preds_dict, plot=False)
    print(auuc_df)


def test_get_synthetic_preds_holdout_uses_given_estimators():
    # The default labels are "<S|T|X|R> Learner (LR|XGB)", so a name outside that
    # set can only appear if the estimators argument is actually used.
    preds_train, preds_valid = get_synthetic_preds_holdout(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        n=500,
        estimators={"My S Learner": LRSRegressor()},
    )

    assert "My S Learner" in preds_train
    assert "My S Learner" in preds_valid
    assert not [k for k in preds_train if "Learner (" in k]
    assert not [k for k in preds_valid if "Learner (" in k]


def test_make_uplift_classification_logistic_is_reproducible():
    # The uplift feature associations used to be drawn from Python's random module,
    # which random_seed does not seed, so the same seed gave different datasets.
    random.seed(1)
    df1, x_names1 = make_uplift_classification_logistic(n_samples=200, random_seed=42)
    random.seed(2)
    df2, x_names2 = make_uplift_classification_logistic(n_samples=200, random_seed=42)

    assert x_names1 == x_names2
    pd.testing.assert_frame_equal(df1, df2)
    
    
def test_make_uplift_classification_logistic_with_fewer_associations_than_features():
    # Informative feature i uses association i, falling back to a random one when the
    # list is shorter. That fallback called np.asscalar, which numpy 1.23 removed.
    df, x_names = make_uplift_classification_logistic(
        n_samples=100, feature_association_list=["linear"]
    )

    assert len(df) == 400
    assert set(x_names) <= set(df.columns)
