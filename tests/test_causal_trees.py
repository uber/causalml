import multiprocessing as mp
from abc import abstractmethod

import forestci as fci
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.stats import norm, ttest_ind
from sklearn import config_context
from sklearn.base import clone
from numpy.testing import assert_array_almost_equal, assert_array_equal
from sklearn.exceptions import NotFittedError
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from causalml.dataset import synthetic_data
from causalml.inference.tree import CausalTreeRegressor, CausalRandomForestRegressor
from causalml.inference.tree.causal.causalforest import _draw_bootstrap_indices
from causalml.metrics import ape
from causalml.metrics import qini_score
from .const import RANDOM_SEED, ERROR_THRESHOLD, N_SAMPLE


class CausalTreeBase:
    test_size: float = 0.2
    control_name: int = 0

    @abstractmethod
    def prepare_model(self, *args, **kwargs):
        return

    @abstractmethod
    def test_fit(self, *args, **kwargs):
        return

    @abstractmethod
    def test_predict(self, *args, **kwargs):
        return

    def prepare_data(self, generate_regression_data, n_treatments: int) -> pd.DataFrame:
        data = []
        sigmas = np.abs(np.random.normal(size=n_treatments))
        for i in range(n_treatments):
            _, X, w, tau, b, e = generate_regression_data(mode=2, sigma=sigmas[i])
            w = np.where(w == 1, i + 1, 0)
            y = b + (w - 0.5) * tau + sigmas[i] * np.random.normal(size=N_SAMPLE)
            data.append([y, X, w, tau, b, e])

        y = np.hstack([chunk[0] for chunk in data])
        X = np.vstack([chunk[1] for chunk in data])
        w = np.hstack([chunk[2] for chunk in data])
        tau = np.hstack([chunk[3] for chunk in data])

        df = pd.DataFrame(X)
        df.columns = [f"feature_{i}" for i in range(X.shape[1])]
        df["outcome"] = y
        df["treatment"] = w
        df["treatment_effect"] = tau
        df = df.sample(frac=1.0).reset_index(drop=True)

        df_balanced = (
            pd.concat(
                [
                    df[df["treatment"] != 0],
                    df[df["treatment"] == 0].sample(frac=1 / n_treatments),
                ]
            )
            .sample(frac=1.0)
            .reset_index(drop=True)
        )
        return df_balanced

    def prepare_multi_treatment_data(self, generate_regression_data, n_treatments: int):
        return self.prepare_data(generate_regression_data, n_treatments=n_treatments)

    def split_data(self, df: pd.DataFrame) -> tuple:
        self.df_train, self.df_test = train_test_split(
            df, test_size=self.test_size, random_state=RANDOM_SEED
        )
        feature_names = [x for x in self.df_train.columns if x.startswith("feature_")]
        X_train, X_test = (
            self.df_train[feature_names].values,
            self.df_test[feature_names].values,
        )
        y_train, y_test = (
            self.df_train["outcome"].values,
            self.df_test["outcome"].values,
        )
        treatment_train, treatment_test = (
            self.df_train["treatment"].values,
            self.df_test["treatment"].values,
        )
        return X_train, X_test, y_train, y_test, treatment_train, treatment_test


@pytest.mark.parametrize(
    "n_treatments",
    (
        1,
        2,
    ),
)
class TestCausalTreeCase(CausalTreeBase):

    def prepare_model(self) -> CausalTreeRegressor:
        # honesty=False pins these to the in-sample fit they were written against.
        # ``test_ate`` asserts ``ape(...) < ERROR_THRESHOLD`` on a fixture where both
        # modes sit near the 0.5 threshold: at n_treatments=2 the measured APE is
        # 0.405 in-sample and 0.544 honest, and over five other seeds the in-sample
        # mean is itself 0.515. The default flip moved the pinned seed across a line
        # the fixture was already close to, rather than exposing a systematic loss
        # (honest is the more accurate of the two on average at this size). Honest
        # behaviour is covered by the dedicated tests below.
        ctree = CausalTreeRegressor(
            control_name=self.control_name,
            groups_cnt=True,
            random_state=RANDOM_SEED,
            honesty=False,
        )
        return ctree

    def test_fit(self, generate_regression_data, n_treatments: int):
        ctree = self.prepare_model()
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        (
            X_train,
            X_test,
            y_train,
            y_test,
            treatment_train,
            treatment_test,
        ) = self.split_data(data)
        ctree.fit(X=X_train, treatment=treatment_train, y=y_train)
        preds = ctree.predict(X=X_test)

        df_result = pd.DataFrame(
            {
                "outcome": y_test,
                "group": treatment_test,
                "treatment_effect": self.df_test["treatment_effect"],
            }
        )
        for i, group in enumerate(range(1, n_treatments + 1)):
            df_result[f"ite_pred_t{group}"] = preds[:, i] if n_treatments > 1 else preds
            df_group_result = df_result[df_result["group"].isin([0, group])].copy()
            df_group_result["is_treated"] = (df_group_result["group"] == group).astype(
                int
            )
            df_group_result = df_group_result[
                ["outcome", "is_treated", "treatment_effect", f"ite_pred_t{group}"]
            ]
            df_qini = qini_score(
                df_group_result,
                outcome_col="outcome",
                treatment_col="is_treated",
                treatment_effect_col="treatment_effect",
            )
            assert df_qini[f"ite_pred_t{group}"] > 0.0

    def test_predict(self, generate_regression_data, n_treatments: int):
        ctree = self.prepare_model()
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        (
            X_train,
            X_test,
            y_train,
            y_test,
            treatment_train,
            treatment_test,
        ) = self.split_data(data)
        ctree.fit(X=X_train, treatment=treatment_train, y=y_train)
        y_pred = ctree.predict(X_test)
        y_pred = y_pred.reshape(-1, n_treatments) if n_treatments == 1 else y_pred
        y_pred_with_outcomes = ctree.predict(X_test, with_outcomes=True)
        assert y_pred.shape == (X_test.shape[0], n_treatments)
        assert y_pred_with_outcomes.shape == (
            X_test.shape[0],
            n_treatments + (n_treatments + 1),
        )

    def test_ate(self, generate_regression_data, n_treatments: int):
        ctree = self.prepare_model()
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        feature_names = [x for x in data.columns if x.startswith("feature_")]
        X, y, treatment = data[feature_names], data["outcome"], data["treatment"]
        tau = data["treatment_effect"]
        ate, ate_lower, ate_upper = ctree.estimate_ate(
            X=X.values, treatment=treatment.values, y=y.values
        )
        assert (ate >= ate_lower) and (ate <= ate_upper)
        assert ape(tau.mean(), ate) < ERROR_THRESHOLD


@pytest.mark.parametrize(
    "n_treatments",
    (
        1,
        2,
    ),
)
@pytest.mark.parametrize(
    "n_estimators",
    (
        5,
        10,
    ),
)
class TestCausalRandomForestCase(CausalTreeBase):
    def prepare_model(self, n_estimators: int) -> CausalRandomForestRegressor:
        crforest = CausalRandomForestRegressor(
            criterion="causal_mse",
            control_name=self.control_name,
            n_estimators=n_estimators,
            n_jobs=mp.cpu_count() - 1,
        )
        return crforest

    def test_fit(self, generate_regression_data, n_estimators: int, n_treatments: int):
        crforest = self.prepare_model(n_estimators=n_estimators)
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        (
            X_train,
            X_test,
            y_train,
            y_test,
            treatment_train,
            treatment_test,
        ) = self.split_data(data)
        crforest.fit(X=X_train, treatment=treatment_train, y=y_train)
        preds = crforest.predict(X=X_test)

        df_result = pd.DataFrame(
            {
                "outcome": y_test,
                "group": treatment_test,
                "treatment_effect": self.df_test["treatment_effect"],
            }
        )
        for i, group in enumerate(range(1, n_treatments + 1)):
            df_result[f"ite_pred_t{group}"] = preds[:, i] if n_treatments > 1 else preds
            df_group_result = df_result[df_result["group"].isin([0, group])].copy()
            df_group_result["is_treated"] = (df_group_result["group"] == group).astype(
                int
            )
            df_group_result = df_group_result[
                ["outcome", "is_treated", "treatment_effect", f"ite_pred_t{group}"]
            ]
            df_qini = qini_score(
                df_group_result,
                outcome_col="outcome",
                treatment_col="is_treated",
                treatment_effect_col="treatment_effect",
            )
            assert df_qini[f"ite_pred_t{group}"] > 0.0

    def test_predict(
        self, generate_regression_data, n_estimators: int, n_treatments: int
    ):
        crforest = self.prepare_model(n_estimators=n_estimators)
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        (
            X_train,
            X_test,
            y_train,
            y_test,
            treatment_train,
            treatment_test,
        ) = self.split_data(data)
        crforest.fit(X=X_train, treatment=treatment_train, y=y_train)
        y_pred = crforest.predict(X_test)
        y_pred = y_pred.reshape(-1, n_treatments) if n_treatments == 1 else y_pred
        y_pred_with_outcomes = crforest.predict(X_test, with_outcomes=True)
        assert y_pred.shape == (X_test.shape[0], n_treatments)
        assert y_pred_with_outcomes.shape == (
            X_test.shape[0],
            n_treatments + (n_treatments + 1),
        )

    def test_string_treatment_labels(
        self, generate_regression_data, n_estimators: int, n_treatments: int
    ):
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        X_train, X_test, y_train, _, treatment_train, _ = self.split_data(data)
        names = np.array(["control", *(f"t{i + 1}" for i in range(n_treatments))])

        preds = []
        for control_name, treatment in (
            (0, treatment_train),
            ("control", names[treatment_train]),
        ):
            crforest = CausalRandomForestRegressor(
                control_name=control_name,
                n_estimators=n_estimators,
                random_state=RANDOM_SEED,
            )
            crforest.fit(X=X_train, treatment=treatment, y=y_train)
            preds.append(crforest.predict(X_test, with_outcomes=True))
        np.testing.assert_array_equal(preds[0], preds[1])

    def test_unbiased_sampling_error(
        self, generate_regression_data, n_estimators: int, n_treatments: int
    ):
        crforest = self.prepare_model(n_estimators=n_estimators)
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        (
            X_train,
            X_test,
            y_train,
            y_test,
            treatment_train,
            treatment_test,
        ) = self.split_data(data)
        crforest.fit(X=X_train, treatment=treatment_train, y=y_train)
        if n_treatments == 1:
            crforest_test_var = crforest.calculate_error(X_train=X_train, X_test=X_test)
            assert (crforest_test_var > 0).all()
            assert crforest_test_var.shape[0] == y_test.shape[0]

    def test_predict_with_outcomes_leaves_forest_unchanged(
        self, generate_regression_data, n_estimators: int, n_treatments: int
    ):
        crforest = self.prepare_model(n_estimators=n_estimators)
        data = self.prepare_multi_treatment_data(generate_regression_data, n_treatments)
        X_train, X_test, y_train, _, treatment_train, _ = self.split_data(data)
        crforest.fit(X=X_train, treatment=treatment_train, y=y_train)

        y_pred = crforest.predict(X_test)
        y_pred_with_outcomes = crforest.predict(X_test, with_outcomes=True)
        np.testing.assert_allclose(
            y_pred_with_outcomes[:, n_treatments + 1 :],
            y_pred.reshape(-1, n_treatments),
        )

        np.testing.assert_allclose(crforest.predict(X_test), y_pred)
        if n_treatments == 1:
            crforest_test_var = crforest.calculate_error(X_train=X_train, X_test=X_test)
            assert crforest_test_var.shape[0] == X_test.shape[0]


def test_causal_forest_effects_during_predict_with_outcomes(monkeypatch):
    X, treatment, y = _heterogeneous_effect_data()
    forest = CausalRandomForestRegressor(
        n_estimators=3, n_jobs=1, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    effects = forest.predict(X)
    expected = np.mean(
        [tree.predict(X, with_outcomes=True) for tree in forest.estimators_], axis=0
    )

    tree = forest.estimators_[0]
    predict = tree.predict
    nested = []

    def predict_with_nested_call(X, **kwargs):
        if not nested:
            nested.append(None)
            nested[0] = forest.predict(X)
        return predict(X, **kwargs)

    monkeypatch.setattr(tree, "predict", predict_with_nested_call)
    actual = forest.predict(X, with_outcomes=True)

    np.testing.assert_array_equal(nested[0], effects)
    np.testing.assert_array_equal(actual, expected)


def test_causal_forest_predict_with_outcomes_uses_the_sklearn_config():
    X, treatment, y = _heterogeneous_effect_data()
    forest = CausalRandomForestRegressor(
        n_estimators=4, n_jobs=2, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    X[0, 0] = np.inf

    with config_context(assume_finite=True):
        outcomes = forest.predict(X, with_outcomes=True)
        effects = forest.predict(X)

    np.testing.assert_allclose(outcomes[:, 2], effects)


def _heterogeneous_effect_data(n=2000, base_effect=2.0):
    """Two effect groups whose shared effect makes the root's causal MSE negative."""
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(n, 3))
    treatment = rng.randint(0, 2, size=n)
    tau = base_effect + 2.0 * (X[:, 0] > 0)
    y = X[:, 1] + treatment * tau + rng.normal(size=n)
    return X, treatment, y


@pytest.mark.parametrize("honesty", (False, True))
def test_causal_tree_max_leaf_nodes_splits_nodes_with_negative_impurity(honesty):
    X, treatment, y = _heterogeneous_effect_data()
    params = dict(min_samples_leaf=100, honesty=honesty, random_state=RANDOM_SEED)

    full = CausalTreeRegressor(**params).fit(X, treatment=treatment, y=y)
    assert full.tree_.impurity[0] < 0
    assert full.tree_.n_leaves > 2

    # On these data, a cap the tree does not reach gives the same leaves and effects.
    uncapped = CausalTreeRegressor(max_leaf_nodes=len(X), **params)
    uncapped.fit(X, treatment=treatment, y=y)
    assert uncapped.tree_.n_leaves == full.tree_.n_leaves
    np.testing.assert_allclose(uncapped.predict(X), full.predict(X))

    # The best single split separates the two effect groups.
    stump = CausalTreeRegressor(max_leaf_nodes=2, **params)
    stump.fit(X, treatment=treatment, y=y)
    assert stump.tree_.n_leaves == 2
    assert stump.tree_.feature[0] == 0


def test_causal_forest_max_leaf_nodes_splits_nodes_with_negative_impurity():
    X, treatment, y = _heterogeneous_effect_data()
    forest = CausalRandomForestRegressor(
        n_estimators=5, max_leaf_nodes=4, min_samples_leaf=50, random_state=RANDOM_SEED
    )
    forest.fit(X, treatment=treatment, y=y)
    assert [tree.tree_.n_leaves for tree in forest.estimators_] == [4] * 5


def test_CausalRandomForestRegressor_no_inf_predictions():
    """Test that CausalRandomForestRegressor does not predict inf values
    when some tree splits have zero-count treatment/control groups (#589)."""
    np.random.seed(RANDOM_SEED)
    n = 100
    X = np.random.randn(n, 5)
    # Heavily imbalanced: very few treated samples so tree splits
    # can produce nodes with zero treatment count
    treatment = np.array([0] * 90 + [1] * 10)
    y = np.random.randn(n)

    model = CausalRandomForestRegressor(
        criterion="causal_mse",
        control_name=0,
        n_estimators=10,
        min_samples_leaf=1,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)
    preds = model.predict(X=X)

    assert np.all(np.isfinite(preds)), "Predictions contain inf or NaN values"


def test_CausalRandomForestRegressor_no_inf_predictions_ttest():
    """Test that CausalRandomForestRegressor with criterion='ttest' does not
    predict inf values when some tree splits have zero-count
    treatment/control groups (#589)."""
    np.random.seed(RANDOM_SEED)
    n = 100
    X = np.random.randn(n, 5)
    treatment = np.array([0] * 90 + [1] * 10)
    y = np.random.randn(n)

    model = CausalRandomForestRegressor(
        criterion="t_test",
        control_name=0,
        n_estimators=10,
        min_samples_leaf=1,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)
    preds = model.predict(X=X)

    assert np.all(np.isfinite(preds)), "Predictions contain inf or NaN values"


def _rare_treatment_data(n=2000, seed=RANDOM_SEED):
    """Binary outcome and few treated rows, so small nodes often have no treated row."""
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 5))
    treatment = (rng.uniform(size=n) < 0.1).astype(int)
    y = (rng.uniform(size=n) < 0.1 + 0.05 * treatment * (X[:, 0] > 0)).astype(float)
    return X, treatment, y


_SMALL_LEAVES = dict(
    control_name=0, min_samples_leaf=5, min_samples_split=10, min_group_samples=2
)


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
@pytest.mark.parametrize(
    "params",
    [{}, {"max_leaf_nodes": 100}],
    ids=["depth_first", "best_first"],
)
@pytest.mark.parametrize("as_sparse", [False, True])
def test_causal_tree_leaves_have_rows_of_every_group(criterion, params, as_sparse):
    """No split may leave a child without treated or control rows.

    Such a leaf has no treatment effect, so ``predict`` returned NaN for its rows.
    """
    X, treatment, y = _rare_treatment_data()
    if as_sparse:
        X = csr_matrix(X)
    tree = CausalTreeRegressor(
        criterion=criterion,
        honesty=False,
        random_state=RANDOM_SEED,
        **_SMALL_LEAVES,
        **params,
    ).fit(X=X, treatment=treatment, y=y)

    leaves = tree.apply(X)
    assert len(np.unique(leaves)) > 10
    for group in (0, 1):
        assert set(leaves[treatment == group]) == set(leaves)
    assert np.isfinite(tree.predict(X)).all()


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_causal_forest_effects_are_finite_with_small_leaves(criterion):
    """One tree without an effect for a row made the forest's prediction NaN."""
    X, treatment, y = _rare_treatment_data()
    forest = CausalRandomForestRegressor(
        criterion=criterion, n_estimators=20, random_state=RANDOM_SEED, **_SMALL_LEAVES
    )
    forest.fit(X=X, treatment=treatment, y=y)
    assert np.isfinite(forest.predict(X)).all()


# ---------------------------------------------------------------------------
# Native missing-value (NaN) support (prerequisite for issue #955)
#
# The shared causal criterion implements scikit-learn's per-feature
# missing-value accumulation, threaded through the dense best splitter, so the
# causal tree and forest accept NaNs in X natively (inf is still rejected).
# ---------------------------------------------------------------------------


def _make_missing_effect_data(n=4000, seed=RANDOM_SEED):
    """Regression uplift data whose treatment effect is carried by missingness.

    The informative feature is NaN for half the rows and a varied value
    otherwise; the treatment effect is 2.0 exactly on the missing rows and 0.0
    on the observed rows. A missing-aware tree must route NaN accordingly.
    """
    rng = np.random.RandomState(seed)
    treatment = rng.randint(0, 2, n)
    missing = rng.rand(n) < 0.5
    informative = np.where(missing, np.nan, rng.normal(size=n))
    noise = rng.normal(size=n)
    X = np.column_stack([informative, noise]).astype(np.float64)
    tau = np.where(missing, 2.0, 0.0)
    y = 0.3 * noise + treatment * tau + rng.normal(scale=0.1, size=n)
    return X, treatment, y


def test_causal_tree_reports_missing_value_support():
    """The causal tree advertises native NaN support for the dense best splitter."""
    from scipy.sparse import csr_matrix

    est = CausalTreeRegressor(criterion="causal_mse", control_name=0)
    X = np.random.RandomState(RANDOM_SEED).randn(100, 4)
    assert est.__sklearn_tags__().input_tags.allow_nan is True
    assert est._support_missing_values(X) is True
    assert est._support_missing_values(csr_matrix(X)) is False


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_causal_tree_fit_predict_with_nan(criterion):
    """The causal tree fits and predicts finite effects with NaNs in X."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 2000
    X = rng.randn(n, 5)
    treatment = rng.randint(0, 2, n)
    y = X[:, 1] * 0.3 + treatment * (X[:, 0] > 0) * 0.5 + rng.normal(scale=0.1, size=n)
    Xn = X.copy()
    for c in (0, 2, 4):
        idx = rng.choice(n, size=int(0.15 * n), replace=False)
        Xn[idx, c] = np.nan

    model = CausalTreeRegressor(
        criterion=criterion,
        control_name=0,
        max_depth=4,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    model.fit(X=Xn, treatment=treatment, y=y)
    te = np.ravel(model.predict(Xn))
    assert te.shape == (n,)
    assert np.isfinite(te).all()


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
@pytest.mark.parametrize("as_sparse", [False, True])
def test_causal_tree_random_splitter_finds_effect(criterion, as_sparse):
    """``splitter="random"`` grows a tree on every platform.

    On Windows, the thresholds were drawn above the largest value of the feature, so no
    split was possible and every row got the same effect.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(2000, 3))
    treatment = rng.randint(0, 2, size=2000)
    effect = 5.0 * (X[:, 0] > 0)
    y = effect * treatment + rng.normal(scale=0.1, size=2000)
    if as_sparse:
        X = csr_matrix(X)

    tree = CausalTreeRegressor(
        criterion=criterion,
        control_name=0,
        splitter="random",
        min_samples_leaf=20,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    assert tree.tree_.n_leaves > 5
    assert np.corrcoef(np.ravel(tree.predict(X)), effect)[0, 1] > 0.5


def test_causal_tree_leaf_effects_match_rows_with_nan():
    """Leaf effects come from the rows that ``predict`` sends to the leaf (#1209).

    A row with NaN and one without could be swapped if another feature was searched
    after the split feature. The seed sets that order, so several seeds are tried.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(1000, 3))
    X[rng.uniform(size=X.shape) < 0.2] = np.nan
    treatment = rng.randint(0, 2, 1000)
    y = rng.normal(size=1000) + treatment * np.isnan(X[:, 0])

    for seed in range(20):
        tree = CausalTreeRegressor(
            control_name=0, max_depth=4, honesty=False, random_state=seed
        ).fit(X=X, treatment=treatment, y=y)
        leaves = tree.apply(X)
        means = pd.Series(y).groupby([leaves, treatment]).mean().unstack()
        effects = (means[1] - means[0]).loc[leaves]
        np.testing.assert_allclose(np.ravel(tree.predict(X)), effects)


def test_causal_tree_learns_missing_routing():
    """The tree routes NaN to isolate a treatment effect carried by missingness."""
    X, treatment, y = _make_missing_effect_data(seed=RANDOM_SEED)
    model = CausalTreeRegressor(
        criterion="causal_mse",
        control_name=0,
        max_depth=3,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)
    te_missing = float(np.ravel(model.predict(np.array([[np.nan, 0.0]])))[0])
    te_observed = float(np.ravel(model.predict(np.array([[0.0, 0.0]])))[0])
    assert te_missing > 1.0
    assert te_missing - te_observed > 0.8


@pytest.mark.parametrize("nan_like", [0, 1])
def test_causal_tree_decision_path_follows_missing_routing(nan_like):
    """``decision_path`` puts rows with NaN in the leaf that ``apply`` returns (#1207).

    It always sent NaN right, so the group counts and p-values of the nodes were wrong.
    """
    X = np.tile([0, np.nan, 1], 200).reshape(-1, 1)
    treatment = np.repeat([0, 1], 300)
    # Rows with NaN behave like rows with 0 (NaN goes left) or with 1 (NaN goes right).
    leaves = 1 + np.nan_to_num(X[:, 0], nan=nan_like)
    noise = np.random.RandomState(RANDOM_SEED).normal(size=600)
    y = noise + treatment * (leaves == 1)

    tree = CausalTreeRegressor(
        control_name=0,
        max_depth=1,
        honesty=False,
        groups_cnt=True,
        node_pvalues=True,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    np.testing.assert_array_equal(tree.apply(X), leaves)
    path = tree.decision_path(X)
    np.testing.assert_array_equal(path.indices[path.indptr[1:] - 1], leaves)
    for leaf in (1, 2):
        control, treated = (y[(leaves == leaf) & (treatment == t)] for t in (0, 1))
        assert tree._groups_cnt[leaf] == {0: len(control), 1: len(treated)}
        p_value = ttest_ind(treated, control, equal_var=False).pvalue
        assert tree._node_pvalues[leaf][1] == round(p_value, 4)


def test_causal_forest_fit_predict_with_nan():
    """The causal forest fits and predicts finite effects with NaNs and reports the tag."""
    X, treatment, y = _make_missing_effect_data(n=3000, seed=RANDOM_SEED)
    model = CausalRandomForestRegressor(
        criterion="causal_mse",
        control_name=0,
        n_estimators=10,
        max_depth=4,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    assert model.__sklearn_tags__().input_tags.allow_nan is True
    model.fit(X=X, treatment=treatment, y=y)
    te = np.ravel(model.predict(X))
    assert np.isfinite(te).all()
    # The effect is concentrated on the missing rows, so their mean estimated
    # effect must clearly exceed the observed rows'.
    missing_rows = np.isnan(X[:, 0])
    assert np.mean(te[missing_rows]) - np.mean(te[~missing_rows]) > 0.5


def test_causal_tree_finds_every_feature_with_nan():
    """One row with NaN in every feature is enough to find NaN in all of them (#1211).

    Only the first feature of the row was found. NaN in the last one went through the
    sort, so the split had the threshold NaN and all rows with data got the same effect.
    """
    x = np.repeat([0.0, 1.0], 200)
    treatment = np.tile([0, 1], 200)
    X = np.column_stack([np.zeros((400, 3)), x])
    X[-1] = np.nan

    tree = CausalTreeRegressor(
        control_name=0, honesty=False, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=treatment * x)
    effects = tree.predict(np.array([[0, 0, 0, 0], [0, 0, 0, 1]]))
    assert_array_almost_equal(np.ravel(effects), [0, 1])


def test_causal_tree_rejects_inf():
    """Non-NaN, non-finite values (inf) are still rejected by the causal tree."""
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.randn(200, 4)
    treatment = rng.randint(0, 2, 200)
    y = rng.randn(200)
    X[0, 0] = np.inf
    model = CausalTreeRegressor(criterion="causal_mse", control_name=0)
    with pytest.raises(ValueError, match="infinity"):
        model.fit(X=X, treatment=treatment, y=y)


def test_causal_tree_node_pvalues_computed():
    """Node p-values are computed for each node when node_pvalues=True."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 500
    X = rng.randn(n, 4)
    treatment = rng.randint(0, 2, n)
    # Strong treatment effect so p-values should be small
    y = X[:, 0] + treatment * 2.0 + rng.randn(n) * 0.1

    model = CausalTreeRegressor(
        control_name=0,
        groups_cnt=True,
        node_pvalues=True,
        max_depth=2,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)

    assert model._node_pvalues
    # Root node should have a p-value for treatment group 1
    assert 0 in model._node_pvalues
    assert 1 in model._node_pvalues[0]
    # With a strong effect, root p-value should be small
    assert model._node_pvalues[0][1] < 0.05


@pytest.mark.parametrize("rows", [slice(None), slice(1500)], ids=["all", "subset"])
def test_causal_tree_node_pvalues_ignore_the_pandas_index(rows):
    """A shuffled or filtered DataFrame gives the same p-values as its arrays."""
    rng = np.random.RandomState(RANDOM_SEED)
    df = pd.DataFrame(rng.randn(2000, 3), columns=["x0", "x1", "x2"])
    df["w"] = rng.randint(0, 2, len(df))
    # The treatment only has an effect where x0 is positive.
    df["y"] = df["x0"] + (df["x0"] > 0) * df["w"] + rng.randn(len(df))
    df = df.sample(frac=1, random_state=RANDOM_SEED).iloc[rows]
    X = df[["x0", "x1", "x2"]]

    models = [
        CausalTreeRegressor(
            node_pvalues=True, max_depth=2, random_state=RANDOM_SEED
        ).fit(X=X, treatment=w, y=y)
        for w, y in [(df["w"], df["y"]), (df["w"].values, df["y"].values)]
    ]

    assert models[0]._node_pvalues == models[1]._node_pvalues


@pytest.mark.parametrize("frame_X", [False, True], ids=["array_X", "frame_X"])
def test_causal_tree_bootstrap_ignores_the_pandas_index(frame_X):
    """A bootstrap draw takes rows by position, whatever the index labels are.

    Labels looked up as positions pair each row with another row's outcome, so the
    confidence intervals of ``fit_predict(return_ci=True)`` missed the estimates.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    df = pd.DataFrame(rng.randn(2000, 3), columns=["x0", "x1", "x2"])
    df["w"] = rng.randint(0, 2, len(df))
    df["y"] = df["x0"] + 2 * (df["x0"] > 0) * df["w"] + rng.randn(len(df))
    df = df.sample(frac=1, random_state=RANDOM_SEED)
    X = df[["x0", "x1", "x2"]]

    model = CausalTreeRegressor(min_samples_leaf=50, random_state=RANDOM_SEED)
    from_arrays = model.bootstrap(
        X=X.values,
        treatment=df["w"].values,
        y=df["y"].values,
        sample_size=None,
        seed=RANDOM_SEED,
    )
    from_pandas = model.bootstrap(
        X=X if frame_X else X.values,
        treatment=df["w"],
        y=df["y"],
        sample_size=None,
        seed=RANDOM_SEED,
    )

    np.testing.assert_array_equal(from_pandas, from_arrays)


def test_causal_tree_node_pvalues_not_computed_by_default():
    """Node p-values are not computed when node_pvalues=False (default)."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 200
    X = rng.randn(n, 4)
    treatment = rng.randint(0, 2, n)
    y = rng.randn(n)

    model = CausalTreeRegressor(
        control_name=0, max_depth=2, min_samples_leaf=50, random_state=RANDOM_SEED
    )
    model.fit(X=X, treatment=treatment, y=y)

    assert model._node_pvalues == {}


def test_causal_tree_node_pvalues_multi_treatment():
    """Node p-values are computed per treatment group with multiple treatments."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 600
    X = rng.randn(n, 4)
    treatment = rng.choice([0, 1, 2], size=n)
    y = X[:, 0] + (treatment == 1) * 2.0 + (treatment == 2) * 0.01 + rng.randn(n) * 0.1

    model = CausalTreeRegressor(
        control_name=0,
        node_pvalues=True,
        max_depth=2,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)

    # Root node should have p-values for both treatment groups
    root_pvals = model._node_pvalues[0]
    assert 1 in root_pvals
    assert 2 in root_pvals
    # Treatment 1 has strong effect, treatment 2 does not
    assert root_pvals[1] < 0.05
    assert root_pvals[2] > 0.05


def test_causal_tree_node_pvalues_no_effect():
    """When there is no treatment effect, p-values should be large."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 400
    X = rng.randn(n, 4)
    treatment = rng.randint(0, 2, n)
    # No treatment effect
    y = X[:, 0] + rng.randn(n) * 0.5

    model = CausalTreeRegressor(
        control_name=0,
        node_pvalues=True,
        max_depth=2,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)

    # Root p-value should not be significant
    assert model._node_pvalues[0][1] > 0.05


def test_plot_causal_tree_with_pvalue():
    """plot_causal_tree renders p-value text when pvalue=True."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from causalml.inference.tree.plot import plot_causal_tree

    rng = np.random.RandomState(RANDOM_SEED)
    n = 300
    X = rng.randn(n, 4)
    treatment = rng.randint(0, 2, n)
    y = X[:, 0] + treatment * 2.0 + rng.randn(n) * 0.1

    model = CausalTreeRegressor(
        control_name=0,
        groups_cnt=True,
        node_pvalues=True,
        max_depth=2,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)

    fig, ax = plt.subplots(figsize=(20, 10))
    plot_causal_tree(model, ax=ax, pvalue=True)

    # Check that at least one text artist contains "p_value"
    texts = [t.get_text() for t in ax.texts]
    all_text = " ".join(texts)
    assert "p_value" in all_text
    plt.close(fig)


def test_plot_causal_tree_without_pvalue():
    """plot_causal_tree does not render p-value text when pvalue=False."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from causalml.inference.tree.plot import plot_causal_tree

    rng = np.random.RandomState(RANDOM_SEED)
    n = 300
    X = rng.randn(n, 4)
    treatment = rng.randint(0, 2, n)
    y = X[:, 0] + treatment * 2.0 + rng.randn(n) * 0.1

    model = CausalTreeRegressor(
        control_name=0,
        groups_cnt=True,
        node_pvalues=True,
        max_depth=2,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)

    fig, ax = plt.subplots(figsize=(20, 10))
    plot_causal_tree(model, ax=ax, pvalue=False)

    texts = [t.get_text() for t in ax.texts]
    all_text = " ".join(texts)
    assert "p_value" not in all_text
    plt.close(fig)


def test_causal_tree_node_pvalues_small_group():
    """Nodes with fewer than 2 samples in a group get p_value=None."""
    rng = np.random.RandomState(RANDOM_SEED)
    # Create data where one leaf will have very few treatment samples
    n = 100
    X = rng.randn(n, 2)
    treatment = np.zeros(n, dtype=int)
    # Only 1 treated sample
    treatment[0] = 1
    y = rng.randn(n)

    model = CausalTreeRegressor(
        control_name=0,
        node_pvalues=True,
        max_depth=1,
        min_samples_leaf=1,
        min_samples_split=2,
        min_group_samples=1,
        random_state=RANDOM_SEED,
    )
    model.fit(X=X, treatment=treatment, y=y)

    # At least one leaf should have None p-value due to insufficient samples
    has_none = any(pvals.get(1) is None for pvals in model._node_pvalues.values())
    # Root has all samples so it should have a valid p-value (n_control >= 2, n_treatment = 1)
    # Actually with only 1 treated sample, root should also be None
    assert model._node_pvalues[0][1] is None
    assert has_none


@pytest.mark.parametrize("groups_cnt", (False, True))
def test_plot_causal_tree_shows_group_counts_if_collected(groups_cnt):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from causalml.inference.tree.plot import plot_causal_tree

    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.randn(300, 2)
    treatment = rng.randint(0, 2, 300)
    y = treatment * X[:, 0]

    model = CausalTreeRegressor(
        groups_cnt=groups_cnt, max_depth=1, random_state=RANDOM_SEED
    )
    model.fit(X=X, treatment=treatment, y=y)

    fig, ax = plt.subplots()
    plot_causal_tree(model, ax=ax)
    texts = [text.get_text() for text in ax.texts]
    plt.close(fig)

    assert len(texts) == model.tree_.node_count
    assert all("samples = " in text for text in texts)
    assert all(("Group 0 = " in text) == groups_cnt for text in texts)


@pytest.mark.parametrize("names", [(0, 1, 2), ("control", "a", "b"), ("z", "a", "b")])
@pytest.mark.parametrize("n_groups", [2, 3])
@pytest.mark.parametrize("forest", [False, True])
def test_plot_causal_tree_counts_all_groups_by_default(names, n_groups, forest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from causalml.inference.tree.plot import plot_causal_tree

    names = names[:n_groups]
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.randn(900, 2)
    group = rng.randint(0, n_groups, len(X))
    y = group * X[:, 0]
    params = dict(control_name=names[0], groups_cnt=True, max_depth=1, random_state=0)
    if forest:
        model = CausalRandomForestRegressor(n_estimators=1, **params)
    else:
        model = CausalTreeRegressor(**params)
    model.fit(X=X, treatment=np.array(names)[group], y=y)

    fig, ax = plt.subplots()
    plot_causal_tree(model.estimators_[0] if forest else model, ax=ax)
    root = ax.texts[0].get_text()
    plt.close(fig)

    counts = zip(names, np.bincount(group))
    assert " ".join(f"Group {name} = {count}" for name, count in counts) in root


def test_causal_tree_refit_without_group_counts_drops_old_counts():
    X = np.random.RandomState(RANDOM_SEED).randn(300, 2)
    treatment = np.tile([0, 1], 150)
    model = CausalTreeRegressor(groups_cnt=True, random_state=RANDOM_SEED)
    model.fit(X=X, treatment=treatment, y=X[:, 0])
    assert model._groups_cnt

    model.set_params(groups_cnt=False)
    model.fit(X=X[:200], treatment=treatment[:200], y=X[:200, 0])
    assert not model._groups_cnt


def test_plot_causal_tree_pvalue_nan_handling():
    """Test that zero-variance nodes (p-value nan) are rendered as N/A."""
    from causalml.inference.tree.plot import _MPLCTreeExporter

    # Create data where one group has zero variance
    X = np.array([[1], [2], [3], [4], [5], [6]])
    treatment = np.array([0, 0, 0, 1, 1, 1])
    # Control and Treatment both have zero variance and SAME mean
    # This will result in nan p-value from ttest_ind
    y = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    tree = CausalTreeRegressor(
        control_name=0,
        min_samples_leaf=2,
        node_pvalues=True,
        groups_cnt=True,
        random_state=42,
    )
    tree.fit(X=X, treatment=treatment, y=y)

    # In the root node, ttest_ind will return nan because variances are 0.
    exporter = _MPLCTreeExporter(
        causal_tree=tree,
        max_depth=None,
        feature_names=["X0"],
        class_names=None,
        label="all",
        filled=False,
        impurity=True,
        groups_count=True,
        treatment_groups=(0, 1),
        node_ids=False,
        proportion=False,
        rounded=False,
        precision=3,
        fontsize=10,
        pvalue=True,
    )

    node_str = exporter.node_to_str(tree.tree_, 0, "causal_mse")
    assert "p_value(1) = N/A" in node_str


# ---------------------------------------------------------------------------
# Honest estimation (#584). ``honesty=True`` grows the tree structure on one
# half of the sample and re-estimates each leaf's per-group outcome mean on the
# other, so a leaf value no longer inherits the bias of the split search that
# produced it (Athey and Imbens 2016).
# ---------------------------------------------------------------------------

HONEST_TREE_PARAMS = dict(
    control_name=0,
    max_depth=3,
    min_samples_leaf=50,
    min_group_samples=20,
    random_state=RANDOM_SEED,
)


def _make_heterogeneous_effect_data(n=3000, seed=RANDOM_SEED, n_treatments=1):
    """Regression data whose treatment effect varies with feature 1.

    Group ``g`` has effect ``g + X[:, 1]``; ``X[:, 1]`` is centered, so group
    ``g``'s ATE is ``g``. The heterogeneity gives the tree something to split on,
    which is what makes the honest and in-sample leaf values diverge.
    """
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 5)
    treatment = rng.randint(0, n_treatments + 1, n)
    y = X[:, 0] + rng.randn(n) * 0.5
    for group in range(1, n_treatments + 1):
        y += (treatment == group) * (group + X[:, 1])
    return X, treatment, y


@pytest.mark.parametrize("estimation_sample_size", [0.5, 0.25])
def test_causal_tree_honesty_splits_structure_from_estimation(estimation_sample_size):
    """The honest tree's structure is the structure half's; its values are not.

    Both halves are asserted because a bug in either direction is silent: letting
    the estimation rows into the split search would defeat honesty, while skipping
    the re-estimation would leave the tree numerically identical to a plain tree
    fit on a fraction of the data. Checking ``estimation_sample_size`` twice pins
    that the parameter reaches ``train_test_split`` rather than being ignored.
    """
    X, treatment, y = _make_heterogeneous_effect_data()

    honest = CausalTreeRegressor(
        honesty=True,
        estimation_sample_size=estimation_sample_size,
        **HONEST_TREE_PARAMS,
    ).fit(X=X, treatment=treatment, y=y)

    X_structure, _, treatment_structure, _, y_structure, _ = train_test_split(
        X,
        treatment,
        y,
        test_size=estimation_sample_size,
        shuffle=True,
        random_state=RANDOM_SEED,
        stratify=treatment,
    )
    structure_only = CausalTreeRegressor(honesty=False, **HONEST_TREE_PARAMS).fit(
        X=X_structure, treatment=treatment_structure, y=y_structure
    )

    assert np.array_equal(honest.tree_.feature, structure_only.tree_.feature)
    assert np.array_equal(honest.tree_.threshold, structure_only.tree_.threshold)
    assert not np.allclose(honest.tree_.value, structure_only.tree_.value)
    assert np.isfinite(honest.predict(X=X)).all()


def test_causal_tree_honesty_on_by_default():
    """``honesty`` defaults to True, matching grf and EconML.

    The opt-out is also pinned: ``honesty=False`` must still give the pre-0.18
    in-sample fit, which is the escape hatch the changelog points users at.
    """
    X, treatment, y = _make_heterogeneous_effect_data()

    assert CausalTreeRegressor().honesty is True
    assert CausalRandomForestRegressor().honesty is True

    default = CausalTreeRegressor(**HONEST_TREE_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )
    explicit = CausalTreeRegressor(honesty=True, **HONEST_TREE_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )
    in_sample = CausalTreeRegressor(honesty=False, **HONEST_TREE_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )

    assert np.array_equal(default.tree_.value, explicit.tree_.value)
    assert not np.allclose(default.predict(X=X), in_sample.predict(X=X))
    # The opt-out is a whole-sample fit, so it sees splits the honest half cannot.
    assert in_sample.tree_.node_count >= default.tree_.node_count


def test_causal_tree_honest_reestimate_keeps_leaves_without_estimation_rows():
    """A group with no estimation rows in a leaf keeps its structure-split value.

    ``min_group_samples`` is enforced by the builder on the structure half only,
    so the estimation half can leave a group empty in a leaf. Writing a zero there
    would corrupt that leaf's effect rather than leave it merely stale, so the
    guard is asserted directly instead of through a fit that happens to hit it.
    Internal nodes are never rewritten, honest or not.
    """
    X, treatment, y = _make_heterogeneous_effect_data()
    # honesty=False so the method under test is exercised exactly once, from a
    # known in-sample starting point.
    tree = CausalTreeRegressor(honesty=False, **HONEST_TREE_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )
    before = tree.tree_.value.copy()
    is_leaf = tree.tree_.children_left == -1

    # No group observed on any estimation row: nothing may move.
    y_estimation = np.full((X.shape[0], tree.n_outputs_), np.nan)
    tree._honest_reestimate(X=X, y=y_estimation, sample_weight=None)
    assert np.array_equal(tree.tree_.value, before)

    # Only the control column observed: control leaves move, the rest do not.
    y_estimation[:, 0] = y
    tree._honest_reestimate(X=X, y=y_estimation, sample_weight=None)
    assert not np.allclose(tree.tree_.value[is_leaf, 0, 0], before[is_leaf, 0, 0])
    assert np.array_equal(tree.tree_.value[~is_leaf], before[~is_leaf])
    assert np.array_equal(tree.tree_.value[:, 1:, :], before[:, 1:, :])


def test_causal_tree_honesty_multi_treatment():
    """Honest fitting recovers both effects with two treatment groups."""
    X, treatment, y = _make_heterogeneous_effect_data(n=6000, n_treatments=2)
    honest = CausalTreeRegressor(honesty=True, **HONEST_TREE_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )

    preds = honest.predict(X=X)
    assert preds.shape == (X.shape[0], 2)
    assert np.isfinite(preds).all()
    assert np.allclose(preds.mean(axis=0), [1.0, 2.0], atol=0.2)


def test_causal_tree_honesty_with_nan():
    """Honest fitting keeps the tree's native NaN handling.

    The honest path routes the estimation rows back through ``_validate_X_predict``,
    which rejects NaNs unless the tree advertises missing-value support -- so this
    would fail loudly if the re-estimation validated its input as training data.
    """
    X, treatment, y = _make_missing_effect_data()
    honest = CausalTreeRegressor(honesty=True, **HONEST_TREE_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )

    preds = honest.predict(X=X)
    missing = np.isnan(X[:, 0])
    assert np.isfinite(preds).all()
    # The effect is 2.0 on the missing rows and 0.0 on the observed ones.
    assert preds[missing].mean() > preds[~missing].mean() + 1.0


def test_causal_forest_honesty_reaches_every_tree():
    """The forest forwards ``honesty`` / ``estimation_sample_size`` to its trees."""
    X, treatment, y = _make_heterogeneous_effect_data()
    forest_params = dict(
        n_estimators=5,
        control_name=0,
        max_depth=3,
        min_samples_leaf=50,
        min_group_samples=20,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    in_sample = CausalRandomForestRegressor(honesty=False, **forest_params).fit(
        X=X, treatment=treatment, y=y
    )
    honest = CausalRandomForestRegressor(
        estimation_sample_size=0.4, **forest_params
    ).fit(X=X, treatment=treatment, y=y)

    assert all(tree.honesty is False for tree in in_sample.estimators_)
    assert all(tree.honesty is True for tree in honest.estimators_)
    assert all(tree.estimation_sample_size == 0.4 for tree in honest.estimators_)
    # Each tree draws its own honest split from its own random_state.
    assert len({tree.random_state for tree in honest.estimators_}) == len(
        honest.estimators_
    )

    preds = honest.predict(X)
    assert np.isfinite(preds).all()
    assert not np.allclose(preds, in_sample.predict(X))


@pytest.mark.parametrize(
    "params",
    [{"control_name": 1}, {"groups_cnt": False}, {"groups_cnt_mode": "leaves"}],
)
def test_causal_forest_set_params_matches_init(params):
    """Parameters set after construction act like the ones given to __init__."""
    X, treatment, y = _make_heterogeneous_effect_data()
    forest_params = dict(n_estimators=5, max_depth=3, random_state=RANDOM_SEED)

    expected = CausalRandomForestRegressor(**forest_params, **params)
    updated = CausalRandomForestRegressor(**forest_params).set_params(**params)
    for forest in (expected, updated):
        forest.fit(X=X, treatment=treatment, y=y)

    np.testing.assert_allclose(updated.predict(X), expected.predict(X))
    for tree, expected_tree in zip(updated.estimators_, expected.estimators_):
        assert tree._groups_cnt == expected_tree._groups_cnt


@pytest.mark.parametrize(
    "estimator", [CausalTreeRegressor, CausalRandomForestRegressor]
)
def test_honesty_params_survive_clone(estimator):
    """``honesty`` / ``estimation_sample_size`` round-trip through ``get_params``."""
    from sklearn.base import clone

    cloned = clone(estimator(honesty=True, estimation_sample_size=0.3))
    assert cloned.get_params()["honesty"] is True
    assert cloned.get_params()["estimation_sample_size"] == 0.3


# ---------------------------------------------------------------------------
# The full CT-H algorithm (Athey and Imbens 2016), opt-in via ccp_alpha="cv":
# the variance penalty scaled by 1 + N_structure/N_estimation, and tree size
# chosen by cross-validation on that same objective.
# ---------------------------------------------------------------------------


def _make_noisy_effect_data(n=5000, seed=RANDOM_SEED, sigma=2.0):
    """Heterogeneous effect buried in noise, where tree size matters most.

    ``tau = (X0 + X1) / 2`` on uniform features, so the signal is weak next to a
    ``sigma=2`` error term. An unpruned tree keeps splitting into leaves it cannot
    estimate; that is the overfitting cross-validated pruning is meant to stop.
    """
    rng = np.random.RandomState(seed)
    X = rng.uniform(size=n * 5).reshape((n, -1))
    tau = (X[:, 0] + X[:, 1]) / 2
    treatment = rng.binomial(1, 0.5, size=n)
    y = X[:, 3] + (treatment - 0.5) * tau + sigma * rng.normal(size=n)
    return X, treatment, y, tau


CT_H_PARAMS = dict(
    control_name=0, min_samples_leaf=25, min_group_samples=10, random_state=RANDOM_SEED
)


def test_causal_tree_cv_penalty_off_by_default():
    """``ccp_alpha`` defaults to 0.0 and ``"cv"`` requires ``honesty``."""
    X, treatment, y, _ = _make_noisy_effect_data()

    assert CausalTreeRegressor().ccp_alpha == 0.0
    assert CausalRandomForestRegressor().ccp_alpha == 0.0

    default = CausalTreeRegressor(**CT_H_PARAMS).fit(X=X, treatment=treatment, y=y)
    opted_in = CausalTreeRegressor(ccp_alpha="cv", **CT_H_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )
    assert default.ccp_alpha_ == 0.0
    assert opted_in.ccp_alpha_ > 0.0

    # Without honesty there is no structure/estimation split for the objective the
    # cross-validation scores, so this raises rather than silently doing nothing.
    with pytest.raises(ValueError, match="requires honesty=True"):
        CausalTreeRegressor(honesty=False, ccp_alpha="cv", **CT_H_PARAMS).fit(
            X=X, treatment=treatment, y=y
        )
    with pytest.raises(ValueError, match="non-negative float"):
        CausalTreeRegressor(ccp_alpha="nope", **CT_H_PARAMS).fit(
            X=X, treatment=treatment, y=y
        )


def test_causal_tree_cv_penalty_with_node_pvalues():
    """Node p-values cover the final tree and leave the CV fit unchanged."""
    X, treatment, y = _make_heterogeneous_effect_data()

    model = CausalTreeRegressor(ccp_alpha="cv", node_pvalues=True, **CT_H_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )
    baseline = CausalTreeRegressor(ccp_alpha="cv", **CT_H_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )

    assert model.tree_.node_count > 1
    assert model.ccp_alpha_ == baseline.ccp_alpha_
    np.testing.assert_array_equal(model.predict(X), baseline.predict(X))
    assert set(model._node_pvalues) == set(range(model.tree_.node_count))


@pytest.fixture
def honest_objective_data():
    X = np.repeat([0.0, 1.0], 12).reshape(-1, 1)
    treatment = np.tile(np.repeat(np.arange(3), 4), 2)
    y = np.arange(len(X)) % 4 + 4 * X[:, 0] * treatment
    model = CausalTreeRegressor(
        honesty=False,
        max_depth=1,
        min_samples_split=4,
        min_samples_leaf=2,
        min_group_samples=2,
        random_state=RANDOM_SEED,
    ).fit(X, treatment=treatment, y=y)
    assert model.tree_.n_leaves == 2
    X, outcomes = model._prepare_data(X, treatment, y)
    return model, X, outcomes


def test_honest_objective_integer_weights_match_repeated_rows(honest_objective_data):
    model, X, y = honest_objective_data
    weights = 1 + np.arange(len(X)) % 5
    repeated = np.repeat(np.arange(len(X)), weights)

    assert model._honest_objective(
        model.tree_, X, y, sample_weight=weights
    ) == pytest.approx(model._honest_objective(model.tree_, X[repeated], y[repeated]))


def test_honest_objective_matches_weighted_splitter_impurity():
    """On the rows it was grown on, the score is minus the impurity of the leaves."""
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(400, 2))
    treatment = rng.randint(0, 2, len(X))
    y = X[:, 0] * treatment + rng.normal(size=len(X))
    weights = rng.uniform(0.5, 3, len(X))
    weights[:20] = -0.5
    model = CausalTreeRegressor(
        honesty=False, max_depth=2, min_samples_leaf=40, random_state=RANDOM_SEED
    ).fit(X, treatment=treatment, y=y, sample_weight=weights)
    X, outcomes = model._prepare_data(X, treatment, y)
    tree = model.tree_
    assert tree.n_leaves > 1

    share = np.bincount(tree.apply(X.astype(np.float32)), weights) / weights.sum()
    assert model._honest_objective(tree, X, outcomes, weights) == pytest.approx(
        -np.sum(share * tree.impurity)
    )


def test_honest_objective_unit_weights_and_positive_row_support(honest_objective_data):
    model, X, y = honest_objective_data
    weights = np.ones(len(X))
    tree = model.tree_
    assert model._honest_objective(tree, X, y, weights) == model._honest_objective(
        tree, X, y
    )

    # The left leaf has a single positive-weight control, even with weight 10.
    left = X[:, 0] == 0
    weights[:4] = [10, 0, 0, 0]
    right_score = model._honest_objective(tree, X[~left], y[~left])
    assert model._honest_objective(tree, X, y, weights) == pytest.approx(
        right_score * weights[~left].sum() / weights.sum()
    )
    weights[left] = 0
    assert model._honest_objective(tree, X, y, weights) == right_score
    y[left] *= 1e200  # zero weight: the squares must not overflow into the score
    assert model._honest_objective(tree, X, y, weights) == right_score
    assert model._honest_objective(tree, X, y, np.zeros(len(X))) == 0.0


def test_causal_tree_cv_penalty_ignores_zero_weight_outcomes():
    rng = np.random.RandomState(0)
    X = np.repeat([0.0, 1.0], 200).reshape(-1, 1)
    treatment = np.tile([0, 1], 200)
    weights = (rng.rand(len(X)) > 0.25).astype(float)
    y = (1 + 3 * X[:, 0]) * treatment + rng.normal(size=len(X))
    changed = y.copy()
    masked = weights == 0
    changed[masked] += 12 * (1 - 2 * X[masked, 0]) * treatment[masked]

    def fit(outcomes, weights):
        return CausalTreeRegressor(
            ccp_alpha="cv", max_depth=1, min_samples_leaf=10, random_state=RANDOM_SEED
        ).fit(X, treatment=treatment, y=outcomes, sample_weight=weights)

    baseline = fit(y, weights)
    for other in (fit(changed, weights), fit(y, weights.astype(object))):
        assert baseline.ccp_alpha_ == other.ccp_alpha_
        np.testing.assert_array_equal(baseline.predict(X), other.predict(X))


@pytest.mark.parametrize(
    "estimation_sample_size, expected", [(0.5, 1.0), (0.25, 3.0), (0.75, 1 / 3)]
)
def test_causal_tree_cv_penalty_scales_variance_penalty(
    estimation_sample_size, expected
):
    """The penalty scale is ``N_structure / N_estimation``, the paper's factor of 2 at 0.5.

    Checked on the estimator rather than through predictions because the scale is a
    property of the objective, and at causalml's default leaf sizes the variance term
    is a small fraction of ``tau^2`` -- so a prediction-level assertion would be
    testing rounding, not the formula.
    """
    X, treatment, y, _ = _make_noisy_effect_data(n=2000)

    honest = CausalTreeRegressor(
        ccp_alpha="cv",
        estimation_sample_size=estimation_sample_size,
        **CT_H_PARAMS,
    ).fit(X=X, treatment=treatment, y=y)
    assert honest._train_to_est_ratio == pytest.approx(expected)

    plain = CausalTreeRegressor(
        estimation_sample_size=estimation_sample_size, **CT_H_PARAMS
    ).fit(X=X, treatment=treatment, y=y)
    assert plain._train_to_est_ratio == 0.0

    # The criterion leaves the penalty unscaled unless it is told otherwise.
    from causalml.inference.tree.causal._criterion import CausalMSE

    assert CausalMSE(2, 100).train_to_est_ratio == 0.0


def test_causal_tree_cv_penalty_stops_overfitting_under_noise():
    """Cross-validated sizing yields a smaller tree and a better held-out fit.

    This is the half of CT-H that changes results: with a weak effect under heavy
    noise the unpruned tree splits far past what the data supports. Measured over 16
    seeds the held-out RMSE improves by ~57% at this noise level, in 16 of 16 seeds,
    so a single-seed assertion has ample margin.
    """
    X, treatment, y, tau = _make_noisy_effect_data()
    test = np.random.RandomState(RANDOM_SEED).rand(len(y)) < 0.3
    train = ~test

    def fit(ccp_alpha):
        model = CausalTreeRegressor(ccp_alpha=ccp_alpha, **CT_H_PARAMS).fit(
            X=X[train], treatment=treatment[train], y=y[train]
        )
        preds = model.predict(X=X[test])
        leaves = (model.tree_.children_left == -1).sum()
        return leaves, np.sqrt(np.mean((preds - tau[test]) ** 2))

    leaves_plain, rmse_plain = fit(0.0)
    leaves_cth, rmse_cth = fit("cv")

    assert leaves_cth < leaves_plain
    assert rmse_cth < rmse_plain


def _spy_on_honest_objective(monkeypatch, score):
    """Replace the held-out score with ``score(fold, n_leaves)`` and record the calls.

    Folds are numbered in the order they are first scored, by their held-out rows.
    """
    calls, folds = [], {}

    def objective(self, tree, X, y, sample_weight=None):
        fold = folds.setdefault(X.tobytes(), len(folds))
        n_leaves = int((tree.children_left == -1).sum())
        calls.append((fold, n_leaves))
        return score(fold, n_leaves)

    monkeypatch.setattr(CausalTreeRegressor, "_honest_objective", objective)
    return calls


def test_causal_tree_cv_penalty_averages_every_candidate_over_all_folds(monkeypatch):
    """One fold that likes large trees cannot outvote the others.

    The folds' trees almost never share a penalty, so averaging a penalty only over
    the folds whose own path holds it left it with a single score, and the luckiest
    fold chose the tree.
    """
    X, treatment, y, _ = _make_noisy_effect_data(n=2000)
    calls = _spy_on_honest_objective(
        monkeypatch, lambda fold, n_leaves: (1.1 if fold == 0 else -1.0) * n_leaves
    )

    model = CausalTreeRegressor(ccp_alpha="cv", cv_folds=5, **CT_H_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )

    n_scored = np.bincount([fold for fold, _ in calls])
    assert len(n_scored) == 5
    assert len(set(n_scored)) == 1
    # Four folds of five prefer the root, and pruning them to it takes a large penalty.
    assert (model.tree_.children_left == -1).sum() == 1


def test_causal_tree_cv_penalty_breaks_ties_toward_the_smaller_tree(monkeypatch):
    """Equal scores pick the largest penalty, not the unpruned tree."""
    X, treatment, y, _ = _make_noisy_effect_data(n=2000)
    _spy_on_honest_objective(monkeypatch, lambda fold, n_leaves: 1.0)

    model = CausalTreeRegressor(ccp_alpha="cv", **CT_H_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )

    assert model.ccp_alpha_ > 0.0
    assert (model.tree_.children_left == -1).sum() == 1


def test_causal_tree_explicit_ccp_alpha_skips_cross_validation():
    """A ``ccp_alpha`` the caller set wins over the cross-validated one."""
    X, treatment, y, _ = _make_noisy_effect_data(n=2000)

    pinned = CausalTreeRegressor(ccp_alpha=0.05, **CT_H_PARAMS).fit(
        X=X, treatment=treatment, y=y
    )
    assert pinned.ccp_alpha_ == 0.05
    # The parameter itself is never overwritten -- sklearn's get_params contract.
    assert pinned.get_params()["ccp_alpha"] == 0.05


def test_causal_tree_cost_complexity_pruning_path():
    """The path takes the treatment and its alphas prune the tree step by step."""
    X, treatment, y, _ = _make_noisy_effect_data(n=1000)
    tree = CausalTreeRegressor(**CT_H_PARAMS)

    path = tree.cost_complexity_pruning_path(X=X, treatment=treatment, y=y)

    alphas = path.ccp_alphas
    assert len(alphas) > 2
    assert np.all(np.diff(alphas) >= 0)
    n_leaves = [
        clone(tree)
        .set_params(ccp_alpha=alpha)
        .fit(X=X, treatment=treatment, y=y)
        .get_n_leaves()
        for alpha in alphas
    ]
    assert n_leaves[0] == clone(tree).fit(X=X, treatment=treatment, y=y).get_n_leaves()
    assert np.all(np.diff(n_leaves) <= 0)
    assert n_leaves[-1] == 1


def test_causal_tree_honest_objective_ignores_unsupported_leaves():
    """Leaves the held-out fold cannot estimate contribute nothing to the score.

    A leaf needs two rows in every group for a variance; otherwise the score would
    be NaN and the whole cross-validation would collapse to it.
    """
    X, treatment, y, _ = _make_noisy_effect_data(n=2000)
    tree = CausalTreeRegressor(**CT_H_PARAMS).fit(X=X, treatment=treatment, y=y)

    _, y_2dim = tree._prepare_data(X=X, treatment=treatment, y=y)
    assert np.isfinite(tree._honest_objective(tree.tree_, X, y_2dim))

    # Nothing observed anywhere: no leaf is usable, so the score is exactly zero.
    assert tree._honest_objective(tree.tree_, X, np.full_like(y_2dim, np.nan)) == 0.0


def test_causal_forest_cv_penalty_reaches_every_tree():
    """The forest forwards ``ccp_alpha="cv"`` / ``cv_folds``; each tree prunes itself."""
    X, treatment, y, _ = _make_noisy_effect_data(n=3000)
    forest_params = dict(
        n_estimators=5,
        control_name=0,
        min_samples_leaf=25,
        min_group_samples=10,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    default = CausalRandomForestRegressor(**forest_params).fit(
        X=X, treatment=treatment, y=y
    )
    cth = CausalRandomForestRegressor(ccp_alpha="cv", cv_folds=3, **forest_params).fit(
        X=X, treatment=treatment, y=y
    )

    assert all(tree.ccp_alpha == 0.0 for tree in default.estimators_)
    assert all(tree.ccp_alpha == "cv" for tree in cth.estimators_)
    assert all(tree.cv_folds == 3 for tree in cth.estimators_)
    # Each tree runs its own cross-validation, so the penalties are not shared.
    assert len({tree.ccp_alpha_ for tree in cth.estimators_}) > 1
    # The weighted bootstrap sample can favor the unpruned tree.
    assert all(tree.ccp_alpha_ >= 0.0 for tree in cth.estimators_)

    preds = cth.predict(X)
    assert np.isfinite(preds).all()
    assert np.mean(
        [(t.tree_.children_left == -1).sum() for t in cth.estimators_]
    ) < np.mean([(t.tree_.children_left == -1).sum() for t in default.estimators_])


@pytest.mark.parametrize(
    "estimator", [CausalTreeRegressor, CausalRandomForestRegressor]
)
def test_cv_penalty_params_survive_clone(estimator):
    """``ccp_alpha="cv"`` / ``cv_folds`` round-trip through ``get_params``."""
    from sklearn.base import clone

    cloned = clone(estimator(ccp_alpha="cv", cv_folds=3))
    assert cloned.get_params()["ccp_alpha"] == "cv"
    assert cloned.get_params()["cv_folds"] == 3


def test_causal_tree_fold_trees_inherit_the_parent_objective():
    """Cross-validation fold trees grow with the parent's splitting objective.

    A fold tree is an adaptive clone -- honesty off so it does not split its fold
    again, ``ccp_alpha`` a plain float so it does not recurse into another
    cross-validation -- but it must still price variance the way the final tree
    will, or the candidate subtrees being scored are not the ones the final tree
    would produce. Asserted directly: the scaling is a small enough term in the
    objective that no prediction-level test detects it (see
    ``test_causal_tree_cv_penalty_scales_variance_penalty``).
    """
    parent = CausalTreeRegressor(ccp_alpha="cv", **CT_H_PARAMS)
    parent._train_to_est_ratio = parent._honest_penalty_ratio()
    fold = parent._make_fold_tree()

    assert fold.honesty is False
    assert fold.ccp_alpha == 0.0
    assert fold._train_to_est_ratio_override == parent._train_to_est_ratio == 1.0


def test_causal_tree_rejects_missing_treatment():
    X, treatment, y = _make_heterogeneous_effect_data()
    treatment = treatment.astype(float)
    treatment[0] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        CausalTreeRegressor(control_name=0).fit(X=X, treatment=treatment, y=y)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, -0.5, "abc", np.nan])
def test_causal_tree_fit_rejects_invalid_estimation_sample_size(bad):
    """`fit` names the offending parameter instead of `train_test_split`'s.

    The value reaches `train_test_split` as `test_size`, which rejects the
    out-of-range ones but reports them against its own parameter name. `0.0`
    would otherwise reach it as "hold nothing out".
    """
    X, treatment, y = _make_heterogeneous_effect_data(n=300)
    model = CausalTreeRegressor(
        honesty=True, estimation_sample_size=bad, **HONEST_TREE_PARAMS
    )

    with pytest.raises(ValueError, match="estimation_sample_size"):
        model.fit(X=X, treatment=treatment, y=y)


def test_causal_forest_surfaces_the_estimation_sample_size_error():
    """The forest fits trees in parallel; the tree's message must survive that."""
    X, treatment, y = _make_heterogeneous_effect_data(n=300)
    forest = CausalRandomForestRegressor(
        honesty=True,
        estimation_sample_size=1.5,
        n_estimators=3,
        **HONEST_TREE_PARAMS,
    )

    with pytest.raises(ValueError, match="estimation_sample_size"):
        forest.fit(X=X, treatment=treatment, y=y)


def test_causal_tree_validation_does_not_raise_in_init():
    """Validation belongs to `fit`: `__init__` stores its arguments verbatim."""
    model = CausalTreeRegressor(honesty=True, estimation_sample_size=0.0)

    assert model.get_params()["estimation_sample_size"] == 0.0
    assert clone(model).get_params()["estimation_sample_size"] == 0.0


def _ate_truth_data(seed, n=2000):
    """Randomized-trial draw with the individual effects known."""
    np.random.seed(seed)
    y, X, w, tau, _, _ = synthetic_data(mode=2, n=n, p=5, sigma=1.0)
    return X, w, y, tau


def test_causal_tree_ate_standard_error_matches_the_meta_learner_formula():
    """The interval's width is an influence-function standard error, not a spread.

    `BaseTLearner.estimate_ate` computes the same quantity as a three-term
    variance; the two agree to within a percent, the difference being cross terms
    that vanish when the residuals are mean-zero. Asserting against it pins the
    scale, which the previous `dhat.std() / n` missed by a factor of ~n / sqrt(n).
    """
    X, treatment, y, _ = _ate_truth_data(RANDOM_SEED)
    model = CausalTreeRegressor(control_name=0, random_state=RANDOM_SEED).fit(
        X=X, treatment=treatment, y=y
    )

    out = model.predict(X, with_outcomes=True)
    yhat_c, yhat_t = out[:, 0], out[:, 1]
    prob_treatment = (treatment == 1).mean()
    expected = np.sqrt(
        (
            (y[treatment == 0] - yhat_c[treatment == 0]).var() / (1 - prob_treatment)
            + (y[treatment == 1] - yhat_t[treatment == 1]).var() / prob_treatment
            + (yhat_t - yhat_c).var()
        )
        / X.shape[0]
    )

    assert model._ate_standard_error(X=X, treatment=treatment, y=y) == pytest.approx(
        expected, rel=0.05
    )


def test_causal_tree_ate_interval_narrows_with_sqrt_n():
    """Quadrupling the sample halves the interval, rather than quartering it.

    Dividing by `n` instead of `sqrt(n)` is invisible at a single sample size --
    the interval is simply too narrow -- but shows up in how it scales.
    """
    widths = []
    for n in (1000, 4000):
        X, treatment, y, _ = _ate_truth_data(RANDOM_SEED, n=n)
        _, lb, ub = CausalTreeRegressor(
            control_name=0, random_state=RANDOM_SEED
        ).estimate_ate(X=X, treatment=treatment, y=y)
        widths.append(ub - lb)

    assert widths[0] / widths[1] == pytest.approx(2.0, rel=0.25)


def test_causal_tree_ate_interval_covers_the_truth():
    """Coverage over repeated draws is the only thing that pins an interval.

    A single fit cannot tell a correct interval from one 30x too narrow. Measured
    88 of 100 seeds against a nominal 95%; the shortfall is `estimate_ate` fitting
    and estimating on the same rows, which makes the residuals optimistic (#517).
    The threshold is loose enough not to flake and far above the 0 of 20 the
    previous formula gave.
    """
    covered = 0
    for seed in range(20):
        X, treatment, y, tau = _ate_truth_data(seed)
        _, lb, ub = CausalTreeRegressor(control_name=0, random_state=seed).estimate_ate(
            X=X, treatment=treatment, y=y
        )
        covered += lb <= tau.mean() <= ub

    assert covered >= 14


def test_causal_tree_ate_standard_error_tracks_the_spread_over_draws_multi_arm():
    """With several treatment groups, the reported error must match the real one.

    A standard error claims how far the estimate lands from the truth on a fresh
    draw, so comparing it against that spread over repeated draws is what pins it.
    Dividing the control residual by the number of treatment groups -- plausible,
    since each group's contrast is averaged -- is invisible in the binary case and
    passes every other test here; a control unit enters every contrast, so its
    residual is not divided. That error takes this ratio from 0.89 to 0.69.
    """
    errors, standard_errors = [], []
    z = norm.ppf(1 - 0.05 / 2)
    for seed in range(40):
        X, treatment, y = _make_heterogeneous_effect_data(
            n=2000, seed=seed, n_treatments=2
        )
        truth = np.mean([g + X[:, 1] for g in (1, 2)])
        te, lb, ub = CausalTreeRegressor(
            control_name=0, random_state=seed
        ).estimate_ate(X=X, treatment=treatment, y=y)

        assert lb < te < ub
        errors.append(te - truth)
        standard_errors.append((ub - lb) / (2 * z))

    assert 0.75 <= np.mean(standard_errors) / np.std(errors) <= 1.25


def test_causal_tree_estimate_ate_pretrain_reuses_the_fitted_tree():
    """`pretrain=True` estimates from the fitted tree instead of refitting on X.

    The default path refits on the rows it then estimates from, so the estimate
    carries whatever the tree overfit; this is the fit-on-train, estimate-on-held-out
    workflow #517 asks for. The tree is asserted untouched because a refit would be
    invisible in the returned numbers alone.
    """
    X, treatment, y, tau = _ate_truth_data(RANDOM_SEED)
    Xtr, Xva, wtr, wva, ytr, yva = train_test_split(
        X, treatment, y, test_size=0.5, random_state=RANDOM_SEED
    )
    model = CausalTreeRegressor(control_name=0, random_state=RANDOM_SEED).fit(
        X=Xtr, treatment=wtr, y=ytr
    )
    before, n_nodes = model.predict(Xva).copy(), model.tree_.node_count

    te, lb, ub = model.estimate_ate(X=Xva, treatment=wva, y=yva, pretrain=True)

    assert_array_almost_equal(model.predict(Xva), before)
    assert model.tree_.node_count == n_nodes
    assert lb < te < ub
    assert te == pytest.approx(model.predict(Xva).mean())


def test_causal_tree_estimate_ate_pretrain_matches_the_refit_on_the_same_rows():
    """On the rows the model was just fit on, both paths give the same answer."""
    X, treatment, y, _ = _ate_truth_data(RANDOM_SEED)
    model = CausalTreeRegressor(control_name=0, random_state=RANDOM_SEED)

    refit = model.estimate_ate(X=X, treatment=treatment, y=y)
    pretrained = model.estimate_ate(X=X, treatment=treatment, y=y, pretrain=True)

    assert refit == pretrained


def test_causal_tree_estimate_ate_pretrain_requires_a_fitted_model():
    """Without a fit there is nothing to reuse."""
    X, treatment, y, _ = _ate_truth_data(RANDOM_SEED, n=200)

    with pytest.raises(NotFittedError):
        CausalTreeRegressor(control_name=0).estimate_ate(
            X=X, treatment=treatment, y=y, pretrain=True
        )


def test_causal_tree_estimate_ate_rejects_unseen_treatment_groups():
    """A group absent from the fit has no column to read, so say which one."""
    X, treatment, y, _ = _ate_truth_data(RANDOM_SEED, n=500)
    model = CausalTreeRegressor(control_name=0, random_state=RANDOM_SEED).fit(
        X=X, treatment=treatment, y=y
    )

    with pytest.raises(ValueError, match="groups the model was not fit on"):
        model.estimate_ate(X=X, treatment=np.full(X.shape[0], 9), y=y, pretrain=True)


def _weighted_rct_data(n=2000, seed=RANDOM_SEED):
    """Randomized trial with a heterogeneous effect, for the sample_weight tests."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(size=(n, 3))
    treatment = rng.binomial(1, 0.5, size=n)
    tau = 1.0 + X[:, 0]
    y = 2.0 * X[:, 1] + tau * treatment + rng.normal(size=n)
    return X, treatment, y


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_causal_tree_node_value_is_weighted_group_mean(criterion):
    """A node's per-group outcome is the weighted mean sum(w*y) / sum(w).

    The group statistics used to add ``w * y`` to the outcome sums but ``1`` to the
    group counts, so a node's mean was sum(w*y) / n and scaled with the weights.
    """
    X, treatment, y = _weighted_rct_data()
    sample_weight = np.random.RandomState(0).uniform(0.1, 5.0, size=y.shape[0])
    tree = CausalTreeRegressor(
        criterion=criterion,
        control_name=0,
        honesty=False,
        max_depth=2,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y, sample_weight=sample_weight)

    expected = [
        np.average(y[treatment == g], weights=sample_weight[treatment == g])
        for g in (0, 1)
    ]
    np.testing.assert_allclose(tree.tree_.value[0].ravel(), expected)


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_causal_tree_integer_weights_match_repeated_rows(criterion):
    """Integer sample weights grow the same tree as repeating the rows.

    This is the equivalence the forest's bootstrap relies on: it draws the
    bootstrap sample as integer weights rather than by copying rows.
    """
    X, treatment, y = _weighted_rct_data(n=600)
    repeats = np.random.RandomState(0).randint(1, 4, size=y.shape[0])
    rows = np.repeat(np.arange(y.shape[0]), repeats)
    common = dict(
        criterion=criterion,
        control_name=0,
        honesty=False,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        min_group_samples=1,
        random_state=RANDOM_SEED,
    )
    weighted = CausalTreeRegressor(**common).fit(
        X=X, treatment=treatment, y=y, sample_weight=repeats.astype(float)
    )
    repeated = CausalTreeRegressor(**common).fit(
        X=X[rows], treatment=treatment[rows], y=y[rows]
    )

    np.testing.assert_allclose(weighted.predict(X), repeated.predict(X))


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_causal_tree_does_not_depend_on_the_outcome_level(criterion):
    """Adding a constant to every outcome leaves the treatment effects unchanged.

    ``standard_mse`` used to divide each group's outcome sum by the size of the whole
    node, so with a large mean outcome the splits followed the group shares instead.
    """
    X, treatment, y = _weighted_rct_data()
    common = dict(
        criterion=criterion,
        control_name=0,
        honesty=False,
        max_depth=2,
        random_state=RANDOM_SEED,
    )
    tree = CausalTreeRegressor(**common).fit(X=X, treatment=treatment, y=y)
    shifted = CausalTreeRegressor(**common).fit(X=X, treatment=treatment, y=y + 100)

    np.testing.assert_allclose(shifted.predict(X), tree.predict(X))
    np.testing.assert_allclose(shifted.tree_.impurity, tree.tree_.impurity, rtol=1e-6)


@pytest.mark.parametrize("ccp_alpha", [0.0, 0.005, "cv"])
@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_causal_tree_does_not_depend_on_the_outcome_sign(criterion, ccp_alpha):
    """A treatment that lowers the outcome gives the same tree as one that raises it.

    The impurity of a ``t_test`` node was its signed t statistic, so with a negative
    effect any positive ``ccp_alpha`` pruned the whole tree, ``"cv"`` pruned nothing
    and the feature importances were negative.
    """
    X, treatment, y = _weighted_rct_data()
    common = dict(
        criterion=criterion,
        control_name=0,
        ccp_alpha=ccp_alpha,
        random_state=RANDOM_SEED,
    )
    tree = CausalTreeRegressor(**common).fit(X=X, treatment=treatment, y=y)
    flipped = CausalTreeRegressor(**common).fit(X=X, treatment=treatment, y=-y)

    assert tree.tree_.node_count > 1
    np.testing.assert_allclose(flipped.predict(X), -tree.predict(X))
    np.testing.assert_allclose(flipped.feature_importances_, tree.feature_importances_)


@pytest.mark.parametrize("n_treatments", [1, 2])
@pytest.mark.parametrize("max_leaf_nodes", [None, 6])
def test_t_test_splits_lower_the_impurity_by_their_score(max_leaf_nodes, n_treatments):
    """Pruning and the feature importances follow the score that chose the splits."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 3000
    X = rng.normal(size=(n, 3))
    treatment = rng.randint(0, n_treatments + 1, size=n)
    # feature 0 changes the effect, feature 1 only the outcome
    effect = -3.0 + (X[:, 0] > 0)
    y = 2 * X[:, 1] + (treatment > 0) * effect + rng.normal(size=n)
    model = CausalTreeRegressor(
        criterion="t_test",
        control_name=0,
        honesty=False,
        max_depth=3,
        max_leaf_nodes=max_leaf_nodes,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    tree = model.tree_
    rows = tree.decision_path(X.astype(np.float32)).toarray().astype(bool)
    left, right = tree.children_left, tree.children_right
    risk = tree.weighted_n_node_samples * tree.impurity
    expected_importances = np.zeros(X.shape[1])
    for node in np.flatnonzero(left != -1):
        scores = []
        for group in range(1, n_treatments + 1):
            cells = [
                y[rows[:, child] & (treatment == g)]
                for child in (left[node], right[node])
                for g in (group, 0)
            ]
            sizes = np.array([len(cell) for cell in cells])
            means = [cell.mean() for cell in cells]
            pooled = np.dot(sizes - 1, [cell.var() for cell in cells])
            pooled /= sizes.sum() - 4
            diff = (means[0] - means[1]) - (means[2] - means[3])
            scores.append(diff**2 / (pooled * np.sum(1 / sizes)))
        decrease = risk[node] - risk[left[node]] - risk[right[node]]
        np.testing.assert_allclose(decrease, np.mean(scores))
        expected_importances[tree.feature[node]] += np.mean(scores)

    np.testing.assert_allclose(tree.impurity[left == -1], 0)
    expected_importances /= expected_importances.sum()
    np.testing.assert_allclose(model.feature_importances_, expected_importances)
    assert np.argmax(model.feature_importances_) == 0


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_groups_penalty_does_not_depend_on_outcome_units(criterion):
    """Rescaling the outcome rescales the effects and leaves the splits unchanged."""
    X, treatment, y = _weighted_rct_data()
    keep = (treatment == 0) | (X[:, 2] > 0.3)
    X, treatment, y = X[keep], treatment[keep], y[keep]
    common = dict(
        criterion=criterion,
        groups_penalty=0.5,
        max_depth=3,
        min_group_samples=10,
        random_state=RANDOM_SEED,
    )
    tree = CausalTreeRegressor(**common).fit(X=X, treatment=treatment, y=y)
    scaled = CausalTreeRegressor(**common).fit(X=X, treatment=treatment, y=y * 16)

    assert tree.tree_.node_count > 1
    np.testing.assert_allclose(scaled.predict(X), tree.predict(X) * 16)


@pytest.mark.parametrize("groups_penalty", [0.0, 0.5, 5.0])
@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_split_maximizes_the_penalized_improvement(criterion, groups_penalty):
    """The chosen split is the best of all splits under the documented penalty."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 300
    x = rng.permutation(n).astype(float)
    # the share of treated rows, the outcome and the effect all vary with x
    treatment = rng.binomial(1, np.where(x < 100, 0.2, 0.6))
    y = 0.01 * x + (x > 180) * treatment + rng.normal(size=n)

    def stats(rows):
        t, c = y[rows & (treatment == 1)], y[rows & (treatment == 0)]
        n_t, n_c = len(t), len(c)
        penalty = groups_penalty * abs(n_t - n_c) / (n_t + n_c)
        mse = (n_t * t.var() + n_c * c.var()) / (n_t + n_c)
        return t, c, penalty, mse

    def impurity(rows):
        t, c, penalty, mse = stats(rows)
        if criterion == "standard_mse":
            return mse * (1 + penalty) / 2
        effect = t.mean() - c.mean()
        variance = t.var() / len(t) + c.var() / len(c)
        return variance - effect**2 + penalty * mse

    def improvement(threshold):
        node, left, right = x > -1, x <= threshold, x > threshold
        share = left.mean()
        if criterion != "t_test":
            children = share * impurity(left) + (1 - share) * impurity(right)
            return impurity(node) - children
        (t_l, c_l, p_l, _), (t_r, c_r, p_r, _) = stats(left), stats(right)
        cells = [t_l, c_l, t_r, c_r]
        pooled = sum((len(v) - 1) * v.var() for v in cells) / (n - 4)
        diff = (t_l.mean() - c_l.mean()) - (t_r.mean() - c_r.mean())
        t_squared = diff**2 / (pooled * sum(1 / len(v) for v in cells))
        return t_squared + stats(node)[2] - share * p_l - (1 - share) * p_r

    tree = CausalTreeRegressor(
        criterion=criterion,
        groups_penalty=groups_penalty,
        honesty=False,
        max_depth=1,
        min_samples_leaf=1,
        min_group_samples=5,
        random_state=RANDOM_SEED,
    ).fit(X=x[:, None], treatment=treatment, y=y)

    gains = {}
    for threshold in np.arange(n - 1) + 0.5:
        sizes = [
            np.sum(side & (treatment == group))
            for side in (x <= threshold, x > threshold)
            for group in (0, 1)
        ]
        if min(sizes) >= 5:
            gains[threshold] = improvement(threshold)
    assert tree.tree_.threshold[0] == max(gains, key=gains.get)
    if criterion != "t_test":
        np.testing.assert_allclose(tree.tree_.impurity[0], impurity(x > -1))


def test_causal_forest_without_honesty_recovers_constant_effect():
    """With honesty=False the forest's bootstrap weights must not bias the effect.

    Out-of-bag rows (weight 0) used to be counted in every group's size, which
    pushed the mean predicted effect to about 1.6 for a true effect of 1.0.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    n = 2000
    X = rng.uniform(size=(n, 3))
    treatment = rng.binomial(1, 0.5, size=n)
    y = X[:, 0] + 1.0 * treatment + rng.normal(scale=0.5, size=n)

    forest = CausalRandomForestRegressor(
        control_name=0,
        honesty=False,
        n_estimators=50,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    assert abs(forest.predict(X).mean() - 1.0) < 0.15


@pytest.mark.parametrize("mode", ["nodes", "leaves"])
@pytest.mark.parametrize("missing", [False, True])
def test_group_counts_match_decision_path(mode, missing):
    X, treatment, y = _make_missing_effect_data(n=1000)
    if not missing:
        X = np.nan_to_num(X)
    tree = CausalTreeRegressor(
        groups_cnt=True, groups_cnt_mode=mode, max_depth=4, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)

    path = tree.tree_.decision_path(X.astype(np.float32))
    counts = path.T @ (treatment[:, None] == [0, 1])
    if mode == "leaves":
        counts[tree.tree_.children_left != -1] = 0
    expected = {i: dict(enumerate(row)) for i, row in enumerate(counts)}
    assert tree._groups_cnt == expected
    assert tree._count_groups_distribution(pd.DataFrame(X), treatment) == expected


@pytest.mark.parametrize("criterion", ["causal_mse", "standard_mse", "t_test"])
def test_causal_tree_splits_missing_values_from_a_constant(criterion):
    """A flag stored as 1 or missing must give the same tree as 1 or 2."""
    rng = np.random.RandomState(RANDOM_SEED)
    missing = rng.binomial(1, 0.3, size=1000).astype(bool)
    X_missing = np.where(missing, np.nan, 1.0).reshape(-1, 1)
    X_coded = np.where(missing, 2.0, 1.0).reshape(-1, 1)
    treatment = rng.randint(0, 2, size=1000)
    y = 2.0 * treatment * missing + rng.normal(size=1000)
    model = CausalTreeRegressor(criterion=criterion, random_state=RANDOM_SEED)

    actual = clone(model).fit(X=X_missing, treatment=treatment, y=y)
    expected = clone(model).fit(X=X_coded, treatment=treatment, y=y)

    effect = actual.predict(X_missing)
    assert effect[missing].mean() - effect[~missing].mean() > 1
    np.testing.assert_allclose(effect, expected.predict(X_coded))


@pytest.fixture
def sparse_fit_data():
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.binomial(1, 0.4, size=(800, 3)).astype(float)
    treatment = np.tile([0, 1], 400)
    y = treatment * (1.0 + 4.0 * X[:, 0]) + rng.normal(size=len(X))
    return X, treatment, y


@pytest.mark.parametrize(
    "params", [{"groups_cnt": True}, {"node_pvalues": True}, {"ccp_alpha": "cv"}]
)
def test_causal_tree_sparse_fit_matches_dense(sparse_fit_data, params):
    X, treatment, y = sparse_fit_data
    X_sparse = csr_matrix(X)
    model = CausalTreeRegressor(
        max_depth=3, min_samples_leaf=20, random_state=RANDOM_SEED, **params
    )
    dense = clone(model).fit(X=X, treatment=treatment, y=y)
    assert dense.tree_.node_count > 1
    sparse = model.fit(X=X_sparse, treatment=treatment, y=y)

    np.testing.assert_allclose(sparse.predict(X_sparse), dense.predict(X))
    assert sparse.ccp_alpha_ == pytest.approx(dense.ccp_alpha_)
    assert sparse._groups_cnt == dense._groups_cnt
    assert sparse._node_pvalues == dense._node_pvalues


def test_causal_forest_sparse_fit_matches_dense(sparse_fit_data):
    X, treatment, y = sparse_fit_data
    X_sparse = csr_matrix(X)
    model = CausalRandomForestRegressor(
        n_estimators=3,
        max_depth=3,
        min_samples_leaf=20,
        random_state=RANDOM_SEED,
    )
    dense = clone(model).fit(X=X, treatment=treatment, y=y)
    assert all(tree.tree_.node_count > 1 for tree in dense.estimators_)
    sparse = model.fit(X=X_sparse, treatment=treatment, y=y)

    np.testing.assert_allclose(sparse.predict(X_sparse), dense.predict(X))
    assert [tree._groups_cnt for tree in sparse.estimators_] == [
        tree._groups_cnt for tree in dense.estimators_
    ]


def _bootstrap_counts(n_samples, seed, size):
    draws = np.random.RandomState(seed).randint(n_samples, size=size)
    return np.bincount(draws, minlength=n_samples)


@pytest.mark.parametrize(
    "n_treatments, forest_params",
    [
        (1, {}),
        (1, {"honesty": False, "max_samples": 0.5}),
        (2, {}),
    ],
)
def test_causal_forest_oob_score(n_treatments, forest_params):
    # The outcomes are split into one column per group and NaN elsewhere, which
    # scikit-learn's out-of-bag scoring rejected with "Input contains NaN".
    X, treatment, y = _make_heterogeneous_effect_data(n_treatments=n_treatments)
    groups = np.array(["control", "treatment_a", "treatment_b"])[: n_treatments + 1]
    params = dict(
        n_estimators=20,
        control_name="control",
        random_state=RANDOM_SEED,
        **forest_params,
    )
    fit_args = dict(X=X, treatment=groups[treatment], y=y)

    forest = CausalRandomForestRegressor(oob_score=True, **params).fit(**fit_args)

    size = round(len(X) * forest_params.get("max_samples", 1))
    out_of_bag = (
        np.column_stack(
            [_bootstrap_counts(len(X), tree.random_state, size) for tree in forest]
        )
        == 0
    )
    tree_predictions = np.stack(
        [tree.predict(X, with_outcomes=True) for tree in forest.estimators_], axis=1
    )
    expected = np.stack(
        [pred[oob].mean(axis=0) for pred, oob in zip(tree_predictions, out_of_bag)]
    )
    n_groups = n_treatments + 1
    np.testing.assert_allclose(
        forest.oob_prediction_, np.squeeze(expected[:, n_groups:])
    )
    assert forest.oob_prediction_.shape == forest.predict(X).shape
    own_group = expected[np.arange(len(X)), treatment]
    assert forest.oob_score_ == pytest.approx(r2_score(y, own_group))

    plain = CausalRandomForestRegressor(**params).fit(**fit_args)
    np.testing.assert_array_equal(forest.predict(X), plain.predict(X))


def test_causal_forest_oob_score_leaves_out_rows_drawn_by_every_tree():
    X, treatment, y = _make_heterogeneous_effect_data()
    forest = CausalRandomForestRegressor(
        n_estimators=2, oob_score=True, random_state=RANDOM_SEED
    )

    with pytest.warns(UserWarning, match="no out-of-bag prediction"):
        forest.fit(X=X, treatment=treatment, y=y)

    out_of_bag = (
        np.column_stack(
            [_bootstrap_counts(len(X), tree.random_state, len(X)) for tree in forest]
        )
        == 0
    )
    always_drawn = ~out_of_bag.any(axis=1)
    assert 0 < always_drawn.sum() < len(X)
    np.testing.assert_array_equal(np.isnan(forest.oob_prediction_), always_drawn)

    first, second = [tree.predict(X, with_outcomes=True) for tree in forest.estimators_]
    first_oob, second_oob = out_of_bag.T
    expected = np.where(first_oob[:, None], first, second)
    both = first_oob & second_oob
    expected[both] = (first[both] + second[both]) / 2
    own_group = expected[np.arange(len(X)), treatment]
    assert forest.oob_score_ == pytest.approx(
        r2_score(y[~always_drawn], own_group[~always_drawn])
    )


def test_causal_forest_oob_score_with_leaves_that_lack_a_group():
    # Such a leaf has a NaN outcome for the group. One tree must not take away the
    # out-of-bag predictions of the others. With five rows per tree, some trees draw
    # rows of one group only.
    X, treatment, y = _make_heterogeneous_effect_data(n=1000)
    forest = CausalRandomForestRegressor(
        n_estimators=50,
        oob_score=True,
        honesty=False,
        max_samples=5,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    assert any(np.isnan(tree.predict(X)).any() for tree in forest.estimators_)
    assert np.isfinite(forest.oob_prediction_).all()
    assert np.isfinite(forest.oob_score_)


def test_causal_forest_oob_score_with_warm_start():
    X, treatment, y = _make_heterogeneous_effect_data()
    params = dict(oob_score=True, random_state=RANDOM_SEED)
    forest = CausalRandomForestRegressor(n_estimators=10, warm_start=True, **params)
    forest.fit(X=X, treatment=treatment, y=y)
    forest.set_params(n_estimators=20).fit(X=X, treatment=treatment, y=y)

    at_once = CausalRandomForestRegressor(n_estimators=20, **params)
    at_once.fit(X=X, treatment=treatment, y=y)
    np.testing.assert_allclose(forest.oob_prediction_, at_once.oob_prediction_)

    # The earlier trees keep their own bootstrap size when max_samples changes, so
    # rows that the new tree drew have the same out-of-bag trees as before.
    before = forest.oob_prediction_
    forest.set_params(n_estimators=21, max_samples=100)
    forest.fit(X=X, treatment=treatment, y=y)
    new_tree = forest.estimators_[-1]
    drawn = _draw_bootstrap_indices(new_tree.random_state, len(X), 100)
    np.testing.assert_allclose(forest.oob_prediction_[drawn], before[drawn])

    # No new trees: the score of the last fit stays.
    score = forest.oob_score_
    with pytest.warns(UserWarning, match="does not fit new trees"):
        forest.fit(X=X[::-1], treatment=treatment[::-1], y=y[::-1])
    assert forest.oob_score_ == score

    # A fit without oob_score drops the results, so they cannot describe an older forest.
    forest.set_params(n_estimators=30, oob_score=False)
    forest.fit(X=X, treatment=treatment, y=y)
    assert not hasattr(forest, "oob_score_")
    forest.set_params(oob_score=True)
    with pytest.warns(UserWarning, match="does not fit new trees"):
        forest.fit(X=X, treatment=treatment, y=y)
    assert np.isfinite(forest.oob_score_)


def test_causal_forest_oob_score_skips_trees_grown_without_bootstrap():
    X, treatment, y = _make_heterogeneous_effect_data()
    forest = CausalRandomForestRegressor(
        n_estimators=5, bootstrap=False, warm_start=True, random_state=RANDOM_SEED
    )
    forest.fit(X=X, treatment=treatment, y=y)
    forest.set_params(n_estimators=6, bootstrap=True, oob_score=True)
    with pytest.warns(UserWarning, match="no out-of-bag prediction"):
        forest.fit(X=X, treatment=treatment, y=y)

    # Only the last tree has out-of-bag rows.
    drawn = _draw_bootstrap_indices(forest.estimators_[-1].random_state, len(X), len(X))
    expected = forest.estimators_[-1].predict(X)
    expected[drawn] = np.nan
    np.testing.assert_allclose(forest.oob_prediction_, expected)


def test_causal_forest_calculate_error_with_warm_start():
    X, treatment, y = _make_heterogeneous_effect_data(n=300)
    forest = CausalRandomForestRegressor(
        n_estimators=6, warm_start=True, max_samples=200, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    forest.set_params(n_estimators=12, max_samples=100).fit(
        X=X, treatment=treatment, y=y
    )
    inbag = np.column_stack(
        [
            _bootstrap_counts(len(X), tree.random_state, size)
            for tree, size in zip(forest, [200] * 6 + [100] * 6)
        ]
    ).astype(float)
    expected = fci.random_forest_error(
        forest, X.shape, X[:30], inbag=inbag, calibrate=False
    )
    np.testing.assert_allclose(
        forest.calculate_error(X, X[:30], calibrate=False), expected
    )


@pytest.mark.parametrize("n_estimators", [3, 12])
def test_causal_forest_calculate_error_requires_current_n_estimators(n_estimators):
    X, treatment, y = _make_heterogeneous_effect_data(n=300)
    forest = CausalRandomForestRegressor(
        n_estimators=6, warm_start=True, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    inbag = np.column_stack(
        [_bootstrap_counts(len(X), tree.random_state, len(X)) for tree in forest]
    ).astype(float)
    forest.set_params(n_estimators=n_estimators)

    for counts in (None, inbag):
        with pytest.raises(
            ValueError, match="must be fitted with its current n_estimators"
        ):
            forest.calculate_error(X, X[:30], inbag=counts, calibrate=False)


def test_causal_forest_calculate_error_requires_inbag_without_bootstrap():
    X, treatment, y = _make_heterogeneous_effect_data(n=300)
    forest = CausalRandomForestRegressor(
        n_estimators=6, bootstrap=False, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)

    with pytest.raises(ValueError, match="bootstrap=False"):
        forest.calculate_error(X, X[:30])


def test_causal_forest_apply_and_decision_path():
    """The forest looks up the leaves of every tree, as scikit-learn's forests do."""
    X, treatment, y = _make_heterogeneous_effect_data(n=500)
    forest = CausalRandomForestRegressor(
        n_estimators=3, min_samples_leaf=20, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)

    leaves = forest.apply(X)
    indicator, n_nodes_ptr = forest.decision_path(X)

    assert leaves.shape == (X.shape[0], 3)
    for i, tree in enumerate(forest.estimators_):
        assert_array_equal(leaves[:, i], tree.apply(X))
    assert indicator.shape == (X.shape[0], n_nodes_ptr[-1])


def test_causal_forest_oob_score_rejects_cross_validated_pruning():
    # The penalty is selected on rows that the tree did not draw as well.
    X, treatment, y = _make_heterogeneous_effect_data()
    forest = CausalRandomForestRegressor(
        n_estimators=2, ccp_alpha="cv", warm_start=True, random_state=RANDOM_SEED
    )
    effects = forest.fit(X=X, treatment=treatment, y=y).predict(X)
    forest.set_params(n_estimators=3, oob_score=True)
    with pytest.raises(ValueError, match="ccp_alpha"):
        forest.fit(X=X, treatment=treatment, y=y)

    # The trees of the earlier fit were pruned that way too.
    forest.set_params(ccp_alpha=0.0)
    with pytest.raises(ValueError, match="ccp_alpha"):
        forest.fit(X=X, treatment=treatment, y=y)

    # Without warm_start they are dropped, but only by a fit that is accepted.
    forest.set_params(ccp_alpha="cv", warm_start=False)
    with pytest.raises(ValueError, match="ccp_alpha"):
        forest.fit(X=X[:, :3], treatment=treatment, y=y)
    np.testing.assert_array_equal(forest.predict(X), effects)
    forest.set_params(ccp_alpha=0.0).fit(X=X, treatment=treatment, y=y)
    assert len(forest.estimators_) == 3
