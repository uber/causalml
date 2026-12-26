"""
Tests for Polars DataFrame/Series support across CausalML meta-learners.

Run with:
    pytest tests/test_polars_support.py -v --noconftest
"""

import pytest
import numpy as np
import pandas as pd

# Skip the entire module if polars is not installed
polars = pytest.importorskip("polars", reason="polars is not installed")
import polars as pl

from sklearn.linear_model import LinearRegression


from sklearn.linear_model import LogisticRegression
from causalml.inference.meta.tlearner import BaseTClassifier
from causalml.inference.meta.slearner import BaseSClassifier
from causalml.inference.meta.xlearner import BaseXClassifier
from causalml.inference.meta.tlearner import BaseTRegressor
from causalml.inference.meta.slearner import BaseSRegressor
from causalml.inference.meta.xlearner import BaseXRegressor
from causalml.inference.meta.rlearner import BaseRRegressor
from causalml.inference.meta.drlearner import (
    BaseDRRegressor,
    BaseDRClassifier,
)
from causalml.inference.meta.utils import convert_pd_to_np, check_p_conditions

from tests.const import RANDOM_SEED

# Fixtures

N = 200
N_FEATURES = 5


@pytest.fixture(scope="module")
def synthetic_data_numpy():
    """Return (X, treatment, y) as NumPy arrays — the baseline."""
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.standard_normal((N, N_FEATURES))
    treatment = rng.choice([0, 1], size=N)
    y = X[:, 0] * treatment + rng.standard_normal(N) * 0.1
    return X, treatment, y


@pytest.fixture(scope="module")
def synthetic_data_pandas(synthetic_data_numpy):
    """Return (X, treatment, y) as pandas objects."""
    X_np, t_np, y_np = synthetic_data_numpy
    X = pd.DataFrame(X_np, columns=[f"f{i}" for i in range(N_FEATURES)])
    treatment = pd.Series(t_np, name="treatment")
    y = pd.Series(y_np, name="outcome")
    return X, treatment, y


@pytest.fixture(scope="module")
def synthetic_data_polars(synthetic_data_numpy):
    """Return (X, treatment, y) as polars objects."""
    X_np, t_np, y_np = synthetic_data_numpy
    X = pl.DataFrame({f"f{i}": X_np[:, i] for i in range(N_FEATURES)})
    treatment = pl.Series("treatment", t_np)
    y = pl.Series("outcome", y_np)
    return X, treatment, y


@pytest.fixture(scope="module")
def synthetic_data_polars_lazy(synthetic_data_polars):
    """Return X as a polars LazyFrame, treatment and y as Series."""
    X, treatment, y = synthetic_data_polars
    return X.lazy(), treatment, y


@pytest.fixture(scope="module")
def synthetic_data_numpy_binary():
    """Return (X, treatment, y) with binary y for classifier tests."""
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.standard_normal((N, N_FEATURES))
    treatment = rng.choice([0, 1], size=N)
    y = rng.choice([0, 1], size=N)
    return X, treatment, y


@pytest.fixture(scope="module")
def synthetic_data_polars_binary(synthetic_data_numpy_binary):
    X_np, t_np, y_np = synthetic_data_numpy_binary
    X = pl.DataFrame({f"f{i}": X_np[:, i] for i in range(N_FEATURES)})
    treatment = pl.Series("treatment", t_np)
    y = pl.Series("outcome", y_np)
    return X, treatment, y


@pytest.fixture(scope="module")
def synthetic_data_polars_lazy_binary(synthetic_data_polars_binary):
    X, treatment, y = synthetic_data_polars_binary
    return X.lazy(), treatment, y


# convert_pd_to_np unit tests


class TestConvertPdToNp:
    def test_numpy_passthrough(self, synthetic_data_numpy):
        X, t, y = synthetic_data_numpy
        X_out, t_out, y_out = convert_pd_to_np(X, t, y)
        np.testing.assert_array_equal(X_out, X)
        np.testing.assert_array_equal(t_out, t)

    def test_pandas_conversion(self, synthetic_data_pandas):
        X, t, y = synthetic_data_pandas
        X_out, t_out, y_out = convert_pd_to_np(X, t, y)
        assert isinstance(X_out, np.ndarray)
        assert isinstance(t_out, np.ndarray)
        assert isinstance(y_out, np.ndarray)

    def test_polars_dataframe_conversion(self, synthetic_data_polars):
        X, t, y = synthetic_data_polars
        X_out, t_out, y_out = convert_pd_to_np(X, t, y)
        assert isinstance(X_out, np.ndarray)
        assert X_out.shape == (N, N_FEATURES)
        assert isinstance(t_out, np.ndarray)
        assert t_out.shape == (N,)
        assert isinstance(y_out, np.ndarray)

    def test_polars_lazyframe_conversion(self, synthetic_data_polars_lazy):
        X_lazy, t, y = synthetic_data_polars_lazy
        X_out = convert_pd_to_np(X_lazy)
        assert isinstance(X_out, np.ndarray)
        assert X_out.shape == (N, N_FEATURES)

    def test_none_passthrough(self):
        result = convert_pd_to_np(None)
        assert result is None

    def test_single_arg(self, synthetic_data_polars):
        X, _, _ = synthetic_data_polars
        X_out = convert_pd_to_np(X)
        assert isinstance(X_out, np.ndarray)

    def test_single_column_polars_df_is_1d(self):
        """A single-column pl.DataFrame should be squeezed to 1-D."""
        s = pl.DataFrame({"a": [1, 2, 3]})
        out = convert_pd_to_np(s)
        assert out.ndim == 1

    def test_multi_column_polars_df_is_2d(self, synthetic_data_polars):
        X, _, _ = synthetic_data_polars
        out = convert_pd_to_np(X)
        assert out.ndim == 2


# check_p_conditions with polars Series


class TestCheckPConditions:
    def test_polars_series_accepted(self):
        t_groups = np.array([1])
        p = pl.Series("p", np.linspace(0.1, 0.9, N))
        # Should not raise
        check_p_conditions(p, t_groups)

    def test_polars_series_out_of_bounds_raises(self):
        t_groups = np.array([1])
        p = pl.Series("p", np.linspace(0.0, 1.0, N))  # includes 0 and 1
        with pytest.raises(AssertionError):
            check_p_conditions(p, t_groups)


# Helper: assert predictions are close between two input formats


def _assert_te_close(te_ref, te_other, atol=1e-5):
    """Treatment-effect arrays from two input formats should be identical."""
    np.testing.assert_allclose(
        te_ref,
        te_other,
        atol=atol,
        err_msg="Treatment effects differ between input formats",
    )


# T-Learner


class TestTLearnerPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseTRegressor(learner=LinearRegression())

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(X=X, treatment=treatment, y=y)
        return self.learner.predict(X)

    def test_polars_matches_numpy(self, synthetic_data_numpy, synthetic_data_polars):
        te_np = self._fit_predict(*synthetic_data_numpy)
        self.learner = BaseTRegressor(learner=LinearRegression())
        te_pl = self._fit_predict(*synthetic_data_polars)
        _assert_te_close(te_np, te_pl)

    def test_polars_matches_pandas(self, synthetic_data_pandas, synthetic_data_polars):
        te_pd = self._fit_predict(*synthetic_data_pandas)
        self.learner = BaseTRegressor(learner=LinearRegression())
        te_pl = self._fit_predict(*synthetic_data_polars)
        _assert_te_close(te_pd, te_pl)

    def test_lazyframe_input(self, synthetic_data_numpy, synthetic_data_polars_lazy):
        te_np = self._fit_predict(*synthetic_data_numpy)
        self.learner = BaseTRegressor(learner=LinearRegression())
        te_pl = self._fit_predict(*synthetic_data_polars_lazy)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars):
        te = self._fit_predict(*synthetic_data_polars)
        assert isinstance(te, np.ndarray)

    @pytest.mark.parametrize(
        "data_fixture",
        [
            "synthetic_data_pandas",
            "synthetic_data_polars",
        ],
    )
    def test_bootstrap_ci_dataframe(self, request, data_fixture):
        X, treatment, y = request.getfixturevalue(data_fixture)

        learner = BaseTRegressor(
            learner=LinearRegression(),
            control_name=0,
        )

        learner.fit(
            X=X,
            treatment=treatment,
            y=y,
            store_bootstraps=True,
            n_bootstraps=5,
            bootstrap_size=100,
            random_state=RANDOM_SEED,
        )

        te, lb, ub = learner.predict(X, return_ci=True)

        assert te.shape == (N, len(learner.t_groups))
        assert lb.shape == te.shape
        assert ub.shape == te.shape
        assert np.all(lb <= ub)

    def test_estimate_ate_polars(self, synthetic_data_polars):
        X, treatment, y = synthetic_data_polars
        ate, lb, ub = self.learner.estimate_ate(X=X, treatment=treatment, y=y)
        assert isinstance(ate, np.ndarray)
        assert lb[0] < ate[0] < ub[0]


# S-Learner


class TestSLearnerPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseSRegressor(learner=LinearRegression())

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(X=X, treatment=treatment, y=y)
        return self.learner.predict(X)

    def test_polars_matches_numpy(self, synthetic_data_numpy, synthetic_data_polars):
        te_np = self._fit_predict(*synthetic_data_numpy)
        self.learner = BaseSRegressor(learner=LinearRegression())
        te_pl = self._fit_predict(*synthetic_data_polars)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars):
        te = self._fit_predict(*synthetic_data_polars)
        assert isinstance(te, np.ndarray)

    def test_estimate_ate_polars(self, synthetic_data_polars):
        X, treatment, y = synthetic_data_polars
        ate, lb, ub = self.learner.estimate_ate(X=X, treatment=treatment, y=y)
        assert isinstance(ate, np.ndarray)
        assert isinstance(lb, np.ndarray)
        assert isinstance(ub, np.ndarray)
        assert lb[0] <= ate[0] <= ub[0]


# X-Learner


class TestXLearnerPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseXRegressor(learner=LinearRegression())

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(X=X, treatment=treatment, y=y)
        return self.learner.predict(X)

    def test_polars_matches_numpy(self, synthetic_data_numpy, synthetic_data_polars):
        te_np = self._fit_predict(*synthetic_data_numpy)
        self.learner = BaseXRegressor(learner=LinearRegression())
        te_pl = self._fit_predict(*synthetic_data_polars)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars):
        te = self._fit_predict(*synthetic_data_polars)
        assert isinstance(te, np.ndarray)


# R-Learner


class TestRLearnerPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        # fixed RANDOM_SEED so KFold splits are identical across both runs
        self.learner = BaseRRegressor(
            learner=LinearRegression(), random_state=RANDOM_SEED
        )

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(X=X, treatment=treatment, y=y)
        return self.learner.predict(X)

    def test_polars_matches_numpy(self, synthetic_data_numpy, synthetic_data_polars):
        # With a fixed RANDOM_SEED the KFold splits are deterministic,
        # so numpy and polars inputs must produce identical results.
        te_np = self._fit_predict(*synthetic_data_numpy)
        self.learner = BaseRRegressor(
            learner=LinearRegression(), random_state=RANDOM_SEED
        )
        te_pl = self._fit_predict(*synthetic_data_polars)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars):
        te = self._fit_predict(*synthetic_data_polars)
        assert isinstance(te, np.ndarray)


# DR-Learner


class TestDRLearnerPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseDRRegressor(learner=LinearRegression())

    def _fit_predict(self, X, treatment, y, seed=None):
        self.learner.fit(X=X, treatment=treatment, y=y, seed=seed)
        return self.learner.predict(X)

    def test_polars_matches_numpy(self, synthetic_data_numpy, synthetic_data_polars):
        # DR-Learner uses KFold with a seed parameter passed to fit(); fix it
        # so both runs use the same splits.
        te_np = self._fit_predict(*synthetic_data_numpy, seed=RANDOM_SEED)
        self.learner = BaseDRRegressor(learner=LinearRegression())
        te_pl = self._fit_predict(*synthetic_data_polars, seed=RANDOM_SEED)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars):
        te = self._fit_predict(*synthetic_data_polars)
        assert isinstance(te, np.ndarray)

    def test_polars_propensity_matches_numpy(
        self, synthetic_data_numpy, synthetic_data_polars
    ):
        """Propensity scores given as a pl.Series are used like a NumPy array."""
        X_np, t_np, y_np = synthetic_data_numpy
        X_pl, t_pl, y_pl = synthetic_data_polars
        p_np = np.random.default_rng(RANDOM_SEED).uniform(0.3, 0.7, size=N)
        p_pl = pl.Series("p", p_np)

        self.learner.fit(X=X_np, treatment=t_np, y=y_np, p=p_np, seed=RANDOM_SEED)
        te_np = self.learner.predict(X_np)
        learner = BaseDRRegressor(learner=LinearRegression())
        learner.fit(X=X_pl, treatment=t_pl, y=y_pl, p=p_pl, seed=RANDOM_SEED)
        _assert_te_close(te_np, learner.predict(X_pl))

        ate_np = self.learner.estimate_ate(
            X=X_np, treatment=t_np, y=y_np, p=p_np, seed=RANDOM_SEED
        )
        ate_pl = learner.estimate_ate(
            X=X_pl, treatment=t_pl, y=y_pl, p=p_pl, seed=RANDOM_SEED
        )
        np.testing.assert_allclose(ate_np, ate_pl, atol=1e-5)

    def test_polars_propensity_multiple_treatments_raises(self, synthetic_data_polars):
        """A single pl.Series of propensity scores cannot cover several groups."""
        X, _, y = synthetic_data_polars
        treatment = pl.Series("treatment", np.arange(N) % 3)
        p = pl.Series("p", np.full(N, 0.5))
        with pytest.raises(AssertionError, match="only 1 unique non-control group"):
            self.learner.fit(X=X, treatment=treatment, y=y, p=p)

    def test_bootstrap_ci_polars_propensity(self, synthetic_data_polars):
        """fit_predict(return_ci=True) resamples a pl.Series of propensity scores."""
        X, treatment, y = synthetic_data_polars
        p = pl.Series("p", np.full(N, 0.5))
        te, te_lower, te_upper = self.learner.fit_predict(
            X=X,
            treatment=treatment,
            y=y,
            p=p,
            return_ci=True,
            n_bootstraps=3,
            bootstrap_size=N,
            seed=RANDOM_SEED,
        )
        assert te.shape == te_lower.shape == te_upper.shape == (N, 1)
        assert np.all(te_lower <= te_upper)


# Edge cases


class TestEdgeCases:
    def test_mixed_inputs_polars_x_numpy_treatment(
        self, synthetic_data_numpy, synthetic_data_polars
    ):
        """X as polars DataFrame, treatment and y as numpy — should work fine."""
        X_pl, _, _ = synthetic_data_polars
        _, t_np, y_np = synthetic_data_numpy
        learner = BaseTRegressor(learner=LinearRegression())
        learner.fit(X=X_pl, treatment=t_np, y=y_np)
        te = learner.predict(X_pl)
        assert isinstance(te, np.ndarray)

    def test_polars_predict_only(self, synthetic_data_numpy, synthetic_data_polars):
        """Fit on numpy, predict on polars — predict must accept polars X."""
        X_np, t_np, y_np = synthetic_data_numpy
        X_pl, _, _ = synthetic_data_polars
        learner = BaseTRegressor(learner=LinearRegression())
        learner.fit(X=X_np, treatment=t_np, y=y_np)
        te = learner.predict(X_pl)
        assert isinstance(te, np.ndarray)
        assert te.shape[0] == N


# T-Learner Classifier


class TestTClassifierPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseTClassifier(learner=LogisticRegression())

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(X=X, treatment=treatment, y=y)
        return self.learner.predict(X)

    def test_polars_matches_numpy(
        self, synthetic_data_numpy_binary, synthetic_data_polars_binary
    ):
        te_np = self._fit_predict(*synthetic_data_numpy_binary)
        self.learner = BaseTClassifier(learner=LogisticRegression())
        te_pl = self._fit_predict(*synthetic_data_polars_binary)
        _assert_te_close(te_np, te_pl)

    def test_lazyframe_input(
        self, synthetic_data_numpy_binary, synthetic_data_polars_lazy_binary
    ):
        te_np = self._fit_predict(*synthetic_data_numpy_binary)
        self.learner = BaseTClassifier(learner=LogisticRegression())
        te_pl = self._fit_predict(*synthetic_data_polars_lazy_binary)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars_binary):
        te = self._fit_predict(*synthetic_data_polars_binary)
        assert isinstance(te, np.ndarray)


# S-Learner Classifier


class TestSClassifierPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseSClassifier(learner=LogisticRegression())

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(X=X, treatment=treatment, y=y)
        return self.learner.predict(X)

    def test_polars_matches_numpy(
        self, synthetic_data_numpy_binary, synthetic_data_polars_binary
    ):
        te_np = self._fit_predict(*synthetic_data_numpy_binary)
        self.learner = BaseSClassifier(learner=LogisticRegression())
        te_pl = self._fit_predict(*synthetic_data_polars_binary)
        _assert_te_close(te_np, te_pl)

    def test_lazyframe_input(
        self, synthetic_data_numpy_binary, synthetic_data_polars_lazy_binary
    ):
        te_np = self._fit_predict(*synthetic_data_numpy_binary)
        self.learner = BaseSClassifier(learner=LogisticRegression())
        te_pl = self._fit_predict(*synthetic_data_polars_lazy_binary)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars_binary):
        te = self._fit_predict(*synthetic_data_polars_binary)
        assert isinstance(te, np.ndarray)


# X-Learner Classifier


class TestXClassifierPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseXClassifier(
            outcome_learner=LogisticRegression(),
            effect_learner=LinearRegression(),
        )

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(X=X, treatment=treatment, y=y)
        return self.learner.predict(X)

    def test_polars_matches_numpy(
        self, synthetic_data_numpy_binary, synthetic_data_polars_binary
    ):
        te_np = self._fit_predict(*synthetic_data_numpy_binary)
        self.learner = BaseXClassifier(
            outcome_learner=LogisticRegression(),
            effect_learner=LinearRegression(),
        )
        te_pl = self._fit_predict(*synthetic_data_polars_binary)
        _assert_te_close(te_np, te_pl)

    def test_lazyframe_input(
        self, synthetic_data_numpy_binary, synthetic_data_polars_lazy_binary
    ):
        te_np = self._fit_predict(*synthetic_data_numpy_binary)
        self.learner = BaseXClassifier(
            outcome_learner=LogisticRegression(),
            effect_learner=LinearRegression(),
        )
        te_pl = self._fit_predict(*synthetic_data_polars_lazy_binary)
        _assert_te_close(te_np, te_pl)

    def test_fit_predict_returns_numpy(self, synthetic_data_polars_binary):
        te = self._fit_predict(*synthetic_data_polars_binary)
        assert isinstance(te, np.ndarray)


class TestDRClassifierPolars:
    @pytest.fixture(autouse=True)
    def _learner(self):
        self.learner = BaseDRClassifier(
            learner=LogisticRegression(),
            treatment_effect_learner=LinearRegression(),
        )

    def _fit_predict(self, X, treatment, y):
        self.learner.fit(
            X=X,
            treatment=treatment,
            y=y,
        )
        return self.learner.predict(X)

    def test_fit_predict_returns_numpy(
        self,
        synthetic_data_polars_binary,
    ):
        te = self._fit_predict(*synthetic_data_polars_binary)

        assert isinstance(te, np.ndarray)
        assert te.shape == (N, len(self.learner.t_groups))
