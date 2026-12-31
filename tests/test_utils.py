import inspect

import numpy as np
import pandas as pd
import pytest

from causalml.inference.meta.utils import get_weighted_variance
from causalml.inference.tree import CausalTreeRegressor
from causalml.inference.tree.utils import (
    cat_continuous,
    cat_group,
    cat_transform,
    cv_fold_index,
    kpi_transform,
    timeit,
)


def test_weighted_variance():
    x = np.array([1, 2, 3, 4, 5])
    sample_weight_equal = np.ones(len(x))

    var_x = get_weighted_variance(x, sample_weight_equal)
    # should get the same variance with equal sample_weight
    assert var_x == x.var()

    x1 = np.array([1, 2, 3, 4, 4, 5, 5])
    sample_weight_equal = np.ones(len(x1))
    sample_weight = [1, 1, 1, 2, 2]
    var_x2 = get_weighted_variance(x, sample_weight)
    var_x1 = get_weighted_variance(x1, sample_weight_equal)

    # should get the same variance by duplicate the observation based on the sample weight
    assert var_x1 == var_x2


def test_timeit_preserves_the_wrapped_signature():
    """``timeit`` must not erase the identity of what it decorates.

    Without ``functools.wraps`` the returned closure reports its own
    ``(*args, **kw)`` signature and the name ``"wrapped"``, which breaks
    anything that introspects the method — ``help()``, Sphinx autodoc, and
    scikit-learn's parameter discovery among them.
    """

    @timeit()
    def example(X, treatment, y, sample_weight=None):
        """Docstring that must survive decoration."""
        return X

    assert example.__name__ == "example"
    assert example.__doc__ == "Docstring that must survive decoration."
    assert list(inspect.signature(example).parameters) == [
        "X",
        "treatment",
        "y",
        "sample_weight",
    ]


def test_timeit_preserves_bootstrap_pool_signature():
    """``CausalTreeRegressor.bootstrap_pool`` is the decorator's only caller."""
    assert CausalTreeRegressor.bootstrap_pool.__name__ == "bootstrap_pool"
    params = list(inspect.signature(CausalTreeRegressor.bootstrap_pool).parameters)
    assert params[:4] == ["self", "X", "treatment", "y"]


def test_timeit_still_returns_the_wrapped_result():
    """Guard the decorator's actual job while changing its metadata handling."""

    @timeit(exclude_kwargs=("secret",))
    def add(a, b, secret=None):
        return a + b

    assert add(2, 3, secret="hidden") == 5


def test_cat_continuous_high_granularity_uses_its_percentiles():
    x = np.arange(1, 101)
    res = cat_continuous(x, granularity="High")

    # 20 cut-offs at p5, p10, ..., p95 and p99 give 21 bins, each labeled with
    # the percentile whose value bounds it
    assert len(set(res)) == 21
    assert res[0] == "<= p5 (%s)" % np.percentile(x, 5)
    assert res[5] == "<= p10 (%s)" % np.percentile(x, 10)
    assert res[50] == "<= p55 (%s)" % np.percentile(x, 55)
    assert res[98] == "<= p99 (%s)" % np.percentile(x, 99)
    # only the values above p99 land in the top bin (it used to take every
    # value above p45, labeled "> p90")
    assert res[99] == "> p99 (%s)" % np.percentile(x, 99)
    assert res.count(res[99]) == 1


@pytest.mark.parametrize("granularity", ["Low", "Medium", "High"])
@pytest.mark.parametrize(
    "x",
    [
        [1.0, np.nan, 4.0, 9.0],
        pd.Series([1, None, 4, pd.NA, 9], index=[8, 3, 8, 2, 6], dtype=object),
        pd.Series([1, pd.NA, 4, 9], dtype="Int64"),
    ],
    ids=["list", "object", "nullable"],
)
def test_cat_continuous_excludes_missing_values(x, granularity):
    missing = np.asarray(pd.isna(x))
    present = x[~missing] if isinstance(x, pd.Series) else [1.0, 4.0, 9.0]

    result = cat_continuous(x, granularity)

    assert isinstance(result, list)
    bins = np.asarray(result, dtype=object)
    assert all(np.isnan(value) for value in bins[missing])
    assert bins[~missing].tolist() == cat_continuous(present, granularity)


@pytest.mark.parametrize("granularity", ["Low", "Medium", "High"])
@pytest.mark.parametrize("x", [[], [np.nan, np.nan]], ids=["empty", "all-missing"])
@pytest.mark.filterwarnings("error")
def test_cat_continuous_without_present_values(x, granularity):
    result = cat_continuous(x, granularity)

    assert isinstance(result, list)
    assert len(result) == len(x)
    assert all(np.isnan(value) for value in result)


def test_kpi_transform_preserves_missing_continuous_values():
    df = pd.DataFrame({"a": [1, np.nan, 4, 9], "b": [9, 4, 2, 1]}, index=[8, 3, 2, 6])

    result = kpi_transform(df, ["a", "b"], ["a_bin", "b_bin"])

    assert result["a_bin"].isna().equals(df["a"].isna())
    assert result["a_bin"].dropna().tolist() == cat_continuous(df["a"].dropna(), "Low")
    assert result["b_bin"].tolist() == cat_continuous(df["b"], "Low")


def test_cv_fold_index_does_not_touch_global_random_state():
    np.random.seed(0)
    expected = np.random.rand(3)

    np.random.seed(0)
    cv_fold_index(n=100, i=0, k=5)
    assert np.array_equal(np.random.rand(3), expected)


def test_cv_fold_index_partitions_samples_and_is_reproducible():
    n, k = 100, 5
    folds = [cv_fold_index(n=n, i=i, k=k) for i in range(k)]

    assert sorted(np.concatenate(folds)) == list(range(n))
    assert np.array_equal(folds[2], cv_fold_index(n=n, i=2, k=k))
    assert not np.array_equal(folds[2], cv_fold_index(n=n, i=2, k=k, random_seed=1))


@pytest.mark.parametrize("as_category", [False, True])
def test_cat_group_keeps_top_categories_and_leaves_input_unchanged(as_category):
    values = ["a"] * 5 + ["b"] * 4 + ["c"] * 3 + ["d"] * 2 + ["e"]
    dfx = pd.DataFrame({"x": pd.Categorical(values) if as_category else values})
    original = dfx.copy()

    grouped = cat_group(dfx, "x", n_group=3)

    assert list(grouped) == ["a"] * 5 + ["b"] * 4 + ["c"] * 3 + ["Other"] * 3
    pd.testing.assert_frame_equal(dfx, original)


def test_cat_group_returns_values_when_within_n_group():
    dfx = pd.DataFrame({"x": ["a", "b", "a", "c"]})

    assert list(cat_group(dfx, "x", n_group=3)) == ["a", "b", "a", "c"]


@pytest.mark.parametrize(
    "index",
    [
        [0, 1, 2, 3],
        # the rows left after filtering or a train/test split
        [10, 11, 12, 13],
        [3, 2, 1, 0],
        # repeated labels, e.g. after concatenating two frames
        [7, 7, 8, 8],
    ],
)
def test_cat_transform_keeps_dummies_on_their_own_rows(index):
    df = pd.DataFrame(
        {"channel": ["web", "app", "web", "app"], "y": [1, 0, 1, 1]}, index=index
    )

    encoded, features = cat_transform(df, "channel", ["channel"])

    assert features == ["channel_app", "channel_web"]
    assert encoded.index.tolist() == index
    assert encoded["channel"].tolist() == ["web", "app", "web", "app"]
    assert encoded["y"].tolist() == [1, 0, 1, 1]
    assert encoded["channel_app"].astype(int).tolist() == [0, 1, 0, 1]
    assert encoded["channel_web"].astype(int).tolist() == [1, 0, 1, 0]
