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
