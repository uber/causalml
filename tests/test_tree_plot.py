import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from causalml.inference.tree import (
    CausalRandomForestRegressor,
    CausalTreeRegressor,
    plot_dist_tree_leaves_values,
)


@pytest.fixture
def plot_leaves(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    yield plot_dist_tree_leaves_values
    plt.close("all")


def make_data(groups):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(900, 2))
    group_index = rng.integers(len(groups), size=len(X))
    treatment = np.asarray(groups)[group_index]
    y = group_index * (4 + 0.5 * X[:, 0]) - (group_index != 0) * 3
    y += rng.normal(scale=0.1, size=len(X))
    return dict(X=X, treatment=treatment, y=y)


def test_plot_leaf_effects_multiple_groups(plot_leaves):
    tree = CausalTreeRegressor(
        control_name="control", max_depth=2, min_samples_leaf=50, random_state=42
    ).fit(**make_data(["control", "_a", "b"]))

    plot_leaves(tree)

    ax = plt.gca()
    assert len(ax.containers) == 2
    # The effect is about 1 for _a and about 5 for b.
    for bars, effect in zip(ax.containers, (1, 5)):
        for bar in bars:
            assert bar.get_x() + bar.get_width() / 2 == pytest.approx(effect, abs=1.5)
    legend = ax.get_legend()
    assert [label.get_text() for label in legend.get_texts()] == [
        "Group _a",
        "Group b",
    ]
    assert [handle.get_facecolor() for handle in legend.get_patches()] == [
        bars[0].get_facecolor() for bars in ax.containers
    ]
    assert len(ax.lines) == 2


def test_plot_leaf_effects_single_group(plot_leaves):
    tree = CausalTreeRegressor(max_depth=2, min_samples_leaf=50, random_state=42).fit(
        **make_data([0, 1])
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plot_leaves(tree)

    assert not any(
        issubclass(warning.category, (FutureWarning, UserWarning))
        and "distplot" in str(warning.message)
        for warning in caught
    )
    ax = plt.gca()
    assert ax.get_legend() is None
    assert len(ax.lines) == 1
    assert sum(
        bar.get_height() * bar.get_width() for bar in ax.patches
    ) == pytest.approx(1)


def test_plot_leaf_effects_forest_tree(plot_leaves):
    forest = CausalRandomForestRegressor(
        n_estimators=1, n_jobs=1, min_samples_leaf=50, random_state=42
    ).fit(**make_data([0, 1, 2]))

    plot_leaves(forest.estimators_[0])

    ax = plt.gca()
    assert len(ax.containers) == 2
    assert [label.get_text() for label in ax.get_legend().get_texts()] == [
        "Group 1",
        "Group 2",
    ]
