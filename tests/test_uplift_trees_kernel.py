"""Behavioral tests for the kernel-backed uplift tree and forest (epic #945).

The public ``UpliftTreeClassifier`` / ``UpliftRandomForestClassifier`` are thin
subclasses of ``_KernelUpliftTreeClassifier`` /
``_KernelUpliftRandomForestClassifier`` (the #955 switchover), which grow uplift
trees on the shared ``_tree`` Cython kernel via the ``UpliftClassificationCriterion``.

These are functional checks of the kernel classes: criterion behavior (KL / ED /
Chi / CTS / DDP / IT / CIT / IDDP, including the two-class guards), regularization,
normalization and honesty effects, validation-based pruning, plot compatibility,
serialization / BaseEstimator conformance, and native missing-value (NaN) support.
The data generators use binary features so split behavior is easy to reason about.
"""

import numpy as np
import pandas as pd
import pytest
from joblib import effective_n_jobs, parallel_backend
from numpy.testing import assert_array_almost_equal, assert_array_equal
from scipy.stats import norm
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from causalml.dataset import make_uplift_classification
from causalml.inference.tree import uplift_tree_plot, uplift_tree_string
from causalml.inference.tree._uplift._tree import BaseUpliftDecisionTree
from causalml.inference.tree._uplift.uplifttree import (
    UpliftTreeClassifier,
    _KernelUpliftTreeClassifier,
)
from causalml.inference.tree._uplift.upliftforest import (
    _KernelUpliftRandomForestClassifier,
    UpliftRandomForestClassifier,
)
from causalml.metrics import auuc_score

from .const import RANDOM_SEED, CONTROL_NAME, TREATMENT_NAMES, CONVERSION

KERNEL_UPLIFT_CRITERIA = ["KL", "ED", "Chi"]


def _make_binary_feature_data(
    n_samples=3000, n_features=5, treatment_names=("treatment1",), seed=RANDOM_SEED
):
    """Generate uplift data with binary features and heterogeneous, group-specific lifts."""
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 2, size=(n_samples, n_features)).astype(np.float32)
    groups = [CONTROL_NAME, *treatment_names]
    treatment = np.array(groups)[rng.randint(0, len(groups), size=n_samples)]

    base = 0.3 + 0.1 * X[:, 1] - 0.05 * X[:, 2]
    p = base.copy()
    for i, tr in enumerate(treatment_names):
        feat = min(3 + i, n_features - 1)
        lift = 0.25 * X[:, 0] + 0.1 * X[:, feat]
        p = np.where(treatment == tr, base + lift, p)
    y = (rng.rand(n_samples) < np.clip(p, 0.0, 1.0)).astype(int)
    return X, treatment, y


def test_kernel_uplift_zero_divergence_root_still_splits():
    """A near-zero-ATE root must still split (regression guard).

    The stock kernel builder turns a node into a leaf when its impurity is
    ~0; uplift growth is instead driven by the split gain, so a root with no
    overall treatment/control divergence must still be splittable when a split
    creates divergent children.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    X = rng.randint(0, 2, size=(n, 3)).astype(np.float32)
    treatment = np.where(rng.rand(n) < 0.5, CONTROL_NAME, "treatment1")
    is_t = treatment == "treatment1"
    # Effect flips sign with X[:,0] => overall ATE ~ 0 at the root, strong
    # heterogeneity below it.
    p = 0.4 + np.where(X[:, 0] > 0, 0.2, -0.2) * is_t
    y = (rng.rand(n) < np.clip(p, 0.0, 1.0)).astype(int)

    kern = _KernelUpliftTreeClassifier(
        criterion="ED",
        control_name=CONTROL_NAME,
        max_depth=2,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    kern.fit(X=X, treatment=treatment, y=y)
    assert kern.tree_.node_count > 1  # root actually split


# --- Regularization: min_samples_treatment gate (issue #947) ----------------


def test_kernel_uplift_min_samples_treatment_gates_splits():
    """``min_samples_treatment`` rejects splits whose child groups are too small.

    With the floor set above any achievable per-group child size, no candidate
    split is admissible and the tree collapses to its root; dropping the floor to
    zero (same data / depth / leaf size) lets it grow -- proving the gate, not some
    other stopping rule, is what prevented growth.
    """
    X, treatment, y = _make_binary_feature_data()

    gated = _KernelUpliftTreeClassifier(
        criterion="ED",
        control_name=CONTROL_NAME,
        max_depth=3,
        min_samples_leaf=1,
        min_samples_treatment=X.shape[0],
        n_reg=0,
        random_state=RANDOM_SEED,
    )
    gated.fit(X=X, treatment=treatment, y=y)
    assert gated.tree_.node_count == 1

    ungated = _KernelUpliftTreeClassifier(
        criterion="ED",
        control_name=CONTROL_NAME,
        max_depth=3,
        min_samples_leaf=1,
        min_samples_treatment=0,
        n_reg=0,
        random_state=RANDOM_SEED,
    )
    ungated.fit(X=X, treatment=treatment, y=y)
    assert ungated.tree_.node_count > 1


# --- Two-class / variance criteria: DDP, IT, CIT (issue #949) ----------------
# These contrast a single treatment against control (two-class only) and are
# never normalized. (IDDP is deferred to the honesty issue #950, since legacy
# forces honesty=True for IDDP and the kernel has no honesty pass yet.)
TWO_CLASS_CRITERIA = ["DDP", "IT", "CIT"]


@pytest.mark.parametrize("criterion", TWO_CLASS_CRITERIA)
def test_kernel_uplift_two_class_guard_rejects_multi_treatment(criterion):
    """DDP/IT/CIT must reject more than one treatment group (legacy uplift.pyx)."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=3000,
        n_features=6,
        treatment_names=("treatment1", "treatment2"),
        seed=7,
    )
    kern = _KernelUpliftTreeClassifier(
        criterion=criterion,
        control_name=CONTROL_NAME,
        max_depth=2,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    with pytest.raises(ValueError, match="two-class"):
        kern.fit(X=X, treatment=treatment, y=y)


# --- Honest approach + IDDP (issue #950) -------------------------------------
# Honesty grows the tree on a training split and re-estimates each leaf's
# per-group P(Y=1|T=g) on a held-out estimation split (Athey & Imbens 2016), so
# the honest leaves differ from a plain tree fit on the full data. IDDP forces
# honesty=True at fit.


def test_kernel_uplift_honesty_changes_leaves():
    """Honesty is not a silent no-op: re-estimated leaves differ from the plain tree.

    The honest tree grows on the training half and re-estimates leaves on the
    held-out half, so its leaf probabilities must differ from a non-honest tree
    fit on the full data.
    """
    X, treatment, y = _make_binary_feature_data()
    common = dict(
        criterion="KL",
        control_name=CONTROL_NAME,
        max_depth=3,
        min_samples_leaf=100,
        min_samples_treatment=10,
        n_reg=100,
        estimation_sample_size=0.5,
        random_state=RANDOM_SEED,
    )
    honest = _KernelUpliftTreeClassifier(honesty=True, **common).fit(
        X=X, treatment=treatment, y=y
    )
    plain = _KernelUpliftTreeClassifier(honesty=False, **common).fit(
        X=X, treatment=treatment, y=y
    )
    assert not np.allclose(
        honest.predict_proba_by_group(X), plain.predict_proba_by_group(X)
    )


def test_kernel_uplift_iddp_forces_honesty():
    """IDDP forces the honest approach at fit, without mutating stored honesty."""
    X, treatment, y = _make_binary_feature_data()
    common = dict(
        criterion="IDDP",
        control_name=CONTROL_NAME,
        max_depth=3,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    forced = _KernelUpliftTreeClassifier(honesty=False, **common).fit(
        X=X, treatment=treatment, y=y
    )
    explicit = _KernelUpliftTreeClassifier(honesty=True, **common).fit(
        X=X, treatment=treatment, y=y
    )
    # honesty=False is forced onto the honest path in fit, matching honesty=True,
    # while the constructor keeps the argument verbatim (sklearn clone/get_params).
    assert forced.get_params()["honesty"] is False
    assert_array_almost_equal(
        forced.predict_proba_by_group(X),
        explicit.predict_proba_by_group(X),
        decimal=12,
    )


def test_kernel_uplift_iddp_guard_rejects_multi_treatment():
    """IDDP is two-class only and must reject more than one treatment group."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=3000,
        n_features=6,
        treatment_names=("treatment1", "treatment2"),
        seed=7,
    )
    kern = _KernelUpliftTreeClassifier(
        criterion="IDDP",
        control_name=CONTROL_NAME,
        max_depth=2,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    with pytest.raises(ValueError, match="two-class"):
        kern.fit(X=X, treatment=treatment, y=y)


# ---------------------------------------------------------------------------
# Plot compatibility (issue #953): the kernel tree exposes a legacy-shaped
# `fitted_uplift_tree`, so plot.py's helpers render it unchanged.
# ---------------------------------------------------------------------------


def _assert_plot_node_tree(root, classes_, node_count):
    """Walk the adapter tree, checking the fields plot.py duck-types."""

    def walk(node):
        if node.results is not None:  # leaf
            assert node.col == -1 and node.value is None
            assert node.trueBranch is None and node.falseBranch is None
            assert len(node.results) == len(classes_)
            return 1
        assert node.results is None
        assert isinstance(node.col, int) and isinstance(node.value, float)
        assert node.trueBranch is not None and node.falseBranch is not None
        return 1 + walk(node.trueBranch) + walk(node.falseBranch)

    assert walk(root) == node_count
    for node in (root,):
        for key in ("impurity", "samples", "group_size", "upliftScore", "matchScore"):
            assert key in node.summary
        assert len(node.summary["upliftScore"]) == 2


@pytest.mark.parametrize("honesty", [False, True])
def test_kernel_uplift_tree_visualization(honesty):
    """`uplift_tree_plot(...).create_png()` renders the kernel tree (mirrors the
    legacy `test_uplift_tree_visualization`)."""
    df, x_names = make_uplift_classification(random_seed=RANDOM_SEED)
    df = df[df["treatment_group_key"].isin([CONTROL_NAME, "treatment1"])]

    model = _KernelUpliftTreeClassifier(
        criterion="KL",
        control_name=CONTROL_NAME,
        max_depth=4,
        min_samples_leaf=200,
        min_samples_treatment=50,
        n_reg=100,
        honesty=honesty,
        random_state=RANDOM_SEED,
    )
    model.fit(
        X=df[x_names].values,
        treatment=df["treatment_group_key"].values,
        y=df["conversion"].values,
    )
    root = model.fitted_uplift_tree

    # Renders to a PNG without raising (the legacy smoke assertion).
    png = uplift_tree_plot(root, x_names).create_png()
    assert len(png) > 0
    uplift_tree_string(root, x_names)  # text renderer smoke

    _assert_plot_node_tree(root, model.classes_, model.tree_.node_count)
    # group_size lists every group; root sample count is the fit-split size.
    assert root.summary["group_size"].count(":") == len(model.classes_)
    assert int(root.summary["samples"]) == model.tree_.n_node_samples[0]


def test_kernel_uplift_tree_plot_multi_treatment():
    """The adapter and plot handle more than one treatment group."""
    df, x_names = make_uplift_classification(random_seed=RANDOM_SEED)  # 4 groups

    model = _KernelUpliftTreeClassifier(
        criterion="KL",
        control_name=CONTROL_NAME,
        max_depth=3,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    model.fit(
        X=df[x_names].values,
        treatment=df["treatment_group_key"].values,
        y=df["conversion"].values,
    )
    root = model.fitted_uplift_tree

    assert len(model.classes_) == 4
    _assert_plot_node_tree(root, model.classes_, model.tree_.node_count)
    assert len(uplift_tree_plot(root, x_names).create_png()) > 0


def test_kernel_uplift_tree_fitted_tree_requires_fit():
    """`fitted_uplift_tree` on an unfitted estimator raises, not returns junk."""
    model = _KernelUpliftTreeClassifier(control_name=CONTROL_NAME)
    with pytest.raises(Exception):
        _ = model.fitted_uplift_tree


# --- Validation-based pruning (issue #951) -----------------------------------
# The kernel ``prune`` collapses an internal node whose two children are leaves
# into a leaf when the split does not improve the treatment effect on a held-out
# validation set, cascading upward, then rebuilds a compact tree. Legacy
# ``UpliftTreeClassifier.prune`` is a no-op (its recursion never descends past
# the root), so these are behavioral checks, not legacy bit-parity.
PRUNE_RULES = ["maxAbsDiff", "bestUplift"]


def _make_prune_signal_data(n_samples=4000, n_features=6, seed=RANDOM_SEED):
    """Feature 0 drives a strong, generalizing uplift sign flip; the rest noise.

    A deep tree over-splits on the noise features; only the feature-0 split
    reproduces on an independent validation draw, so pruning should drop the
    noise splits and keep the feature-0 split.
    """
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 2, size=(n_samples, n_features)).astype(np.float32)
    treatment = np.where(rng.rand(n_samples) < 0.5, "treatment1", CONTROL_NAME)
    lift = np.where(X[:, 0] > 0, 0.30, -0.30)
    p = np.where(treatment == "treatment1", 0.4 + lift, 0.4)
    y = (rng.rand(n_samples) < np.clip(p, 0.0, 1.0)).astype(int)
    return X, treatment, y


def _fit_prunable_tree(X, treatment, y, max_depth=4):
    """A deep, unregularized tree that over-splits (so there is something to prune)."""
    kern = _KernelUpliftTreeClassifier(
        criterion="KL",
        control_name=CONTROL_NAME,
        max_depth=max_depth,
        min_samples_leaf=50,
        n_reg=0,
        min_samples_treatment=0,
        normalization=False,
        random_state=RANDOM_SEED,
    )
    kern.fit(X=X, treatment=treatment, y=y)
    return kern


def _reachable_node_ids(tree):
    """Node ids reachable from the root by following children_left/right."""
    left, right = tree.children_left, tree.children_right
    seen, stack = set(), [0]
    while stack:
        node = stack.pop()
        if node == -1 or node in seen:
            continue
        seen.add(node)
        stack.extend((left[node], right[node]))
    return seen


@pytest.mark.parametrize("rule", PRUNE_RULES)
def test_kernel_uplift_prune_reduces_and_stays_compact(rule):
    X, t, y = _make_prune_signal_data(seed=RANDOM_SEED)
    Xv, tv, yv = _make_prune_signal_data(seed=RANDOM_SEED + 1)
    kern = _fit_prunable_tree(X, t, y)
    before = kern.tree_.node_count
    kern.prune(X=Xv, treatment=tv, y=yv, minGain=0.005, rule=rule)
    after = kern.tree_.node_count

    assert after < before  # pruning removed nodes
    # Compact rebuild: every id < node_count is reachable, no orphans.
    assert _reachable_node_ids(kern.tree_) == set(range(after))
    left, right = kern.tree_.children_left, kern.tree_.children_right
    assert ((left == -1) == (right == -1)).all()  # leaf iff no children


@pytest.mark.parametrize("rule", PRUNE_RULES)
def test_kernel_uplift_prune_idempotent(rule):
    X, t, y = _make_prune_signal_data(seed=RANDOM_SEED)
    Xv, tv, yv = _make_prune_signal_data(seed=RANDOM_SEED + 1)
    kern = _fit_prunable_tree(X, t, y)
    kern.prune(X=Xv, treatment=tv, y=yv, minGain=0.005, rule=rule)
    once = kern.tree_.node_count
    proba_once = kern.predict_proba_by_group(X)

    kern.prune(X=Xv, treatment=tv, y=yv, minGain=0.005, rule=rule)
    assert kern.tree_.node_count == once
    assert_array_almost_equal(kern.predict_proba_by_group(X), proba_once, decimal=12)


@pytest.mark.parametrize("rule", PRUNE_RULES)
def test_kernel_uplift_prune_mingain_monotonic(rule):
    X, t, y = _make_prune_signal_data(seed=RANDOM_SEED)
    Xv, tv, yv = _make_prune_signal_data(seed=RANDOM_SEED + 1)
    counts = []
    for min_gain in (0.0, 0.001, 0.01, 0.05, 0.2):
        kern = _fit_prunable_tree(X, t, y)
        kern.prune(X=Xv, treatment=tv, y=yv, minGain=min_gain, rule=rule)
        counts.append(kern.tree_.node_count)
    # Higher minGain prunes at least as aggressively.
    assert all(a >= b for a, b in zip(counts, counts[1:]))


@pytest.mark.parametrize("rule", PRUNE_RULES)
def test_kernel_uplift_prune_keeps_generalizing_split(rule):
    """The one generalizing split survives aggressive pruning; noise is dropped."""
    X, t, y = _make_prune_signal_data(seed=RANDOM_SEED)
    Xv, tv, yv = _make_prune_signal_data(seed=RANDOM_SEED + 1)
    kern = _fit_prunable_tree(X, t, y)
    kern.prune(X=Xv, treatment=tv, y=yv, minGain=0.05, rule=rule)

    # Collapses to the single feature-0 split: root + two leaves.
    assert kern.tree_.node_count == 3
    assert kern.tree_.feature[0] == 0
    # Predictions still recover the feature-0 uplift sign flip.
    uplift = kern.predict(X)[:, 0]
    assert uplift[X[:, 0] == 1].mean() > 0.1
    assert uplift[X[:, 0] == 0].mean() < -0.1


@pytest.mark.parametrize("rule", PRUNE_RULES)
def test_kernel_uplift_prune_predictions_valid(rule):
    X, t, y = _make_prune_signal_data(seed=RANDOM_SEED)
    Xv, tv, yv = _make_prune_signal_data(seed=RANDOM_SEED + 1)
    kern = _fit_prunable_tree(X, t, y)
    kern.prune(X=Xv, treatment=tv, y=yv, minGain=0.01, rule=rule)

    proba = kern.predict_proba_by_group(X)
    assert proba.shape == (X.shape[0], kern.n_outputs_)
    assert np.isfinite(proba).all()
    assert (proba >= 0).all() and (proba <= 1).all()


def test_kernel_uplift_prune_invalid_rule_raises():
    X, t, y = _make_prune_signal_data(seed=RANDOM_SEED)
    kern = _fit_prunable_tree(X, t, y)
    with pytest.raises(ValueError, match="maxAbsDiff"):
        kern.prune(X=X, treatment=t, y=y, rule="bogus")


# ---------------------------------------------------------------------------
# Forest (issue #952): _KernelUpliftRandomForestClassifier bags the kernel tree
# on sklearn's ForestRegressor scaffolding, replacing the legacy joblib forest.
# ---------------------------------------------------------------------------


def test_kernel_uplift_forest_predict_shape_with_sparse_groups():
    """#569: row-bootstrap can miss whole treatment groups; predict stays well-shaped.

    Minority groups with a single sample are excluded from most bootstraps, so
    some trees see a strict subset of the forest's classes (and some collapse to
    control-only and are dropped). ``_align_tree_predict`` must still yield a
    full-width, NaN-free prediction, identically in serial and parallel.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    n = 102
    X = rng.randn(n, 3).astype(np.float32)
    treatment = np.array(
        [CONTROL_NAME] * 100 + [TREATMENT_NAMES[1]] + [TREATMENT_NAMES[2]]
    )
    y = rng.randint(0, 2, n)

    model = _KernelUpliftRandomForestClassifier(
        control_name=CONTROL_NAME,
        n_estimators=10,
        min_samples_leaf=1,
        min_samples_treatment=0,
        max_features=None,
        random_state=RANDOM_SEED,
        n_jobs=2,
    )
    model.fit(X=X, treatment=treatment, y=y)

    # At least one surviving tree missed a group (the condition _align handles).
    assert any(len(t.classes_) < len(model.classes_) for t in model.estimators_)

    preds = model.predict(X)
    assert preds.shape == (n, len(model.classes_) - 1)
    assert not np.any(np.isnan(preds))

    with parallel_backend("loky", n_jobs=2):
        preds_par = model.predict(X)
    assert np.allclose(preds, preds_par)


@pytest.mark.parametrize("backend", ["loky", "threading", "multiprocessing"])
@pytest.mark.parametrize("joblib_prefer", ["threads", "processes"])
def test_kernel_uplift_forest_backend_determinism_and_auuc(
    generate_classification_data, backend, joblib_prefer
):
    """Predictions are backend-invariant and beat random on AUUC.

    Mirrors the legacy 12-case forest test (backends x joblib_prefer); the
    early_stopping axis is dropped because the kernel tree has no validation-set
    early stopping.
    """
    df, x_names = generate_classification_data()
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)

    with parallel_backend(backend):
        model = _KernelUpliftRandomForestClassifier(
            control_name=CONTROL_NAME,
            min_samples_leaf=50,
            random_state=RANDOM_SEED,
            joblib_prefer=joblib_prefer,
        )
        model.fit(
            X=df_train[x_names].values,
            treatment=df_train["treatment_group_key"].values,
            y=df_train[CONVERSION].values,
        )

        predictions = {"single": model.predict(df_test[x_names].values)}
        for name, be in [
            ("loky", "loky"),
            ("threading", "threading"),
            ("mp", "multiprocessing"),
        ]:
            with parallel_backend(be, n_jobs=2):
                predictions[name] = model.predict(df_test[x_names].values)

    values = list(predictions.values())
    assert all(np.array_equal(values[0], rest) for rest in values[1:])

    result = pd.DataFrame(values[0], columns=model.classes_[1:])
    best_treatment = np.where(
        (result < 0).all(axis=1), CONTROL_NAME, result.idxmax(axis=1)
    )
    actual_is_best = np.where(df_test["treatment_group_key"] == best_treatment, 1, 0)
    actual_is_control = np.where(df_test["treatment_group_key"] == CONTROL_NAME, 1, 0)
    synthetic = (actual_is_best == 1) | (actual_is_control == 1)
    synth = result[synthetic]
    auuc_metrics = synth.assign(
        is_treated=1 - actual_is_control[synthetic],
        conversion=df_test.loc[synthetic, CONVERSION].values,
        treatment_effect=df_test.loc[synthetic, "treatment_effect"].values,
        uplift_tree=synth.max(axis=1),
    ).drop(columns=list(model.classes_[1:]))
    auuc = auuc_score(
        auuc_metrics,
        outcome_col=CONVERSION,
        treatment_col="is_treated",
        treatment_effect_col="treatment_effect",
        normalize=True,
    )
    assert auuc["uplift_tree"] > 0.5


@pytest.mark.parametrize("criterion, honesty", [("KL", True), ("IDDP", False)])
def test_kernel_uplift_forest_honest_halves_share_no_row(
    monkeypatch, criterion, honesty
):
    """No row may both grow an honest tree and estimate its leaves (#1173)."""
    X, treatment, y = _make_binary_feature_data(n_samples=1000)
    row_ids = np.arange(len(X))
    X = np.column_stack([X, row_ids])  # the last feature identifies the row
    structure, estimation = [], []
    grow = BaseUpliftDecisionTree.fit
    reestimate = _KernelUpliftTreeClassifier._honest_reestimate

    def record_grow(self, X, y, **kwargs):
        structure.append(X[:, -1])
        return grow(self, X, y, **kwargs)

    def record_reestimate(self, X_est, y_est, **kwargs):
        estimation.append(X_est[:, -1])
        return reestimate(self, X_est, y_est, **kwargs)

    monkeypatch.setattr(BaseUpliftDecisionTree, "fit", record_grow)
    monkeypatch.setattr(
        _KernelUpliftTreeClassifier, "_honest_reestimate", record_reestimate
    )
    params = dict(
        control_name=CONTROL_NAME,
        evaluationFunction=criterion,
        honesty=honesty,
        min_samples_leaf=20,
        random_state=RANDOM_SEED,
    )
    forest = UpliftRandomForestClassifier(n_estimators=5, **params)
    for model in (forest, UpliftTreeClassifier(**params)):
        model.fit(X=X, treatment=treatment, y=y)
        assert model.honesty is honesty  # IDDP does not change it (#1199)

    assert len(structure) == len(estimation) == 6
    for halves in zip(structure, estimation):
        assert np.intersect1d(*halves).size == 0
        np.testing.assert_array_equal(np.sort(np.concatenate(halves)), row_ids)
    assert len({np.sort(rows).tobytes() for rows in estimation}) == 6

    # A shuffle before the split would repeat its permutation, as both use one seed.
    clone(forest.estimators_[0]).fit(X=X, treatment=treatment, y=y)
    np.testing.assert_array_equal(structure[0], structure[6])


def test_kernel_uplift_honest_reestimate_group_without_rows():
    """A group with no estimation rows gets a rate of 0 instead of an error."""
    X, treatment, y = _make_binary_feature_data()
    tree = _KernelUpliftTreeClassifier(
        control_name=CONTROL_NAME, max_depth=2, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    y_2dim = _group_outcome_matrix(tree, treatment, y.astype(np.float64))
    y_2dim[:, 1] = np.nan

    tree._honest_reestimate(X, y_2dim)

    is_leaf = tree.tree_.children_left == -1
    assert (tree.tree_.value[is_leaf, 1, 0] == 0.0).all()
    assert (tree.tree_.value[is_leaf, 0, 0] > 0.0).all()


def _rare_group_data(n=4000, seed=RANDOM_SEED):
    """Data with 2% treated rows, so small honest leaves often have none to estimate."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(size=(n, 5))
    treated = rng.rand(n) < 0.02
    y = (rng.rand(n) < 0.2 + 0.3 * X[:, 0] + 0.2 * treated).astype(int)
    return X, np.where(treated, "treatment1", CONTROL_NAME), y


SMALL_HONEST_LEAVES = dict(
    control_name=CONTROL_NAME,
    honesty=True,
    max_depth=6,
    min_samples_leaf=20,
    min_samples_treatment=1,
    random_state=RANDOM_SEED,
)


@pytest.mark.parametrize(
    "missing, by_weight, n_nodes",
    [("leaf", False, 5), ("leaf", True, 5), ("everywhere", False, 7)],
)
def test_kernel_uplift_prune_unestimated_leaves(missing, by_weight, n_nodes):
    """Only the split above a leaf without treated estimation rows is undone.

    Rows with zero weight do not count. A group without any estimation rows is
    ignored, since pruning cannot provide its rate.
    """
    X, treatment, y = _make_binary_feature_data()
    tree = _KernelUpliftTreeClassifier(
        control_name=CONTROL_NAME, max_depth=2, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    grown, gains = tree.tree_, tree._node_split_gains
    assert grown.node_count == 7  # nodes 5 and 6 are the leaves below node 4

    y_2dim = _group_outcome_matrix(tree, treatment, y.astype(np.float64))
    dropped = treatment != CONTROL_NAME
    if missing == "leaf":
        dropped &= grown.apply(X) == 6
    sample_weight = None
    if by_weight:
        sample_weight = np.where(dropped, 0.0, 1.0)
    else:
        y_2dim[dropped, 1] = np.nan
    tree._prune_unestimated_leaves(X, y_2dim, sample_weight=sample_weight)

    assert tree.tree_.node_count == n_nodes
    np.testing.assert_array_equal(tree.tree_.threshold[:4], grown.threshold[:4])
    np.testing.assert_array_equal(tree._node_split_gains[:4], gains[:4])
    assert (tree.tree_.children_left[4] == -1) == (n_nodes == 5)


@pytest.mark.parametrize("case", ["plain", "sample_weight", "nan", "prune_fraction"])
def test_uplift_tree_honesty_prune_leaves(monkeypatch, case):
    """With the option, every leaf has estimation rows for every group (#1206)."""
    X, treatment, y = _rare_group_data()
    params, sample_weight = dict(SMALL_HONEST_LEAVES), None
    if case == "sample_weight":
        rng = np.random.RandomState(RANDOM_SEED)
        sample_weight = rng.randint(0, 3, size=len(y)).astype(np.float64)
    elif case == "nan":
        X = _inject_nan(X, cols=range(X.shape[1]))
    elif case == "prune_fraction":
        params["prune_fraction"] = 0.3

    estimation = []
    reestimate = _KernelUpliftTreeClassifier._honest_reestimate

    def record_reestimate(self, X_est, y_est, sample_weight=None):
        estimation.append((X_est, y_est, sample_weight))
        return reestimate(self, X_est, y_est, sample_weight=sample_weight)

    monkeypatch.setattr(
        _KernelUpliftTreeClassifier, "_honest_reestimate", record_reestimate
    )

    n_incomplete, n_before_pruning = [], []
    for honesty_prune_leaves in (False, True):
        tree = UpliftTreeClassifier(honesty_prune_leaves=honesty_prune_leaves, **params)
        tree.fit(X=X, treatment=treatment, y=y, sample_weight=sample_weight)
        X_est, y_est, weight = estimation.pop()
        counted = ~np.isnan(y_est)
        if weight is not None:
            counted &= weight[:, None] > 0
        leaf_ids = tree.tree_.apply(X_est)
        leaves = np.flatnonzero(tree.tree_.children_left == -1)
        complete = [counted[leaf_ids == leaf].any(axis=0).all() for leaf in leaves]
        n_incomplete.append(complete.count(False))
        n_before_pruning.append(getattr(tree, "n_nodes_before_pruning_", None))

    if case == "prune_fraction":
        # The validation pruning comes second, so it starts from a smaller tree.
        assert n_before_pruning[1] < n_before_pruning[0]
    else:
        assert n_incomplete[0] > 0
    assert n_incomplete[1] == 0
    # The new leaves hold rates of the estimation rows: estimating again changes nothing.
    value = tree.tree_.value.copy()
    tree._honest_reestimate(X_est, y_est, sample_weight=weight)
    np.testing.assert_array_equal(tree.tree_.value, value)
    assert len(tree._node_group_counts) == tree.tree_.node_count
    assert len(tree._node_split_gains) == tree.tree_.node_count


def test_uplift_tree_honesty_prune_leaves_without_splits():
    """A tree that is a single leaf stays as it is."""
    X, treatment, y = _rare_group_data(n=1000)
    params = dict(SMALL_HONEST_LEAVES, min_samples_leaf=len(y))
    expected = UpliftTreeClassifier(**params).fit(X=X, treatment=treatment, y=y)
    tree = UpliftTreeClassifier(honesty_prune_leaves=True, **params)
    tree.fit(X=X, treatment=treatment, y=y)

    assert tree.tree_.node_count == 1
    np.testing.assert_array_equal(tree.predict(X), expected.predict(X))


def test_uplift_tree_honesty_prune_leaves_refit():
    """A second fit gives the same tree as a new estimator."""
    refitted = UpliftTreeClassifier(honesty_prune_leaves=True, **SMALL_HONEST_LEAVES)
    for n, seed in ((1000, 1), (4000, 2)):
        X, treatment, y = _rare_group_data(n=n, seed=seed)
        refitted.fit(X=X, treatment=treatment, y=y)
    fresh = clone(refitted).fit(X=X, treatment=treatment, y=y)

    np.testing.assert_array_equal(refitted.predict(X), fresh.predict(X))
    np.testing.assert_array_equal(refitted._node_group_counts, fresh._node_group_counts)


def test_uplift_forest_honesty_prune_leaves():
    """Leaves without treated estimation rows no longer pull the rate down (#1206)."""
    X, treatment, y = _rare_group_data()
    y[treatment != CONTROL_NAME] = 1  # every treated row responds
    forest = UpliftRandomForestClassifier(n_estimators=10, **SMALL_HONEST_LEAVES)
    forest.fit(X=X, treatment=treatment, y=y)
    assert forest.predict(X, full_output=True)["treatment1"].min() < 0.9

    forest.set_params(honesty_prune_leaves=True).fit(X=X, treatment=treatment, y=y)
    assert (forest.predict(X, full_output=True)["treatment1"] == 1.0).all()


@pytest.mark.parametrize("cls", [UpliftTreeClassifier, UpliftRandomForestClassifier])
def test_uplift_honesty_prune_leaves_saved_before(cls):
    """Models saved before the option existed can be cloned and refitted with it."""
    X, treatment, y = _rare_group_data(n=1000)
    model = cls(**SMALL_HONEST_LEAVES)
    assert model.honesty_prune_leaves is False
    del model.__dict__["honesty_prune_leaves"]
    if cls is UpliftRandomForestClassifier:
        del model.estimator.__dict__["honesty_prune_leaves"]
        model.estimator_params = tuple(
            name for name in model.estimator_params if name != "honesty_prune_leaves"
        )
    assert clone(model).honesty_prune_leaves is False

    model.set_params(honesty_prune_leaves=True).fit(X=X, treatment=treatment, y=y)
    assert clone(model).honesty_prune_leaves is True
    assert all(t.honesty_prune_leaves for t in getattr(model, "uplift_forest", [model]))


def test_kernel_uplift_forest_full_output():
    """full_output returns the per-group / recommendation / delta frame."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=2000,
        n_features=6,
        treatment_names=("treatment1", "treatment2"),
        seed=RANDOM_SEED,
    )
    model = _KernelUpliftRandomForestClassifier(
        control_name=CONTROL_NAME,
        n_estimators=5,
        max_depth=3,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X=X, treatment=treatment, y=y)

    delta = model.predict(X)
    full = model.predict(X, full_output=True)
    expected_cols = (
        list(model.classes_)
        + ["recommended_treatment"]
        + [f"delta_{g}" for g in model.classes_[1:]]
        + ["max_delta"]
    )
    assert list(full.columns) == expected_cols
    assert full.shape[0] == X.shape[0]
    # The bare-array predict is exactly the delta columns of the full frame.
    assert_array_almost_equal(
        delta, full[[f"delta_{g}" for g in model.classes_[1:]]].values
    )


def test_uplift_forest_delta_independent_of_recommendation_column_name():
    X = np.arange(600).reshape(-1, 1)
    y = np.tile([0, 1, 0, 0], 150)

    def predict_for(label):
        forest = UpliftRandomForestClassifier(
            control_name="control", n_estimators=3, random_state=42
        )
        forest.fit(X, treatment=np.tile(["control", label], 300), y=y)
        return forest.predict(X), forest.predict(X, full_output=True)

    expected, _ = predict_for("test")
    actual, full = predict_for("recommended_treatment")
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(full["delta_recommended_treatment"], expected[:, 0])
    np.testing.assert_allclose(full["max_delta"], expected[:, 0])


def test_kernel_uplift_forest_feature_importances():
    """feature_importances_ averages the trees and is a normalized distribution."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=2000,
        n_features=6,
        treatment_names=("treatment1",),
        seed=RANDOM_SEED,
    )
    model = _KernelUpliftRandomForestClassifier(
        control_name=CONTROL_NAME,
        n_estimators=5,
        max_depth=3,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X=X, treatment=treatment, y=y)
    fi = model.feature_importances_
    assert fi.shape == (X.shape[1],)
    assert np.isclose(fi.sum(), 1.0)
    assert (fi >= 0.0).all()


def test_kernel_uplift_feature_importances_match_manual_gains():
    """The importances are the sample-weighted gains of the splits."""
    X, treatment, y = _make_binary_feature_data(n_samples=3000, seed=RANDOM_SEED)
    est = _KernelUpliftTreeClassifier(
        criterion="ED",
        max_depth=3,
        min_samples_leaf=50,
        min_samples_treatment=0,
        n_reg=0,
        normalization=False,
        random_state=RANDOM_SEED,
    )
    est.fit(X=X, treatment=treatment, y=y)

    tree = est.tree_
    # The Euclidean divergence of each node, from the raw rates (no shrinkage).
    p = tree.value[:, :, 0]
    total_divergence = 2.0 * (p[:, 1] - p[:, 0]) ** 2 * tree.n_node_samples
    expected = np.zeros(X.shape[1])
    for node, (left, right) in enumerate(zip(tree.children_left, tree.children_right)):
        if left != -1:
            expected[tree.feature[node]] += (
                total_divergence[left]
                + total_divergence[right]
                - total_divergence[node]
            )
    assert (expected > 0).sum() > 1
    np.testing.assert_allclose(
        est.feature_importances_, expected / expected.sum(), atol=1e-12
    )


def _make_continuous_feature_data(n_treatments, n_samples=3000):
    """Generate uplift data with continuous features and more controls than treated."""
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(n_samples, 4)).astype(np.float32)
    groups = np.array([CONTROL_NAME, "treatment1", "treatment2"][: n_treatments + 1])
    share = [0.6, 0.4] if n_treatments == 1 else [0.5, 0.3, 0.2]
    arm = rng.choice(n_treatments + 1, size=n_samples, p=share)
    lift = 0.05 + 0.2 * (X[:, 0] > 0.8) + 0.1 * (X[:, 1] < -0.5)
    y = (rng.random(n_samples) < 0.3 + (arm > 0) * lift).astype(int)
    return X, groups[arm], y


@pytest.mark.parametrize("min_samples_treatment", [0, 20])
@pytest.mark.parametrize(
    "criterion, n_treatments",
    [
        (criterion, n)
        for criterion in ("KL", "ED", "Chi", "CTS", "DDP", "IT", "CIT", "IDDP")
        for n in ((1, 2) if criterion in ("KL", "ED", "Chi", "CTS") else (1,))
    ],
)
def test_uplift_tree_does_not_depend_on_the_feature_sign(
    criterion, n_treatments, min_samples_treatment
):
    """Growing on ``-X`` swaps left and right, and changes nothing else."""
    X, treatment, y = _make_continuous_feature_data(n_treatments)
    trees = [
        UpliftTreeClassifier(
            control_name=CONTROL_NAME,
            evaluationFunction=criterion,
            max_depth=4,
            min_samples_leaf=60,
            min_samples_treatment=min_samples_treatment,
            random_state=RANDOM_SEED,
        ).fit(X=sign * X, treatment=treatment, y=y)
        for sign in (1, -1)
    ]
    assert trees[0].tree_.node_count > 3
    np.testing.assert_allclose(trees[1].predict(-X), trees[0].predict(X), atol=1e-12)
    np.testing.assert_allclose(
        trees[1].feature_importances_, trees[0].feature_importances_, atol=1e-9
    )


@pytest.mark.parametrize("criterion", KERNEL_UPLIFT_CRITERIA)
def test_uplift_tree_weighted_split_can_leave_a_group_on_one_side(criterion):
    """Rounding in the weights of a group must not hide a split.

    All rows of the small group are on one side of many candidate splits, so its
    weight there equals its total weight, up to rounding.
    """
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(1000, 3)).astype(np.float32)
        arm = rng.choice(3, size=1000, p=[0.95, 0.04, 0.01])
        treatment = np.array([CONTROL_NAME, "treatment1", "treatment2"])[arm]
        y = (rng.random(1000) < 0.3 + (arm > 0) * 0.2 * (X[:, 0] > 0.5)).astype(int)
        weight = rng.uniform(0.1, 3, size=1000)
        gains = [
            UpliftTreeClassifier(
                control_name=CONTROL_NAME,
                evaluationFunction=criterion,
                max_depth=1,
                min_samples_leaf=5,
                min_samples_treatment=0,
                random_state=RANDOM_SEED,
            )
            .fit(
                X=sign * X,
                treatment=treatment,
                y=y,
                sample_weight=weight,
            )
            ._node_split_gains[0]
            for sign in (1, -1)
        ]
        np.testing.assert_allclose(gains[1], gains[0], rtol=1e-9)


@pytest.mark.parametrize("n_treatments", [1, 2])
def test_uplift_tree_normalized_gains_match_the_formula(n_treatments):
    """Each gain is divided by the factor of Rzepakowski and Jaroszewicz (2012)."""
    X, treatment, y = _make_continuous_feature_data(n_treatments)
    raw_gains, gains = [], []
    est = _KernelUpliftTreeClassifier(
        criterion="ED",
        control_name=CONTROL_NAME,
        max_depth=3,
        min_samples_leaf=60,
        min_samples_treatment=0,
        n_reg=0,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    def entropy(*p):
        return -sum(q * np.log(q) for q in p if q > 0)

    def divergence(rows):
        rate = [y[rows & (treatment == group)].mean() for group in est.classes_]
        return sum(2 * (r - rate[0]) ** 2 for r in rate[1:])

    def kl(a, b):
        return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))

    tree = est.tree_
    reached = tree.decision_path(X).toarray().astype(bool)
    for node in np.flatnonzero(tree.children_left != -1):
        parent = reached[:, node]
        left = reached[:, tree.children_left[node]]
        right = reached[:, tree.children_right[node]]
        raw_gains.append(
            left.sum() / parent.sum() * divergence(left)
            + right.sum() / parent.sum() * divergence(right)
            - divergence(parent)
        )
        # The rows of each group, control first, in the node and in one child.
        n = np.array([(parent & (treatment == g)).sum() for g in est.classes_])
        share = np.array([(left & (treatment == g)).sum() for g in est.classes_]) / n
        treated_share = (share[1:] * n[1:]).sum() / n[1:].sum()
        factor = 0.5 + 0.9 * entropy(n[0] / n.sum(), 1 - n[0] / n.sum()) * kl(
            treated_share, share[0]
        )
        for i, n_group in enumerate(n):
            factor += n_group / n.sum() * entropy(share[i], 1 - share[i])
            if i > 0:
                p_control = n[0] / (n[0] + n_group)
                factor += (
                    0.1 * entropy(p_control, 1 - p_control) * kl(share[i], share[0])
                )
        gains.append(est._node_split_gains[node] * factor)

    assert len(gains) > 2
    np.testing.assert_allclose(gains, raw_gains, rtol=1e-6)


@pytest.mark.parametrize(
    "criterion", ["KL", "ED", "Chi", "CTS", "DDP", "IT", "CIT", "IDDP"]
)
def test_uplift_feature_importances_find_the_effect(criterion):
    """Trees and forests give the feature that drives the effect the top score.

    The importances used to come from the node impurities. That gave negative
    scores in forests, and ignored all splits but the first for some criteria.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    n = 3000
    X = rng.normal(size=(n, 5))
    treatment = np.where(rng.rand(n) < 0.5, CONTROL_NAME, "treatment1")
    # Feature 0 changes the effect; feature 1 only changes the outcome.
    p = 0.2 + 0.1 * (X[:, 1] > 0) + 0.4 * (X[:, 0] > 0) * (treatment != CONTROL_NAME)
    y = (rng.rand(n) < p).astype(int)
    params = dict(
        control_name=CONTROL_NAME,
        evaluationFunction=criterion,
        max_depth=4,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    tree = UpliftTreeClassifier(**params).fit(X=X, treatment=treatment, y=y)
    forest = UpliftRandomForestClassifier(n_estimators=10, **params)
    forest.fit(X=X, treatment=treatment, y=y)

    for model in (tree, forest):
        fi = model.feature_importances_
        assert (fi >= 0.0).all()
        np.testing.assert_allclose(fi.sum(), 1.0)
        assert fi.argmax() == 0
    # Every split counts, not only the one at the root.
    split_features = set(tree.tree_.feature[tree.tree_.children_left != -1])
    assert set(np.flatnonzero(tree.feature_importances_)) == split_features


def test_uplift_feature_importances_after_pruning():
    """Pruning removes the gains of the collapsed splits and keeps the others."""
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(4000, 5))
    treatment = np.where(rng.rand(4000) < 0.5, CONTROL_NAME, "treatment1")
    lift = (0.2 * (X[:, 0] > 0) + 0.2 * (X[:, 1] > 0)) * (treatment != CONTROL_NAME)
    y = (rng.rand(4000) < 0.3 + lift).astype(int)
    tree = UpliftTreeClassifier(
        control_name=CONTROL_NAME, max_depth=6, min_samples_leaf=20
    )
    tree.fit(X=X[:3000], treatment=treatment[:3000], y=y[:3000])

    def gains_by_split():
        t = tree.tree_
        return {
            (t.feature[i], t.threshold[i], t.n_node_samples[i]): gain
            for i, gain in enumerate(tree._node_split_gains)
            if t.children_left[i] != -1
        }

    before = gains_by_split()
    tree.prune(X=X[3000:], treatment=treatment[3000:], y=y[3000:], minGain=0.01)
    after = gains_by_split()

    assert 0 < len(after) < len(before)
    assert after.items() <= before.items()
    assert len(tree._node_split_gains) == tree.tree_.node_count
    np.testing.assert_allclose(tree.feature_importances_.sum(), 1.0)


def test_uplift_feature_importances_without_splits():
    X, treatment, y = _make_binary_feature_data(n_samples=300, seed=RANDOM_SEED)
    tree = UpliftTreeClassifier(control_name=CONTROL_NAME, min_samples_leaf=300)
    tree.fit(X=X, treatment=treatment, y=y)
    np.testing.assert_array_equal(tree.feature_importances_, np.zeros(X.shape[1]))


# ---------------------------------------------------------------------------
# Serialization + BaseEstimator conformance (issue #954)
# ---------------------------------------------------------------------------
# The kernel classes inherit SerializableLearner (save/load) and are sklearn
# BaseEstimators (get_params / clone) via BaseDecisionTree / ForestRegressor.
# Full check_estimator does not apply: fit takes (X, treatment, y), so sklearn's
# fit(X, y)-shaped checks cannot run. These cover the achievable conformance.


def _make_serialization_estimator(kind, **overrides):
    """Construct an unfitted kernel tree or forest with test-friendly defaults."""
    if kind == "tree":
        params = dict(
            criterion="KL",
            control_name=CONTROL_NAME,
            max_depth=3,
            min_samples_leaf=100,
            random_state=RANDOM_SEED,
        )
        params.update(overrides)
        return _KernelUpliftTreeClassifier(**params)
    params = dict(
        control_name=CONTROL_NAME,
        n_estimators=5,
        criterion="KL",
        max_depth=3,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    params.update(overrides)
    return _KernelUpliftRandomForestClassifier(**params, n_jobs=-1)


@pytest.mark.parametrize("kind", ["tree", "forest"])
def test_kernel_uplift_save_load_round_trip(kind, tmp_path):
    """save() then load() restores an estimator with identical predictions."""
    X, treatment, y = _make_binary_feature_data()
    est = _make_serialization_estimator(kind).fit(X=X, treatment=treatment, y=y)
    path = str(tmp_path / f"{kind}.causalml")
    est.save(path)

    loaded = type(est).load(path)
    assert type(loaded) is type(est)
    assert_array_almost_equal(
        np.asarray(loaded.predict(X)), np.asarray(est.predict(X)), decimal=12
    )


@pytest.mark.parametrize("kind", ["tree", "forest"])
def test_kernel_uplift_unfitted_save_raises(kind, tmp_path):
    """Saving before fit is rejected."""
    est = _make_serialization_estimator(kind)
    with pytest.raises(ValueError):
        est.save(str(tmp_path / "unfitted.causalml"))


@pytest.mark.parametrize("kind", ["tree", "forest"])
def test_kernel_uplift_get_params_clone_round_trip(kind):
    """clone() reproduces the constructor params exactly (BaseEstimator)."""
    est = _make_serialization_estimator(kind)
    assert clone(est).get_params() == est.get_params()


def test_kernel_uplift_load_class_mismatch_raises(tmp_path):
    """Loading a saved tree as the forest class is rejected."""
    X, treatment, y = _make_binary_feature_data()
    tree = _make_serialization_estimator("tree").fit(X=X, treatment=treatment, y=y)
    path = str(tmp_path / "tree.causalml")
    tree.save(path)
    with pytest.raises(ValueError):
        _KernelUpliftRandomForestClassifier.load(path)


def test_kernel_uplift_init_stores_args_verbatim():
    """__init__ stores its arguments unchanged (sklearn get_params / clone contract).

    In particular ``criterion="IDDP"`` must not mutate the stored ``honesty`` --
    IDDP forces the honest approach in fit(), not in the constructor (see
    ``test_kernel_uplift_iddp_forces_honesty``).
    """
    args = dict(
        criterion="IDDP",
        control_name="ctrl",
        max_depth=7,
        min_samples_leaf=42,
        min_samples_treatment=3,
        n_reg=5,
        normalization=False,
        honesty=False,
        estimation_sample_size=0.3,
        random_state=123,
    )
    params = _KernelUpliftTreeClassifier(**args).get_params()
    for name, value in args.items():
        assert params[name] == value


@pytest.mark.parametrize("old, new", [("KL", "IDDP"), ("IDDP", "KL"), ("KL", "DDP")])
@pytest.mark.parametrize(
    "uplift_class", [UpliftTreeClassifier, UpliftRandomForestClassifier]
)
def test_uplift_set_params_evaluation_function(uplift_class, old, new):
    """``clone`` and ``fit`` follow ``set_params(evaluationFunction=...)`` (#1199)."""
    X, treatment, y = _make_binary_feature_data()
    params = dict(control_name=CONTROL_NAME, random_state=RANDOM_SEED)

    def fit_predict(model):
        return model.fit(X=X, treatment=treatment, y=y).predict(X)

    pred_new = fit_predict(uplift_class(evaluationFunction=new, **params))
    model = uplift_class(evaluationFunction=old, **params)
    pred_old = fit_predict(model)
    assert not np.array_equal(pred_old, pred_new)

    model.set_params(evaluationFunction=new)
    assert clone(model).get_params() == model.get_params()
    np.testing.assert_array_equal(fit_predict(model), pred_new)

    model.evaluationFunction = old  # a plain assignment works too
    np.testing.assert_array_equal(fit_predict(model), pred_old)


# ---------------------------------------------------------------------------
# Native missing-value (NaN) support (prerequisite for issue #955)
#
# The uplift/causal criterion implements scikit-learn's per-feature missing-value
# accumulation (``init_missing`` / ``sum_missing`` folded into the child chosen by
# ``missing_go_to_left``), which the dense best splitter threads through. These
# tests assert NaNs in X are accepted, routed, and learned -- and that non-NaN
# non-finite values (inf) are still rejected.
# ---------------------------------------------------------------------------


def _inject_nan(X, cols, frac=0.15, seed=RANDOM_SEED):
    """Return a float64 copy of ``X`` with ``frac`` of each of ``cols`` set to NaN."""
    rng = np.random.RandomState(seed)
    Xn = np.asarray(X, dtype=np.float64).copy()
    for c in cols:
        idx = rng.choice(len(Xn), size=int(frac * len(Xn)), replace=False)
        Xn[idx, c] = np.nan
    return Xn


def test_kernel_uplift_reports_missing_value_support():
    """The estimator advertises native NaN support for the dense best splitter."""
    from scipy.sparse import csr_matrix

    est = _KernelUpliftTreeClassifier(criterion="KL")
    X, _, _ = _make_binary_feature_data(n_samples=200, seed=RANDOM_SEED)
    assert est.__sklearn_tags__().input_tags.allow_nan is True
    assert est._support_missing_values(X) is True
    # Sparse input is not covered by the missing-value machinery.
    assert est._support_missing_values(csr_matrix(X)) is False


@pytest.mark.parametrize("criterion", KERNEL_UPLIFT_CRITERIA)
def test_uplift_tree_splits_missing_values_from_a_constant(criterion):
    """A flag stored as 1 or missing must give the same tree as 1 or 2."""
    rng = np.random.RandomState(RANDOM_SEED)
    missing = rng.binomial(1, 0.3, size=2000).astype(bool)
    X_missing = np.where(missing, np.nan, 1.0).reshape(-1, 1)
    X_coded = np.where(missing, 2.0, 1.0).reshape(-1, 1)
    treated = rng.binomial(1, 0.5, size=2000).astype(bool)
    treatment = np.where(treated, "treatment", "control")
    y = rng.binomial(1, 0.2 + 0.5 * (treated & missing))
    model = UpliftTreeClassifier(
        control_name="control", evaluationFunction=criterion, random_state=RANDOM_SEED
    )

    actual = clone(model).fit(X_missing, treatment=treatment, y=y)
    expected = clone(model).fit(X_coded, treatment=treatment, y=y)

    proba = actual.predict(X_missing)
    uplift = proba[:, 1] - proba[:, 0]
    assert uplift[missing].mean() - uplift[~missing].mean() > 0.3
    assert_array_almost_equal(proba, expected.predict(X_coded))


@pytest.mark.parametrize("criterion", KERNEL_UPLIFT_CRITERIA)
def test_kernel_uplift_fit_predict_with_nan(criterion):
    """Fitting and predicting with NaNs in X yields valid probabilities."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=3000, n_features=6, seed=RANDOM_SEED
    )
    Xn = _inject_nan(X, cols=(0, 2, 4), frac=0.15)
    est = _KernelUpliftTreeClassifier(
        criterion=criterion, max_depth=4, min_samples_leaf=100, random_state=RANDOM_SEED
    )
    est.fit(X=Xn, treatment=treatment, y=y)
    proba = est.predict_proba_by_group(Xn)
    assert proba.shape == (len(Xn), 2)
    assert np.isfinite(proba).all()
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    # The NaNs did not prevent the tree from growing.
    assert est.tree_.max_depth >= 1


@pytest.mark.parametrize("rule", ["maxAbsDiff", "bestUplift"])
def test_uplift_tree_prune_with_nan(rule):
    """Pruning accepts NaNs in X, standalone and through ``prune_fraction``."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=3000, n_features=6, seed=RANDOM_SEED
    )
    Xn = _inject_nan(X, cols=(0, 2, 4), frac=0.15)
    params = dict(
        control_name=CONTROL_NAME,
        max_depth=6,
        min_samples_leaf=20,
        random_state=RANDOM_SEED,
    )

    tree = UpliftTreeClassifier(**params)
    tree.fit(X=Xn[:2000], treatment=treatment[:2000], y=y[:2000])
    n_nodes = tree.tree_.node_count
    # The validation rows follow the same path as in predict, NaN or not.
    tree.prune(
        X=Xn[2000:], treatment=treatment[2000:], y=y[2000:], minGain=0.001, rule=rule
    )
    assert 1 < tree.tree_.node_count < n_nodes
    assert np.isfinite(tree.predict(Xn)).all()

    tree = UpliftTreeClassifier(prune_fraction=0.3, prune_rule=rule, **params)
    tree.fit(X=Xn, treatment=treatment, y=y)
    assert tree.tree_.node_count <= tree.n_nodes_before_pruning_
    assert np.isfinite(tree.predict(Xn)).all()


def test_kernel_uplift_all_nan_column_and_row():
    """An entirely-missing feature and an all-NaN prediction row are handled."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=2000, n_features=5, seed=RANDOM_SEED
    )
    Xn = np.asarray(X, dtype=np.float64).copy()
    Xn[:, 2] = np.nan  # a fully-missing feature must not break the fit
    est = _KernelUpliftTreeClassifier(
        criterion="KL", max_depth=3, min_samples_leaf=100, random_state=RANDOM_SEED
    ).fit(X=Xn, treatment=treatment, y=y)
    all_nan = np.full((1, X.shape[1]), np.nan)
    proba = est.predict_proba_by_group(all_nan)
    assert proba.shape == (1, 2)
    assert np.isfinite(proba).all()


def test_uplift_tree_leaf_rates_match_rows_with_nan():
    """Leaf rates come from the rows that ``predict`` sends to the leaf (#1209).

    A row with NaN and one without could be swapped if another feature was searched
    after the split feature. The seed sets that order, so several seeds are tried. The
    data are adapted from scikit-learn's test for the same bug
    (scikit-learn/scikit-learn#32351).
    """
    missing = [[np.nan, 1], [np.nan, 2], [np.nan, 1], [np.nan, 2]]
    observed = [[1, 1], [2, 2], [3, 1], [4, 2]]
    X = np.array((missing + observed) * 2)
    treatment = np.repeat([CONTROL_NAME, "treatment1"], 8)
    # Only treated rows with a missing value respond.
    y = ((treatment == "treatment1") & np.isnan(X[:, 0])).astype(int)

    for seed in range(20):
        tree = UpliftTreeClassifier(
            control_name=CONTROL_NAME,
            evaluationFunction="ED",
            max_depth=1,
            min_samples_leaf=1,
            min_samples_treatment=1,
            n_reg=0,
            random_state=seed,
        ).fit(X=X, treatment=treatment, y=y)
        rates = tree.predict(np.array([[1, 1], [np.nan, 1]]))
        np.testing.assert_array_equal(rates, [[0, 0], [0, 1]])


def test_kernel_uplift_learns_missing_routing():
    """The tree routes NaN to isolate a treatment effect carried by missingness.

    The uplift is concentrated in the rows whose informative feature is missing;
    a missing-aware tree must send those NaN rows to a high-uplift leaf and the
    observed rows to a near-zero-uplift leaf.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    treatment = np.array([CONTROL_NAME, "treatment1"])[rng.randint(0, 2, n)]
    missing = rng.rand(n) < 0.5
    # Informative feature: missing for half the rows, otherwise a varied value so
    # the splitter does not discard it as constant.
    informative = np.where(missing, np.nan, rng.normal(size=n))
    noise = rng.normal(size=n)
    X = np.column_stack([informative, noise]).astype(np.float64)
    is_t = treatment == "treatment1"
    p = np.where(is_t & missing, 0.7, 0.2)  # uplift only where the feature is missing
    y = (rng.rand(n) < p).astype(int)

    est = _KernelUpliftTreeClassifier(
        criterion="KL",
        max_depth=3,
        min_samples_leaf=100,
        min_samples_treatment=10,
        normalization=False,
        n_reg=0,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    uplift_missing = est.predict(np.array([[np.nan, 0.0]]))[0, 0]
    uplift_observed = est.predict(np.array([[0.0, 0.0]]))[0, 0]
    assert uplift_missing > 0.3
    assert uplift_missing - uplift_observed > 0.25


@pytest.mark.parametrize("nan_like", [0, 1])
def test_uplift_tree_group_counts_follow_missing_routing(nan_like):
    """``fit`` and ``fill`` count NaN rows in the leaf ``apply`` returns (#1207)."""
    rng = np.random.RandomState(RANDOM_SEED)
    X = np.tile([0, np.nan, 1], 1000).reshape(-1, 1)
    treatment = rng.choice([CONTROL_NAME, "treatment1"], size=3000)
    # Rows with NaN behave like rows with 0 (NaN goes left) or with 1 (NaN goes right).
    leaves = 1 + np.nan_to_num(X[:, 0], nan=nan_like)
    lift = 0.5 * ((leaves == 1) & (treatment == "treatment1"))
    y = (rng.rand(3000) < 0.2 + lift).astype(int)

    tree = UpliftTreeClassifier(
        control_name=CONTROL_NAME, max_depth=1, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    assert_array_equal(tree.apply(X), leaves)
    assert_array_equal(tree._node_group_counts[1:], pd.crosstab(leaves, treatment))

    tree.fill(X=X[:900], treatment=treatment[:900], y=y[:900])
    counts = pd.crosstab(leaves[:900], treatment[:900])
    assert_array_equal(tree._node_group_counts[1:], counts)


def test_kernel_uplift_rejects_inf():
    """Non-NaN, non-finite values (inf) are still rejected."""
    X, treatment, y = _make_binary_feature_data(n_samples=500, seed=RANDOM_SEED)
    Xinf = np.asarray(X, dtype=np.float64).copy()
    Xinf[0, 0] = np.inf
    est = _KernelUpliftTreeClassifier(criterion="KL", random_state=RANDOM_SEED)
    with pytest.raises(ValueError, match="infinity"):
        est.fit(X=Xinf, treatment=treatment, y=y)


def test_kernel_uplift_forest_with_nan():
    """The forest fits and predicts with NaNs and advertises NaN support."""
    X, treatment, y = _make_binary_feature_data(
        n_samples=3000, n_features=6, seed=RANDOM_SEED
    )
    Xn = _inject_nan(X, cols=(1, 3, 5), frac=0.12)
    model = _KernelUpliftRandomForestClassifier(
        control_name=CONTROL_NAME,
        n_estimators=6,
        max_depth=4,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    assert model.__sklearn_tags__().input_tags.allow_nan is True
    model.fit(X=Xn, treatment=treatment, y=y)
    delta = model.predict(Xn)
    assert delta.shape == (len(Xn), 1)
    assert np.isfinite(delta).all()


def test_uplift_tree_finds_every_feature_with_nan():
    """One row with NaN in every feature is enough to find NaN in all of them (#1211).

    Only the first feature of the row was found. NaN in the last one went through the
    sort, so the split had the threshold NaN and all rows with data got the same rates.
    """
    x = np.repeat([0.0, 1.0], 200)
    treatment = np.tile([CONTROL_NAME, "treatment1"], 200)
    y = ((treatment == "treatment1") & (x == 1)).astype(int)
    X = np.column_stack([np.zeros((400, 3)), x])
    X[-1] = np.nan

    tree = UpliftTreeClassifier(
        control_name=CONTROL_NAME, random_state=RANDOM_SEED
    ).fit(X=X, treatment=treatment, y=y)
    rates = tree.predict(np.array([[0, 0, 0, 0], [0, 0, 0, 1]]))
    assert_array_almost_equal(rates, [[0, 0], [0, 1]])


def test_kernel_uplift_forest_n_jobs_defaults_to_serial():
    """Both forests default to one worker (#991).

    Trees are fitted in parallel and each concurrent fit holds its own working
    set, so peak memory grows with the worker count -- which means the same fit
    needs more memory on a machine with more cores. scikit-learn's forests use
    the same across-trees parallelism and default to serial for this reason.
    """
    assert _KernelUpliftRandomForestClassifier(control_name=CONTROL_NAME).n_jobs is None
    assert (
        UpliftRandomForestClassifier(control_name=CONTROL_NAME).n_jobs is None
    ), "the legacy-shaped subclass must not reintroduce n_jobs=-1"
    assert effective_n_jobs(None) == 1


@pytest.mark.parametrize("n_jobs", [None, 1, 2, -1])
def test_kernel_uplift_forest_predictions_independent_of_n_jobs(n_jobs):
    """n_jobs is a memory/speed knob only -- it must not move the numbers.

    This is what makes the #991 default change safe: raising or lowering
    n_jobs changes peak memory and wall time, never the fitted model.
    """
    X, treatment, y = _make_binary_feature_data(n_samples=2000, n_features=5)
    common = dict(
        control_name=CONTROL_NAME,
        n_estimators=6,
        max_depth=4,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    serial = _KernelUpliftRandomForestClassifier(**common, n_jobs=1)
    serial.fit(X=X, treatment=treatment, y=y)

    other = _KernelUpliftRandomForestClassifier(**common, n_jobs=n_jobs)
    other.fit(X=X, treatment=treatment, y=y)

    assert_array_almost_equal(serial.predict(X), other.predict(X), decimal=12)


# ---------------------------------------------------------------------------
# Fit-time pruning (#1003). `prune_fraction` holds rows out of the fit, grows on
# the rest, and prunes on the holdout with the existing `prune()`.
# ---------------------------------------------------------------------------


def _prune_data(n=3000, seed=RANDOM_SEED):
    df, x_names = make_uplift_classification(
        n_samples=n, treatment_name=["control", "t1"], random_seed=seed
    )
    return (
        df[x_names].values,
        df["treatment_group_key"].values,
        df["conversion"].values,
    )


def test_uplift_tree_prune_fraction_off_by_default():
    """`prune_fraction` defaults to None and leaves the fit untouched."""
    X, treatment, y = _prune_data()
    assert UpliftTreeClassifier(control_name="control").prune_fraction is None

    common = dict(
        control_name="control",
        max_depth=None,
        min_samples_leaf=20,
        random_state=RANDOM_SEED,
    )
    default = UpliftTreeClassifier(**common).fit(X=X, treatment=treatment, y=y)
    explicit = UpliftTreeClassifier(prune_fraction=None, **common).fit(
        X=X, treatment=treatment, y=y
    )
    pruned = UpliftTreeClassifier(prune_fraction=0.3, **common).fit(
        X=X, treatment=treatment, y=y
    )

    assert np.array_equal(default.tree_.value, explicit.tree_.value)
    # Against the tree's own pre-prune size, not against `default`: `default` is
    # grown on all the rows, so a smaller pruned tree could just be the effect of
    # holding rows out rather than of any pruning.
    assert pruned.tree_.node_count < pruned.n_nodes_before_pruning_
    assert not hasattr(default, "n_nodes_before_pruning_")


def test_uplift_tree_prune_fraction_keeps_node_counts_consistent():
    """Pruning renumbers nodes, so `_node_group_counts` is rebuilt to match.

    `_node_group_counts` is indexed by node id (the uplift-score p-value and the
    plot's group_size read it), and `prune()` replaces `tree_` without touching
    it. A stale array is longer than the pruned tree, so it silently returns
    another node's counts rather than raising.
    """
    X, treatment, y = _prune_data()
    model = UpliftTreeClassifier(
        control_name="control",
        max_depth=None,
        min_samples_leaf=20,
        prune_fraction=0.3,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    assert model._node_group_counts.shape[0] == model.tree_.node_count
    assert model._node_group_counts.shape[1] == model.n_outputs_


def test_uplift_tree_prune_fraction_prunes_before_honest_reestimation():
    """Pruning runs before the honest re-estimation, not after.

    Otherwise the estimation rows, which set the node values that `prune` reads,
    would affect which splits are kept. The order is asserted directly because the
    fitted tree keeps no training rows to check the leaf values against.
    """
    X, treatment, y = _prune_data()
    calls = []
    cls = UpliftTreeClassifier
    real_prune, real_reestimate = cls.prune, cls._honest_reestimate

    def spy_prune(self, *a, **k):
        calls.append("prune")
        return real_prune(self, *a, **k)

    def spy_reestimate(self, *a, **k):
        calls.append("reestimate")
        return real_reestimate(self, *a, **k)

    cls.prune, cls._honest_reestimate = spy_prune, spy_reestimate
    try:
        model = cls(
            control_name="control",
            max_depth=None,
            min_samples_leaf=20,
            prune_fraction=0.3,
            honesty=True,
            random_state=RANDOM_SEED,
        ).fit(X=X, treatment=treatment, y=y)
    finally:
        cls.prune, cls._honest_reestimate = real_prune, real_reestimate

    assert calls == ["prune", "reestimate"]
    assert np.isfinite(model.predict(X)).all()


def test_uplift_tree_fit_retains_no_training_rows():
    """A fitted tree holds no copy of the data it was fitted on.

    `UpliftRandomForestClassifier` fits each tree on its own full-size bootstrap
    copy, so an array parked on the estimator is multiplied by `n_estimators`.
    """
    X, treatment, y = _prune_data(n=2000)
    model = UpliftTreeClassifier(
        control_name="control",
        max_depth=None,
        min_samples_leaf=20,
        prune_fraction=0.3,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    big = [
        name
        for name, value in vars(model).items()
        if isinstance(value, np.ndarray) and value.shape[:1] == (X.shape[0],)
    ]
    assert not big, f"fitted estimator retains row-length arrays: {big}"
    assert not hasattr(model, "_prune_holdout")


def test_uplift_tree_standalone_prune_remaps_node_group_counts():
    """`prune()` carries the per-node counts over to the pruned node ids.

    Pruning renumbers nodes, and `_node_group_counts` is indexed by node id. A
    stale array is longer than the pruned tree, so it returns another node's
    counts rather than raising. The remap is checked against a full recomputation
    on the original training rows.
    """
    X, treatment, y = _prune_data()
    train = np.random.RandomState(RANDOM_SEED).rand(len(y)) < 0.7
    model = UpliftTreeClassifier(
        control_name="control",
        max_depth=None,
        min_samples_leaf=20,
        random_state=RANDOM_SEED,
    ).fit(X=X[train], treatment=treatment[train], y=y[train])

    model.prune(X=X[~train], treatment=treatment[~train], y=y[~train])
    assert model._node_group_counts.shape[0] == model.tree_.node_count

    X_enc, y_2dim = model._prepare_data(
        X=X[train], treatment=treatment[train], y=y[train]
    )
    assert_array_almost_equal(
        model._node_group_counts, model._compute_node_group_counts(X_enc, y_2dim)
    )


@pytest.mark.parametrize("criterion", ["KL", "IDDP"])
def test_uplift_tree_standalone_prune_keeps_honest_rates(monkeypatch, criterion):
    """A leaf that `prune()` makes in an honest tree holds the rates of the
    estimation rows, not of the rows that chose the splits."""
    rows = {}
    reestimate = UpliftTreeClassifier._honest_reestimate

    def spy(self, X_est, y_est, sample_weight=None):
        rows.update(X=np.ascontiguousarray(X_est, dtype=np.float32), y=y_est)
        reestimate(self, X_est, y_est, sample_weight=sample_weight)

    monkeypatch.setattr(UpliftTreeClassifier, "_honest_reestimate", spy)
    X, treatment, y = _prune_data()
    train = np.random.RandomState(RANDOM_SEED).rand(len(y)) < 0.7
    model = UpliftTreeClassifier(
        control_name="control",
        max_depth=None,
        min_samples_leaf=20,
        evaluationFunction=criterion,
        honesty=True,
        random_state=RANDOM_SEED,
    ).fit(X=X[train], treatment=treatment[train], y=y[train])
    n_nodes = model.tree_.node_count

    model.prune(X=X[~train], treatment=treatment[~train], y=y[~train])

    assert 1 < model.tree_.node_count < n_nodes
    rates = pd.DataFrame(rows["y"]).groupby(model.tree_.apply(rows["X"])).mean()
    np.testing.assert_allclose(
        model.tree_.value[rates.index, :, 0], rates.fillna(0.0), rtol=1e-6
    )


def test_uplift_tree_fill_updates_internal_nodes():
    """`fill()` shows the uplift of the new rows at the root, too."""
    X, treatment, y = _prune_data()
    new = np.random.RandomState(RANDOM_SEED).rand(len(y)) < 0.5
    model = UpliftTreeClassifier(
        control_name="control", max_depth=2, random_state=RANDOM_SEED
    ).fit(X=X[~new], treatment=treatment[~new], y=y[~new])

    model.fill(X=X[new], treatment=treatment[new], y=y[new])

    rates = pd.Series(y[new]).groupby(treatment[new]).mean()
    uplift = (rates.drop("control") - rates["control"]).max()
    root = model.fitted_uplift_tree
    assert root.trueBranch is not None
    assert root.summary["upliftScore"][0] == pytest.approx(uplift, abs=1e-4)


@pytest.mark.parametrize("estimation_sample_size", [0.2, 0.8])
def test_honest_uplift_tree_p_values_use_the_estimation_rows(estimation_sample_size):
    """The rates of an honest tree and their p-values come from the same rows."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 4000
    X = rng.normal(size=(n, 2))
    treatment = rng.choice([CONTROL_NAME, "treatment1"], size=n)
    y = (rng.rand(n) < 0.3 + 0.1 * (treatment != CONTROL_NAME)).astype(int)

    tree = UpliftTreeClassifier(
        control_name=CONTROL_NAME,
        honesty=True,
        estimation_sample_size=estimation_sample_size,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)

    def assert_p_values(X, treatment, y):
        path = tree.tree_.decision_path(X.astype(np.float32)).toarray() > 0

        def check(node, node_id):
            in_node = path[:, node_id]
            control = y[in_node & (treatment == CONTROL_NAME)]
            treated = y[in_node & (treatment != CONTROL_NAME)]
            variance = control.var() / len(control) + treated.var() / len(treated)
            z = (treated.mean() - control.mean()) / np.sqrt(variance)
            p_value = 2 * norm.sf(abs(z))
            assert node.summary["upliftScore"][1] == pytest.approx(p_value, rel=1e-3)
            if node.trueBranch is not None:
                check(node.falseBranch, tree.tree_.children_left[node_id])
                check(node.trueBranch, tree.tree_.children_right[node_id])

        check(tree.fitted_uplift_tree, 0)

    assert tree.tree_.node_count > 1
    stratify = np.stack([treatment != CONTROL_NAME, y], axis=1).astype(int)
    split = train_test_split(
        X,
        treatment,
        y,
        stratify=stratify,
        test_size=estimation_sample_size,
        random_state=RANDOM_SEED,
    )
    assert_p_values(*split[1::2])

    # The p-values follow the nodes when the tree is pruned, and new rows after fill().
    n_nodes = tree.tree_.node_count
    tree.prune(X=X[:500], treatment=treatment[:500], y=y[:500], minGain=1)
    assert tree.tree_.node_count < n_nodes
    assert_p_values(*split[1::2])
    tree.fill(X=X[:900], treatment=treatment[:900], y=y[:900])
    assert_p_values(X[:900], treatment[:900], y[:900])


def test_uplift_forest_trees_can_be_filled():
    """`fill()` works for a tree of a forest, as for a single tree."""
    X, treatment, y = _prune_data()
    new = np.random.RandomState(RANDOM_SEED).rand(len(y)) < 0.5
    forest = UpliftRandomForestClassifier(
        control_name="control", n_estimators=2, random_state=RANDOM_SEED
    ).fit(X=X[~new], treatment=treatment[~new], y=y[~new])
    tree = forest.uplift_forest[0]

    tree.fill(X=X[new], treatment=treatment[new], y=y[new])

    rates = pd.Series(y[new]).groupby(treatment[new]).mean()
    uplift = (rates.drop("control") - rates["control"]).max()
    root = tree.fitted_uplift_tree
    assert root.trueBranch is not None
    assert root.summary["upliftScore"][0] == pytest.approx(uplift, abs=1e-4)


def test_uplift_tree_prune_fraction_refit():
    """A second fit works and gives the same tree as a new estimator."""
    datasets = [
        _make_binary_feature_data(n_samples=n, n_features=8, seed=seed)
        for n, seed in ((1000, 1), (4000, 2))
    ]
    params = dict(
        control_name=CONTROL_NAME,
        max_depth=6,
        min_samples_leaf=20,
        prune_fraction=0.3,
        random_state=RANDOM_SEED,
    )
    refitted = UpliftTreeClassifier(**params)
    for X, treatment, y in datasets:
        refitted.fit(X=X, treatment=treatment, y=y)
    X, treatment, y = datasets[-1]
    fresh = UpliftTreeClassifier(**params).fit(X=X, treatment=treatment, y=y)

    np.testing.assert_array_equal(refitted.predict(X), fresh.predict(X))
    np.testing.assert_array_equal(refitted._node_group_counts, fresh._node_group_counts)


def test_uplift_tree_prune_fraction_survives_clone():
    """The three pruning parameters round-trip through `get_params`."""
    cloned = clone(
        UpliftTreeClassifier(
            control_name="control",
            prune_fraction=0.3,
            min_gain=0.01,
            prune_rule="bestUplift",
        )
    )
    assert cloned.get_params()["prune_fraction"] == 0.3
    assert cloned.get_params()["min_gain"] == 0.01
    assert cloned.get_params()["prune_rule"] == "bestUplift"


@pytest.mark.parametrize("missing", [np.nan, None])
@pytest.mark.parametrize(
    "model_class", [UpliftTreeClassifier, UpliftRandomForestClassifier]
)
def test_uplift_models_reject_missing_treatment(model_class, missing):
    X, treatment, y = _make_binary_feature_data(n_samples=1000)
    treatment = (treatment != CONTROL_NAME).astype(int).astype(object)
    treatment[0] = missing

    with pytest.raises(ValueError, match="missing values"):
        model_class(control_name=0).fit(X, treatment=treatment, y=y)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, -0.5, "abc", np.nan])
def test_uplift_tree_fit_rejects_invalid_prune_fraction(bad):
    """`fit` names the offending parameter instead of `train_test_split`'s.

    `0.0` is the case worth catching: `fit` branched on truthiness before, so it
    read as off and pruning was skipped without a word. The others already raised,
    but from `train_test_split` and against `test_size`.
    """
    X, treatment, y = _prune_data(n=300)
    model = UpliftTreeClassifier(
        control_name="control", max_depth=3, min_samples_leaf=10, prune_fraction=bad
    )

    with pytest.raises(ValueError, match="prune_fraction"):
        model.fit(X=X, treatment=treatment, y=y)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, -0.5, "abc", np.nan])
def test_uplift_tree_fit_rejects_invalid_estimation_sample_size(bad):
    """The honest fraction gets the same check as the pruning one."""
    X, treatment, y = _prune_data(n=300)
    model = UpliftTreeClassifier(
        control_name="control",
        max_depth=3,
        min_samples_leaf=10,
        honesty=True,
        estimation_sample_size=bad,
    )

    with pytest.raises(ValueError, match="estimation_sample_size"):
        model.fit(X=X, treatment=treatment, y=y)


def test_uplift_tree_validation_does_not_raise_in_init():
    """Validation belongs to `fit`: `__init__` stores its arguments verbatim.

    sklearn's contract is that a constructor only assigns parameters, which is what
    `get_params` / `clone` round-trip on. Raising here would break both.
    """
    model = UpliftTreeClassifier(control_name="control", prune_fraction=0.0)

    assert model.get_params()["prune_fraction"] == 0.0
    assert clone(model).get_params()["prune_fraction"] == 0.0


def test_uplift_tree_fit_accepts_the_valid_fractions():
    """`None` (off) and an in-range fraction both fit."""
    X, treatment, y = _prune_data(n=300)
    common = dict(control_name="control", max_depth=3, min_samples_leaf=10)

    UpliftTreeClassifier(**common, prune_fraction=None).fit(
        X=X, treatment=treatment, y=y
    )
    UpliftTreeClassifier(**common, prune_fraction=0.3, honesty=True).fit(
        X=X, treatment=treatment, y=y
    )


def _group_outcome_matrix(tree, treatment, y):
    """(samples x groups) outcomes, NaN outside each row's own group (as ``fill``)."""
    y_2dim = np.full((y.shape[0], tree.n_outputs_), np.nan)
    for group, group_index in tree._group2index.items():
        y_2dim[:, group_index] = np.where(treatment == group, y, np.nan)
    return y_2dim


@pytest.mark.parametrize("criterion", KERNEL_UPLIFT_CRITERIA)
def test_kernel_uplift_root_value_is_weighted_rate(criterion):
    """The root's per-group P(Y=1|T=g) is sum(w*y) / sum(w).

    The group counts used to grow by 1 per row while the outcome sums grew by
    ``w * y``, so uniform weights of 2 doubled every rate (to above 1).
    """
    X, treatment, y = _make_binary_feature_data(
        treatment_names=("treatment1", "treatment2")
    )
    sample_weight = np.random.RandomState(0).uniform(0.2, 5.0, size=y.shape[0])
    tree = _KernelUpliftTreeClassifier(
        criterion=criterion,
        control_name=CONTROL_NAME,
        max_depth=2,
        honesty=False,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y, sample_weight=sample_weight)

    expected = np.zeros(tree.n_outputs_)
    for group, group_index in tree._group2index.items():
        mask = treatment == group
        expected[group_index] = np.average(y[mask], weights=sample_weight[mask])
    np.testing.assert_allclose(tree.tree_.value[0].ravel(), expected)


@pytest.mark.parametrize("criterion", KERNEL_UPLIFT_CRITERIA)
def test_kernel_uplift_integer_weights_match_repeated_rows(criterion):
    """Integer sample weights grow the same uplift tree as repeating the rows."""
    X, treatment, y = _make_binary_feature_data(n_samples=1500)
    repeats = np.random.RandomState(0).randint(1, 4, size=y.shape[0])
    rows = np.repeat(np.arange(y.shape[0]), repeats)
    common = dict(
        criterion=criterion,
        control_name=CONTROL_NAME,
        max_depth=3,
        min_samples_leaf=1,
        min_samples_treatment=0,
        n_reg=100,
        honesty=False,
        random_state=RANDOM_SEED,
    )
    weighted = _KernelUpliftTreeClassifier(**common).fit(
        X=X, treatment=treatment, y=y, sample_weight=repeats.astype(float)
    )
    repeated = _KernelUpliftTreeClassifier(**common).fit(
        X=X[rows], treatment=treatment[rows], y=y[rows]
    )

    np.testing.assert_allclose(
        weighted.predict_proba_by_group(X), repeated.predict_proba_by_group(X)
    )


def test_kernel_uplift_honest_reestimate_uses_sample_weight():
    """Honest leaf rates are weighted means over the estimation rows."""
    X, treatment, y = _make_binary_feature_data()
    tree = _KernelUpliftTreeClassifier(
        criterion="KL",
        control_name=CONTROL_NAME,
        max_depth=2,
        honesty=False,
        random_state=RANDOM_SEED,
    ).fit(X=X, treatment=treatment, y=y)
    sample_weight = np.where(y == 1, 4.0, 1.0)
    y_2dim = _group_outcome_matrix(tree, treatment, y.astype(np.float64))

    tree._honest_reestimate(X, y_2dim, sample_weight=sample_weight)

    leaf_ids = tree.tree_.apply(np.ascontiguousarray(X, dtype=np.float32))
    for leaf in np.unique(leaf_ids):
        for group, group_index in tree._group2index.items():
            mask = (leaf_ids == leaf) & (treatment == group)
            if mask.any():
                expected = np.average(y[mask], weights=sample_weight[mask])
                assert tree.tree_.value[leaf, group_index, 0] == pytest.approx(expected)


@pytest.mark.parametrize("rows", [slice(None), slice(2000)], ids=["all", "subset"])
def test_kernel_uplift_forest_ignores_the_sample_weight_index(rows):
    """Weights from a shuffled or filtered DataFrame stay with their own rows."""
    rng = np.random.RandomState(RANDOM_SEED)
    df = pd.DataFrame({"x": rng.randn(3000), "w": rng.choice(["control", "t"], 3000)})
    df["y"] = (rng.rand(3000) < 0.3 + 0.3 * (df["w"] == "t") * (df["x"] > 0)) * 1
    df["weight"] = np.where(df["x"] > 0, 5.0, 0.1)
    df = df.sample(frac=1, random_state=RANDOM_SEED).iloc[rows]

    preds = [
        UpliftRandomForestClassifier(
            control_name="control", n_estimators=3, random_state=RANDOM_SEED
        )
        .fit(X=df[["x"]], treatment=df["w"], y=df["y"], sample_weight=weight)
        .predict(df[["x"]])
        for weight in (df["weight"], df["weight"].values)
    ]

    np.testing.assert_allclose(preds[0], preds[1])


@pytest.mark.parametrize("container", [list, np.array, pd.Index])
def test_uplift_tree_plot_and_string_accept_feature_name_containers(container, capsys):
    X, treatment, y = _make_binary_feature_data(n_samples=1000)
    model = UpliftTreeClassifier(control_name=CONTROL_NAME, random_state=RANDOM_SEED)
    model.fit(X, treatment=treatment, y=y)
    tree = model.fitted_uplift_tree
    names = [f"feature_{i}" for i in range(X.shape[1])]
    expected = f"{names[tree.col]} >= {tree.value}"

    uplift_tree_string(tree, container(names))
    assert capsys.readouterr().out.startswith(f"{expected}?")
    dot = uplift_tree_plot(tree, container(names)).to_string()
    assert f"0 [label=<{expected.replace('>=', '&ge;')}<br/>" in dot


def test_uplift_tree_plot_escapes_names():
    """Names holding HTML characters used to break the graph's labels, those
    ``cat_transform`` gives a binned feature (``age_<= p10 (26.99)``) included."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = 2000
    X = rng.integers(0, 2, size=(n, 1)).astype(float)
    treatment = rng.choice(["control", "R&D <b>"], size=n)
    y = rng.binomial(1, 0.2 + 0.5 * X[:, 0] * (treatment != "control"))
    model = UpliftTreeClassifier(control_name="control", random_state=RANDOM_SEED)
    model.fit(X, treatment=treatment, y=y)

    dot = uplift_tree_plot(model.fitted_uplift_tree, ["age_<= p10"]).to_string()

    assert "age_&lt;= p10 &ge; 0.5" in dot
    # In the group sizes of all three nodes and the means of the two leaves.
    assert dot.count("R&amp;D &lt;b&gt;:") == 5


@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"honesty": True},
        {"honesty": True, "honesty_prune_leaves": True},
        {"prune_fraction": 0.3},
    ],
)
def test_uplift_tree_sparse_matches_dense(params, sparse_format):
    from scipy.sparse import csr_matrix

    X, treatment, y = _make_binary_feature_data(n_samples=2000)
    X_sparse = csr_matrix(X).asformat(sparse_format)
    model = UpliftTreeClassifier(
        control_name=CONTROL_NAME, random_state=RANDOM_SEED, **params
    )
    dense = clone(model).fit(X, treatment=treatment, y=y)
    assert dense.tree_.node_count > 1
    sparse = clone(model).fit(X_sparse, treatment=treatment, y=y)

    assert_array_almost_equal(sparse.predict(X_sparse), dense.predict(X))
    assert_array_equal(sparse._node_group_counts, dense._node_group_counts)

    for method in ("fill", "prune"):
        new_data = dict(treatment=treatment[:500], y=y[:500])
        getattr(dense, method)(X[:500], **new_data)
        getattr(sparse, method)(X_sparse[:500], **new_data)
        assert sparse.tree_.node_count == dense.tree_.node_count
        assert_array_almost_equal(sparse.predict(X_sparse), dense.predict(X))


@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
@pytest.mark.parametrize("honesty", [False, True])
def test_uplift_forest_sparse_matches_dense(honesty, sparse_format):
    from scipy.sparse import csr_matrix

    X, treatment, y = _make_binary_feature_data(n_samples=2000)
    X_sparse = csr_matrix(X).asformat(sparse_format)
    model = UpliftRandomForestClassifier(
        control_name=CONTROL_NAME,
        n_estimators=3,
        honesty=honesty,
        random_state=RANDOM_SEED,
    )
    dense = clone(model).fit(X, treatment=treatment, y=y)
    assert all(tree.tree_.node_count > 1 for tree in dense.estimators_)
    sparse = clone(model).fit(X_sparse, treatment=treatment, y=y)

    assert_array_almost_equal(sparse.predict(X_sparse), dense.predict(X))


@pytest.mark.parametrize("field", ["treatment", "y", "sample_weight"])
def test_uplift_forest_checks_lengths_before_sampling(field):
    X, treatment, y = _make_binary_feature_data(n_samples=1000)
    inputs = dict(treatment=treatment, y=y, sample_weight=np.ones(len(X)))
    inputs[field] = np.append(inputs[field], inputs[field][0])
    forest = UpliftRandomForestClassifier(
        control_name=CONTROL_NAME, n_estimators=1, random_state=RANDOM_SEED
    )

    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        forest.fit(X, **inputs)


def test_kernel_uplift_tree_summary_keeps_small_p_values():
    rng = np.random.default_rng(RANDOM_SEED)
    treatment = rng.choice(["control", "treatment1"], size=400)
    y = rng.binomial(1, np.where(treatment == "control", 0.1, 0.9))
    tree = UpliftTreeClassifier(control_name="control", max_depth=1)
    tree.fit(rng.normal(size=(400, 2)), treatment=treatment, y=y)
    p_value = tree.fitted_uplift_tree.summary["upliftScore"][1]
    assert 0 < p_value < 1e-20


def test_kernel_uplift_forest_apply_and_decision_path():
    """The forest looks up the leaves of every tree, as scikit-learn's forests do."""
    X, treatment, y = _make_binary_feature_data(n_samples=1000)
    forest = UpliftRandomForestClassifier(
        control_name=CONTROL_NAME,
        n_estimators=3,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    ).fit(X, treatment=treatment, y=y)

    leaves = forest.apply(X)
    indicator, n_nodes_ptr = forest.decision_path(X)

    assert leaves.shape == (X.shape[0], 3)
    for i, tree in enumerate(forest.estimators_):
        assert_array_equal(leaves[:, i], tree.apply(X))
    assert indicator.shape == (X.shape[0], n_nodes_ptr[-1])
