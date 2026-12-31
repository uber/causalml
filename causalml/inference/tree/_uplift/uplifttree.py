"""Kernel-backed uplift tree classifier.

Hosts the private ``_KernelUpliftTreeClassifier`` (grown on the shared ``_tree``
Cython kernel) and the public :class:`UpliftTreeClassifier`, a thin
backward-compatible subclass of it (issue #955 switchover). The kernel-backed
KL / ED / Chi / CTS / DDP / IT / CIT / IDDP criteria support the Rzepakowski
``n_reg`` / ``min_samples_treatment`` regularization, ``normalization``, the
honest approach (held-out leaf re-estimation, Athey & Imbens 2016), and
validation-based pruning; the two-class criteria (DDP/IT/CIT/IDDP) reject
multi-treatment input and IDDP forces honesty on. A legacy-shaped
``fitted_uplift_tree`` lets ``plot.py`` render the tree unchanged (issue #953).
"""

import warnings
from typing import Union

import numpy as np
from numpy import float32 as DTYPE
from scipy.sparse import issparse
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted

from causalml.inference.meta.utils import check_treatment_vector
from causalml.inference.serialization import SerializableLearner

from ._tree import BaseUpliftDecisionTree
from .._tree._tree import Tree, build_pruned_tree_from_mask
from ..utils import _check_fraction


def _as_lookup_input(X):
    """``X`` as the kernel needs it to look up the nodes of a row: dense or CSR."""
    if issparse(X):
        # The tree is grown on CSC.
        return X.tocsr().astype(DTYPE, copy=False)
    return np.ascontiguousarray(X, dtype=DTYPE)


class _UpliftTreeNode:
    """A minimal ``DecisionTree``-shaped node for ``plot.py``.

    ``plot.py``'s ``uplift_tree_string`` / ``uplift_tree_plot`` duck-type the
    legacy pure-Python ``DecisionTree`` node. This exposes exactly the fields
    they read (``classes_``, ``col``, ``value``, ``trueBranch``, ``falseBranch``,
    ``results``, ``summary``) so the plot helpers work unchanged against the
    kernel tree; it does not depend on the legacy node (which is removed at the
    epic switchover).
    """

    def __init__(
        self,
        classes_,
        col=-1,
        value=None,
        trueBranch=None,
        falseBranch=None,
        results=None,
        summary=None,
    ):
        self.classes_ = classes_
        self.col = col
        self.value = value
        self.trueBranch = trueBranch
        self.falseBranch = falseBranch
        self.results = results  # per-group P(Y=1|T) on a leaf, None on a split
        self.summary = summary


class _KernelUpliftTreeClassifier(SerializableLearner, BaseUpliftDecisionTree):
    """A single uplift tree grown on the shared ``_tree`` Cython kernel.

    Inherits :class:`~causalml.inference.serialization.SerializableLearner` for
    ``save`` / ``load`` and is a scikit-learn ``BaseEstimator`` via
    ``BaseDecisionTree`` (``get_params`` / ``clone`` round-trip). ``__init__``
    stores its arguments verbatim per the sklearn convention. Full
    ``check_estimator`` is not applicable: the supervised-uplift ``fit`` takes
    ``(X, treatment, y)``, so sklearn's ``fit(X, y)``-shaped checks cannot run.
    """

    # Models saved before this parameter existed do not store it.
    honesty_prune_leaves = False

    def __init__(
        self,
        *,
        criterion: str = "KL",
        control_name: Union[int, str] = "control",
        max_depth: int = 3,
        min_samples_leaf: int = 100,
        min_samples_split: Union[int, float] = 2,
        min_samples_treatment: int = 10,
        n_reg: int = 100,
        normalization: bool = True,
        honesty: bool = False,
        estimation_sample_size: float = 0.5,
        honesty_prune_leaves: bool = False,
        prune_fraction: float = None,
        min_gain: float = 0.0001,
        prune_rule: str = "maxAbsDiff",
        max_features: Union[int, float, str, None] = None,
        min_weight_fraction_leaf: float = 0.0,
        random_state: int = None,
    ):
        self.control_name = control_name
        self.min_samples_treatment = min_samples_treatment
        self.n_reg = n_reg
        self.normalization = normalization
        self.honesty = honesty
        self.estimation_sample_size = estimation_sample_size
        self.honesty_prune_leaves = honesty_prune_leaves
        self.prune_fraction = prune_fraction
        self.min_gain = min_gain
        self.prune_rule = prune_rule
        super().__init__(
            criterion=criterion,
            splitter="best",
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=None,
            random_state=random_state,
            min_impurity_decrease=0.0,
            ccp_alpha=0.0,
        )

    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        sample_weight: Union[np.ndarray, None] = None,
        check_input: bool = True,
    ):
        """Fit the uplift tree.

        Args:
            X (np.ndarray or scipy.sparse matrix): feature matrix
            treatment (np.ndarray): treatment vector, includes the control group
            y (np.ndarray): binary outcome vector (coerced to {0, 1})
            sample_weight (np.ndarray): optional sample weights
            check_input (bool): default True
        Returns:
            self
        """
        # Validated here rather than in __init__ so the constructor stores its
        # arguments verbatim (sklearn get_params / clone round-trip).
        _check_fraction("estimation_sample_size", self.estimation_sample_size)
        _check_fraction("prune_fraction", self.prune_fraction, allow_none=True)

        if self.prune_fraction is not None:
            return self._fit_with_pruning(
                X=X,
                treatment=treatment,
                y=y,
                sample_weight=sample_weight,
                check_input=check_input,
            )

        X_enc, y_2dim = self._prepare_data(X=X, treatment=treatment, y=y)

        # IDDP requires the honest approach (legacy uplift.pyx ~468-469). Resolved
        # here rather than in __init__ so the constructor stores its arguments
        # verbatim (sklearn get_params / clone round-trip).
        honest = self.honesty or self.criterion == "IDDP"
        if not honest:
            super().fit(
                X=X_enc, y=y_2dim, sample_weight=sample_weight, check_input=check_input
            )
            self._maybe_prune()
            self._node_group_counts = self._compute_node_group_counts(X_enc, y_2dim)
            self._node_estimation_counts = self._node_group_counts
            return self

        # Honest approach (Athey & Imbens 2016): grow the tree on one split and
        # re-estimate the leaf probabilities on a held-out estimation split. The
        # split mirrors the legacy tree exactly -- stratified on (treatment, y),
        # same test_size / shuffle / random_state -- so the two trees partition
        # the data identically.
        treatment = np.asarray(treatment)
        treatment_idx = np.fromiter(
            (self._group2index[t] for t in treatment), dtype=int, count=len(treatment)
        )
        y_bin = (np.asarray(y).ravel() > 0).astype(int)
        stratify = np.stack([treatment_idx, y_bin], axis=1)

        arrays = [X_enc, y_2dim]
        if sample_weight is not None:
            arrays.append(sample_weight)
        try:
            split = train_test_split(
                *arrays,
                stratify=stratify,
                test_size=self.estimation_sample_size,
                shuffle=True,
                random_state=self.random_state,
            )
        except ValueError:
            split = train_test_split(
                *arrays,
                test_size=self.estimation_sample_size,
                shuffle=True,
                random_state=self.random_state,
            )
        X_tr, X_est, y_tr, y_est = split[0], split[1], split[2], split[3]
        sw_tr = split[4] if sample_weight is not None else None
        sw_est = split[5] if sample_weight is not None else None

        super().fit(X=X_tr, y=y_tr, sample_weight=sw_tr, check_input=check_input)
        if self.honesty_prune_leaves:
            # Before `_maybe_prune`, which then also checks the splits above new leaves.
            self._prune_unestimated_leaves(X_est, y_est, sample_weight=sw_est)
        # Prune first, so that the estimation rows do not affect the splits.
        self._maybe_prune()
        self._honest_reestimate(X_est, y_est, sample_weight=sw_est)
        # Per-group counts for plotting come from the structure (train) split.
        self._node_group_counts = self._compute_node_group_counts(X_tr, y_tr)
        # The p-values need the counts of the rows that the rates come from.
        self._node_estimation_counts = self._compute_node_group_counts(X_est, y_est)
        return self

    def _fit_with_pruning(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        sample_weight: Union[np.ndarray, None],
        check_input: bool,
    ):
        """Hold rows out for pruning, then fit normally (``prune_fraction``).

        The pruning rows come out first, so neither the split search nor the honest
        estimation half sees them -- a split kept because it helps on the rows that
        chose it is what pruning is meant to catch. The holdout is parked on the
        instance for :meth:`_maybe_prune`, which the ordinary fit path calls at the
        point where the tree is grown but the leaves are not yet estimated, and is
        dropped again on the way out so a fitted tree holds no training data.
        """
        treatment = np.asarray(treatment)
        y_arr = np.asarray(y).ravel()
        stratify = np.stack(
            [
                np.asarray([self.control_name != t for t in treatment], dtype=int),
                (y_arr > 0).astype(int),
            ],
            axis=1,
        )

        arrays = [X, treatment, y_arr]
        if sample_weight is not None:
            arrays.append(sample_weight)
        split_kwargs = dict(
            test_size=self.prune_fraction, shuffle=True, random_state=self.random_state
        )
        try:
            split = train_test_split(*arrays, stratify=stratify, **split_kwargs)
        except ValueError:
            split = train_test_split(*arrays, **split_kwargs)

        X_grow, X_prune = split[0], split[1]
        w_grow, w_prune = split[2], split[3]
        y_grow, y_prune = split[4], split[5]
        sw_grow = split[6] if sample_weight is not None else None

        # prune_fraction is cleared so the recursive call takes the ordinary path.
        prune_fraction, self.prune_fraction = self.prune_fraction, None
        self._prune_holdout = (X_prune, w_prune, y_prune)
        try:
            self.fit(
                X=X_grow,
                treatment=w_grow,
                y=y_grow,
                sample_weight=sw_grow,
                check_input=check_input,
            )
        finally:
            self.prune_fraction = prune_fraction
            del self._prune_holdout
        return self

    def _maybe_prune(self) -> None:
        """Prune on the held-out rows, if ``fit`` set any aside."""
        holdout = getattr(self, "_prune_holdout", None)
        if holdout is None:
            return
        X_prune, w_prune, y_prune = holdout
        # Left by an earlier fit; the counts of this tree are not computed yet.
        self._node_group_counts = None
        self._node_estimation_counts = None
        self.n_nodes_before_pruning_ = self.tree_.node_count
        self.prune(
            X=X_prune,
            treatment=w_prune,
            y=y_prune,
            minGain=self.min_gain,
            rule=self.prune_rule,
        )

    def _prune_unestimated_leaves(
        self,
        X_est: np.ndarray,
        y_est: np.ndarray,
        sample_weight: Union[np.ndarray, None] = None,
    ) -> None:
        """Undo each split with a child that has no estimation rows for some group.

        :meth:`_honest_reestimate` would store 0.0 for that group, so the parent
        becomes a leaf instead. As in the re-estimation, rows with zero weight do not
        count. A group without any estimation rows is ignored, because no node could
        provide its rate. Only the presence of the groups is read, not the outcomes,
        so the tree stays honest.
        """
        tree = self.tree_
        if tree.node_count == 1:  # no split to undo
            return
        leaf_ids = tree.apply(_as_lookup_input(X_est))
        in_group = ~np.isnan(y_est)
        if sample_weight is not None:
            in_group &= np.asarray(sample_weight)[:, None] > 0
        rows, groups = np.nonzero(in_group)
        has_rows = np.zeros((tree.node_count, self.n_outputs_), dtype=bool)
        has_rows[leaf_ids[rows], groups] = True

        left, right = tree.children_left, tree.children_right
        is_leaf = left == -1
        # Children have larger ids than their parent, so this fills them first.
        for node in np.flatnonzero(~is_leaf)[::-1]:
            has_rows[node] = has_rows[left[node]] | has_rows[right[node]]
        complete = (has_rows | ~has_rows[0]).all(axis=1)
        leaves_in_subtree = is_leaf | ~(complete[left] & complete[right])
        if np.array_equal(leaves_in_subtree, is_leaf):
            return

        pruned = Tree(self.n_features_, tree.n_classes, self.n_outputs_)
        build_pruned_tree_from_mask(pruned, tree, leaves_in_subtree.astype(np.uint8))
        # An earlier fit left the counts of its own tree; fit sets them again.
        self._node_group_counts = None
        self._node_estimation_counts = None
        self._remap_node_arrays(leaves_in_subtree)
        self.tree_ = pruned

    def _honest_reestimate(
        self,
        X_est: np.ndarray,
        y_est: np.ndarray,
        sample_weight: Union[np.ndarray, None] = None,
    ) -> None:
        """Overwrite each node's per-group P(Y=1|T=g) on the estimation split.

        Routes the estimation rows through the grown tree and, for every node,
        recomputes each group's rate as ``sum(w * y) / sum(w)`` over the estimation
        rows reaching that node (0.0 when a group is absent); without weights this
        is the raw ``n_pos / n`` of legacy ``fillTree`` /
        ``uplift_classification_results``. ``tree_.value`` shares memory with the
        tree, so the assignment mutates the leaf estimates the predictions read.
        Internal nodes are included because :meth:`prune` can turn them into leaves.
        """
        leaf_ids = self.tree_.apply(_as_lookup_input(X_est))
        value = self.tree_.value  # (node_count, n_groups, 1), writable view
        n_nodes = self.tree_.node_count
        left, right = self.tree_.children_left, self.tree_.children_right
        # Children have larger ids than their parent, so this adds them up first.
        internal = np.flatnonzero(left != -1)[::-1]

        for g in range(self.n_outputs_):
            col = y_est[:, g]
            valid = ~np.isnan(col)
            leaves = leaf_ids[valid]
            if sample_weight is None:
                weights = np.ones(leaves.shape[0], dtype=np.float64)
            else:
                weights = np.asarray(sample_weight, dtype=np.float64)[valid]
            n = np.bincount(leaves, weights=weights, minlength=n_nodes)
            n_pos = np.bincount(leaves, weights=weights * col[valid], minlength=n_nodes)
            for node in internal:
                n[node] = n[left[node]] + n[right[node]]
                n_pos[node] = n_pos[left[node]] + n_pos[right[node]]
            # Not zeros_like(n): bincount returns integers when no row is valid.
            value[:, g, 0] = np.divide(n_pos, n, out=np.zeros(n_nodes), where=n > 0)

    def _compute_node_group_counts(self, X_enc: np.ndarray, y_2dim: np.ndarray):
        """Per-node, per-group sample counts N(T=g) reaching each node.

        The kernel ``Tree`` stores only total ``n_node_samples`` per node, but the
        plot's ``group_size`` line and the uplift-score p-value need per-group
        counts. Route the fit rows through the tree once (``decision_path``) and
        tally each group by its non-NaN column in ``y_2dim`` -- the same routing
        the honest re-estimation uses. Returns an ``(n_nodes, n_groups)`` array.
        """
        dpath = self.tree_.decision_path(_as_lookup_input(X_enc))
        counts = np.zeros((self.tree_.node_count, self.n_outputs_), dtype=np.int64)
        for g in range(self.n_outputs_):
            mask = ~np.isnan(y_2dim[:, g])
            counts[:, g] = np.asarray(dpath[mask].sum(axis=0)).ravel()
        return counts

    @staticmethod
    def _uplift_score(p: np.ndarray, n: np.ndarray) -> tuple:
        """Legacy node uplift score ``[maxDiff, p_value]`` from per-group P and N.

        ``maxDiff`` is the largest ``P(Y=1|T=t) - P(Y=1|control)`` over treatments;
        ``p_value`` is the legacy two-proportion z-test between control and the
        best (or, if none beat control, least-bad) treatment (uplift.pyx ~2109).
        """
        p_c, n_c = p[0], n[0]
        max_diff, best, subopt = -1.0, 0, 0
        for i in range(1, len(p)):
            diff = p[i] - p_c
            if diff >= max_diff:
                max_diff, subopt = diff, i
                if diff > 0:
                    best = i
        idx = best if max_diff > 0 else subopt
        p_t, n_t = p[idx], n[idx]
        if n_t > 0 and n_c > 0:
            variance = p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c
            p_value = (
                norm.sf(abs(p_c - p_t) / np.sqrt(variance)) * 2 if variance > 0 else 1.0
            )
        else:
            p_value = 1.0
        return max_diff, p_value

    @property
    def fitted_uplift_tree(self) -> "_UpliftTreeNode":
        """The fitted tree as a legacy-``DecisionTree``-shaped node, for plotting.

        Mirrors the legacy ``UpliftTreeClassifier.fitted_uplift_tree`` attribute
        so ``uplift_tree_plot`` / ``uplift_tree_string`` render the kernel tree
        unchanged. Built lazily from the kernel ``Tree`` node arrays and the
        per-group counts recorded at fit.
        """
        check_is_fitted(self, "tree_")
        return self._build_plot_node(0)

    def _build_plot_node(self, node_id: int) -> "_UpliftTreeNode":
        """Recursively build the plot node for ``node_id`` and its subtree."""
        tree = self.tree_
        p = tree.value[node_id, :, 0]  # per-group P(Y=1|T=g)
        n = self._node_group_counts[node_id]  # per-group N(T=g)
        # Trees saved before this attribute existed do not have it.
        n_est = getattr(self, "_node_estimation_counts", self._node_group_counts)
        max_diff, p_value = self._uplift_score(p, n_est[node_id])
        summary = {
            "impurity": "%.3f" % tree.impurity[node_id],
            "samples": "%d" % tree.n_node_samples[node_id],
            "group_size": "".join(
                " %s: %d" % (cls, cnt) for cls, cnt in zip(self.classes_, n)
            ),
            # significant digits, so that a small p-value is not shown as 0
            "upliftScore": [round(float(max_diff), 4), float(f"{p_value:.4g}")],
            "matchScore": round(float(max_diff), 4),
        }

        left, right = tree.children_left[node_id], tree.children_right[node_id]
        if left == -1:  # leaf
            return _UpliftTreeNode(
                classes_=self.classes_, results=list(p), summary=summary
            )
        # Legacy renders "col >= value? yes -> trueBranch"; the kernel sends
        # X[col] > threshold to the right child, so right is the "yes" branch.
        return _UpliftTreeNode(
            classes_=self.classes_,
            col=int(tree.feature[node_id]),
            value=float(tree.threshold[node_id]),
            trueBranch=self._build_plot_node(right),
            falseBranch=self._build_plot_node(left),
            summary=summary,
        )

    def prune(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        minGain: float = 0.0001,
        rule: str = "maxAbsDiff",
    ):
        """Validation-based bottom-up merge pruning.

        Collapses an internal node whose two children are leaves into a leaf
        when the split does not improve the treatment-effect estimate on the
        held-out validation set ``(X, treatment, y)``, cascading upward until no
        further merge helps, then rebuilds a compact tree.

        This reimplements the *intent* of the legacy
        ``UpliftTreeClassifier.prune`` on the kernel tree. (The legacy recursion
        never descended past the root -- its guard only recurses when a child is
        missing -- so legacy pruning is a no-op; there is no legacy behavior to
        match bit-for-bit here.)

        Args:
            X (np.ndarray or scipy.sparse matrix): validation feature matrix.
            treatment (np.ndarray): validation treatment vector (incl. control).
            y (np.ndarray): validation binary outcome vector.
            minGain (float): a split is kept only if it raises the summed child
                uplift over the parent by more than this.
            rule (str): ``"maxAbsDiff"`` (max-abs-diff treatment, signed,
                child-size weighted) or ``"bestUplift"`` (best positive-uplift
                treatment, total sample-fraction weighted).
        Returns:
            self
        """
        if rule not in ("maxAbsDiff", "bestUplift"):
            raise ValueError(f"rule must be 'maxAbsDiff' or 'bestUplift'; got {rule!r}")

        X = check_array(
            X, dtype=DTYPE, accept_sparse="csc", ensure_all_finite="allow-nan"
        )
        treatment = np.asarray(treatment)
        y = (np.asarray(y).ravel() > 0).astype(np.float64)
        t_idx = np.fromiter(
            (self._group2index[t] for t in treatment), dtype=int, count=len(treatment)
        )

        tree = self.tree_
        n_nodes = tree.node_count
        left = tree.children_left
        right = tree.children_right
        is_orig_leaf = left == -1
        n_groups = self.n_outputs_

        # Build-time (training) per-group P(Y=1|T=g) at every node -- the raw
        # leaf estimate the kernel stores in ``value``; a collapsed node falls
        # back to this, mirroring legacy ``backupResults``.
        train_p = tree.value[:, :, 0]  # (n_nodes, n_groups)
        diffs = train_p[:, 1:] - train_p[:, [0]]  # (n_nodes, n_treatments)
        rows = np.arange(n_nodes)
        max_diff_t = np.abs(diffs).argmax(axis=1) + 1  # group idx of max |uplift|
        max_diff_sign = np.sign(diffs[rows, max_diff_t - 1])
        best_t = diffs.argmax(axis=1) + 1  # group idx of best positive uplift
        best_t = np.where(diffs[rows, best_t - 1] > 0, best_t, 0)  # 0 == control

        # Validation per-node, per-group counts and positive-outcome rates.
        dpath = tree.decision_path(_as_lookup_input(X))  # sparse (n_val, n_nodes)
        n_val = np.zeros((n_nodes, n_groups))
        p_val = np.zeros((n_nodes, n_groups))
        for g in range(n_groups):
            in_g = t_idx == g
            if not in_g.any():
                continue
            dp_g = dpath[in_g]
            counts = np.asarray(dp_g.sum(axis=0)).ravel()
            pos = np.asarray(dp_g[y[in_g] > 0].sum(axis=0)).ravel()
            n_val[:, g] = counts
            p_val[:, g] = np.divide(
                pos, counts, out=np.zeros_like(counts, dtype=float), where=counts > 0
            )

        def uplift(node, treat_idx, sign):
            """Signed validation uplift of ``treat_idx`` vs control at ``node``."""
            return sign * (p_val[node, treat_idx] - p_val[node, 0])

        def keep_split(node):
            """True if the split at ``node`` should be kept (not pruned)."""
            lft, rgt = left[node], right[node]
            if rule == "maxAbsDiff":
                cur = uplift(node, max_diff_t[node], max_diff_sign[node])
                child = 0.0
                for c in (lft, rgt):
                    mt = max_diff_t[c]
                    denom = n_val[node, mt] + n_val[node, 0]
                    if denom <= 0:
                        continue
                    weight = (n_val[c, mt] + n_val[c, 0]) / denom
                    child += uplift(c, mt, max_diff_sign[c]) * weight
                gain = child - cur
            else:  # bestUplift
                cur = uplift(node, best_t[node], 1.0)
                total = n_val[lft].sum() + n_val[rgt].sum()
                if total <= 0:
                    return False
                child = n_val[lft].sum() / total * uplift(
                    lft, best_t[lft], 1.0
                ) + n_val[rgt].sum() / total * uplift(rgt, best_t[rgt], 1.0)
                gain = child - cur
            return gain > minGain and child >= 0.0

        # Bottom-up merge: repeatedly collapse internal nodes whose children are
        # both leaves-now and whose split is not worth keeping, until stable.
        collapsed = np.zeros(n_nodes, dtype=bool)
        changed = True
        while changed:
            changed = False
            for node in range(n_nodes):
                if is_orig_leaf[node] or collapsed[node]:
                    continue
                lft, rgt = left[node], right[node]
                leaf_now_l = is_orig_leaf[lft] or collapsed[lft]
                leaf_now_r = is_orig_leaf[rgt] or collapsed[rgt]
                if leaf_now_l and leaf_now_r and not keep_split(node):
                    collapsed[node] = True
                    changed = True

        if not collapsed.any():
            return self

        # Rebuild a compact tree: every surviving leaf (original leaves +
        # collapsed internal nodes) is marked in the mask.
        leaves_in_subtree = (is_orig_leaf | collapsed).astype(np.uint8)
        pruned = Tree(self.n_features_, self.tree_.n_classes, self.n_outputs_)
        build_pruned_tree_from_mask(pruned, self.tree_, leaves_in_subtree)
        self._remap_node_arrays(leaves_in_subtree)
        self.tree_ = pruned
        return self

    def _remap_node_arrays(self, leaves_in_subtree: np.ndarray) -> None:
        """Carry the per-node arrays over to the pruned tree's node ids.

        These are ``_node_group_counts``, ``_node_estimation_counts`` and
        ``_node_split_gains``.

        The counts are per-node totals of the rows reaching each node, and a node
        that survives pruning is reached by exactly the same rows, so the values
        transfer unchanged -- only the ids move. Collapsing a subtree does not
        change its root's count either, since every row that reached a descendant
        reached the root first.

        Without this the array keeps the unpruned tree's length, and because it is
        longer than the pruned tree nothing raises: ``_node_group_counts[node_id]``
        just returns some other node's counts. The uplift-score p-value and the
        plot's ``group_size`` read it that way.

        The mapping replays ``_build_pruned_tree``'s traversal: a stack-based
        preorder that pushes the right child before the left, so ids are assigned
        in the order nodes are popped.
        """
        left, right = self.tree_.children_left, self.tree_.children_right
        old_ids, stack = [], [0]
        while stack:
            old_id = stack.pop()
            old_ids.append(old_id)
            if not leaves_in_subtree[old_id]:
                stack.append(right[old_id])
                stack.append(left[old_id])
        for name in (
            "_node_group_counts",
            "_node_estimation_counts",
            "_node_split_gains",
        ):
            values = getattr(self, name, None)
            if values is not None:
                setattr(self, name, values[old_ids])

    def predict_proba_by_group(
        self, X: np.ndarray, check_input: bool = True
    ) -> np.ndarray:
        """Per-group leaf probabilities P(Y=1 | T=g).

        Returns:
            np.ndarray, shape (n_samples, n_groups); column 0 is the control
            group, columns 1..k the treatment groups in sorted order.
        """
        return BaseUpliftDecisionTree.predict(self, X, check_input=check_input)

    def predict(self, X: np.ndarray, check_input: bool = True) -> np.ndarray:
        """Per-treatment individual treatment effect P(Y=1|T=t) - P(Y=1|control).

        Returns:
            np.ndarray, shape (n_samples, n_treatments).
        """
        proba = self.predict_proba_by_group(X, check_input=check_input)
        return proba[:, 1:] - proba[:, [0]]

    def _prepare_data(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
    ) -> tuple:
        """Encode (X, treatment, y) as (X, group-matrix y).

        The outcome is coerced to binary and reshaped to a
        ``(n_samples, n_groups)`` NaN-masked matrix with the control group in
        column 0 -- the same encoding the causal trees use.
        """
        if y.shape[0] != treatment.shape[0]:
            raise ValueError(
                f"The number of `treatment` and `y` rows are not equal: "
                f"{y.shape[0]} {treatment.shape[0]}"
            )
        check_treatment_vector(treatment, self.control_name)
        self.unique_groups = list(set(treatment))
        self.unique_treatments = sorted(
            [x for x in self.unique_groups if x != self.control_name]
        )
        self._group2index = {
            self.control_name: 0,
            **{treatment: i + 1 for i, treatment in enumerate(self.unique_treatments)},
        }
        self.classes_ = [self.control_name] + self.unique_treatments

        # Missing (NaN) feature values are handled natively by the kernel
        # splitter; finiteness is enforced (support-gated) by the base fit's
        # ``_compute_missing_values_in_feature_mask``.
        X = check_array(
            X, dtype=DTYPE, accept_sparse="csc", ensure_all_finite="allow-nan"
        )
        y = check_array(y, ensure_2d=False, dtype=None)
        y = (y > 0).astype(np.float64)
        self.n_samples, self.n_features = X.shape

        y_2dim = np.zeros((self.n_samples, len(self.unique_treatments) + 1))
        for group, group_index in self._group2index.items():
            y_2dim[:, group_index] = np.where(treatment == group, y, np.nan)

        return X, y_2dim


class UpliftTreeClassifier(_KernelUpliftTreeClassifier):
    """Uplift tree classifier.

    Kernel-backed drop-in for the historical Cython ``UpliftTreeClassifier``
    (issue #955 switchover). The legacy constructor names, defaults, and
    ``predict`` semantics are preserved: ``evaluationFunction`` selects the split
    criterion (``KL`` / ``ED`` / ``Chi`` / ``CTS`` / ``DDP`` / ``IT`` / ``CIT`` /
    ``IDDP``); ``predict`` returns per-group ``P(Y=1|T=g)`` including the control
    column; ``fill`` re-annotates the fitted tree with new data. The tree is
    grown on the shared ``_tree`` Cython kernel (see
    :class:`_KernelUpliftTreeClassifier`).

    Trees with ``evaluationFunction="IDDP"`` are honest even with ``honesty=False``.

    ``early_stopping_eval_diff_scale`` and ``fit``'s ``X_val`` / ``treatment_val``
    / ``y_val`` are accepted for backward compatibility but ignored: validation-set
    early stopping is not implemented on the kernel tree.

    ``prune_fraction`` (default ``None``, off) makes ``fit`` do the split-and-prune
    itself: that fraction of the rows is held out stratified on (treatment, outcome),
    the tree is grown on the rest, and :meth:`prune` runs on the holdout with
    ``min_gain`` / ``prune_rule``. The pruning rows are taken out before the honest
    split, so neither the split search nor the estimation half sees them, and
    ``n_nodes_before_pruning_`` records the size pruning started from. :meth:`prune`
    is unchanged for callers managing their own holdout. ``prune_fraction`` and
    ``estimation_sample_size`` are held-out fractions, so ``fit`` rejects anything
    outside ``(0, 1)`` — including ``0.0``, which would otherwise read as off.

    ``honesty_prune_leaves`` (default ``False``) applies to honest trees. A leaf without
    estimation rows for a group has no estimate for it and reports a rate of 0, so a
    treatment that helps can look harmful there. With ``True``, ``fit`` undoes each split
    that leaves a child without estimation rows for some group. Such leaves are rare with
    the default leaf sizes and more common with smaller ones, a small group or a small
    ``estimation_sample_size``.

    ``min_samples_treatment`` (default ``10``) also avoids most of these leaves: it
    requires that many rows of each group in both children of a split. An honest tree
    counts only the rows that grow it, so this cannot rule them out. With a very rare
    group, both parameters can cost many splits, which makes the estimates for the other
    groups coarser.

    On ``make_uplift_classification`` (n=3000, 6 seeds, ``max_depth=None``,
    ``min_samples_leaf=20``), ``prune_fraction=0.3`` took held-out qini from -1.74 to
    -1.44, and to 0.83 combined with ``honesty=True``; an unpruned tree at that depth
    is badly overfit. Measured on one simulated design, so treat the magnitudes as
    indicative.
    """

    def __init__(
        self,
        control_name,
        max_features=None,
        max_depth=3,
        min_samples_leaf=100,
        min_samples_treatment=10,
        n_reg=100,
        early_stopping_eval_diff_scale=1,
        evaluationFunction="KL",
        normalization=True,
        honesty=False,
        estimation_sample_size=0.5,
        prune_fraction=None,
        min_gain=0.0001,
        prune_rule="maxAbsDiff",
        random_state=None,
        honesty_prune_leaves=False,
    ):
        # Retained verbatim for the sklearn get_params / clone contract on the
        # legacy signature (mapped to the kernel ``criterion`` below).
        self.evaluationFunction = evaluationFunction
        # Legacy validation-set early stopping is not implemented on the kernel
        # tree; kept for backward-compatible construction only.
        self.early_stopping_eval_diff_scale = early_stopping_eval_diff_scale
        super().__init__(
            criterion=evaluationFunction,
            control_name=control_name,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_treatment=min_samples_treatment,
            n_reg=n_reg,
            normalization=normalization,
            honesty=honesty,
            estimation_sample_size=estimation_sample_size,
            honesty_prune_leaves=honesty_prune_leaves,
            prune_fraction=prune_fraction,
            min_gain=min_gain,
            prune_rule=prune_rule,
            max_features=max_features,
            random_state=random_state,
        )

    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray = None,
        treatment_val: np.ndarray = None,
        y_val: np.ndarray = None,
        sample_weight: Union[np.ndarray, None] = None,
        check_input: bool = True,
    ):
        """Fit the uplift tree. ``X_val`` / ``treatment_val`` / ``y_val`` (legacy
        early stopping) are accepted for backward compatibility but ignored."""
        if X_val is not None or treatment_val is not None or y_val is not None:
            warnings.warn(
                "Validation-set early stopping (X_val / treatment_val / y_val, "
                "early_stopping_eval_diff_scale) is not supported by the "
                "kernel-backed UpliftTreeClassifier and is ignored.",
                UserWarning,
            )
        # set_params() changes evaluationFunction only.
        self.criterion = self.evaluationFunction
        return super().fit(
            X, treatment, y, sample_weight=sample_weight, check_input=check_input
        )

    def predict(self, X: np.ndarray, check_input: bool = True) -> np.ndarray:
        """Per-group ``P(Y=1|T=g)`` for each row (control in column 0).

        Preserves the historical ``UpliftTreeClassifier.predict`` return shape
        ``(n_samples, n_groups)``; a leaf with no samples of an otherwise-present
        group yields a NaN rate under ``min_samples_treatment=0``, which is
        zero-filled to match the legacy ``uplift_classification_results``.
        """
        proba = self.predict_proba_by_group(X, check_input=check_input)
        return np.nan_to_num(proba, nan=0.0)

    def fill(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray):
        """Re-estimate node probabilities and counts on new data.

        Routes ``(X, treatment, y)`` through the fitted tree and overwrites every
        node's per-group ``P(Y=1|T=g)`` and counts from the supplied data
        (typically a validation set) using the existing group encoding --
        mirroring the legacy ``UpliftTreeClassifier.fill`` used to re-annotate the
        plotted tree. Returns ``self``.
        """
        check_is_fitted(self, "tree_")
        X = check_array(
            X, dtype=DTYPE, accept_sparse="csc", ensure_all_finite="allow-nan"
        )
        treatment = np.asarray(treatment)
        y = (np.asarray(y).ravel() > 0).astype(np.float64)
        y_2dim = np.full((X.shape[0], self.n_outputs_), np.nan)
        for group, group_index in self._group2index.items():
            y_2dim[:, group_index] = np.where(treatment == group, y, np.nan)
        self._honest_reestimate(X, y_2dim)
        self._node_group_counts = self._compute_node_group_counts(X, y_2dim)
        self._node_estimation_counts = self._node_group_counts
        return self
