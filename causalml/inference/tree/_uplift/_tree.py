"""Kernel-backed base class for uplift decision trees (experimental).

Mirrors ``causal/_tree.py`` but wires the shared ``_tree`` kernel to the uplift
criteria and the uplift builders (``_uplift/_builder.py``), which thread the
Rzepakowski ``n_reg`` / ``min_samples_treatment`` parent-shrinkage regularization
down the tree. The criteria also support Rzepakowski ``normalization``. This
module is internal; it is not exported from ``tree/__init__.py`` and the legacy
``UpliftTreeClassifier`` remains the public default. Honesty and the forest are
handled in later issues of the epic.
"""

import numbers
import warnings
from math import ceil
from typing import Union

import numpy as np
from scipy.sparse import issparse
from sklearn.utils import check_random_state
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    validate_data,
)

from .._tree._classes import DTYPE, DOUBLE
from .._tree._classes import SPARSE_SPLITTERS, DENSE_SPLITTERS
from .._tree._classes import Tree, BaseDecisionTree
from .._tree._splitter import Splitter

from ._builder import DepthFirstUpliftTreeBuilder, BestFirstUpliftTreeBuilder
from ._criterion import (
    KLCriterion,
    EDCriterion,
    ChiCriterion,
    CTSCriterion,
    DDPCriterion,
    ITCriterion,
    CITCriterion,
    IDDPCriterion,
)

UPLIFT_TREE_CRITERIA = {
    "KL": KLCriterion,
    "ED": EDCriterion,
    "Chi": ChiCriterion,
    "CTS": CTSCriterion,
    "DDP": DDPCriterion,
    "IT": ITCriterion,
    "CIT": CITCriterion,
    "IDDP": IDDPCriterion,
}

# Criteria that contrast a single treatment against control and cannot handle
# more than one treatment group (legacy ``uplift.pyx`` ~533-536).
TWO_CLASS_ONLY_CRITERIA = {"DDP", "IT", "CIT", "IDDP"}


def get_check_y_params() -> dict:
    """Prepares flags for sklearn 1.6+."""
    return dict(ensure_2d=False, dtype=None, ensure_all_finite=False)


class BaseUpliftDecisionTree(BaseDecisionTree):
    """Base class for kernel-backed uplift trees.

    Source: https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/tree/_classes.py
    (adapted, following ``causal/_tree.py``).
    """

    def _support_missing_values(self, X) -> bool:
        """Whether native missing-value (NaN) splitting is available for ``X``.

        Mirrors scikit-learn's ``BaseDecisionTree._support_missing_values``: the
        kernel splitter carries the missing-value machinery for the dense
        best-first splitter only (see ``__sklearn_tags__``), so NaNs are rejected
        for sparse input or a non-default splitter.
        """
        return (
            not issparse(X)
            and self.__sklearn_tags__().input_tags.allow_nan
            and self.monotonic_cst is None
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # The uplift/causal criterion implements scikit-learn's per-feature
        # missing-value accumulation, which the dense best splitter threads
        # through; the random and sparse splitters do not.
        tags.input_tags.allow_nan = self.splitter == "best"
        return tags

    @property
    def feature_importances_(self) -> np.ndarray:
        """Normalized feature importances (sum to 1, or all 0 without a split).

        The importance of a feature is the total gain of the splits on it, each
        weighted by the samples that reach the node. The kernel computes
        importances from the node impurities instead, which do not work here: the
        impurity of the root is a constant placeholder and the other nodes hold a
        divergence, which grows with better splits, or 0 for the criteria that
        only define a gain.
        """
        check_is_fitted(self)
        tree = self.tree_
        gains = getattr(self, "_node_split_gains", None)
        if gains is None:  # fitted and saved before the gains were stored
            importances = np.abs(tree.compute_feature_importances())
        else:
            is_split = tree.children_left != -1
            importances = np.bincount(
                tree.feature[is_split],
                weights=(tree.weighted_n_node_samples * np.maximum(gains, 0.0))[
                    is_split
                ],
                minlength=tree.n_features,
            )
        total = importances.sum()
        return importances / total if total > 0 else importances

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Union[np.ndarray, None] = None,
        check_input: bool = True,
    ):
        random_state = check_random_state(self.random_state)

        if self.ccp_alpha < 0.0:
            raise ValueError("ccp_alpha must be greater than or equal to 0")

        missing_values_in_feature_mask = None
        if check_input:
            check_X_params = dict(
                dtype=DTYPE, accept_sparse="csc", ensure_all_finite=False
            )
            check_y_params = get_check_y_params()
            X, y = validate_data(
                self, X, y, validate_separately=(check_X_params, check_y_params)
            )
            # Native missing-value support (scikit-learn convention): rejects inf
            # and, when NaNs are not supported, rejects them too; otherwise returns
            # the per-feature missing mask threaded to the builder.
            missing_values_in_feature_mask = (
                self._compute_missing_values_in_feature_mask(X)
            )
            if issparse(X):
                X.sort_indices()
                if X.indices.dtype != np.intc or X.indptr.dtype != np.intc:
                    raise ValueError(
                        "No support for np.int64 index based sparse matrices"
                    )

            if self.criterion not in UPLIFT_TREE_CRITERIA.keys():
                raise ValueError(
                    f"Only {list(UPLIFT_TREE_CRITERIA.keys())} criteria are supported"
                )

        n_samples, self.n_features_ = X.shape
        self.n_features_in_ = self.n_features_

        y = np.atleast_1d(y)

        # n_outputs_ is the number of groups [control, treatment_1, ..., treatment_{n-1}]
        self.n_outputs_ = y.shape[1]

        # DDP/IT/CIT contrast a single treatment against control; reject
        # multi-treatment inputs, matching legacy uplift.pyx (~533-536).
        if (
            isinstance(self.criterion, str)
            and self.criterion in TWO_CLASS_ONLY_CRITERIA
            and self.n_outputs_ > 2
        ):
            raise ValueError(
                f"The {self.criterion} criterion can only cope with two-class "
                "problems (control vs. a single treatment); got "
                f"{self.n_outputs_ - 1} treatment groups."
            )

        if getattr(y, "dtype", None) != DOUBLE or not y.flags.contiguous:
            y = np.ascontiguousarray(y, dtype=DOUBLE)

        max_depth = np.iinfo(np.int32).max if self.max_depth is None else self.max_depth
        max_leaf_nodes = -1 if self.max_leaf_nodes is None else self.max_leaf_nodes

        if isinstance(self.min_samples_leaf, numbers.Integral):
            if not 1 <= self.min_samples_leaf:
                raise ValueError(
                    "min_samples_leaf must be at least 1 "
                    "or in (0, 0.5], got %s" % self.min_samples_leaf
                )
            min_samples_leaf = self.min_samples_leaf
        else:  # float
            if not 0.0 < self.min_samples_leaf <= 0.5:
                raise ValueError(
                    "min_samples_leaf must be at least 1 "
                    "or in (0, 0.5], got %s" % self.min_samples_leaf
                )
            min_samples_leaf = int(ceil(self.min_samples_leaf * n_samples))

        if isinstance(self.min_samples_split, numbers.Integral):
            if not 2 <= self.min_samples_split:
                raise ValueError(
                    "min_samples_split must be an integer "
                    "greater than 1 or a float in (0.0, 1.0]; "
                    "got the integer %s" % self.min_samples_split
                )
            min_samples_split = self.min_samples_split
        else:  # float
            if not 0.0 < self.min_samples_split <= 1.0:
                raise ValueError(
                    "min_samples_split must be an integer "
                    "greater than 1 or a float in (0.0, 1.0]; "
                    "got the float %s" % self.min_samples_split
                )
            min_samples_split = int(ceil(self.min_samples_split * n_samples))
            min_samples_split = max(2, min_samples_split)

        min_samples_split = max(min_samples_split, 2 * min_samples_leaf)

        if isinstance(self.max_features, str):
            if self.max_features == "sqrt":
                max_features = max(1, int(np.sqrt(self.n_features_)))
            elif self.max_features == "log2":
                max_features = max(1, int(np.log2(self.n_features_)))
            else:
                raise ValueError(
                    "Invalid value for max_features. "
                    "Allowed string values are 'sqrt' or 'log2'."
                )
        elif self.max_features is None:
            max_features = self.n_features_
        elif isinstance(self.max_features, numbers.Integral):
            max_features = self.max_features
        else:  # float
            if self.max_features > 0.0:
                max_features = max(1, int(self.max_features * self.n_features_))
            else:
                max_features = 0

        self.max_features_ = max_features

        if len(y) != n_samples:
            raise ValueError(
                "Number of labels=%d does not match "
                "number of samples=%d" % (len(y), n_samples)
            )
        if not 0 <= self.min_weight_fraction_leaf <= 0.5:
            raise ValueError("min_weight_fraction_leaf must in [0, 0.5]")
        if max_depth <= 0:
            raise ValueError("max_depth must be greater than zero. ")
        if not (0 < max_features <= self.n_features_):
            raise ValueError("max_features must be in (0, n_features]")
        if not isinstance(max_leaf_nodes, numbers.Integral):
            raise ValueError(
                "max_leaf_nodes must be integral number but was %r" % max_leaf_nodes
            )
        if -1 < max_leaf_nodes < 2:
            raise ValueError(
                ("max_leaf_nodes {0} must be either None or larger than 1").format(
                    max_leaf_nodes
                )
            )

        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X, dtype=DOUBLE)

        if sample_weight is None:
            min_weight_leaf = self.min_weight_fraction_leaf * n_samples
        else:
            min_weight_leaf = self.min_weight_fraction_leaf * np.sum(sample_weight)

        # Build tree
        criterion = self.criterion
        if isinstance(criterion, str):
            criterion = UPLIFT_TREE_CRITERIA[criterion](self.n_outputs_, n_samples)
            # Rzepakowski parent-shrinkage regularization (issue #947).
            criterion.n_reg = getattr(self, "n_reg", 0)
            criterion.min_samples_treatment = getattr(self, "min_samples_treatment", 0)
            # Rzepakowski normalization (issue #948).
            criterion.normalization = getattr(self, "normalization", False)

        SPLITTERS = SPARSE_SPLITTERS if issparse(X) else DENSE_SPLITTERS

        splitter = self.splitter
        if not isinstance(self.splitter, Splitter):
            splitter = SPLITTERS[self.splitter](
                criterion,
                self.max_features_,
                min_samples_leaf,
                min_weight_leaf,
                random_state,
                monotonic_cst=None,
            )
            self.tree_ = Tree(
                self.n_features_,
                np.array([1] * self.n_outputs_, dtype=np.intp),
                self.n_outputs_,
            )

        # Use BestFirst if max_leaf_nodes given; use DepthFirst otherwise
        if max_leaf_nodes < 0:
            builder = DepthFirstUpliftTreeBuilder(
                splitter,
                min_samples_split,
                min_samples_leaf,
                min_weight_leaf,
                max_depth,
                self.min_impurity_decrease,
            )
        else:
            builder = BestFirstUpliftTreeBuilder(
                splitter,
                min_samples_split,
                min_samples_leaf,
                min_weight_leaf,
                max_depth,
                max_leaf_nodes,
                self.min_impurity_decrease,
            )
        # First column of y is always the control group.
        builder.build(self.tree_, X, y, sample_weight, missing_values_in_feature_mask)
        self._node_split_gains = np.asarray(builder.split_gains, dtype=np.float64)

        self._prune_tree()

        return self
