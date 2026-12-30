from threading import Lock
from typing import Union

from contextlib import contextmanager
import numpy as np
import forestci as fci
from joblib import Parallel, delayed
from warnings import catch_warnings, simplefilter, warn

from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import r2_score
from sklearn.utils import parallel
from sklearn.utils.validation import (
    check_is_fitted,
    check_random_state,
    _check_sample_weight,
    validate_data,
)
from sklearn import __version__ as sklearn_version
from sklearn.ensemble._forest import MAX_INT
from sklearn.ensemble._forest import ForestRegressor
from sklearn.ensemble._forest import compute_sample_weight, issparse
from sklearn.ensemble._forest import (
    _generate_sample_indices,
    _get_n_samples_bootstrap,
    _partition_estimators,
)

from .causaltree import CausalTreeRegressor
from ._tree import get_check_y_params
from causalml.inference.serialization import SerializableLearner

try:
    from packaging.version import parse as Version
except ModuleNotFoundError:
    from distutils.version import LooseVersion as Version

DOUBLE = np.float64
DTYPE = np.float32

# scikit-learn 1.9 refactored the forest sample_weight handling
# (https://github.com/scikit-learn/scikit-learn/pull/31529), making `sample_weight`
# a required positional argument on several private helpers vendored below.
# We pass `sample_weight=None` on >=1.9 to preserve the pre-1.9 uniform-bootstrap
# behavior (the vendored `_parallel_build_trees` already applies the user's
# `sample_weight` itself), keeping causal-forest results identical across versions.
_SKLEARN_GE_19 = Version(sklearn_version) >= Version("1.9.0")


@contextmanager
def _forestci_sklearn19_compat():
    """Make forestci's pre-1.9 sampler calls work under scikit-learn >= 1.9.

    forestci (<= 0.7) calls scikit-learn's private ``_generate_sample_indices``
    and ``_get_n_samples_bootstrap`` with their pre-1.9 arity (no
    ``sample_weight``), which raises ``TypeError`` on scikit-learn >= 1.9 (the
    same refactor handled elsewhere in this module). Until the upstream fix
    (scikit-learn-contrib/forest-confidence-interval#122) ships in a release and
    we can bump the ``forestci`` pin, temporarily wrap those names in forestci's
    module namespace to supply ``sample_weight=None`` -- the pre-1.9
    uniform-bootstrap default, so results are unchanged. This patches the exact
    globals ``forestci.calc_inbag`` resolves at call time, covering both the
    direct call and the recursive ``calibrate=True`` path. No-op on < 1.9.

    Note: this mutates ``forestci.forestci`` module globals for the duration of
    the call (restored in ``finally``); it is not safe under concurrent calls
    from multiple threads.
    """
    if not _SKLEARN_GE_19:
        yield
        return

    import forestci.forestci as _impl

    def _gsi(random_state, n_samples, n_samples_bootstrap, sample_weight=None):
        return _generate_sample_indices(
            random_state, n_samples, n_samples_bootstrap, sample_weight
        )

    def _gnsb(n_samples, max_samples, sample_weight=None):
        return _get_n_samples_bootstrap(n_samples, max_samples, sample_weight)

    orig = (_impl._generate_sample_indices, _impl._get_n_samples_bootstrap)
    _impl._generate_sample_indices, _impl._get_n_samples_bootstrap = _gsi, _gnsb
    try:
        yield
    finally:
        _impl._generate_sample_indices, _impl._get_n_samples_bootstrap = orig


if Version(sklearn_version) >= Version("1.1.0"):
    _joblib_parallel_args = dict(prefer="threads")
else:
    from sklearn.utils.fixes import _joblib_parallel_args

    _joblib_parallel_args = _joblib_parallel_args(prefer="threads")


def _draw_bootstrap_indices(random_state, n_samples, n_samples_bootstrap):
    """Rows drawn for the tree with this ``random_state``."""
    if _SKLEARN_GE_19:
        # `sample_weight=None` -> uniform draw, matching pre-1.9 behavior
        return _generate_sample_indices(
            random_state, n_samples, n_samples_bootstrap, sample_weight=None
        )
    return _generate_sample_indices(random_state, n_samples, n_samples_bootstrap)


def _parallel_build_trees(
    tree,
    forest,
    X,
    treatment,
    y,
    sample_weight,
    tree_idx,
    n_trees,
    verbose=0,
    class_weight=None,
    n_samples_bootstrap=None,
):
    """
    Private function used to fit a single tree in parallel."""
    if verbose > 1:
        print("building tree %d of %d" % (tree_idx + 1, n_trees))

    if forest.bootstrap:
        n_samples = X.shape[0]
        if sample_weight is None:
            curr_sample_weight = np.ones((n_samples,), dtype=np.float64)
        else:
            curr_sample_weight = sample_weight.copy()

        indices = _draw_bootstrap_indices(
            tree.random_state, n_samples, n_samples_bootstrap
        )
        # a warm start can change max_samples, so keep the size for the out-of-bag rows
        tree._n_samples_bootstrap = n_samples_bootstrap
        sample_counts = np.bincount(indices, minlength=n_samples)
        curr_sample_weight *= sample_counts

        if class_weight == "subsample":
            with catch_warnings():
                simplefilter("ignore", DeprecationWarning)
                curr_sample_weight *= compute_sample_weight("auto", y, indices=indices)
        elif class_weight == "balanced_subsample":
            curr_sample_weight *= compute_sample_weight("balanced", y, indices=indices)

        tree.fit(
            X,
            y=y,
            treatment=treatment,
            sample_weight=curr_sample_weight,
            check_input=True,
            prepare_data=False,
        )
    else:
        tree.fit(
            X,
            y=y,
            treatment=treatment,
            sample_weight=sample_weight,
            check_input=True,
            prepare_data=False,
        )

    return tree


class CausalRandomForestRegressor(SerializableLearner, ForestRegressor):
    """A random forest of :class:`CausalTreeRegressor` estimators.

    .. note::
        **Observational data needs inverse-propensity weights.** The causal criteria
        compare raw group means with no adjustment for treatment assignment, so a varying
        propensity biases both the splits and the leaf estimates. Pass inverse-propensity
        weights as ``sample_weight`` to ``fit``; see the note on
        :class:`CausalTreeRegressor` for the recipe and the measured effect.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        control_name: Union[int, str] = 0,
        criterion: str = "causal_mse",
        alpha: float = 0.05,
        max_depth: int = None,
        min_samples_split: int = 60,
        min_samples_leaf: int = 100,
        min_group_samples: int = 50,
        min_weight_fraction_leaf: float = 0.0,
        max_features: Union[int, float, str] = 1.0,
        max_leaf_nodes: int = None,
        min_impurity_decrease: float = float("-inf"),
        bootstrap: bool = True,
        oob_score: bool = False,
        n_jobs: int = None,
        random_state: int = None,
        verbose: int = 0,
        warm_start: bool = False,
        ccp_alpha: Union[float, str] = 0.0,
        groups_penalty: float = 0.0,
        max_samples: int = None,
        groups_cnt: bool = True,
        groups_cnt_mode: str = "nodes",
        honesty: bool = True,
        estimation_sample_size: float = 0.5,
        cv_folds: int = 5,
    ):
        """
        Initialize Random Forest of CausalTreeRegressors

        Args:
            n_estimators: (int, default=100)
                    Number of trees in the forest
            control_name: (str or int)
                    Name of control group
            criterion: ({"causal_mse", "standard_mse"}, default="causal_mse"):
                    Function to measure the quality of a split.
            alpha: (float)
                    The confidence level alpha of the ATE estimate and ITE bootstrap estimates
            max_depth: (int, default=None)
                    The maximum depth of the tree.
            min_samples_split: (int or float, default=2)
                The minimum number of samples required to split an internal node:
            min_samples_leaf: (int or float), default=100
                The minimum number of samples required to be at a leaf node.
            min_weight_fraction_leaf: (float, default=0.0)
                The minimum weighted fraction of the sum total of weights (of all
                the input samples) required to be at a leaf node.
            max_features: (int, float or {"auto", "sqrt", "log2"}, default=None)
                The number of features to consider when looking for the best split
            max_leaf_nodes: (int, default=None)
                Grow a tree with ``max_leaf_nodes`` in best-first fashion.
            min_impurity_decrease: (float, default=float("-inf")))
                A node will be split if this split induces a decrease of the impurity
                greater than or equal to this value.
            bootstrap : (bool, default=True)
                Whether bootstrap samples are used when building trees.
            oob_score : bool, default=False
                Whether to predict each row from the trees that did not draw it (needs
                ``bootstrap=True``). ``oob_prediction_`` then holds these treatment
                effects, in the shape of ``predict()``, and ``oob_score_`` the R^2 of the
                predicted outcomes in each row's own group. The score shows how well the
                forest predicts outcomes, not how accurate the treatment effects are.
                Not available with ``ccp_alpha="cv"``, which selects each tree's penalty
                also on rows that the tree did not draw. With ``warm_start=True``, pass
                the same rows in the same order to every ``fit``.
            n_jobs : int, default=None
                    The number of jobs to run in parallel.
            random_state : (int, RandomState instance or None, default=None)
                    Controls both the randomness of the bootstrapping of the samples used
                    when building trees (if ``bootstrap=True``) and the sampling of the
                    features to consider when looking for the best split at each node
                    (if ``max_features < n_features``).
            verbose : (int, default=0)
                    Controls the verbosity when fitting and predicting.
            warm_start : (bool, default=False)
                    When set to ``True``, reuse the solution of the previous call to fit
                    and add more estimators to the ensemble, otherwise, just fit a whole
                    new forest.
            ccp_alpha : (non-negative float, default=0.0)
                    Complexity parameter used for Minimal Cost-Complexity Pruning.

                    ``"cv"`` has every tree select its own penalty by
                    ``cv_folds``-fold cross-validation, completing the CT-H algorithm; see
                    :class:`CausalTreeRegressor`. Measured no gain on a forest: held-out
                    CATE RMSE went from 0.084 to 0.130 at ``sigma=0.5`` (+55%, 0 of 10
                    paired seeds better, 100 trees; +50% with 50 trees) and was unchanged
                    at ``sigma=2.0``, while the same setting on a single tree reduces RMSE
                    by 25% to 55%. Averaging across trees already removes the variance the
                    cross-validated pruning targets, so pruning each tree to a few leaves
                    adds bias and reduces ensemble diversity, at a larger cost when noise
                    is lower. Each tree also runs its own cross-validation, so fitting
                    costs roughly ``cv_folds`` times as much.
            groups_penalty: (float, default=0.0)
                    Penalty on splits that leave treatment and control groups of unequal size in a node. It is
                    multiplied by ``|n_t - n_c| / (n_t + n_c)``, averaged over the treatment groups, and for
                    ``causal_mse`` and ``standard_mse`` by the outcome variance within the groups, so its strength
                    does not depend on the sample size or the units of the outcome.
            max_samples : (int or float, default=None)
                    If bootstrap is True, the number of samples to draw from X
                    to train each base estimator.
            groups_cnt: (bool), count treatment and control groups for each node/leaf
            groups_cnt_mode: (str, 'nodes', 'leaves'), mode for samples counting
            honesty: (bool, default=True)
                    Grow every tree with :class:`CausalTreeRegressor`'s honest approach:
                    each tree splits its sample in two, grows its structure on one half
                    and re-estimates its leaf outcome means on the other. Each tree draws
                    its own split from its own ``random_state``. On by default, matching
                    ``grf``'s ``honesty = TRUE`` and EconML's ``honest=True``; pass
                    ``honesty=False`` for the pre-0.18 behavior.

                    With ``bootstrap=True`` the two mechanisms compose rather than
                    replace each other: the bootstrap counts arrive as the tree's
                    ``sample_weight``, so they weight both the structure fit and the leaf
                    re-estimation, and out-of-bag rows (count 0) contribute to neither
                    half. This is not the subsample-without-replacement scheme of
                    :cite:`athey2019generalized`; set ``bootstrap=False`` for an honest
                    split alone.
            estimation_sample_size: (float, default=0.5)
                    Fraction of each tree's sample held out for leaf re-estimation when
                    ``honesty=True``. Ignored otherwise.
            cv_folds: (int, default=5)
                    Folds each tree uses to select its penalty when ``ccp_alpha="cv"``.
                    Ignored otherwise.
        """
        self._estimator = CausalTreeRegressor(
            control_name=control_name,
            criterion=criterion,
            groups_cnt=groups_cnt,
            groups_cnt_mode=groups_cnt_mode,
        )

        _estimator_key = (
            "estimator"
            if Version(sklearn_version) >= Version("1.2.0")
            else "base_estimator"
        )
        _parent_args = {
            _estimator_key: self._estimator,
            "n_estimators": n_estimators,
            "estimator_params": (
                "criterion",
                "control_name",
                "max_depth",
                "min_samples_split",
                "min_weight_fraction_leaf",
                "max_features",
                "max_leaf_nodes",
                "min_impurity_decrease",
                "ccp_alpha",
                "groups_penalty",
                "min_samples_leaf",
                "min_group_samples",
                "random_state",
                "honesty",
                "estimation_sample_size",
                "cv_folds",
            ),
            "bootstrap": bootstrap,
            "oob_score": oob_score,
            "n_jobs": n_jobs,
            "random_state": random_state,
            "verbose": verbose,
            "warm_start": warm_start,
            "max_samples": max_samples,
        }

        super().__init__(**_parent_args)

        self.criterion = criterion
        self.control_name = control_name
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_group_samples = min_group_samples
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha
        self.groups_penalty = groups_penalty
        self.alpha = alpha
        self.groups_cnt = groups_cnt
        self.groups_cnt_mode = groups_cnt_mode
        self.honesty = honesty
        self.estimation_sample_size = estimation_sample_size
        self.cv_folds = cv_folds

    def _fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray = None,
    ):
        """
        Build a forest of trees from the training set (X, y).
        With modified _parallel_build_trees for Causal Trees used in BaseForest.fit()
        Source: https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/ensemble/_forest.py

        Parameters
        ----------
        X (np.ndarray): {array-like, sparse matrix} of shape (n_samples, n_features)
            The training input samples. Internally, its dtype will be converted
            to ``dtype=np.float32``. If a sparse matrix is provided, it will be
            converted into a sparse ``csc_matrix``.

        treatment (np.ndarray): treatment vector, includes control group

        y (np.ndarray): array-like of shape (n_samples,) or (n_samples, n_outputs)
            The target values (class labels in classification, real numbers in
            regression).

        sample_weight (np.ndarray): array-like of shape (n_samples,), default=None
            Sample weights. If None, then samples are equally weighted. Splits
            that would create child nodes with net zero or negative weight are
            ignored while searching for a split in each node. In the case of
            classification, splits are also ignored if they would result in any
            single class carrying a negative weight in either child node.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # Validate or convert input data
        if issparse(y):
            raise ValueError("sparse multilabel-indicator for y is not supported.")
        # NaNs are handled natively by the kernel trees (each fit with
        # ``check_input=True`` computes its own missing mask); keep them through
        # the forest-level validation. Non-NaN non-finite values are still rejected.
        check_X_params = dict(
            dtype=DTYPE, accept_sparse="csc", ensure_all_finite="allow-nan"
        )
        check_y_params = get_check_y_params()
        X, y = validate_data(
            self,
            X,
            y,
            multi_output=True,
            accept_sparse="csc",
            validate_separately=(check_X_params, check_y_params),
        )
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        if issparse(X):
            # Pre-sort indices to avoid that each individual tree of the
            # ensemble sorts the indices.
            X.sort_indices()

        y = np.atleast_1d(y)
        if y.ndim == 2 and y.shape[1] == 1:
            warn(
                "A column-vector y was passed when a 1d array was"
                " expected. Please change the shape of y to "
                "(n_samples,), for example using ravel().",
                DataConversionWarning,
                stacklevel=2,
            )

        if y.ndim == 1:
            y = np.reshape(y, (-1, 1))

        if self.criterion == "poisson":
            if np.any(y < 0):
                raise ValueError(
                    "Some value(s) of y are negative which is "
                    "not allowed for Poisson regression."
                )
            if np.sum(y) <= 0:
                raise ValueError(
                    "Sum of y is not strictly positive which "
                    "is necessary for Poisson regression."
                )
        groups = np.unique(treatment).size
        self.n_outputs_ = groups - 1
        self.max_outputs_ = self.n_outputs_ + groups
        if _SKLEARN_GE_19:
            # 1.9 requires sample_weight; for a regressor this returns (y, None)
            # regardless, so threading it through is harmless.
            y, expanded_class_weight = self._validate_y_class_weight(y, sample_weight)
        else:
            y, expanded_class_weight = self._validate_y_class_weight(y)

        if getattr(y, "dtype", None) != DOUBLE or not y.flags.contiguous:
            y = np.ascontiguousarray(y, dtype=DOUBLE)

        if expanded_class_weight is not None:
            if sample_weight is not None:
                sample_weight = sample_weight * expanded_class_weight
            else:
                sample_weight = expanded_class_weight

        if not self.bootstrap and self.max_samples is not None:
            raise ValueError(
                "`max_sample` cannot be set if `bootstrap=False`. "
                "Either switch to `bootstrap=True` or set "
                "`max_sample=None`."
            )
        elif self.bootstrap:
            if _SKLEARN_GE_19:
                n_samples_bootstrap = _get_n_samples_bootstrap(
                    n_samples=X.shape[0],
                    max_samples=self.max_samples,
                    sample_weight=None,
                )
            else:
                n_samples_bootstrap = _get_n_samples_bootstrap(
                    n_samples=X.shape[0], max_samples=self.max_samples
                )
        else:
            n_samples_bootstrap = None

        # Check parameters
        self._validate_estimator()

        if not self.bootstrap and self.oob_score:
            raise ValueError("Out of bag estimation only available if bootstrap=True")

        if not self.oob_score:
            # Results of an earlier fit do not describe the forest that this one leaves.
            for attribute in ("oob_score_", "oob_prediction_"):
                if hasattr(self, attribute):
                    delattr(self, attribute)

        random_state = check_random_state(self.random_state)

        if not self.warm_start or not hasattr(self, "estimators_"):
            # Free allocated memory, if any
            self.estimators_ = []

        n_more_estimators = self.n_estimators - len(self.estimators_)

        if n_more_estimators < 0:
            raise ValueError(
                "n_estimators=%d must be larger or equal to "
                "len(estimators_)=%d when warm_start==True"
                % (self.n_estimators, len(self.estimators_))
            )

        elif n_more_estimators == 0:
            warn(
                "Warm-start fitting without increasing n_estimators does not "
                "fit new trees."
            )
        else:
            if self.warm_start and len(self.estimators_) > 0:
                # We draw from the random state to get the random state we
                # would have got if we hadn't used a warm_start.
                random_state.randint(MAX_INT, size=len(self.estimators_))

            trees = [
                self._make_estimator(append=False, random_state=random_state)
                for _ in range(n_more_estimators)
            ]
            trees = Parallel(
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                **_joblib_parallel_args,
            )(
                delayed(_parallel_build_trees)(
                    tree=t,
                    forest=self,
                    X=X,
                    treatment=treatment,
                    y=y,
                    sample_weight=sample_weight,
                    tree_idx=i,
                    n_trees=len(trees),
                    verbose=self.verbose,
                    class_weight=self.class_weight,
                    n_samples_bootstrap=n_samples_bootstrap,
                )
                for i, t in enumerate(trees)
            )

            self.estimators_.extend(trees)

        if self.oob_score and (
            n_more_estimators > 0 or not hasattr(self, "oob_score_")
        ):
            self._set_causal_oob_attributes(X, y)

        if hasattr(self, "classes_") and self.n_outputs_ == 1:
            self.n_classes_ = self.n_classes_[0]
            self.classes_ = self.classes_[0]

        return self

    def _set_causal_oob_attributes(self, X: np.ndarray, y: np.ndarray):
        """Set ``oob_prediction_`` and ``oob_score_``.

        scikit-learn's version compares the predictions with ``y``. Here the trees
        predict treatment effects, and ``y`` has one column per group with a value only
        in the column of the row's own group. So the effects are stored, and the score
        compares the predicted outcome in the row's own group with the observed one.

        Args:
            X (np.ndarray): validated feature matrix, (n_samples, n_features)
            y (np.ndarray): outcomes by group from ``_prepare_data``, (n_samples, groups)
        """
        if issparse(X):
            X = X.tocsr()

        n_samples, n_groups = y.shape
        # Columns as in predict(with_outcomes=True): outcomes by group, then effects.
        oob_sum = np.zeros((n_samples, self.max_outputs_), dtype=np.float64)
        oob_count = np.zeros((n_samples, self.max_outputs_), dtype=np.int64)

        for tree in self.estimators_:
            n_drawn = getattr(tree, "_n_samples_bootstrap", None)
            if n_drawn is None:
                # An earlier fit with bootstrap=False or an older version grew the tree.
                continue
            drawn = _draw_bootstrap_indices(tree.random_state, n_samples, n_drawn)
            rows = np.flatnonzero(np.bincount(drawn, minlength=n_samples) == 0)
            if rows.size == 0:
                continue
            pred = tree.predict(X[rows], with_outcomes=True, check_input=False)
            # A leaf without rows of a group has no outcome (NaN) for that group.
            has_value = ~np.isnan(pred)
            oob_sum[rows] += np.where(has_value, pred, 0.0)
            oob_count[rows] += has_value

        oob_mean = np.full_like(oob_sum, np.nan)
        np.divide(oob_sum, oob_count, out=oob_mean, where=oob_count > 0)
        if np.isnan(oob_mean).any():
            warn(
                "Some rows have no out-of-bag prediction for every group, so their "
                "oob_prediction_ is NaN. oob_score_ leaves out rows without a prediction "
                "for their own group. More trees or larger leaves would reduce their "
                "number.",
                UserWarning,
            )

        effects = oob_mean[:, n_groups:]
        self.oob_prediction_ = effects.ravel() if effects.shape[1] == 1 else effects

        own_group = np.argmax(~np.isnan(y), axis=1)
        observed = y[np.arange(n_samples), own_group]
        predicted = oob_mean[np.arange(n_samples), own_group]
        scored = ~np.isnan(predicted)
        self.oob_score_ = (
            r2_score(observed[scored], predicted[scored])
            if scored.sum() > 1
            else np.nan
        )

    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray = None,
    ):
        """
        Fit Causal RandomForest

        Args:
            X: (np.ndarray), feature matrix
            treatment: (np.ndarray), treatment vector
            y: (np.ndarray), outcome vector
            sample_weight: (np.ndarray), sample weights. Pass inverse-propensity weights
                here on observational data — see the note on the class.

        Returns:
             self
        """
        kept_trees = getattr(self, "estimators_", []) if self.warm_start else []
        if self.oob_score and any(
            model.ccp_alpha == "cv" for model in [self, *kept_trees]
        ):
            raise ValueError(
                "oob_score=True is not available with ccp_alpha='cv': each tree selects "
                "its penalty also on rows that it did not draw, so its predictions for "
                "them would not be out-of-bag."
            )

        # The trees take their parameters from the forest when they are built, but the
        # template that prepares the data only got them in __init__.
        self._estimator.set_params(
            control_name=self.control_name,
            groups_cnt=self.groups_cnt,
            groups_cnt_mode=self.groups_cnt_mode,
        )
        X, y = self._estimator._prepare_data(X=X, treatment=treatment, y=y)
        return self._fit(X=X, treatment=treatment, y=y, sample_weight=sample_weight)

    def predict(self, X: np.ndarray, with_outcomes: bool = False) -> np.ndarray:
        """Predict individual treatment effects

        Args:
            X (np.ndarray): a feature matrix
            with_outcomes (bool), default=False,
                                  include outcomes Y_hat(X|T=0), Y_hat(X|T=1) along with individual treatment effect
        Returns:
           (np.ndarray): individual treatment effect (ITE), dim=(samples, groups-1)
                        or ITE with outcomes:
                        [Y_hat(X|T=0), Y_hat(X|T=1),...,Y_hat(X|T=n), ITE_1, ITE_2,...,ITE_n], dim=(samples, 2*groups-1)
        """
        if not with_outcomes:
            return super().predict(X)

        # As ForestRegressor.predict, but without changing the forest or its trees:
        # another thread may call predict() on them at the same time.
        check_is_fitted(self)
        X = self._validate_X_predict(X)

        n_jobs, _, _ = _partition_estimators(self.n_estimators, self.n_jobs)
        y_hat = np.zeros((X.shape[0], self.max_outputs_), dtype=DOUBLE)
        lock = Lock()

        def accumulate(tree):
            prediction = tree.predict(X, with_outcomes=True, check_input=False)
            with lock:
                y_hat[:] += prediction

        # scikit-learn's versions pass its configuration on to the threads.
        parallel.Parallel(n_jobs=n_jobs, verbose=self.verbose, require="sharedmem")(
            parallel.delayed(accumulate)(tree) for tree in self.estimators_
        )
        y_hat /= len(self.estimators_)
        return y_hat

    def calculate_error(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        inbag: np.ndarray = None,
        calibrate: bool = True,
        memory_constrained: bool = False,
        memory_limit: int = None,
    ) -> np.ndarray:
        """
        Calculate error bars from scikit-learn RandomForest estimators
        Source:
        https://github.com/scikit-learn-contrib/forest-confidence-interval

        Args:
            X_train: (np.ndarray), training subsample of feature matrix, (n_train_sample, n_features)
            X_test: (np.ndarray), test subsample of feature matrix, (n_train_sample, n_features)
            inbag: (ndarray, optional),
                    The inbag matrix that fit the data. If set to `None` (default) it
                    will be inferred from the forest. However, this only works for trees
                    for which bootstrapping was set to `True`. That is, if sampling was
                    done with replacement. Otherwise, users need to provide their own
                    inbag matrix.
            calibrate: (boolean, optional)
                    Whether to apply calibration to mitigate Monte Carlo noise.
                    Some variance estimates may be negative due to Monte Carlo effects if
                    the number of trees in the forest is too small. To use calibration,
                    Default: True
            memory_constrained: (boolean, optional)
                    Whether or not there is a restriction on memory. If False, it is
                    assumed that a ndarray of shape (n_train_sample,n_test_sample) fits
                    in main memory. Setting to True can actually provide a speedup if
                    memory_limit is tuned to the optimal range.
            memory_limit: (int, optional)
                    An upper bound for how much memory the intermediate matrices will take
                    up in Megabytes. This must be provided if memory_constrained=True.

        Returns:
            (np.ndarray), An array with the unbiased sampling variance for a RandomForest object.

        Note:
            This method delegates to ``forestci`` (forest-confidence-interval), which
            calls scikit-learn's private ``_get_n_samples_bootstrap`` and
            ``_generate_sample_indices`` with their pre-1.9 signatures. Under
            scikit-learn >= 1.9 those helpers require an extra ``sample_weight``
            argument, so ``forestci`` (<= 0.7) would raise ``TypeError`` here. As a
            temporary measure this call runs inside ``_forestci_sklearn19_compat()``,
            which patches those helpers to pass ``sample_weight=None`` (the pre-1.9
            uniform-bootstrap default, so results are unchanged), pending the upstream
            fix (forest-confidence-interval#122) and a ``forestci`` pin bump. The shim
            is not thread-safe (see its docstring). See
            https://github.com/uber/causalml/issues/906.
        """
        if self.n_outputs_ != 1:
            raise NotImplementedError(
                f"forestci supports n_outputs=1. n_outputs={self.n_outputs_}"
            )

        with _forestci_sklearn19_compat():
            var = fci.random_forest_error(
                self,
                X_train,
                X_test,
                inbag=inbag,
                calibrate=calibrate,
                memory_constrained=memory_constrained,
                memory_limit=memory_limit,
            )
        return var
