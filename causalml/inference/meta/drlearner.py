from copy import deepcopy
import hashlib
import logging
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from sklearn.model_selection import KFold, StratifiedKFold
from tqdm import tqdm

try:
    from xgboost import XGBRegressor
except ValueError as exc:
    from causalml.exceptions import handle_xgboost_error

    handle_xgboost_error(exc)

from causalml.inference.meta.base import BaseLearner, LearnerKwargsMixin
from causalml.inference.meta.utils import (
    _bootstrap_indices,
    check_treatment_vector,
    check_p_conditions,
    collect_if_lazy,
    filter_mask,
    filter_index,
    n_rows,
    predict_positive_proba,
    to_numpy,
)
from causalml.metrics import regression_metrics, classification_metrics
from causalml.propensity import _validate_clip_bounds, compute_propensity_score

logger = logging.getLogger("causalml")


def _canonical_csr(X):
    """The CSR matrix of X with sorted indices and no duplicate or explicit zero entries,
    so that equal matrices are stored in the same way. X itself does not change."""
    X = sparse.csr_matrix(X)
    if not X.has_canonical_format or not X.data.all():
        X = X.copy()
        X.sum_duplicates()
        X.eliminate_zeros()
    return X


def _feature_hashes(X):
    """Hash each feature row independently, ignoring the DataFrame index."""
    if sparse.issparse(X):
        # Combine (column, value) pairs within each CSR row without densifying X.
        X = _canonical_csr(X)
        entries = pd.DataFrame({"column": X.indices, "value": X.data})
        hashes = pd.util.hash_pandas_object(entries, index=False).to_numpy()
        nonempty = np.diff(X.indptr) > 0
        rows = np.zeros(X.shape[0], dtype=np.uint64)
        rows[nonempty] = np.add.reduceat(hashes, X.indptr[:-1][nonempty])
        return rows
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(to_numpy(X))
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def _row_order(X, treatment, y, p):
    """Identify a permutation of the fitting observations, including duplicates."""
    rows = pd.DataFrame({"X": _feature_hashes(X), "treatment": treatment, "y": y})
    keys = pd.util.hash_pandas_object(rows, index=False).to_numpy()
    # Propensities only break ties between otherwise identical observations.
    scores = (
        [to_numpy(p[g]) for g in sorted(p)] if isinstance(p, dict) else [to_numpy(p)]
    )
    order = np.lexsort((*scores, keys))
    return hashlib.sha256(keys[order].tobytes()).digest(), order


def _data_fingerprint(X, treatment):
    """Digest of the feature values, treatment and row order of a data set."""
    digest = hashlib.sha256()
    if sparse.issparse(X):
        X = _canonical_csr(X)
        for part in (np.asarray(X.shape), X.data, X.indices, X.indptr):
            digest.update(np.ascontiguousarray(part).tobytes())
    else:
        # Hash by row so string, categorical and nullable columns work too.
        digest.update(_feature_hashes(X).tobytes())
    digest.update("\x1f".join(map(str, treatment)).encode())
    return digest.hexdigest()


class BaseDRLearner(BaseLearner):
    """A parent class for DR-learner regressor classes.

    A DR-learner estimates treatment effects with machine learning models.

    Details of DR-learner are available at `Kennedy (2020) <https://arxiv.org/abs/2004.14497>`_.
    """

    def __init__(
        self,
        learner=None,
        control_outcome_learner=None,
        treatment_outcome_learner=None,
        treatment_effect_learner=None,
        ate_alpha=0.05,
        control_name=0,
        p_clip_bounds=(0.02, 0.98),
    ):
        """Initialize a DR-learner.

        Args:
            learner (optional): a model to estimate outcomes and treatment effects in both the control and treatment
                groups
            control_outcome_learner (optional): a model to estimate outcomes in the control group
            treatment_outcome_learner (optional): a model to estimate outcomes in the treatment group
            treatment_effect_learner (optional): a model to estimate treatment effects in the treatment group
            ate_alpha (float, optional): the confidence level alpha of the ATE estimate
            control_name (str or int, optional): name of control group
            p_clip_bounds (tuple, optional): lower and upper bounds for clipping propensity scores,
                estimated or user-supplied, before they are inverted in the doubly robust
                pseudo-outcome and the ATE standard error, as in
                ``causalml.metrics.cate_scoring.compute_dr_pseudo_outcomes``. Default (0.02, 0.98)

        Note: arguments are stored verbatim (scikit-learn convention) so that
        ``get_params`` / ``clone`` work correctly. Model construction is deferred
        to ``fit()``. Per the scikit-learn convention, ``__init__`` does not
        validate or raise — validation happens in ``fit()``.
        """
        # Store verbatim — no deepcopy, no logic (scikit-learn convention).
        self.learner = learner
        self.control_outcome_learner = control_outcome_learner
        self.treatment_outcome_learner = treatment_outcome_learner
        self.treatment_effect_learner = treatment_effect_learner
        self.ate_alpha = ate_alpha
        self.control_name = control_name
        self.p_clip_bounds = p_clip_bounds
        # Sentinel so estimate_ate(pretrain=True) raises a clean ValueError
        # instead of AttributeError when called before fit().
        self.propensity = {}

    def _make_split_indices(self, treatment, y, seed):
        """Create the three cross-fitting partitions."""
        cv = KFold(n_splits=3, shuffle=True, random_state=seed)
        return [index for _, index in cv.split(y)]

    def fit(self, X, treatment, y, p=None, seed=None):
        """Fit the inference model.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
                A pl.LazyFrame is collected once at the start of this method; the
                feature matrix is otherwise kept in its native format throughout,
                including the KFold partitions (sliced via :func:`filter_index`).
            treatment (np.array, pd.Series, or pl.Series): a treatment vector
            y (np.array, pd.Series, or pl.Series): an outcome vector
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None will run ElasticNetPropensityModel() to generate the propensity scores.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
            seed (int): random seed for cross-fitting
        """
        X = collect_if_lazy(X)
        if (self.learner is None) and (
            (self.control_outcome_learner is None)
            or (self.treatment_outcome_learner is None)
            or (self.treatment_effect_learner is None)
        ):
            raise ValueError(
                "Either `learner` or all three of `control_outcome_learner`, "
                "`treatment_outcome_learner`, and `treatment_effect_learner` "
                "must be specified."
            )
        _validate_clip_bounds(self.p_clip_bounds)
        check_treatment_vector(treatment, self.control_name)
        treatment_np = to_numpy(treatment)
        y_np = to_numpy(y)

        self.t_groups = np.unique(treatment_np[treatment_np != self.control_name])
        self.t_groups.sort()
        self._classes = {group: i for i, group in enumerate(self.t_groups)}

        # Resolve base models from stored constructor args (scikit-learn convention).
        _control_outcome_learner = (
            self.control_outcome_learner
            if self.control_outcome_learner is not None
            else deepcopy(self.learner)
        )
        _treatment_outcome_learner = (
            self.treatment_outcome_learner
            if self.treatment_outcome_learner is not None
            else deepcopy(self.learner)
        )
        _treatment_effect_learner = (
            self.treatment_effect_learner
            if self.treatment_effect_learner is not None
            else deepcopy(self.learner)
        )

        # The estimator splits the data into 3 partitions for cross-fit on the propensity score estimation,
        # the outcome regression, and the treatment regression on the doubly robust estimates. The use of
        # the partitions is rotated so we do not lose on the sample size.
        if seed is None:
            seed = np.random.randint(np.iinfo(np.int32).max)
        # Kept to recompute the out-of-fold outcome predictions in estimate_ate().
        self._cv_seed = seed
        self._fit_data = _data_fingerprint(X, treatment_np)
        split_indices = self._make_split_indices(
            treatment=treatment_np,
            y=y_np,
            seed=seed,
        )

        self.models_mu_c = [
            deepcopy(_control_outcome_learner),
            deepcopy(_control_outcome_learner),
            deepcopy(_control_outcome_learner),
        ]
        self.models_mu_t = {
            group: [
                deepcopy(_treatment_outcome_learner),
                deepcopy(_treatment_outcome_learner),
                deepcopy(_treatment_outcome_learner),
            ]
            for group in self.t_groups
        }
        self.models_tau = {
            group: [
                deepcopy(_treatment_effect_learner),
                deepcopy(_treatment_effect_learner),
                deepcopy(_treatment_effect_learner),
            ]
            for group in self.t_groups
        }
        if p is None:
            self.propensity = {
                group: np.zeros(y_np.shape[0]) for group in self.t_groups
            }
            self._propensity_data = self._fit_data
        else:
            # Estimated propensities from an earlier fit belong to other data.
            self.propensity = {}
            self._propensity_data = None

        for ifold in range(3):
            treatment_idx = split_indices[ifold]
            outcome_idx = split_indices[(ifold + 1) % 3]
            tau_idx = split_indices[(ifold + 2) % 3]

            treatment_treat = filter_index(treatment, treatment_idx)
            treatment_out_np = treatment_np[outcome_idx]
            treatment_tau_np = treatment_np[tau_idx]
            treatment_treat_np = treatment_np[treatment_idx]

            y_out = y_np[outcome_idx]
            y_tau = y_np[tau_idx]

            X_treat = filter_index(X, treatment_idx)
            X_out = filter_index(X, outcome_idx)
            X_tau = filter_index(X, tau_idx)

            if p is None:
                logger.info("Generating propensity score")
                cur_p = dict()

                for group in self.t_groups:
                    mask = (treatment_treat_np == group) | (
                        treatment_treat_np == self.control_name
                    )
                    X_filt = filter_mask(X_treat, mask)
                    w_filt = (treatment_treat_np[mask] == group).astype(int)
                    w = (treatment_tau_np == group).astype(int)
                    cur_p[group], _ = compute_propensity_score(
                        X=X_filt, treatment=w_filt, X_pred=X_tau, treatment_pred=w
                    )
                    self.propensity[group][tau_idx] = cur_p[group]
            else:
                cur_p = dict()
                if isinstance(p, (np.ndarray, pd.Series)):
                    cur_p = {self.t_groups[0]: to_numpy(p)[tau_idx]}
                else:
                    cur_p = {g: to_numpy(prop)[tau_idx] for g, prop in p.items()}
                check_p_conditions(cur_p, self.t_groups)

            logger.info("Generate outcome regressions")
            self.models_mu_c[ifold].fit(
                filter_mask(X_out, treatment_out_np == self.control_name),
                y_out[treatment_out_np == self.control_name],
            )
            for group in self.t_groups:
                self.models_mu_t[group][ifold].fit(
                    filter_mask(X_out, treatment_out_np == group),
                    y_out[treatment_out_np == group],
                )

            logger.info("Fit pseudo outcomes from the DR formula")

            for group in self.t_groups:
                mask = (treatment_tau_np == group) | (
                    treatment_tau_np == self.control_name
                )
                X_filt = filter_mask(X_tau, mask)
                y_filt = y_tau[mask]
                w_filt = (treatment_tau_np[mask] == group).astype(int)
                p_filt = np.clip(cur_p[group][mask], *self.p_clip_bounds)
                mu_t = self._predict_outcome(self.models_mu_t[group][ifold], X_filt)
                mu_c = self._predict_outcome(self.models_mu_c[ifold], X_filt)
                dr = (
                    (w_filt - p_filt)
                    / p_filt
                    / (1 - p_filt)
                    * (y_filt - mu_t * w_filt - mu_c * (1 - w_filt))
                    + mu_t
                    - mu_c
                )
                self.models_tau[group][ifold].fit(X_filt, dr)

        # Keep only the fold number per sorted observation, not the training
        # data or predictions. This preserves the seeded split used during fit.
        digest, order = _row_order(
            X, treatment_np, y_np, self.propensity if p is None else p
        )
        folds = np.empty(len(y_np), dtype=np.uint8)
        for fold, indices in enumerate(split_indices):
            folds[indices] = fold
        self._fit_folds = (digest, folds[order])
        return self

    def _predict_outcome(self, model, X):
        return model.predict(X)

    def _match_folds(self, X, treatment, y, p):
        """Return the training fold of each evaluation row, or None for new data."""
        fit_digest, fit_folds = self._fit_folds
        if len(y) != len(fit_folds):
            return None
        digest, order = _row_order(X, treatment, y, p)
        if digest != fit_digest:
            return None
        folds = np.empty_like(fit_folds)
        folds[order] = fit_folds
        return folds

    def _out_of_fold_outcomes(self, X, folds=None):
        """Outcome predictions for the rows fit() saw, each from the fold models
        that fit() used for its pseudo-outcome, which were fit without its fold."""
        n = n_rows(X)
        if folds is None:
            cv = KFold(n_splits=3, shuffle=True, random_state=self._cv_seed)
            split_indices = [index for _, index in cv.split(np.zeros(n))]
        else:
            split_indices = [np.flatnonzero(folds == i) for i in range(3)]
        yhat_c = np.zeros(n)
        yhat_ts = {group: np.zeros(n) for group in self.t_groups}
        for ifold in range(3):
            tau_idx = split_indices[(ifold + 2) % 3]
            X_tau = filter_index(X, tau_idx)
            yhat_c[tau_idx] = self._predict_outcome(self.models_mu_c[ifold], X_tau)
            for group in self.t_groups:
                yhat_ts[group][tau_idx] = self._predict_outcome(
                    self.models_mu_t[group][ifold], X_tau
                )
        return yhat_c, yhat_ts

    def bootstrap(self, X, treatment, y, p=None, size=None, rng=None, seed=None):
        """Runs a single bootstrap with optional deterministic cross-fit seed.

        Args:
            X (np.matrix, np.array, pd.DataFrame, or pl.DataFrame): a feature matrix.
                Resampled natively via :func:`filter_index`.
            treatment (np.array): a treatment vector (numpy)
            y (np.array): an outcome vector (numpy)
            p (dict, optional): a dict of {treatment group: propensity scores (numpy)}
            size (int, optional): draws with replacement. None uses the number of rows in X.
            rng (np.random.Generator, optional): random number generator for
                deterministic resampling
            seed (int, optional): random seed for cross-fitting within the
                resampled fit() call
        Returns:
            (numpy.ndarray): Predictions of treatment effects on the full X
                from a model trained on the resampled subset.
        """
        idxs = _bootstrap_indices(X, size, rng)
        X_b = filter_index(X, idxs)

        if p is not None:
            p_b = {group: filter_index(_p, idxs) for group, _p in p.items()}
        else:
            p_b = None

        treatment_b = filter_index(treatment, idxs)
        y_b = filter_index(y, idxs)
        self.fit(X=X_b, treatment=treatment_b, y=y_b, p=p_b, seed=seed)
        return self.predict(X=X, p=p)

    def predict(
        self, X, treatment=None, y=None, p=None, return_components=False, verbose=True
    ):
        """Predict treatment effects.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
                A pl.LazyFrame is collected once at the start of this method.
            treatment (np.array, pd.Series, or pl.Series, optional): a treatment vector
            y (np.array, pd.Series, or pl.Series, optional): an outcome vector
            verbose (bool, optional): whether to output progress logs
        Returns:
            (numpy.ndarray): Predictions of treatment effects.
        """
        X = collect_if_lazy(X)

        te = np.zeros((n_rows(X), self.t_groups.shape[0]))
        yhat_ts = {}

        yhat_c = np.r_[[model.predict(X) for model in self.models_mu_c]].mean(axis=0)
        yhat_cs = {group: yhat_c for group in self.t_groups}

        for i, group in enumerate(self.t_groups):
            models_tau = self.models_tau[group]
            _te = np.r_[[model.predict(X) for model in models_tau]].mean(axis=0)
            te[:, i] = np.ravel(_te)
            yhat_ts[group] = np.r_[
                [model.predict(X) for model in self.models_mu_t[group]]
            ].mean(axis=0)

            if (y is not None) and (treatment is not None) and verbose:
                treatment_np = to_numpy(treatment)
                mask = (treatment_np == group) | (treatment_np == self.control_name)
                treatment_filt_np = treatment_np[mask]
                y_filt = to_numpy(filter_mask(y, mask))
                w = (treatment_filt_np == group).astype(int)

                yhat = np.zeros_like(y_filt, dtype=float)
                yhat[w == 0] = yhat_c[mask][w == 0]
                yhat[w == 1] = yhat_ts[group][mask][w == 1]

                logger.info("Error metrics for group {}".format(group))
                regression_metrics(y_filt, yhat, w)

        if not return_components:
            return te
        else:
            return te, yhat_cs, yhat_ts

    def fit_predict(
        self,
        X,
        treatment,
        y,
        p=None,
        return_ci=False,
        n_bootstraps=1000,
        bootstrap_size=None,
        return_components=False,
        verbose=True,
        seed=None,
    ):
        """Fit the treatment effect and outcome models of the DR learner and predict treatment effects.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix
            treatment (np.array, pd.Series, or pl.Series): a treatment vector
            y (np.array, pd.Series, or pl.Series): an outcome vector
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None will run ElasticNetPropensityModel() to generate the propensity scores.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
            return_ci (bool): whether to return confidence intervals
            n_bootstraps (int): number of bootstrap iterations
            bootstrap_size (int, optional): draws per bootstrap. None uses the number
                of rows in X. Intervals are not rescaled for other sizes.
            return_components (bool, optional): whether to return outcome for treatment and control seperately
            verbose (str): whether to output progress logs
            seed (int): random seed for cross-fitting
        Returns:
            (numpy.ndarray): Predictions of treatment effects.
        """
        if return_ci and return_components:
            raise ValueError("return_ci and return_components cannot both be True.")
        X = collect_if_lazy(X)
        self.fit(X, treatment, y, p, seed)

        if p is None:
            p = self.propensity

        check_p_conditions(p, self.t_groups)
        if isinstance(p, (np.ndarray, pd.Series)):
            p = {self.t_groups[0]: to_numpy(p)}
        elif isinstance(p, dict):
            p = {k: to_numpy(v) for k, v in p.items()}

        te = self.predict(
            X,
            treatment=treatment,
            y=y,
            return_components=return_components,
            verbose=verbose,
        )

        if not return_ci:
            return te
        else:
            treatment_np = to_numpy(treatment)
            y_np = to_numpy(y)

            t_groups_global = self.t_groups
            _classes_global = self._classes
            models_mu_c_global = deepcopy(self.models_mu_c)
            models_mu_t_global = deepcopy(self.models_mu_t)
            models_tau_global = deepcopy(self.models_tau)
            propensity_global = self.propensity
            propensity_data_global = self._propensity_data
            fit_data_global, cv_seed_global = self._fit_data, self._cv_seed
            fit_folds_global = self._fit_folds
            te_bootstraps = np.zeros(
                shape=(n_rows(X), self.t_groups.shape[0], n_bootstraps)
            )
            rng = np.random.default_rng(seed) if seed is not None else None

            logger.info("Bootstrap Confidence Intervals")
            for i in tqdm(range(n_bootstraps)):
                bootstrap_seed = (
                    int(rng.integers(np.iinfo(np.int32).max))
                    if rng is not None
                    else None
                )
                te_b = self.bootstrap(
                    X,
                    treatment_np,
                    y_np,
                    p,
                    size=bootstrap_size,
                    rng=rng,
                    seed=bootstrap_seed,
                )
                te_bootstraps[:, :, i] = te_b

            te_lower = np.percentile(te_bootstraps, (self.ate_alpha / 2) * 100, axis=2)
            te_upper = np.percentile(
                te_bootstraps, (1 - self.ate_alpha / 2) * 100, axis=2
            )

            self.t_groups = t_groups_global
            self._classes = _classes_global
            self.models_mu_c = deepcopy(models_mu_c_global)
            self.models_mu_t = deepcopy(models_mu_t_global)
            self.models_tau = deepcopy(models_tau_global)
            self.propensity = propensity_global
            self._propensity_data = propensity_data_global
            self._fit_data, self._cv_seed = fit_data_global, cv_seed_global
            self._fit_folds = fit_folds_global

            return (te, te_lower, te_upper)

    def estimate_ate(
        self,
        X,
        treatment,
        y,
        p=None,
        bootstrap_ci=False,
        n_bootstraps=1000,
        bootstrap_size=None,
        seed=None,
        pretrain=False,
    ):
        """Estimate the Average Treatment Effect (ATE).

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix
            treatment (np.array, pd.Series, or pl.Series): a treatment vector
            y (np.array, pd.Series, or pl.Series): an outcome vector
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None will run ElasticNetPropensityModel() to generate the propensity scores.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
            bootstrap_ci (bool): whether run bootstrap for confidence intervals
            n_bootstraps (int): number of bootstrap iterations
            bootstrap_size (int, optional): draws per bootstrap. None uses the number
                of rows in X. Intervals are not rescaled for other sizes.
            seed (int): random seed for cross-fitting
            pretrain (bool): whether a model has been fit, default False.
        Returns:
            The mean and confidence interval (LB, UB) of the ATE estimate. Without
            ``bootstrap_ci``, the standard error is the standard deviation of the
            doubly robust influence function over the treated and control rows,
            divided by the square root of their number. On the data ``fit()`` saw,
            the outcome predictions in it are out-of-fold, as in the pseudo-outcomes.
            Passing the training rows in a different order with ``pretrain=True``
            preserves their original folds. Supply ``p`` in the new row order.
            Cached propensity scores are only used in the original order.
        """
        X = collect_if_lazy(X)

        if pretrain:
            if not hasattr(self, "t_groups"):
                raise ValueError(
                    "No fitted model found. Call fit() before estimate_ate(pretrain=True)."
                )
            te, yhat_cs, yhat_ts = self.predict(
                X, treatment, y, p, return_components=True
            )
        else:
            te, yhat_cs, yhat_ts = self.fit_predict(
                X, treatment, y, p, return_components=True, seed=seed
            )

        treatment_np = to_numpy(treatment)
        y_np = to_numpy(y)
        # Cached propensities are positional, even when we can recover the
        # original outcome folds for a permutation of the training rows.
        if p is None:
            if getattr(self, "_propensity_data", None) != _data_fingerprint(
                X, treatment_np
            ):
                raise ValueError(
                    "No propensity scores for the rows of X. Pass p to "
                    "estimate_ate() when X is not the data the model was fit on, "
                    "or when the model was fit with p."
                )
            p = self.propensity
        else:
            check_p_conditions(p, self.t_groups)
        if isinstance(p, dict):
            p = {k: to_numpy(v) for k, v in p.items()}
        else:
            p = {self.t_groups[0]: to_numpy(p)}

        for group in self.t_groups:
            if group not in p or p[group].shape[0] != y_np.shape[0]:
                raise ValueError(
                    "No propensity scores for the rows of X. Pass p to "
                    "estimate_ate() when X is not the data the model was fit on, "
                    "or when the model was fit with p."
                )

        # Only training observations need held-out predictions. On unseen data
        # keep the fold averages from predict().
        folds = None
        if not pretrain:
            training_rows = True
        elif getattr(self, "_fit_folds", None) is not None:
            folds = self._match_folds(X, treatment_np, y_np, p)
            training_rows = folds is not None
        else:
            # Models saved before fold tracking only recognize the fitting order.
            training_rows = getattr(self, "_fit_data", None) == _data_fingerprint(
                X, treatment_np
            )
        if training_rows:
            yhat_c, yhat_ts = self._out_of_fold_outcomes(X, folds)
            yhat_cs = {group: yhat_c for group in self.t_groups}

        ate = np.zeros(self.t_groups.shape[0])
        ate_lb = np.zeros(self.t_groups.shape[0])
        ate_ub = np.zeros(self.t_groups.shape[0])

        for i, group in enumerate(self.t_groups):
            _ate = te[:, i].mean()

            mask = (treatment_np == group) | (treatment_np == self.control_name)
            treatment_filt = treatment_np[mask]
            w = (treatment_filt == group).astype(int)

            yhat_c = yhat_cs[group][mask]
            yhat_t = yhat_ts[group][mask]
            y_filt = y_np[mask]
            p_filt = np.clip(p[group][mask], *self.p_clip_bounds)

            # Influence function of the doubly robust (AIPW) ATE, weighted by
            # the same propensity scores as the DR pseudo-outcomes in fit().
            psi = (
                yhat_t
                - yhat_c
                + w * (y_filt - yhat_t) / p_filt
                - (1 - w) * (y_filt - yhat_c) / (1 - p_filt)
            )
            se = psi.std() / np.sqrt(y_filt.shape[0])

            _ate_lb = _ate - se * norm.ppf(1 - self.ate_alpha / 2)
            _ate_ub = _ate + se * norm.ppf(1 - self.ate_alpha / 2)

            ate[i] = _ate
            ate_lb[i] = _ate_lb
            ate_ub[i] = _ate_ub

        if not bootstrap_ci:
            return ate, ate_lb, ate_ub
        else:
            t_groups_global = self.t_groups
            _classes_global = self._classes
            models_mu_c_global = deepcopy(self.models_mu_c)
            models_mu_t_global = deepcopy(self.models_mu_t)
            models_tau_global = deepcopy(self.models_tau)
            propensity_global = self.propensity
            propensity_data_global = self._propensity_data
            fit_data_global, cv_seed_global = self._fit_data, self._cv_seed
            fit_folds_global = getattr(self, "_fit_folds", None)

            logger.info("Bootstrap Confidence Intervals for ATE")
            ate_bootstraps = np.zeros(shape=(self.t_groups.shape[0], n_bootstraps))
            rng = np.random.default_rng(seed) if seed is not None else None

            for n in tqdm(range(n_bootstraps)):
                bootstrap_seed = (
                    int(rng.integers(np.iinfo(np.int32).max))
                    if rng is not None
                    else None
                )
                cate_b = self.bootstrap(
                    X,
                    treatment_np,
                    y_np,
                    p,
                    size=bootstrap_size,
                    rng=rng,
                    seed=bootstrap_seed,
                )
                ate_bootstraps[:, n] = cate_b.mean(axis=0)

            ate_lower = np.percentile(
                ate_bootstraps, (self.ate_alpha / 2) * 100, axis=1
            )
            ate_upper = np.percentile(
                ate_bootstraps, (1 - self.ate_alpha / 2) * 100, axis=1
            )

            self.t_groups = t_groups_global
            self._classes = _classes_global
            self.models_mu_c = deepcopy(models_mu_c_global)
            self.models_mu_t = deepcopy(models_mu_t_global)
            self.models_tau = deepcopy(models_tau_global)
            self.propensity = propensity_global
            self._propensity_data = propensity_data_global
            self._fit_data, self._cv_seed = fit_data_global, cv_seed_global
            self._fit_folds = fit_folds_global
            return ate, ate_lower, ate_upper


class BaseDRRegressor(BaseDRLearner):
    """A parent class for DR-learner regressor classes."""

    def __init__(
        self,
        learner=None,
        control_outcome_learner=None,
        treatment_outcome_learner=None,
        treatment_effect_learner=None,
        ate_alpha=0.05,
        control_name=0,
        p_clip_bounds=(0.02, 0.98),
    ):
        super().__init__(
            learner=learner,
            control_outcome_learner=control_outcome_learner,
            treatment_outcome_learner=treatment_outcome_learner,
            treatment_effect_learner=treatment_effect_learner,
            ate_alpha=ate_alpha,
            control_name=control_name,
            p_clip_bounds=p_clip_bounds,
        )


class BaseDRClassifier(BaseDRLearner):
    """A parent class for DR-learner classifier classes."""

    def __init__(
        self,
        learner=None,
        control_outcome_learner=None,
        treatment_outcome_learner=None,
        treatment_effect_learner=None,
        ate_alpha=0.05,
        control_name=0,
        p_clip_bounds=(0.02, 0.98),
    ):
        super().__init__(
            learner=learner,
            control_outcome_learner=control_outcome_learner,
            treatment_outcome_learner=treatment_outcome_learner,
            treatment_effect_learner=treatment_effect_learner,
            ate_alpha=ate_alpha,
            control_name=control_name,
            p_clip_bounds=p_clip_bounds,
        )

    def _make_split_indices(self, treatment, y, seed):
        """Create cross-fitting partitions for classifier outcome models."""
        treatment = np.asarray(treatment)
        y = np.asarray(y)

        def valid_training_splits(split_indices):
            for test_idx in split_indices:
                train_mask = np.ones(len(y), dtype=bool)
                train_mask[test_idx] = False

                for arm in np.unique(treatment):
                    arm_mask = treatment == arm

                    # Preserve support for treatment arms with a constant outcome.
                    if np.unique(y[arm_mask]).size < 2:
                        continue

                    if np.unique(y[train_mask & arm_mask]).size < 2:
                        return False

            return True

        # Preserve the original KFold behavior whenever it is valid.
        cv = KFold(n_splits=3, shuffle=True, random_state=seed)
        split_indices = [test_idx for _, test_idx in cv.split(y)]

        if valid_training_splits(split_indices):
            return split_indices

        # KFold produced a training partition without both outcome classes.
        # Retry with joint treatment/outcome stratification.
        joint_keys = list(zip(treatment.tolist(), y.tolist()))
        key_to_label = {
            key: index for index, key in enumerate(dict.fromkeys(joint_keys))
        }
        joint_labels = np.asarray(
            [key_to_label[key] for key in joint_keys],
            dtype=int,
        )

        # Count only combinations that actually occur in the data.
        joint_counts = np.bincount(joint_labels)

        if joint_counts.min() < 3:
            raise ValueError(
                "BaseDRClassifier requires at least 3 observations in every "
                "observed treatment/outcome combination for stratified "
                "3-fold cross-fitting. The smallest combination contains "
                f"{joint_counts.min()} observations."
            )

        cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=seed,
        )

        split_indices = [
            test_idx for _, test_idx in cv.split(np.zeros(len(y)), joint_labels)
        ]

        if not valid_training_splits(split_indices):
            raise ValueError(
                "Unable to construct valid cross-fitting partitions containing "
                "both outcome classes in every treatment arm with variable "
                "outcomes."
            )

        return split_indices

    def _predict_outcome(self, model, X):
        return predict_positive_proba(model, X)

    def predict(
        self, X, treatment=None, y=None, p=None, return_components=False, verbose=True
    ):
        """Predict treatment effects (classifier variant — uses predict_proba for outcomes).

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
                A pl.LazyFrame is collected once at the start of this method.
            treatment (np.array, pd.Series, or pl.Series, optional): a treatment vector. Used for computing
                classification metrics when y is also provided.
            y (np.array, pd.Series, or pl.Series, optional): an outcome vector. Used for computing
                classification metrics when treatment is also provided.
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1). Currently not used in prediction but kept for API consistency.
            return_components (bool, optional): whether to return outcome probabilities for treatment and control
                groups separately. Defaults to False.
            verbose (bool, optional): whether to output progress logs. Defaults to True.
        Returns:
            (numpy.ndarray): predictions of treatment effects. If ``return_components``
            is True, also returns a dict of predicted probabilities for the control
            group (``yhat_cs``) and a dict for the treatment group (``yhat_ts``).
        """
        X = collect_if_lazy(X)

        te = np.zeros((n_rows(X), self.t_groups.shape[0]))
        yhat_ts = {}

        yhat_c = np.r_[
            [predict_positive_proba(model, X) for model in self.models_mu_c]
        ].mean(axis=0)
        yhat_cs = {group: yhat_c for group in self.t_groups}

        for i, group in enumerate(self.t_groups):
            models_tau = self.models_tau[group]
            _te = np.r_[[model.predict(X) for model in models_tau]].mean(axis=0)
            te[:, i] = np.ravel(_te)
            yhat_ts[group] = np.r_[
                [predict_positive_proba(model, X) for model in self.models_mu_t[group]]
            ].mean(axis=0)

            if (y is not None) and (treatment is not None) and verbose:
                treatment_np = to_numpy(treatment)
                mask = (treatment_np == group) | (treatment_np == self.control_name)
                treatment_filt_np = treatment_np[mask]
                y_filt = to_numpy(filter_mask(y, mask))
                w = (treatment_filt_np == group).astype(int)

                yhat = np.zeros_like(y_filt, dtype=float)
                yhat[w == 0] = yhat_c[mask][w == 0]
                yhat[w == 1] = yhat_ts[group][mask][w == 1]

                logger.info("Error metrics for group {}".format(group))
                classification_metrics(y_filt, yhat, w)

        if not return_components:
            return te
        else:
            return te, yhat_cs, yhat_ts


class XGBDRRegressor(LearnerKwargsMixin, BaseDRRegressor):
    def __init__(
        self, ate_alpha=0.05, control_name=0, p_clip_bounds=(0.02, 0.98), **kwargs
    ):
        """Initialize a DR-learner with two XGBoost models."""
        super().__init__(
            learner=XGBRegressor(**kwargs),
            ate_alpha=ate_alpha,
            control_name=control_name,
            p_clip_bounds=p_clip_bounds,
        )
        self.learner_kwargs = kwargs
