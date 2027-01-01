from copy import deepcopy
import logging
import numpy as np
from tqdm import tqdm
from scipy.stats import norm
from sklearn.base import clone
from sklearn.model_selection import (
    cross_val_predict,
    KFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.utils import check_random_state

try:
    from xgboost import XGBRegressor, XGBClassifier
except ValueError as exc:
    from causalml.exceptions import handle_xgboost_error

    handle_xgboost_error(exc)

from causalml.inference.meta.base import BaseLearner
from causalml.inference.meta.drlearner import _data_fingerprint
from causalml.inference.meta.utils import (
    check_treatment_vector,
    collect_if_lazy,
    filter_mask,
    n_rows,
    to_numpy,
    get_xgboost_objective_metric,
    get_weighted_variance,
)
from causalml.propensity import (
    ElasticNetPropensityModel,
    _predict_propensity_score,
    compute_propensity_score,
    compute_r_residuals,
)

logger = logging.getLogger("causalml")


class BaseRLearner(BaseLearner):
    """A parent class for R-learner classes.

    An R-learner estimates treatment effects with two machine learning models and the propensity score.

    Details of R-learner are available at `Nie and Wager (2019) <https://arxiv.org/abs/1712.04912>`_.
    """

    def __init__(
        self,
        learner=None,
        outcome_learner=None,
        effect_learner=None,
        propensity_learner=None,
        ate_alpha=0.05,
        control_name=0,
        n_fold=5,
        random_state=None,
        cv_n_jobs=-1,
    ):
        """Initialize an R-learner.

        Args:
            learner (optional): a model to estimate outcomes and treatment effects
            outcome_learner (optional): a model to estimate outcomes
            effect_learner (optional): a model to estimate treatment effects. It needs to take `sample_weight` as an
                input argument for `fit()`
            propensity_learner (optional): a model to estimate propensity scores. `ElasticNetPropensityModel()` will
                be used by default.
            ate_alpha (float, optional): the confidence level alpha of the ATE estimate
            control_name (str or int, optional): name of control group
            n_fold (int, optional): the number of cross-fitting folds for outcome_learner and propensity_learner
            random_state (int or RandomState, optional): a seed (int) or random number generator (RandomState)
            cv_n_jobs (int, optional): number of parallel jobs to run for cross_val_predict. -1 means using all
                processors

        Note: arguments are stored verbatim (scikit-learn convention) so that
        ``get_params`` / ``clone`` work correctly. Model construction is deferred
        to ``fit()``. Per the scikit-learn convention, ``__init__`` does not
        validate or raise — validation of ``learner``/``outcome_learner``/
        ``effect_learner`` happens in ``fit()``.
        """
        # Store verbatim — no deepcopy, no logic (scikit-learn convention).
        self.learner = learner
        self.outcome_learner = outcome_learner
        self.effect_learner = effect_learner
        self.propensity_learner = propensity_learner
        self.ate_alpha = ate_alpha
        self.control_name = control_name
        self.n_fold = n_fold
        self.random_state = random_state
        self.cv_n_jobs = cv_n_jobs

    def _make_propensity_model(self):
        if self.propensity_learner is None:
            return ElasticNetPropensityModel()
        return deepcopy(self.propensity_learner)

    def fit(self, X, treatment, y, p=None, sample_weight=None, verbose=True):
        """Fit the treatment effect and outcome models of the R learner.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
                A pl.LazyFrame is collected once at the start of this method; the
                feature matrix is otherwise kept in its native format throughout,
                including the call to ``cross_val_predict`` (scikit-learn >= 1.6
                accepts pandas and Polars DataFrames natively).
            treatment (np.array, pd.Series, or pl.Series): a treatment vector
            y (np.array, pd.Series, or pl.Series): an outcome vector
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None, propensity_learner is cross-fitted on the outcome model's folds.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
            sample_weight (np.array, pd.Series, or pl.Series, optional): an array of sample weights indicating the
                weight of each observation for `effect_learner`. If None, it assumes equal weight.
            verbose (bool, optional): whether to output progress logs

        Note:
            With multiple treatment groups, out-of-fold outcome estimates used
            in the R-loss are cross-fitted separately on each ``{group, control}``
            subset (one cross-fit per treatment group), while ``self.model_mu``
            is fitted once on all rows for ``predict(return_components=True)``.
        """
        X = collect_if_lazy(X)
        if (self.learner is None) and (
            (self.outcome_learner is None) or (self.effect_learner is None)
        ):
            raise ValueError(
                "Either `learner` or both `outcome_learner` and `effect_learner` "
                "must be specified."
            )
        check_treatment_vector(treatment, self.control_name)
        treatment_np = to_numpy(treatment)
        y_np = to_numpy(y)

        if sample_weight is not None:
            assert len(sample_weight) == len(
                y_np
            ), "Data length must be equal for sample_weight and the input data"
            sample_weight = to_numpy(sample_weight)

        self.t_groups = np.unique(treatment_np[treatment_np != self.control_name])
        self.t_groups.sort()

        self.model_p = self._make_propensity_model()

        # The folds of each {group, control} pair, as positions in the pair and in X.
        splits, folds = {}, {}
        if p is None:
            cv = StratifiedKFold(
                n_splits=self.n_fold, shuffle=True, random_state=self.random_state
            )
            for group in self.t_groups:
                rows = np.flatnonzero(
                    (treatment_np == group) | (treatment_np == self.control_name)
                )
                splits[group] = list(cv.split(rows, treatment_np[rows]))
                folds[group] = [(rows[tr], rows[te]) for tr, te in splits[group]]
            self._set_crossfit_propensity(X=X, treatment=treatment_np, folds=folds)
            p = self.propensity
        else:
            p = self._format_p(p, self.t_groups)
            # Propensity models and scores from an earlier fit belong to other data.
            self.propensity_model = None
            self.propensity = {}

        self._classes = {group: i for i, group in enumerate(self.t_groups)}

        # Resolve base models from stored constructor args (scikit-learn convention).
        self.model_mu = (
            deepcopy(self.outcome_learner)
            if self.outcome_learner is not None
            else deepcopy(self.learner)
        )
        self.model_tau = (
            deepcopy(self.effect_learner)
            if self.effect_learner is not None
            else deepcopy(self.learner)
        )

        self.models_tau = {group: deepcopy(self.model_tau) for group in self.t_groups}
        self.vars_c = {}
        self.vars_t = {}

        for group in self.t_groups:
            mask = (treatment_np == group) | (treatment_np == self.control_name)
            treatment_filt = filter_mask(treatment, mask)
            treatment_filt_np = to_numpy(treatment_filt)
            X_filt = filter_mask(X, mask)
            y_filt = y_np[mask]
            p_filt = p[group][mask]
            w = (treatment_filt_np == group).astype(int)

            if verbose:
                logger.info(
                    "generating out-of-fold CV outcome estimates for {}".format(group)
                )
            y_residual, _ = compute_r_residuals(
                X_filt,
                treatment_filt_np,
                y_filt,
                outcome_learner=self.model_mu,
                n_folds=self.n_fold,
                random_state=self.random_state,
                n_jobs=self.cv_n_jobs,
                compute_w_residual=False,
                splits=splits.get(group),
            )
            yhat_filt = y_filt - y_residual

            weight = (w - p_filt) ** 2
            diff_c = y_filt[w == 0] - yhat_filt[w == 0]
            diff_t = y_filt[w == 1] - yhat_filt[w == 1]
            if sample_weight is not None:
                sample_weight_filt = sample_weight[mask]
                self.vars_c[group] = get_weighted_variance(
                    diff_c, sample_weight_filt[w == 0]
                )
                self.vars_t[group] = get_weighted_variance(
                    diff_t, sample_weight_filt[w == 1]
                )
                weight *= sample_weight_filt
            else:
                self.vars_c[group] = diff_c.var()
                self.vars_t[group] = diff_t.var()

            if verbose:
                logger.info(
                    "training the treatment effect model for {} with R-loss".format(
                        group
                    )
                )
            self.models_tau[group].fit(
                X_filt, (y_filt - yhat_filt) / (w - p_filt), sample_weight=weight
            )

        # Fit the nuisance outcome model on the full data so it can be
        # reused by predict(return_components=True).
        self.model_mu.fit(X, y_np)
        return self

    def predict(
        self,
        X,
        p=None,
        return_components=False,
    ):
        """Predict treatment effects.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): propensity scores.
            return_components (bool): whether to return nuisance components
                ``(te, yhat, p)``. For multiple treatment groups, ``yhat`` comes
                from ``self.model_mu`` fitted on all rows rather than the
                per-arm pairwise cross-fitted estimates used in the R-loss.

        Returns:
            numpy.ndarray or tuple
        """

        X = collect_if_lazy(X)

        te = np.zeros((n_rows(X), self.t_groups.shape[0]))

        for i, group in enumerate(self.t_groups):
            te[:, i] = self.models_tau[group].predict(X)

        if not return_components:
            return te

        if p is None:
            if getattr(self, "propensity_model", None) is None:
                raise ValueError(
                    "No propensity model is available. Please provide `p` or fit the learner with p=None."
                )
            p = {
                group: _predict_propensity_score(self.propensity_model[group], X)
                for group in self.t_groups
            }
        else:
            p = self._format_p(p, self.t_groups)

        yhat = self.model_mu.predict(X)

        return te, yhat, p

    def _set_crossfit_propensity(self, X, treatment, cv=None, folds=None):
        """Set self.propensity to out-of-fold scores per arm, fit on the folds of cv.

        If given, folds[arm] is used instead: a list of (train, test) positions in X.
        Rows in no test part must be outside the arm and the control: they keep the
        full-data scores.
        self.propensity_model keeps full-data models for predict(p=None).
        """
        self._set_propensity_models(X=X, treatment=treatment, y=None)
        # Kept so that estimate_ate() does not use the scores for other rows.
        self._propensity_data = _data_fingerprint(X, treatment)
        n = len(treatment)
        for group in self.t_groups:
            arm = (treatment == group) | (treatment == self.control_name)
            p = self.propensity[group].astype(float)
            splits = cv.split(np.zeros(n), treatment) if folds is None else folds[group]
            for train, test in splits:
                fit_rows, test_rows = np.zeros(n, bool), np.zeros(n, bool)
                fit_rows[train], test_rows[test] = True, True
                fit_rows &= arm
                p[test_rows], _ = compute_propensity_score(
                    X=filter_mask(X, fit_rows),
                    treatment=(treatment[fit_rows] == group).astype(int),
                    p_model=clone(self.model_p),
                    X_pred=filter_mask(X, test_rows),
                )
            self.propensity[group] = p

    def fit_predict(
        self,
        X,
        treatment,
        y,
        p=None,
        sample_weight=None,
        return_ci=False,
        n_bootstraps=1000,
        bootstrap_size=None,
        return_components=False,
        verbose=True,
    ):
        """Fit the R learner and predict treatment effects.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix
            treatment (np.array, pd.Series, or pl.Series): a treatment vector
            y (np.array, pd.Series, or pl.Series): an outcome vector
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None, propensity_learner is cross-fitted on the outcome model's folds.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
            sample_weight (np.array, pd.Series, or pl.Series, optional): an array of sample weights indicating the
                weight of each observation for `effect_learner`. If None, it assumes equal weight.
            return_ci (bool): whether to return confidence intervals
            n_bootstraps (int): number of bootstrap iterations
            bootstrap_size (int, optional): draws per bootstrap. None uses the number
                of rows in X. Intervals are not rescaled for other sizes.
            return_components (bool, optional): whether to return the nuisance
            outcome prediction (yhat) and propensity estimates (p) in addition
            to treatment effects.
            verbose (bool): whether to output progress logs
        Returns:
            (numpy.ndarray): Predictions of treatment effects.
        """
        if return_ci and return_components:
            raise ValueError("return_ci and return_components cannot both be True.")
        X = collect_if_lazy(X)
        self.fit(X, treatment, y, p, sample_weight, verbose=verbose)

        if p is None:
            p = self.propensity
        else:
            p = self._format_p(p, self.t_groups)

        te = self.predict(
            X,
            p=p,
            return_components=return_components,
        )

        if not return_ci:
            return te
        else:
            treatment_np = to_numpy(treatment)
            y_np = to_numpy(y)

            t_groups_global = self.t_groups
            _classes_global = self._classes
            model_mu_global = deepcopy(self.model_mu)
            models_tau_global = deepcopy(self.models_tau)
            vars_c_global, vars_t_global = self.vars_c, self.vars_t
            propensity_global = getattr(self, "propensity", {})
            propensity_model_global = getattr(self, "propensity_model", None)
            te_bootstraps = np.zeros(
                shape=(n_rows(X), self.t_groups.shape[0], n_bootstraps)
            )

            logger.info("Bootstrap Confidence Intervals")
            rng = check_random_state(self.random_state)
            for i in tqdm(range(n_bootstraps)):
                if p is None:
                    p = self.propensity
                else:
                    p = self._format_p(p, self.t_groups)
                te_b = self.bootstrap(
                    X,
                    treatment_np,
                    y_np,
                    p,
                    size=bootstrap_size,
                    rng=rng,
                    sample_weight=sample_weight,
                )
                te_bootstraps[:, :, i] = te_b

            te_lower = np.percentile(te_bootstraps, (self.ate_alpha / 2) * 100, axis=2)
            te_upper = np.percentile(
                te_bootstraps, (1 - self.ate_alpha / 2) * 100, axis=2
            )

            self.t_groups = t_groups_global
            self._classes = _classes_global
            self.model_mu = deepcopy(model_mu_global)
            self.models_tau = deepcopy(models_tau_global)
            self.vars_c, self.vars_t = vars_c_global, vars_t_global
            self.propensity = propensity_global
            self.propensity_model = propensity_model_global

            return (te, te_lower, te_upper)

    def estimate_ate(
        self,
        X,
        treatment=None,
        y=None,
        p=None,
        sample_weight=None,
        bootstrap_ci=False,
        n_bootstraps=1000,
        bootstrap_size=None,
        pretrain=False,
    ):
        """Estimate the Average Treatment Effect (ATE).

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix
            treatment (np.array, pd.Series, or pl.Series): a treatment vector.
                Required when pretrain=True to estimate the ATE confidence interval.
            y (np.array, pd.Series, or pl.Series): an outcome vector.
                Only needed when pretrain=False.
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None, propensity_learner is cross-fitted on the outcome model's folds.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
                With pretrain=True, the bootstrap uses the scores from fit() if X and treatment are the training data,
                and predicts the scores of other rows with the fitted propensity models.
            sample_weight (np.array, pd.Series, or pl.Series, optional): an array of sample weights indicating the
                weight of each observation for `effect_learner`. If None, it assumes equal weight.
            bootstrap_ci (bool): whether run bootstrap for confidence intervals
            n_bootstraps (int): number of bootstrap iterations
            bootstrap_size (int, optional): draws per bootstrap. None uses the number
                of rows in X. Intervals are not rescaled for other sizes.
            pretrain (bool): whether a model has been fit, default False.
        Returns:
            The mean and confidence interval (LB, UB) of the ATE estimate.
        """
        X = collect_if_lazy(X)
        treatment_np = to_numpy(treatment)
        y_np = to_numpy(y)

        if pretrain:
            if treatment is None:
                raise ValueError(
                    "treatment must be provided when pretrain=True "
                    "to estimate the ATE confidence interval."
                )
            te = self.predict(X, p)
        else:
            if treatment is None or y is None:
                raise ValueError("treatment and y must be provided when pretrain=False")
            te = self.fit_predict(
                X,
                treatment,
                y,
                p,
                sample_weight,
                return_ci=False,
            )

        ate = np.zeros(self.t_groups.shape[0])
        ate_lb = np.zeros(self.t_groups.shape[0])
        ate_ub = np.zeros(self.t_groups.shape[0])

        for i, group in enumerate(self.t_groups):
            _ate = te[:, i].mean()

            # Compare the group with the control group only; the rows of the
            # other treatment groups belong to neither side of this contrast.
            mask = (treatment_np == group) | (treatment_np == self.control_name)
            w = (treatment_np[mask] == group).astype(int)
            prob_treatment = float(sum(w)) / w.shape[0]

            se = np.sqrt(
                (
                    (self.vars_t[group] / prob_treatment)
                    + (self.vars_c[group] / (1 - prob_treatment))
                    + te[mask, i].var()
                )
                / w.shape[0]
            )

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
            model_mu_global = deepcopy(self.model_mu)
            models_tau_global = deepcopy(self.models_tau)
            vars_c_global, vars_t_global = self.vars_c, self.vars_t
            propensity_global = getattr(self, "propensity", {})
            propensity_model_global = getattr(self, "propensity_model", None)

            if p is None and not propensity_global:
                raise ValueError(
                    "No propensity score is available. Please provide `p` or fit the learner with p=None."
                )
            if (
                p is None
                and pretrain
                and getattr(self, "_propensity_data", None)
                != _data_fingerprint(X, treatment_np)
            ):
                # The cached scores follow the training rows, not the rows of X.
                p = {
                    group: _predict_propensity_score(self.propensity_model[group], X)
                    for group in self.t_groups
                }

            logger.info("Bootstrap Confidence Intervals for ATE")
            ate_bootstraps = np.zeros(shape=(self.t_groups.shape[0], n_bootstraps))

            rng = check_random_state(self.random_state)
            for n in tqdm(range(n_bootstraps)):
                if p is None:
                    p = self.propensity
                else:
                    p = self._format_p(p, self.t_groups)
                cate_b = self.bootstrap(
                    X,
                    treatment_np,
                    y_np,
                    p,
                    size=bootstrap_size,
                    rng=rng,
                    sample_weight=sample_weight,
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
            self.model_mu = deepcopy(model_mu_global)
            self.models_tau = deepcopy(models_tau_global)
            self.vars_c, self.vars_t = vars_c_global, vars_t_global
            self.propensity = propensity_global
            self.propensity_model = propensity_model_global
            return ate, ate_lower, ate_upper


class BaseRRegressor(BaseRLearner):
    """A parent class for R-learner regressor classes."""

    def __init__(
        self,
        learner=None,
        outcome_learner=None,
        effect_learner=None,
        propensity_learner=None,
        ate_alpha=0.05,
        control_name=0,
        n_fold=5,
        random_state=None,
    ):
        super().__init__(
            learner=learner,
            outcome_learner=outcome_learner,
            effect_learner=effect_learner,
            propensity_learner=propensity_learner,
            ate_alpha=ate_alpha,
            control_name=control_name,
            n_fold=n_fold,
            random_state=random_state,
        )


def _make_rclassifier_cv_splits(
    treatment, y, n_fold, random_state, stratify_joint=True
):
    """Create safe cross-fitting splits for a treatment-control subset."""
    treatment = np.asarray(treatment)
    y = np.asarray(y)

    if len(treatment) != len(y):
        raise ValueError("treatment and y must have the same length.")

    if n_fold < 2 or n_fold > len(y):
        raise ValueError(
            "n_fold must be at least 2 and no greater than the number of rows."
        )

    if np.unique(treatment).size != 2:
        raise ValueError(
            "Each treatment-control subset must contain both treatment groups."
        )

    if np.unique(y).size != 2:
        raise ValueError(
            "Each treatment-control subset must contain both outcome classes."
        )

    def valid_training_folds(splits):
        return all(
            np.unique(treatment[train_idx]).size == 2
            and np.unique(y[train_idx]).size == 2
            for train_idx, _ in splits
        )

    splits = None

    if stratify_joint:
        # First try joint treatment/outcome stratification.
        joint_keys = list(zip(treatment.tolist(), y.tolist()))
        key_to_label = {
            key: index for index, key in enumerate(dict.fromkeys(joint_keys))
        }
        joint_labels = np.asarray([key_to_label[key] for key in joint_keys])

        if np.bincount(joint_labels).min() >= n_fold:
            splitter = StratifiedKFold(
                n_splits=n_fold,
                shuffle=True,
                random_state=random_state,
            )
            candidate = list(splitter.split(np.zeros(len(y)), joint_labels))

            if valid_training_folds(candidate):
                splits = candidate

        # Fall back to treatment-only stratification.
        treatment_counts = np.unique(treatment, return_counts=True)[1]

        if splits is None and treatment_counts.min() >= n_fold:
            splitter = StratifiedKFold(
                n_splits=n_fold,
                shuffle=True,
                random_state=random_state,
            )
            candidate = list(splitter.split(np.zeros(len(y)), treatment))

            if valid_training_folds(candidate):
                splits = candidate

    else:
        # A supplied propensity score means only outcome cross-fitting is needed.
        # Preserve the previous outcome-only stratification behavior.
        outcome_counts = np.unique(y, return_counts=True)[1]

        if outcome_counts.min() >= n_fold:
            splitter = StratifiedKFold(
                n_splits=n_fold,
                shuffle=True,
                random_state=random_state,
            )
            candidate = list(splitter.split(np.zeros(len(y)), y))

            if valid_training_folds(candidate):
                splits = candidate

    # Final fallback.
    if splits is None:
        splitter = KFold(
            n_splits=n_fold,
            shuffle=True,
            random_state=random_state,
        )
        candidate = list(splitter.split(np.zeros(len(y))))

        if valid_training_folds(candidate):
            splits = candidate

    if splits is None:
        raise ValueError(
            "Unable to create cross-validation folds whose training "
            "partitions contain both treatment groups and both outcome "
            "classes. Reduce n_fold or provide more observations."
        )

    return splits


class BaseRClassifier(BaseRLearner):
    """A parent class for R-learner classifier classes."""

    def __init__(
        self,
        outcome_learner=None,
        effect_learner=None,
        propensity_learner=None,
        ate_alpha=0.05,
        control_name=0,
        n_fold=5,
        random_state=None,
    ):
        """Initialize an R-learner classifier.

        Args:
            outcome_learner: a classifier for outcomes.
            effect_learner: a regressor for treatment effects (needs ``sample_weight`` in fit).
            propensity_learner (optional): a propensity model. Defaults to ElasticNetPropensityModel.
            ate_alpha (float, optional): confidence level alpha
            control_name (str or int, optional): name of control group
            n_fold (int, optional): cross-fitting folds for outcome_learner and propensity_learner
            random_state (int or RandomState, optional): random seed
        """
        if (outcome_learner is None) and (effect_learner is None):
            raise ValueError(
                "Either the outcome learner or the effect learner must be specified."
            )

        super().__init__(
            learner=None,
            outcome_learner=outcome_learner,
            effect_learner=effect_learner,
            propensity_learner=propensity_learner,
            ate_alpha=ate_alpha,
            control_name=control_name,
            n_fold=n_fold,
            random_state=random_state,
        )

    def fit(self, X, treatment, y, p=None, sample_weight=None, verbose=True):
        """Fit the R-learner classifier (uses predict_proba for outcome estimates).

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
                A pl.LazyFrame is collected once at the start of this method.
            treatment (np.array, pd.Series, or pl.Series): a treatment vector
            y (np.array, pd.Series, or pl.Series): an outcome vector
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None, propensity_learner is cross-fitted on the outcome model's folds.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
            sample_weight (np.array, pd.Series, or pl.Series, optional): an array of sample weights indicating the
                weight of each observation for `effect_learner`. If None, it assumes equal weight.
            verbose (bool, optional): whether to output progress logs

        Note:
            With multiple treatment groups, out-of-fold outcome estimates used
            in the R-loss are cross-fitted separately on each ``{group, control}``
            subset (one cross-fit per treatment group), while ``self.model_mu``
            is fitted once on all rows for ``predict(return_components=True)``.
        """
        X = collect_if_lazy(X)
        check_treatment_vector(treatment, self.control_name)
        treatment_np = to_numpy(treatment)
        y_np = to_numpy(y)

        if sample_weight is not None:
            assert len(sample_weight) == len(
                y_np
            ), "Data length must be equal for sample_weight and the input data"
            sample_weight = to_numpy(sample_weight)

        self.t_groups = np.unique(treatment_np[treatment_np != self.control_name])
        self.t_groups.sort()

        self.model_p = self._make_propensity_model()

        # Build one set of folds per treatment-control pair.
        # Reuse these exact folds for propensity and outcome cross-fitting.
        splits, folds = {}, {}

        for group in self.t_groups:
            rows = np.flatnonzero(
                (treatment_np == group) | (treatment_np == self.control_name)
            )

            treatment_filt = (treatment_np[rows] == group).astype(int)
            y_filt = y_np[rows]

            # Local indices within this treatment-control subset.
            splits[group] = _make_rclassifier_cv_splits(
                treatment=treatment_filt,
                y=y_filt,
                n_fold=self.n_fold,
                random_state=self.random_state,
                stratify_joint=(p is None),
            )

            # Convert to global indices for _set_crossfit_propensity().
            folds[group] = [
                (rows[train_idx], rows[test_idx])
                for train_idx, test_idx in splits[group]
            ]

        if p is None:
            self._set_crossfit_propensity(
                X=X,
                treatment=treatment_np,
                folds=folds,
            )
            p = self.propensity
        else:
            p = self._format_p(p, self.t_groups)

            # Propensity models and scores from an earlier fit belong to other data.
            self.propensity_model = None
            self.propensity = {}

        self._classes = {group: i for i, group in enumerate(self.t_groups)}

        # Resolve base models from stored constructor args.
        self.model_mu = deepcopy(self.outcome_learner)
        self.model_tau = deepcopy(self.effect_learner)

        self.models_tau = {group: deepcopy(self.model_tau) for group in self.t_groups}
        self.vars_c = {}
        self.vars_t = {}

        for group in self.t_groups:
            mask = (treatment_np == group) | (treatment_np == self.control_name)
            treatment_filt = filter_mask(treatment, mask)
            X_filt = filter_mask(X, mask)
            y_filt = y_np[mask]
            p_filt = p[group][mask]
            w = (to_numpy(treatment_filt) == group).astype(int)

            if verbose:
                logger.info(
                    "generating out-of-fold CV outcome estimates for {}".format(group)
                )
            yhat_filt = cross_val_predict(
                self.model_mu,
                X_filt,
                y_filt,
                cv=splits[group],
                method="predict_proba",
                n_jobs=self.cv_n_jobs,
            )[:, 1]

            weight = (w - p_filt) ** 2
            diff_c = y_filt[w == 0] - yhat_filt[w == 0]
            diff_t = y_filt[w == 1] - yhat_filt[w == 1]
            if sample_weight is not None:
                sample_weight_filt = sample_weight[mask]
                self.vars_c[group] = get_weighted_variance(
                    diff_c, sample_weight_filt[w == 0]
                )
                self.vars_t[group] = get_weighted_variance(
                    diff_t, sample_weight_filt[w == 1]
                )
                weight *= sample_weight_filt
            else:
                self.vars_c[group] = diff_c.var()
                self.vars_t[group] = diff_t.var()

            if verbose:
                logger.info(
                    "training the treatment effect model for {} with R-loss".format(
                        group
                    )
                )
            self.models_tau[group].fit(
                X_filt, (y_filt - yhat_filt) / (w - p_filt), sample_weight=weight
            )

        self.model_mu.fit(X, y_np)
        return self

    def predict(
        self,
        X,
        p=None,
        return_components=False,
    ):
        """Predict treatment effects.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): propensity scores.
            return_components (bool): whether to return nuisance components
                ``(te, yhat, p)``. For multiple treatment groups, ``yhat`` comes
                from ``self.model_mu`` fitted on all rows rather than the
                per-arm pairwise cross-fitted estimates used in the R-loss.

        Returns:
            numpy.ndarray or tuple
        """

        X = collect_if_lazy(X)

        te = np.zeros((n_rows(X), self.t_groups.shape[0]))

        for i, group in enumerate(self.t_groups):
            te[:, i] = self.models_tau[group].predict(X)

        if not return_components:
            return te

        if p is None:
            if getattr(self, "propensity_model", None) is None:
                raise ValueError(
                    "No propensity model is available. Please provide `p` or fit the learner with p=None."
                )
            p = {
                group: _predict_propensity_score(self.propensity_model[group], X)
                for group in self.t_groups
            }
        else:
            p = self._format_p(p, self.t_groups)

        yhat = self.model_mu.predict_proba(X)[:, 1]

        return te, yhat, p


class XGBRRegressor(BaseRRegressor):
    """An R-learner regressor using XGBoost models.

    Stores every constructor argument verbatim (scikit-learn convention) so
    that ``get_params()`` / ``clone()`` work correctly. All XGBRegressor
    construction is deferred to ``fit()``.

    Additional XGBoost keyword arguments (e.g. ``max_depth``, ``learning_rate``)
    are accepted via ``**xgb_kwargs`` and stored verbatim as ``self.xgb_kwargs``,
    so that ``get_params()`` surfaces them and ``clone()`` round-trips them
    correctly.
    """

    def __init__(
        self,
        early_stopping=True,
        test_size=0.3,
        early_stopping_rounds=30,
        effect_learner_objective="reg:squarederror",
        effect_learner_n_estimators=500,
        random_state=42,
        ate_alpha=0.05,
        control_name=0,
        n_fold=5,
        xgb_kwargs=None,
    ):
        """Initialize an R-learner regressor with XGBoost models.

        Args:
            early_stopping (bool, optional): whether to use early stopping for the effect learner
            test_size (float, optional): held-out fraction for early stopping eval set
            early_stopping_rounds (int, optional): early stopping patience
            effect_learner_objective (str, optional): XGBoost objective for the effect learner
            effect_learner_n_estimators (int, optional): n_estimators for the effect learner
            random_state (int, optional): random seed (must be int)
            ate_alpha (float, optional): confidence level alpha of the ATE estimate
            control_name (str or int, optional): name of control group
            n_fold (int, optional): cross-fitting folds for the outcome and propensity learners
            xgb_kwargs (dict, optional): additional keyword arguments forwarded verbatim
                to both XGBRegressor instances (outcome and effect learners), e.g.
                ``xgb_kwargs={'max_depth': 4, 'learning_rate': 0.05}``.

        Note: all arguments are stored verbatim (scikit-learn convention) so that
        ``get_params`` / ``clone`` work correctly. XGBRegressor construction is
        deferred to ``fit()``.
        """
        assert isinstance(random_state, int), "random_state should be int."

        # Store verbatim — no transformation, no XGBRegressor construction here.
        self.early_stopping = early_stopping
        self.test_size = test_size
        self.early_stopping_rounds = early_stopping_rounds
        self.effect_learner_objective = effect_learner_objective
        self.effect_learner_n_estimators = effect_learner_n_estimators
        self.xgb_kwargs = xgb_kwargs

        super().__init__(
            learner=None,
            outcome_learner=None,
            effect_learner=None,
            ate_alpha=ate_alpha,
            control_name=control_name,
            n_fold=n_fold,
            random_state=random_state,
        )

    def fit(self, X, treatment, y, p=None, sample_weight=None, verbose=True):
        """Fit using early-stopping XGBoost R-learner.

        Args:
            X (np.matrix, np.array, pd.DataFrame, pl.DataFrame, or pl.LazyFrame): a feature matrix.
                A pl.LazyFrame is collected once at the start of this method.
            treatment (np.array, pd.Series, or pl.Series): a treatment vector
            y (np.array, pd.Series, or pl.Series): an outcome vector
            p (np.ndarray, pd.Series, pl.Series, or dict, optional): an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of
                float (0,1); if None, propensity_learner is cross-fitted on the outcome model's folds.
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability.
            sample_weight (np.array, pd.Series, or pl.Series, optional): an array of sample weights indicating the
                weight of each observation for `effect_learner`. If None, it assumes equal weight.
            verbose (bool, optional): whether to output progress logs

        Note:
            With multiple treatment groups, out-of-fold outcome estimates used
            in the R-loss are cross-fitted separately on each ``{group, control}``
            subset (one cross-fit per treatment group), while ``self.model_mu``
            is fitted once on all rows for ``predict(return_components=True)``.
        """
        X = collect_if_lazy(X)
        check_treatment_vector(treatment, self.control_name)
        treatment_np = to_numpy(treatment)
        y_np = to_numpy(y)

        # initialize equal sample weight if it's not provided, for simplicity purpose
        sample_weight = (
            to_numpy(sample_weight) if sample_weight is not None else np.ones(len(y_np))
        )
        assert len(sample_weight) == len(
            y_np
        ), "Data length must be equal for sample_weight and the input data"
        self.t_groups = np.unique(treatment_np[treatment_np != self.control_name])
        self.t_groups.sort()

        self.model_p = self._make_propensity_model()

        self.cv = KFold(
            n_splits=self.n_fold, shuffle=True, random_state=self.random_state
        )
        if p is None:
            self._set_crossfit_propensity(X=X, treatment=treatment_np, cv=self.cv)
            p = self.propensity
        else:
            p = self._format_p(p, self.t_groups)
            # Propensity models and scores from an earlier fit belong to other data.
            self.propensity_model = None
            self.propensity = {}

        self._classes = {group: i for i, group in enumerate(self.t_groups)}

        # Resolve XGBRegressor models here (not in __init__) so get_params/clone
        # stay correct — the constructor only stores plain, verbatim values.
        # self.xgb_kwargs holds any extra XGBoost params (e.g. max_depth) verbatim.
        objective, metric = get_xgboost_objective_metric(self.effect_learner_objective)
        xgb_kw = self.xgb_kwargs or {}
        if self.early_stopping:
            effect_learner = XGBRegressor(
                objective=objective,
                n_estimators=self.effect_learner_n_estimators,
                eval_metric=metric,
                early_stopping_rounds=self.early_stopping_rounds,
                random_state=self.random_state,
                **xgb_kw,
            )
        else:
            effect_learner = XGBRegressor(
                objective=objective,
                n_estimators=self.effect_learner_n_estimators,
                eval_metric=metric,
                random_state=self.random_state,
                **xgb_kw,
            )
        outcome_learner = XGBRegressor(random_state=self.random_state, **xgb_kw)

        self.model_mu = outcome_learner
        self.model_tau = effect_learner

        self.models_tau = {group: deepcopy(self.model_tau) for group in self.t_groups}
        self.vars_c = {}
        self.vars_t = {}

        for group in self.t_groups:
            treatment_mask = (treatment_np == group) | (
                treatment_np == self.control_name
            )
            treatment_filt = filter_mask(treatment, treatment_mask)
            w = (to_numpy(treatment_filt) == group).astype(int)

            X_filt = filter_mask(X, treatment_mask)
            y_filt = y_np[treatment_mask]
            p_filt = p[group][treatment_mask]
            sample_weight_filt = sample_weight[treatment_mask]

            if verbose:
                logger.info(
                    "generating out-of-fold CV outcome estimates for {}".format(group)
                )
            yhat_filt = cross_val_predict(
                self.model_mu, X_filt, y_filt, cv=self.cv, n_jobs=self.cv_n_jobs
            )

            if verbose:
                logger.info(
                    "training the treatment effect model for {} with R-loss".format(
                        group
                    )
                )

            if self.early_stopping:
                (
                    X_train_filt,
                    X_test_filt,
                    y_train_filt,
                    y_test_filt,
                    yhat_train_filt,
                    yhat_test_filt,
                    w_train,
                    w_test,
                    p_train_filt,
                    p_test_filt,
                    sample_weight_train_filt,
                    sample_weight_test_filt,
                ) = train_test_split(
                    X_filt,
                    y_filt,
                    yhat_filt,
                    w,
                    p_filt,
                    sample_weight_filt,
                    test_size=self.test_size,
                    random_state=self.random_state,
                )

                self.models_tau[group].fit(
                    X=X_train_filt,
                    y=(y_train_filt - yhat_train_filt) / (w_train - p_train_filt),
                    sample_weight=sample_weight_train_filt
                    * ((w_train - p_train_filt) ** 2),
                    eval_set=[
                        (
                            X_test_filt,
                            (y_test_filt - yhat_test_filt) / (w_test - p_test_filt),
                        )
                    ],
                    sample_weight_eval_set=[
                        sample_weight_test_filt * ((w_test - p_test_filt) ** 2)
                    ],
                    verbose=verbose,
                )
            else:
                self.models_tau[group].fit(
                    X_filt,
                    (y_filt - yhat_filt) / (w - p_filt),
                    sample_weight=sample_weight_filt * ((w - p_filt) ** 2),
                )

            diff_c = y_filt[w == 0] - yhat_filt[w == 0]
            diff_t = y_filt[w == 1] - yhat_filt[w == 1]
            sample_weight_filt_c = sample_weight_filt[w == 0]
            sample_weight_filt_t = sample_weight_filt[w == 1]
            self.vars_c[group] = get_weighted_variance(diff_c, sample_weight_filt_c)
            self.vars_t[group] = get_weighted_variance(diff_t, sample_weight_filt_t)

        self.model_mu.fit(X, y_np)
        return self


class XGBRClassifier(BaseRClassifier):
    """An R-learner classifier using XGBoost models.

    The outcome model is an ``XGBClassifier`` (its ``predict_proba`` drives the
    outcome cross-fit) and the effect model is an ``XGBRegressor``. Every
    constructor argument is stored verbatim (scikit-learn convention) so that
    ``get_params()`` / ``clone()`` work correctly; the XGBoost models are
    constructed in ``fit()``.
    """

    def __init__(
        self,
        propensity_learner=None,
        ate_alpha=0.05,
        control_name=0,
        n_fold=5,
        random_state=None,
        outcome_xgb_kwargs=None,
        effect_xgb_kwargs=None,
    ):
        """Initialize an R-learner classifier with XGBoost models.

        Args:
            propensity_learner (optional): a propensity model. Defaults to
                ``ElasticNetPropensityModel()``.
            ate_alpha (float, optional): the confidence level alpha of the ATE estimate
            control_name (str or int, optional): name of control group
            n_fold (int, optional): cross-fitting folds for the outcome and propensity learners
            random_state (int or RandomState, optional): random seed
            outcome_xgb_kwargs (dict, optional): keyword arguments forwarded verbatim
                to the ``XGBClassifier`` outcome model, e.g. ``{'max_depth': 4}``.
            effect_xgb_kwargs (dict, optional): keyword arguments forwarded verbatim
                to the ``XGBRegressor`` effect model.

        Note: all arguments are stored verbatim (scikit-learn convention) so that
        ``get_params`` / ``clone`` work correctly. XGBoost model construction is
        deferred to ``fit()``.
        """
        # Store verbatim — no XGBoost construction here.
        self.outcome_xgb_kwargs = outcome_xgb_kwargs
        self.effect_xgb_kwargs = effect_xgb_kwargs

        # BaseRClassifier.__init__ rejects both learners being None; bypass it by
        # initializing through the grandparent, since the learners are built in
        # fit() rather than passed in.
        BaseRLearner.__init__(
            self,
            learner=None,
            outcome_learner=None,
            effect_learner=None,
            propensity_learner=propensity_learner,
            ate_alpha=ate_alpha,
            control_name=control_name,
            n_fold=n_fold,
            random_state=random_state,
        )

    def fit(self, X, treatment, y, p=None, sample_weight=None, verbose=True):
        """Build the XGBoost models, then fit as an R-learner classifier."""
        self.outcome_learner = XGBClassifier(**(self.outcome_xgb_kwargs or {}))
        self.effect_learner = XGBRegressor(**(self.effect_xgb_kwargs or {}))
        return BaseRClassifier.fit(
            self, X, treatment, y, p=p, sample_weight=sample_weight, verbose=verbose
        )
