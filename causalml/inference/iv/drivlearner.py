import logging
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import pandas as pd
from causalml.inference.meta.drlearner import _data_fingerprint, _row_order
from causalml.inference.meta.explainer import Explainer
from causalml.inference.meta.utils import (
    _bootstrap_indices,
    check_treatment_vector,
    check_p_conditions,
    convert_pd_to_np,
)
from causalml.metrics import regression_metrics
from causalml.propensity import compute_propensity_score
from scipy.stats import norm
from sklearn.model_selection import KFold
from tqdm import tqdm

try:
    from xgboost import XGBRegressor
except ValueError as exc:
    from causalml.exceptions import handle_xgboost_error

    handle_xgboost_error(exc)

from causalml.inference.serialization import SerializableLearner

logger = logging.getLogger("causalml")


def _initial_effect(compliance, dr_y, dr_w):
    """Initial effect for the DRIV pseudo-outcome: sum(c * dr_y) / sum(c * dr_w).

    With signed compliance c the denominator can cancel to about 0. When it is not clearly away
    from 0, sum(c**2) of the clipped compliance is used instead; it is the expected denominator
    when c equals the conditional mean of dr_w.
    """
    denominator = np.sum(compliance * dr_w)
    if not abs(denominator) > 1e-8 * np.sum(compliance**2):
        denominator = np.sum(compliance**2)
    return np.sum(compliance * dr_y) / denominator


def _assignment_effects(y, w, z, p_1, p_0, pZ, mu_t, mu_c):
    """Doubly robust effects of the assignment on the outcome and on the treatment for each unit,
    each corrected with the residuals of the unit's own arm."""
    dr_y = z * (y - mu_t) / pZ - (1 - z) * (y - mu_c) / (1 - pZ) + mu_t - mu_c
    dr_w = z * (w - p_1) / pZ - (1 - z) * (w - p_0) / (1 - pZ) + p_1 - p_0
    return dr_y, dr_w


def _pseudo_outcome(y, w, z, p_1, p_0, pZ, mu_t, mu_c, tau_init=None):
    """Regression target and weight for the effect model.

    Args:
        y (np.array): outcome
        w (np.array): 1 if the unit took the treatment, else 0
        z (np.array): (0,1)-valued assignment
        p_1 (np.array): P(W=1|Z=1,X)
        p_0 (np.array): P(W=1|Z=0,X)
        pZ (np.array): P(Z=1|X)
        mu_t (np.array): E[Y|Z=1,X]
        mu_c (np.array): E[Y|Z=0,X]
        tau_init (np.array, optional): a preliminary effect for each unit, from models that did not
            see these units. If None, one initial effect is computed for all units.
    Returns:
        (tuple): the doubly robust pseudo-outcome and its weight, (pZ * (1 - pZ) * compliance)**2 with
            the clipped compliance and pZ * (1 - pZ) divided by its mean.
    """
    dr_y, dr_w = _assignment_effects(y, w, z, p_1, p_0, pZ, mu_t, mu_c)
    # dr_w contains the unit's own treatment, which is confounded with
    # the outcome, so it must not be a regressor or a weight. Only the
    # compliance, a function of X, can take that role. Keep its sign, so
    # rows where the assignment lowers the treatment count too.
    compliance = p_1 - p_0
    compliance = np.where(compliance < 0, -1, 1) * np.maximum(np.abs(compliance), 1e-3)
    if tau_init is None:
        tau_init = _initial_effect(compliance, dr_y, dr_w)
    # With one treatment, Cov(Z, W | X) = pZ * (1 - pZ) * (p_1 - p_0) for the true probabilities.
    # The first factor is divided by its mean, so that a constant pZ does not scale the weights,
    # which would matter to regularized effect models.
    overlap = pZ * (1 - pZ)
    weight = (overlap / np.mean(overlap) * compliance) ** 2
    return tau_init + (dr_y - tau_init * dr_w) / compliance, weight


class BaseDRIVLearner(SerializableLearner):
    """A parent class for DRIV-learner regressor classes.

    A DRIV-learner estimates endogenous treatment effects for compliers with machine learning models.

    Details of DR-learner are available at `Kennedy (2020) <https://arxiv.org/abs/2004.14497>`_.
    The DR moment condition for LATE comes from
    `Chernozhukov et al (2018) <https://academic.oup.com/ectj/article/21/1/C1/5056401>`_.

    Within each X, all units whose treatment changes with the assignment must change in the same
    direction: the assignment can make the treatment more likely for some X and less likely for
    others. The estimated signed compliance, P(W=1|Z=1,X) - P(W=1|Z=0,X), keeps its sign and is
    clipped to at least 0.001 in absolute value.

    By default, the treatment effect model is weighted by ``(pZ * (1 - pZ) * compliance)**2``, with the
    clipped compliance and with ``pZ * (1 - pZ)`` divided by its mean in each fit. With one treatment, this
    estimates the squared covariance of the assignment and the treatment given X, up to scale, except where
    the compliance is clipped. ``IntentToTreatDRIV`` of EconML with ``opt_reweighted=True`` also
    uses the squared covariance, but clips the covariance itself. If the model cannot represent the effect,
    it is the best fit for the weighted population instead of for all units equally. Set
    ``opt_reweighted=False`` to weight all units equally.

    The pseudo-outcome starts from an initial effect and corrects it. By default, this is one number for
    all units. ``preliminary_effect_learner`` replaces it with a preliminary model of the effect given X, as
    in `Syrgkanis et al (2019) <https://arxiv.org/abs/1905.10176>`_, so that errors in the estimated
    compliance can matter less. The methodology page gives the bias and its conditions.

    With several treatments, each one is compared with the control group on the rows of these two groups,
    but ``pZ`` is the assignment probability among all rows. If the assignment changes the share of the
    other treatments, it differs from the assignment probability in these two groups. The weight is then not
    the squared covariance in them, and the pseudo-outcome can be biased.
    """

    # Defaults for learners saved before these attributes existed
    model_tau_init = None
    opt_reweighted = True
    _fit_folds = None

    def _is_fitted(self):
        """DRIV learners set t_groups during fit()."""
        return hasattr(self, "t_groups")

    def __init__(
        self,
        learner=None,
        control_outcome_learner=None,
        treatment_outcome_learner=None,
        treatment_effect_learner=None,
        ate_alpha=0.05,
        control_name=0,
        preliminary_effect_learner=None,
        opt_reweighted=True,
    ):
        """Initialize a DR-learner.

        Args:
            learner (optional): a model to estimate outcomes and treatment effects in both the control and treatment
                groups
            control_outcome_learner (optional): a model to estimate outcomes in the control group
            treatment_outcome_learner (optional): a model to estimate outcomes in the treatment group
            treatment_effect_learner (optional): a model to estimate treatment effects in the treatment group. It needs
                to take `sample_weight` as an input argument in `fit()`, unless `opt_reweighted` is False.
            ate_alpha (float, optional): the confidence level alpha of the ATE estimate
            control_name (str or int, optional): name of control group
            preliminary_effect_learner (optional): a model to estimate a preliminary treatment effect given X, which
                the pseudo-outcome of the treatment effect model starts from. It is fit on other folds than the
                treatment effect model and needs to take `sample_weight` as an input argument in `fit()`. If None,
                the pseudo-outcome starts from one initial effect for all units.
            opt_reweighted (bool, optional): whether to weight the treatment effect model by
                `(pZ * (1 - pZ) * compliance)**2`. If False, all units have the same weight, and units with
                a compliance close to 0 can dominate the fit.
        """
        assert (learner is not None) or (
            (control_outcome_learner is not None)
            and (treatment_outcome_learner is not None)
            and (treatment_effect_learner is not None)
        )

        if control_outcome_learner is None:
            self.model_mu_c = deepcopy(learner)
        else:
            self.model_mu_c = control_outcome_learner

        if treatment_outcome_learner is None:
            self.model_mu_t = deepcopy(learner)
        else:
            self.model_mu_t = treatment_outcome_learner

        if treatment_effect_learner is None:
            self.model_tau = deepcopy(learner)
        else:
            self.model_tau = treatment_effect_learner

        self.model_tau_init = preliminary_effect_learner
        self.opt_reweighted = opt_reweighted

        self.ate_alpha = ate_alpha
        self.control_name = control_name

        self.propensity_1 = None
        self.propensity_0 = None
        self.propensity_assign = None

    def __repr__(self):
        return (
            "{}(control_outcome_learner={},\n"
            "\ttreatment_outcome_learner={},\n"
            "\ttreatment_effect_learner={})".format(
                self.__class__.__name__,
                self.model_mu_c.__repr__(),
                self.model_mu_t.__repr__(),
                self.model_tau.__repr__(),
            )
        )

    def fit(
        self, X, assignment, treatment, y, p=None, pZ=None, seed=None, calibrate=True
    ):
        """Fit the inference model.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            assignment (np.array or pd.Series): a (0,1)-valued assignment vector. The assignment is the
                instrumental variable that does not depend on unknown confounders. The assignment status
                can make the treatment more likely for some X and less likely for others.
            treatment (np.array or pd.Series): a treatment vector
            y (np.array or pd.Series): an outcome vector
            p (2-tuple of np.ndarray, pd.Series, pl.Series or dict, optional): The first (second) element corresponds to
                unassigned (assigned) units. Each is an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of float
                (0,1). If None will run ElasticNetPropensityModel() to generate the propensity scores.
            pZ (np.array or pd.Series, optional): an array of assignment probability of float (0,1); if None
                will run ElasticNetPropensityModel() to generate the assignment probability score.
            seed (int): random seed for cross-fitting
        """
        X, treatment, assignment, y = convert_pd_to_np(X, treatment, assignment, y)
        check_treatment_vector(treatment, self.control_name)
        self.t_groups = np.unique(treatment[treatment != self.control_name])
        self.t_groups.sort()
        self._classes = {group: i for i, group in enumerate(self.t_groups)}

        # The estimator splits the data into 3 partitions for cross-fit on the propensity score estimation,
        # the outcome regression, and the treatment regression on the doubly robust estimates. The use of
        # the partitions is rotated so we do not lose on the sample size.  We do not cross-fit the assignment
        # score estimation as the assignment process is usually simple.
        if seed is None:
            seed = np.random.randint(np.iinfo(np.int32).max)
        # Kept to recompute the out-of-fold outcome predictions in estimate_ate().
        self._cv_seed = seed
        self._fit_data = _data_fingerprint(X, treatment)
        cv = KFold(n_splits=3, shuffle=True, random_state=seed)
        split_indices = [index for _, index in cv.split(y)]

        self.models_mu_c = {
            group: [
                deepcopy(self.model_mu_c),
                deepcopy(self.model_mu_c),
                deepcopy(self.model_mu_c),
            ]
            for group in self.t_groups
        }
        self.models_mu_t = {
            group: [
                deepcopy(self.model_mu_t),
                deepcopy(self.model_mu_t),
                deepcopy(self.model_mu_t),
            ]
            for group in self.t_groups
        }
        self.models_tau = {
            group: [
                deepcopy(self.model_tau),
                deepcopy(self.model_tau),
                deepcopy(self.model_tau),
            ]
            for group in self.t_groups
        }

        if p is None:
            self.propensity_1 = {
                group: np.zeros(y.shape[0]) for group in self.t_groups
            }  # propensity scores for those assigned
            self.propensity_0 = {
                group: np.zeros(y.shape[0]) for group in self.t_groups
            }  # propensity scores for those not assigned
        if pZ is None:
            self.propensity_assign, _ = compute_propensity_score(
                X=X,
                treatment=assignment,
                X_pred=X,
                treatment_pred=assignment,
                calibrate_p=calibrate,
            )
        else:
            self.propensity_assign = convert_pd_to_np(pZ)

        for ifold in range(3):
            treatment_idx = split_indices[ifold]
            outcome_idx = split_indices[(ifold + 1) % 3]
            tau_idx = split_indices[(ifold + 2) % 3]

            treatment_treat, treatment_out, treatment_tau = (
                treatment[treatment_idx],
                treatment[outcome_idx],
                treatment[tau_idx],
            )
            assignment_treat, assignment_out, assignment_tau = (
                assignment[treatment_idx],
                assignment[outcome_idx],
                assignment[tau_idx],
            )
            y_treat, y_out, y_tau = y[treatment_idx], y[outcome_idx], y[tau_idx]
            X_treat, X_out, X_tau = X[treatment_idx], X[outcome_idx], X[tau_idx]
            pZ_treat = self.propensity_assign[treatment_idx]
            pZ_tau = self.propensity_assign[tau_idx]
            # Propensity scores of the rows the preliminary effect model is fit on
            init_p_1, init_p_0 = dict(), dict()

            if p is None:
                logger.info("Generating propensity score")
                cur_p_1 = dict()
                cur_p_0 = dict()

                for group in self.t_groups:
                    mask = (treatment_treat == group) | (
                        treatment_treat == self.control_name
                    )
                    mask_1, mask_0 = (
                        mask & (assignment_treat == 1),
                        mask & (assignment_treat == 0),
                    )
                    cur_p_1[group], p_model_1 = compute_propensity_score(
                        X=X_treat[mask_1],
                        treatment=(treatment_treat[mask_1] == group).astype(int),
                        X_pred=X_tau,
                        treatment_pred=(treatment_tau == group).astype(int),
                    )
                    if (treatment_treat[mask_0] == group).sum() == 0:
                        cur_p_0[group] = np.zeros(X_tau.shape[0])
                        p_model_0 = None
                    else:
                        cur_p_0[group], p_model_0 = compute_propensity_score(
                            X=X_treat[mask_0],
                            treatment=(treatment_treat[mask_0] == group).astype(int),
                            X_pred=X_tau,
                            treatment_pred=(treatment_tau == group).astype(int),
                        )
                    self.propensity_1[group][tau_idx] = cur_p_1[group]
                    self.propensity_0[group][tau_idx] = cur_p_0[group]
                    if self.model_tau_init is not None:
                        init_p_1[group] = p_model_1.predict(X_treat)
                        init_p_0[group] = (
                            np.zeros(X_treat.shape[0])
                            if p_model_0 is None
                            else p_model_0.predict(X_treat)
                        )
            else:
                cur_p_1 = dict()
                cur_p_0 = dict()
                p_0, p_1 = self._validate_p(p)
                cur_p_0 = {g: prop[tau_idx] for g, prop in p_0.items()}
                cur_p_1 = {g: prop[tau_idx] for g, prop in p_1.items()}

                if self.model_tau_init is not None:
                    init_p_0 = {g: prop[treatment_idx] for g, prop in p_0.items()}
                    init_p_1 = {g: prop[treatment_idx] for g, prop in p_1.items()}

            logger.info("Generate outcome regressions")
            for group in self.t_groups:
                mask = (treatment_out == group) | (treatment_out == self.control_name)
                mask_1, mask_0 = (
                    mask & (assignment_out == 1),
                    mask & (assignment_out == 0),
                )
                self.models_mu_c[group][ifold].fit(X_out[mask_0], y_out[mask_0])
                self.models_mu_t[group][ifold].fit(X_out[mask_1], y_out[mask_1])

            logger.info("Fit pseudo outcomes from the DR formula")

            for group in self.t_groups:
                mask = (treatment_tau == group) | (treatment_tau == self.control_name)
                treatment_filt = treatment_tau[mask]
                X_filt = X_tau[mask]
                y_filt = y_tau[mask]
                w_filt = (treatment_filt == group).astype(int)
                p_1_filt = cur_p_1[group][mask]
                p_0_filt = cur_p_0[group][mask]
                z_filt = assignment_tau[mask]
                pZ_filt = pZ_tau[mask]
                tau_init = None
                if self.model_tau_init is not None:
                    # The outcome models did not see these rows, and the effect model is fit on others.
                    init = (treatment_treat == group) | (
                        treatment_treat == self.control_name
                    )
                    X_init = X_treat[init]
                    init_outcome, init_weight = _pseudo_outcome(
                        y=y_treat[init],
                        w=(treatment_treat[init] == group).astype(int),
                        z=assignment_treat[init],
                        p_1=init_p_1[group][init],
                        p_0=init_p_0[group][init],
                        pZ=pZ_treat[init],
                        mu_t=self.models_mu_t[group][ifold].predict(X_init),
                        mu_c=self.models_mu_c[group][ifold].predict(X_init),
                    )
                    model_tau_init = deepcopy(self.model_tau_init)
                    model_tau_init.fit(X_init, init_outcome, sample_weight=init_weight)
                    tau_init = np.ravel(model_tau_init.predict(X_filt))
                pseudo_outcome, weight = _pseudo_outcome(
                    y=y_filt,
                    w=w_filt,
                    z=z_filt,
                    p_1=p_1_filt,
                    p_0=p_0_filt,
                    pZ=pZ_filt,
                    mu_t=self.models_mu_t[group][ifold].predict(X_filt),
                    mu_c=self.models_mu_c[group][ifold].predict(X_filt),
                    tau_init=tau_init,
                )
                if self.opt_reweighted:
                    self.models_tau[group][ifold].fit(
                        X_filt, pseudo_outcome, sample_weight=weight
                    )
                else:
                    self.models_tau[group][ifold].fit(X_filt, pseudo_outcome)

        scores = (self.propensity_0, self.propensity_1) if p is None else (p_0, p_1)
        rows = self._iv_row_order(
            X, assignment, treatment, y, scores, self.propensity_assign
        )
        if rows is None:
            self._fit_folds = None
            return
        digest, order = rows
        folds = np.empty(len(y), dtype=np.uint8)
        for fold, indices in enumerate(split_indices):
            folds[indices] = fold
        self._fit_folds = (digest, folds[order])

    def predict(self, X, treatment=None, y=None, return_components=False, verbose=True):
        """Predict treatment effects.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            treatment (np.array or pd.Series, optional): a treatment vector
            y (np.array or pd.Series, optional): an outcome vector
            verbose (bool, optional): whether to output progress logs
        Returns:
            (numpy.ndarray): Predictions of treatment effects for units whose treatment status
                changes with assignment.
        """
        X, treatment, y = convert_pd_to_np(X, treatment, y)

        te = np.zeros((X.shape[0], self.t_groups.shape[0]))
        yhat_cs = {}
        yhat_ts = {}

        for i, group in enumerate(self.t_groups):
            models_tau = self.models_tau[group]
            _te = np.r_[[model.predict(X) for model in models_tau]].mean(axis=0)
            te[:, i] = np.ravel(_te)
            yhat_cs[group] = np.r_[
                [model.predict(X) for model in self.models_mu_c[group]]
            ].mean(axis=0)
            yhat_ts[group] = np.r_[
                [model.predict(X) for model in self.models_mu_t[group]]
            ].mean(axis=0)

            if (y is not None) and (treatment is not None) and verbose:
                mask = (treatment == group) | (treatment == self.control_name)
                treatment_filt = treatment[mask]
                y_filt = y[mask]
                w = (treatment_filt == group).astype(int)

                yhat = np.zeros_like(y_filt, dtype=float)
                yhat[w == 0] = yhat_cs[group][mask][w == 0]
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
        assignment,
        treatment,
        y,
        p=None,
        pZ=None,
        return_ci=False,
        n_bootstraps=1000,
        bootstrap_size=None,
        return_components=False,
        verbose=True,
        seed=None,
        calibrate=True,
    ):
        """Fit the treatment effect and outcome models of the R learner and predict treatment effects.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            assignment (np.array or pd.Series): a (0,1)-valued assignment vector. The assignment is the
                instrumental variable that does not depend on unknown confounders. The assignment status
                can make the treatment more likely for some X and less likely for others.
            treatment (np.array or pd.Series): a treatment vector
            y (np.array or pd.Series): an outcome vector
            p (2-tuple of np.ndarray, pd.Series, pl.Series or dict, optional): The first (second) element corresponds to
                unassigned (assigned) units. Each is an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of float
                (0,1). If None will run ElasticNetPropensityModel() to generate the propensity scores.
            pZ (np.array or pd.Series, optional): an array of assignment probability of float (0,1); if None
                will run ElasticNetPropensityModel() to generate the assignment probability score.
            return_ci (bool): whether to return confidence intervals
            n_bootstraps (int): number of bootstrap iterations
            bootstrap_size (int, optional): draws per bootstrap. None uses the number
                of rows in X. Intervals are not rescaled for other sizes.
            return_components (bool, optional): whether to return outcome for treatment and control seperately
            verbose (str): whether to output progress logs
            seed (int): random seed for cross-fitting and for the bootstrap samples
        Returns:
            (numpy.ndarray): Predictions of treatment effects for units whose treatment status
                changes with assignment. Output dim: [n_samples, n_treatment]
                If return_ci, returns CATE [n_samples, n_treatment], LB [n_samples, n_treatment],
                UB [n_samples, n_treatment]
        """
        X, assignment, treatment, y = convert_pd_to_np(X, assignment, treatment, y)
        self.fit(
            X,
            assignment,
            treatment,
            y,
            p=p,
            pZ=pZ,
            seed=seed,
            calibrate=calibrate,
        )

        if p is None:
            p = (self.propensity_0, self.propensity_1)
        else:
            p = self._validate_p(p)

        if pZ is None:
            pZ = self.propensity_assign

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
            te_bootstraps = np.zeros(
                shape=(X.shape[0], self.t_groups.shape[0], n_bootstraps)
            )

            logger.info("Bootstrap Confidence Intervals")
            seeds = self._bootstrap_seeds(seed, n_bootstraps)
            with self._keep_fitted_state():
                for i in tqdm(range(n_bootstraps)):
                    te_bootstraps[:, :, i] = self.bootstrap(
                        X,
                        assignment,
                        treatment,
                        y,
                        p,
                        pZ,
                        size=bootstrap_size,
                        seed=seeds[i],
                    )

            te_lower = np.percentile(te_bootstraps, (self.ate_alpha / 2) * 100, axis=2)
            te_upper = np.percentile(
                te_bootstraps, (1 - self.ate_alpha / 2) * 100, axis=2
            )

            return (te, te_lower, te_upper)

    def estimate_ate(
        self,
        X,
        assignment,
        treatment,
        y,
        p=None,
        pZ=None,
        bootstrap_ci=False,
        n_bootstraps=1000,
        bootstrap_size=None,
        seed=None,
        calibrate=True,
        pretrain=False,
    ):
        """Estimate the Average Treatment Effect (ATE) for compliers.

        This is the local average treatment effect (LATE) of the doubly robust score, the ratio of the average
        effects of the assignment on the outcome and on the treatment, with the variance of that score. It is
        the estimator of ``DoubleMLIIVM`` in DoubleML. It does not use the treatment effect model.

        It can differ from ``predict().mean()``, which averages the predicted effects over all units: units
        with a higher compliance count more here. The two agree on average if the effect does not
        vary together with the compliance.

        The bootstrap draws rows with replacement and refits on each sample, so copies of one row can be in
        both the training and the evaluation folds of the cross-fitting. ``DoubleMLIIVM`` instead uses a
        multiplier bootstrap, which keeps the fitted models and reweights the score.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            assignment (np.array or pd.Series): an assignment vector. The assignment is the
                instrumental variable that does not depend on unknown confounders. The assignment status
                influences treatment in a monotonic way, i.e. one can only be more likely to take the
                treatment if assigned.
            treatment (np.array or pd.Series): a treatment vector
            y (np.array or pd.Series): an outcome vector
            p (2-tuple of np.ndarray, pd.Series, pl.Series or dict, optional): The first (second) element corresponds to
                unassigned (assigned) units. Each is an array of propensity scores of float (0,1) in the
                single-treatment case; or, a dictionary of treatment groups that map to propensity vectors of float
                (0,1). If None will run ElasticNetPropensityModel() to generate the propensity scores.
            pZ (np.array or pd.Series, optional): an array of assignment probability of float (0,1); if None
                will run ElasticNetPropensityModel() to generate the assignment probability score.
            bootstrap_ci (bool): whether run bootstrap for confidence intervals
            n_bootstraps (int): number of bootstrap iterations
            bootstrap_size (int, optional): draws per bootstrap. None uses the number
                of rows in X. Intervals are not rescaled for other sizes.
            seed (int): random seed for cross-fitting and for the bootstrap samples
            pretrain (bool): whether a model has been fit, default False. When True
                the fitted models are reused instead of being refit, so these rows
                can be ones they never saw. ``p`` is required in that case: the
                propensity :meth:`fit` stored belongs to the rows it was fit on, and
                the estimate needs the propensity of the rows passed here. The same
                holds for ``assignment`` and ``pZ``. The rows
                of :meth:`fit` can come in any order, with the values used there.
        Returns:
            The LATE estimate and its confidence interval (LB, UB) for each treatment.
        """
        if pretrain:
            if not hasattr(self, "t_groups"):
                raise ValueError(
                    "No fitted model found. Call fit() before estimate_ate(pretrain=True)."
                )
            missing = [
                name
                for name, value in (("assignment", assignment), ("p", p), ("pZ", pZ))
                if value is None
            ]
            if missing:
                raise ValueError(
                    f"estimate_ate(pretrain=True) requires {' and '.join(missing)} of the "
                    "rows passed here. The values stored by fit() belong to the rows it "
                    "was fit on."
                )
            _, yhat_cs, yhat_ts = self.predict(X, treatment, y, return_components=True)
        else:
            _, yhat_cs, yhat_ts = self.fit_predict(
                X,
                assignment,
                treatment,
                y,
                p=p,
                pZ=pZ,
                return_components=True,
                seed=seed,
                calibrate=calibrate,
            )
        if pZ is None:
            pZ = self.propensity_assign
        X, assignment, treatment, y = convert_pd_to_np(X, assignment, treatment, y)

        if p is None:
            p = (self.propensity_0, self.propensity_1)
        else:
            p = self._validate_p(p)

        # predict() averages all fold models, so each of its outcome predictions
        # is partly in-sample. On the rows fit() saw, use out-of-fold ones: match
        # them in any order, or by features and treatment in the order of fit().
        folds = (
            self._match_folds(X, assignment, treatment, y, p, pZ) if pretrain else None
        )
        if folds is not None or getattr(self, "_fit_data", None) == _data_fingerprint(
            X, treatment
        ):
            yhat_cs, yhat_ts = self._out_of_fold_outcomes(X, folds)

        ate, se = self._late(assignment, treatment, y, p, pZ, yhat_cs, yhat_ts)
        if np.isnan(ate).any():
            raise ValueError(
                "The average effect of the assignment on the treatment is 0 for "
                f"{self.t_groups[np.isnan(ate)].tolist()}, so the effect among compliers "
                "is undefined."
            )

        if not bootstrap_ci:
            margin = se * norm.ppf(1 - self.ate_alpha / 2)
            return ate, ate - margin, ate + margin
        else:

            logger.info("Bootstrap Confidence Intervals for ATE")
            ate_bootstraps = np.zeros(shape=(self.t_groups.shape[0], n_bootstraps))

            seeds = self._bootstrap_seeds(seed, n_bootstraps)
            with self._keep_fitted_state():
                for n in tqdm(range(n_bootstraps)):
                    ate_bootstraps[:, n] = self._bootstrap_late(
                        X,
                        assignment,
                        treatment,
                        y,
                        p,
                        pZ,
                        size=bootstrap_size,
                        seed=seeds[n],
                    )

            n_undefined = np.isnan(ate_bootstraps).sum(axis=1)
            for group, count in zip(self.t_groups, n_undefined):
                if count:
                    logger.warning(
                        f"The LATE of group {group} is undefined in {count} of "
                        f"{n_bootstraps} bootstrap samples, where the average effect of "
                        "the assignment on the treatment is 0. The interval leaves them "
                        "out and is not reliable: the assignment is a weak instrument."
                    )

            ate_lower = np.nanpercentile(
                ate_bootstraps, (self.ate_alpha / 2) * 100, axis=1
            )
            ate_upper = np.nanpercentile(
                ate_bootstraps, (1 - self.ate_alpha / 2) * 100, axis=1
            )
            return ate, ate_lower, ate_upper

    def _validate_p(self, p):
        """Checks the two propensities in p and returns each as a dict of arrays by
        treatment group."""
        check_p_conditions(p[0], self.t_groups, allow_zero=True)
        check_p_conditions(p[1], self.t_groups)
        return tuple(
            (
                {group: convert_pd_to_np(prop) for group, prop in p_z.items()}
                if isinstance(p_z, dict)
                else {self.t_groups[0]: convert_pd_to_np(p_z)}
            )
            for p_z in p
        )

    def _late(self, assignment, treatment, y, p, pZ, yhat_cs, yhat_ts):
        """LATE and its standard error for each treatment, from the Neyman-orthogonal score
        dr_y - LATE * dr_w of Chernozhukov et al (2018). Both are NaN where the mean of dr_w
        cancels to 0, by the same relative threshold as DoubleML. A score that is not finite
        raises an error, as that has another cause."""
        pZ = convert_pd_to_np(pZ)
        late = np.zeros(self.t_groups.shape[0])
        se = np.zeros(self.t_groups.shape[0])
        for i, group in enumerate(self.t_groups):
            mask = (treatment == group) | (treatment == self.control_name)
            dr_y, dr_w = _assignment_effects(
                y=y[mask],
                w=(treatment[mask] == group).astype(int),
                z=assignment[mask],
                p_1=p[1][group][mask],
                p_0=p[0][group][mask],
                pZ=pZ[mask],
                mu_t=yhat_ts[group][mask],
                mu_c=yhat_cs[group][mask],
            )
            if not (np.isfinite(dr_y).all() and np.isfinite(dr_w).all()):
                raise ValueError(
                    f"The doubly robust score of group {group} has NaN or infinite values. "
                    "Check y, p, pZ and the predictions of the outcome learners."
                )
            if np.abs(dr_w.mean()) <= 1e-12 * np.abs(dr_w).mean():
                late[i] = se[i] = np.nan
                continue
            late[i] = dr_y.mean() / dr_w.mean()
            score = dr_y - late[i] * dr_w
            se[i] = np.sqrt(score.var() / mask.sum()) / np.abs(dr_w.mean())
        return late, se

    def _iv_row_order(self, X, assignment, treatment, y, p, pZ):
        """Order of the rows by all values that estimate_ate() takes, and its digest."""
        columns = [y, assignment, convert_pd_to_np(pZ)]
        columns.extend(side[g] for side in p for g in self.t_groups)
        columns = {i: np.ravel(column) for i, column in enumerate(columns)}
        # fit() does not check the lengths, so leave such rows to the fit-order check.
        if any(values.shape != treatment.shape for values in columns.values()):
            return None
        rows = pd.util.hash_pandas_object(pd.DataFrame(columns), index=False)
        return _row_order(X, treatment, rows.to_numpy(), {})

    def _match_folds(self, X, assignment, treatment, y, p, pZ):
        """Return the training fold of each evaluation row, or None for new data."""
        if self._fit_folds is None or len(y) != len(self._fit_folds[1]):
            return None
        fit_digest, fit_folds = self._fit_folds
        rows = self._iv_row_order(X, assignment, treatment, y, p, pZ)
        if rows is None or rows[0] != fit_digest:
            return None
        _, order = rows
        folds = np.empty_like(fit_folds)
        folds[order] = fit_folds
        return folds

    def _out_of_fold_outcomes(self, X, folds=None):
        """Outcome predictions for the rows fit() saw, each from the fold models
        that fit() used for its pseudo-outcome, which were fit without its fold."""
        n = X.shape[0]
        if folds is None:
            cv = KFold(n_splits=3, shuffle=True, random_state=self._cv_seed)
            split_indices = [index for _, index in cv.split(np.zeros(n))]
        else:
            split_indices = [np.flatnonzero(folds == i) for i in range(3)]
        yhat_cs = {group: np.zeros(n) for group in self.t_groups}
        yhat_ts = {group: np.zeros(n) for group in self.t_groups}
        for ifold in range(3):
            tau_idx = split_indices[(ifold + 2) % 3]
            for group in self.t_groups:
                yhat_cs[group][tau_idx] = np.ravel(
                    self.models_mu_c[group][ifold].predict(X[tau_idx])
                )
                yhat_ts[group][tau_idx] = np.ravel(
                    self.models_mu_t[group][ifold].predict(X[tau_idx])
                )
        return yhat_cs, yhat_ts

    @contextmanager
    def _keep_fitted_state(self):
        """Puts back what fit() stored, after the bootstrap has refit this learner."""
        names = (
            "t_groups",
            "_classes",
            "models_mu_c",
            "models_mu_t",
            "models_tau",
            "propensity_1",
            "propensity_0",
            "propensity_assign",
            "_cv_seed",
            "_fit_data",
            "_fit_folds",
        )
        # fit() assigns new objects to these, so there is nothing to copy
        state = {name: getattr(self, name) for name in names}
        try:
            yield
        finally:
            for name, value in state.items():
                setattr(self, name, value)

    @staticmethod
    def _bootstrap_seeds(seed, n_bootstraps):
        """One cross-fitting seed for each bootstrap sample, so they do not share one split."""
        if seed is None:
            return [None] * n_bootstraps
        rng = np.random.RandomState(seed)
        return rng.randint(np.iinfo(np.int32).max, size=n_bootstraps).tolist()

    def bootstrap(self, X, assignment, treatment, y, p, pZ, size=None, seed=None):
        """Fit on a bootstrap sample and predict on the whole population.

        If size is None, draw as many samples as there are rows in X.
        """
        self._fit_bootstrap_sample(X, assignment, treatment, y, p, pZ, size, seed)
        return self.predict(X=X)

    def _bootstrap_late(self, X, assignment, treatment, y, p, pZ, size=None, seed=None):
        """Runs a single bootstrap. Fits on bootstrapped sample, then estimates the LATE on that sample."""
        X_b, assignment_b, treatment_b, y_b, p_b, pZ_b = self._fit_bootstrap_sample(
            X, assignment, treatment, y, p, pZ, size, seed
        )
        yhat_cs, yhat_ts = self._out_of_fold_outcomes(X_b)
        return self._late(assignment_b, treatment_b, y_b, p_b, pZ_b, yhat_cs, yhat_ts)[
            0
        ]

    def _fit_bootstrap_sample(self, X, assignment, treatment, y, p, pZ, size, seed):
        """Fits on a bootstrapped sample and returns that sample. ``seed`` sets both the rows
        drawn and the cross-fitting split."""
        X, assignment, treatment, y = convert_pd_to_np(X, assignment, treatment, y)
        rng = np.random if seed is None else np.random.RandomState(seed)
        idxs = _bootstrap_indices(X, size, rng)
        if seed is not None:
            seed = rng.randint(np.iinfo(np.int32).max)
        X_b = X[idxs]

        # t_groups is not known yet if this is the first fit, so fit() checks p_b
        p_b = tuple(
            (
                {g: convert_pd_to_np(prop)[idxs] for g, prop in p_z.items()}
                if isinstance(p_z, dict)
                else convert_pd_to_np(p_z)[idxs]
            )
            for p_z in p
        )

        pZ_b = convert_pd_to_np(pZ)[idxs]
        assignment_b = assignment[idxs]
        treatment_b = treatment[idxs]
        y_b = y[idxs]
        self.fit(
            X=X_b,
            assignment=assignment_b,
            treatment=treatment_b,
            y=y_b,
            p=p_b,
            pZ=pZ_b,
            seed=seed,
        )
        return X_b, assignment_b, treatment_b, y_b, self._validate_p(p_b), pZ_b

    def get_importance(
        self,
        X=None,
        tau=None,
        model_tau_feature=None,
        features=None,
        method="auto",
        normalize=True,
        test_size=0.3,
        random_state=None,
    ):
        """
        Builds a model (using X to predict estimated/actual tau), and then calculates feature importances
        based on a specified method.

        Currently supported methods are:

            - auto (calculates importance based on estimator's default implementation
              of feature importance; estimator must be tree-based).
              Note: if none provided, it uses lightgbm's LGBMRegressor as estimator,
              and "gain" as importance type.
            - permutation (calculates importance based on mean decrease in accuracy
              when a feature column is permuted; estimator can be any form).

        Hint: for permutation, downsample data for better performance especially if
        X.shape[1] is large.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            tau (np.array): a treatment effect vector (estimated/actual)
            model_tau_feature (sklearn/lightgbm/xgboost model object): an unfitted model object
            features (np.array): list/array of feature names. If None, an enumerated list will be used
            method (str): auto, permutation
            normalize (bool): normalize by sum of importances if method=auto (defaults to True)
            test_size (float/int): if float, represents the proportion of the dataset to include in the test split.
                                   If int, represents the absolute number of test samples (used for estimating
                                   permutation importance)
            random_state (int/RandomState instance/None): random state used in permutation importance estimation
        """
        explainer = Explainer(
            method=method,
            control_name=self.control_name,
            X=X,
            tau=tau,
            model_tau=model_tau_feature,
            features=features,
            classes=self._classes,
            normalize=normalize,
            test_size=test_size,
            random_state=random_state,
        )
        return explainer.get_importance()

    def get_shap_values(self, X=None, model_tau_feature=None, tau=None, features=None):
        """
        Builds a model (using X to predict estimated/actual tau), and then calculates shapley values.
        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            tau (np.array): a treatment effect vector (estimated/actual)
            model_tau_feature (sklearn/lightgbm/xgboost model object): an unfitted model object
            features (optional, np.array): list/array of feature names. If None, an enumerated list will be used.
        """
        explainer = Explainer(
            method="shapley",
            control_name=self.control_name,
            X=X,
            tau=tau,
            model_tau=model_tau_feature,
            features=features,
            classes=self._classes,
        )
        return explainer.get_shap_values()

    def plot_importance(
        self,
        X=None,
        tau=None,
        model_tau_feature=None,
        features=None,
        method="auto",
        normalize=True,
        test_size=0.3,
        random_state=None,
    ):
        """
        Builds a model (using X to predict estimated/actual tau), and then plots feature importances
        based on a specified method.

        Currently supported methods are:

            - auto (calculates importance based on estimator's default implementation
              of feature importance; estimator must be tree-based).
              Note: if none provided, it uses lightgbm's LGBMRegressor as estimator,
              and "gain" as importance type.
            - permutation (calculates importance based on mean decrease in accuracy
              when a feature column is permuted; estimator can be any form).

        Hint: for permutation, downsample data for better performance especially if
        X.shape[1] is large.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            tau (np.array): a treatment effect vector (estimated/actual)
            model_tau_feature (sklearn/lightgbm/xgboost model object): an unfitted model object
            features (optional, np.array): list/array of feature names. If None, an enumerated list will be used
            method (str): auto, permutation
            normalize (bool): normalize by sum of importances if method=auto (defaults to True)
            test_size (float/int): if float, represents the proportion of the dataset to include in the test split.
                                   If int, represents the absolute number of test samples (used for estimating
                                   permutation importance)
            random_state (int/RandomState instance/None): random state used in permutation importance estimation
        """
        explainer = Explainer(
            method=method,
            control_name=self.control_name,
            X=X,
            tau=tau,
            model_tau=model_tau_feature,
            features=features,
            classes=self._classes,
            normalize=normalize,
            test_size=test_size,
            random_state=random_state,
        )
        explainer.plot_importance()

    def plot_shap_values(
        self,
        X=None,
        tau=None,
        model_tau_feature=None,
        features=None,
        shap_dict=None,
        **kwargs,
    ):
        """
        Plots distribution of shapley values.

        If shapley values have been pre-computed, pass it through the shap_dict parameter.
        If shap_dict is not provided, this builds a new model (using X to predict estimated/actual tau),
        and then calculates shapley values.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix. Required if shap_dict is None.
            tau (np.array): a treatment effect vector (estimated/actual)
            model_tau_feature (sklearn/lightgbm/xgboost model object): an unfitted model object
            features (optional, np.array): list/array of feature names. If None, an enumerated list will be used.
            shap_dict (optional, dict): a dict of shapley value matrices. If None, shap_dict will be computed.
        """
        override_checks = False if shap_dict is None else True
        explainer = Explainer(
            method="shapley",
            control_name=self.control_name,
            X=X,
            tau=tau,
            model_tau=model_tau_feature,
            features=features,
            override_checks=override_checks,
            classes=self._classes,
        )
        explainer.plot_shap_values(shap_dict=shap_dict)

    def plot_shap_dependence(
        self,
        treatment_group,
        feature_idx,
        X,
        tau,
        model_tau_feature=None,
        features=None,
        shap_dict=None,
        interaction_idx="auto",
        **kwargs,
    ):
        """
        Plots dependency of shapley values for a specified feature, colored by an interaction feature.

        If shapley values have been pre-computed, pass it through the shap_dict parameter.
        If shap_dict is not provided, this builds a new model (using X to predict estimated/actual tau),
        and then calculates shapley values.

        This plots the value of the feature on the x-axis and the SHAP value of the same feature
        on the y-axis. This shows how the model depends on the given feature, and is like a
        richer extension of the classical partial dependence plots. Vertical dispersion of the
        data points represents interaction effects.

        Args:
            treatment_group (str or int): name of treatment group to create dependency plot on
            feature_idx (str or int): feature index / name to create dependency plot on
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            tau (np.array): a treatment effect vector (estimated/actual)
            model_tau_feature (sklearn/lightgbm/xgboost model object): an unfitted model object
            features (optional, np.array): list/array of feature names. If None, an enumerated list will be used.
            shap_dict (optional, dict): a dict of shapley value matrices. If None, shap_dict will be computed.
            interaction_idx (optional, str or int): feature index / name used in coloring scheme as interaction feature.
                If "auto" then shap.common.approximate_interactions is used to pick what seems to be the
                strongest interaction (note that to find to true strongest interaction you need to compute
                the SHAP interaction values).
        """
        override_checks = False if shap_dict is None else True
        explainer = Explainer(
            method="shapley",
            control_name=self.control_name,
            X=X,
            tau=tau,
            model_tau=model_tau_feature,
            features=features,
            override_checks=override_checks,
            classes=self._classes,
        )
        explainer.plot_shap_dependence(
            treatment_group=treatment_group,
            feature_idx=feature_idx,
            shap_dict=shap_dict,
            interaction_idx=interaction_idx,
            **kwargs,
        )


class BaseDRIVRegressor(BaseDRIVLearner):
    """
    A parent class for DRIV-learner regressor classes.
    """

    def __init__(
        self,
        learner=None,
        control_outcome_learner=None,
        treatment_outcome_learner=None,
        treatment_effect_learner=None,
        ate_alpha=0.05,
        control_name=0,
        preliminary_effect_learner=None,
        opt_reweighted=True,
    ):
        """Initialize a DRIV-learner regressor.

        Args:
            learner (optional): a model to estimate outcomes and treatment effects in both the control and treatment
                groups
            control_outcome_learner (optional): a model to estimate outcomes in the control group
            treatment_outcome_learner (optional): a model to estimate outcomes in the treatment group
            treatment_effect_learner (optional): a model to estimate treatment effects in the treatment group. It needs
                to take `sample_weight` as an input argument in `fit()`, unless `opt_reweighted` is False.
            ate_alpha (float, optional): the confidence level alpha of the ATE estimate
            control_name (str or int, optional): name of control group
            preliminary_effect_learner (optional): a model to estimate a preliminary treatment effect given X, which
                the pseudo-outcome of the treatment effect model starts from. It is fit on other folds than the
                treatment effect model and needs to take `sample_weight` as an input argument in `fit()`. If None,
                the pseudo-outcome starts from one initial effect for all units.
            opt_reweighted (bool, optional): whether to weight the treatment effect model by
                `(pZ * (1 - pZ) * compliance)**2`. If False, all units have the same weight, and units with
                a compliance close to 0 can dominate the fit.
        """
        super().__init__(
            learner=learner,
            control_outcome_learner=control_outcome_learner,
            treatment_outcome_learner=treatment_outcome_learner,
            treatment_effect_learner=treatment_effect_learner,
            ate_alpha=ate_alpha,
            control_name=control_name,
            preliminary_effect_learner=preliminary_effect_learner,
            opt_reweighted=opt_reweighted,
        )


class XGBDRIVRegressor(BaseDRIVRegressor):
    def __init__(
        self,
        ate_alpha=0.05,
        control_name=0,
        *args,
        preliminary_effect_learner=None,
        opt_reweighted=True,
        **kwargs,
    ):
        """Initialize a DRIV-learner with XGBoost models.

        `preliminary_effect_learner` and `opt_reweighted` are the options of `BaseDRIVLearner`. The other
        arguments are passed to `XGBRegressor`.
        """
        super().__init__(
            learner=XGBRegressor(*args, **kwargs),
            ate_alpha=ate_alpha,
            control_name=control_name,
            preliminary_effect_learner=preliminary_effect_learner,
            opt_reweighted=opt_reweighted,
        )
