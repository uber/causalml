import logging
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from scipy.stats import norm
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import column_or_1d

from causalml.inference.meta.utils import (
    check_treatment_vector,
    check_p_conditions,
    convert_pd_to_np,
)
from causalml.inference._arg_order import shim_arg_order

logger = logging.getLogger("causalml")


def logit_tmle(x, y, a, h0, h1):
    p = expit(a + x[0] * h0 + x[1] * h1)
    return np.mean(-np.log(np.power(p, y) * np.power(1 - p, 1 - y)))


def logit_tmle_grad(x, y, a, h0, h1):
    p = expit(a + x[0] * h0 + x[1] * h1)
    return np.array([-np.mean((y - p) * h0), -np.mean((y - p) * h1)])


def logit_tmle_hess(x, y, a, h0, h1):
    p = expit(a + x[0] * h0 + x[1] * h1)
    return np.array(
        [
            [np.mean(p * (1 - p) * h0 * h0), np.mean(p * (1 - p) * h0 * h1)],
            [np.mean(p * (1 - p) * h0 * h1), np.mean(p * (1 - p) * h1 * h1)],
        ]
    )


def _joint_propensity(p, t_groups, min_propensity=1e-3):
    """Convert propensity scores relative to control into probabilities among all groups.

    The score of a group is P(group) / (P(group) + P(control)), so its odds are P(group) / P(control). The odds of all
    groups give P(control) = 1 / (1 + sum(odds)) and P(group) = odds * P(control). This is the softmax of the log odds,
    which stays finite for scores close to 0 or 1.

    Args:
        p (dict): a dictionary of treatment groups that map to propensity vectors relative to control
        t_groups (numpy.array): the treatment groups
        min_propensity (float, optional): a lower bound for the probabilities of several treatment groups. The
            probability of control gets smaller with each group, and its inverse is used as a weight.

    Returns:
        (tuple)

            - p_control (numpy.array): the probability of control for each row
            - p_treat (dict): the probability of each treatment group for each row
    """
    if len(t_groups) == 1:
        p_group = np.asarray(p[t_groups[0]])
        return 1 - p_group, {t_groups[0]: p_group}

    log_odds = [logit(np.asarray(p[group], dtype=float)) for group in t_groups]
    log_odds = np.column_stack([np.zeros(len(log_odds[0]))] + log_odds)
    prob = np.maximum(softmax(log_odds, axis=1), min_propensity)

    return prob[:, 0], dict(zip(t_groups, prob[:, 1:].T))


def simple_tmle(y, w, q0w, q1w, p, alpha=0.0001, w0=None, p0=None):
    """Calculate the ATE and variances with the simplified TMLE method.

    Args:
        y (numpy.array): an outcome vector
        w (numpy.array): a treatment vector
        q0w (numpy.array): an outcome prediction vector given no treatment
        q1w (numpy.array): an outcome prediction vector given treatment
        p (numpy.array): a propensity score vector
        alpha (float, optional): a clipping threshold for predictions
        w0 (numpy.array, optional): an indicator vector of the control rows. If None, 1 - w. The outcomes of rows that
            are neither treated nor control are not used, but the effect is averaged over these rows too.
        p0 (numpy.array, optional): a vector of the probabilities of control. If None, 1 - p.

    Returns:
        (tuple)

            - ate (float): ATE
            - se (float): The standard error of ATE
    """
    w0 = 1 - w if w0 is None else w0
    p0 = 1 - p if p0 is None else p0
    observed = (w + w0) > 0

    scaler = MinMaxScaler()
    ystar = scaler.fit_transform(y[observed].reshape(-1, 1)).flatten()

    q0 = np.clip(scaler.transform(q0w.reshape(-1, 1)).flatten(), alpha, 1 - alpha)
    q1 = np.clip(scaler.transform(q1w.reshape(-1, 1)).flatten(), alpha, 1 - alpha)
    qaw = q0 * (1 - w) + q1 * w
    intercept = logit(qaw)

    h1 = w / p
    h0 = w0 / p0
    sol = minimize(
        logit_tmle,
        np.zeros(2),
        args=(ystar, intercept[observed], h0[observed], h1[observed]),
        method="Newton-CG",
        jac=logit_tmle_grad,
        hess=logit_tmle_hess,
    )

    qawstar = scaler.inverse_transform(
        expit(intercept + sol.x[0] * h0 + sol.x[1] * h1).reshape(-1, 1)
    ).flatten()
    q0star = scaler.inverse_transform(
        expit(logit(q0) + sol.x[0] / p0).reshape(-1, 1)
    ).flatten()
    q1star = scaler.inverse_transform(
        expit(logit(q1) + sol.x[1] / p).reshape(-1, 1)
    ).flatten()

    ic = (h1 - h0) * (y - qawstar) + q1star - q0star - np.mean(q1star - q0star)

    return np.mean(q1star - q0star), np.sqrt(np.var(ic) / np.size(y))


@shim_arg_order
class TMLELearner:
    """Targeted maximum likelihood estimation.

    Each treatment group is compared with the control group. With several treatment groups, the effect of each group is
    averaged over all rows, including those of the other groups, so that the effects can be compared.

    Ref: Gruber, S., & Van Der Laan, M. J. (2009). Targeted maximum likelihood estimation: A gentle introduction.
    """

    def __init__(
        self,
        learner,
        ate_alpha=0.05,
        control_name=0,
        cv=None,
    ):
        """Initialize a TMLE learner.

        Args:
            learner: a model to estimate the outcome
            ate_alpha (float, optional): the confidence level alpha of the ATE estimate
            control_name (str or int, optional): the name of the control group
            cv (sklearn.model_selection._BaseKFold, optional): sklearn CV object.
                For each treatment versus control comparison, every observation
                must appear in exactly one validation fold.
        """
        self.model_tau = learner
        self.ate_alpha = ate_alpha
        self.control_name = control_name
        self.cv = cv

    def __repr__(self):
        return "{}(model={}, cv={})".format(
            self.__class__.__name__, self.model_tau.__repr__(), self.cv
        )

    def estimate_ate(self, X, treatment, y, p, segment=None, return_ci=False):
        """Estimate the Average Treatment Effect (ATE).

        treatment and y can have shape (n,) or (n, 1).

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            treatment (np.array or pd.Series): a treatment vector
            y (np.array or pd.Series): an outcome vector
            p (np.ndarray or pd.Series or dict): an array of propensity scores of float (0,1) in the single-treatment
                case; or, a dictionary of treatment groups that map to propensity vectors of float (0,1).
                With several treatment groups, the scores of a group must be its probability relative to control,
                P(group) / (P(group) + P(control)), not its overall probability. They are needed for all rows,
                including those of the other groups. The probabilities among all groups follow from them and are
                clipped to at least 0.001.
            segment (np.array, optional): An optional segment vector of int. If given, the ATE and its CI will be
                                          estimated for each segment.
            return_ci (bool, optional): Whether to return confidence intervals

        Returns:
            (tuple): The ATE and its confidence interval (LB, UB) for each treatment, t and segment, s
        """
        X, treatment, y = convert_pd_to_np(X, treatment, y)
        # A column and a vector would broadcast to an (n, n) influence curve.
        treatment = column_or_1d(treatment)
        y = column_or_1d(y)
        check_treatment_vector(treatment, self.control_name)
        self.t_groups = np.unique(treatment[treatment != self.control_name])
        self.t_groups.sort()

        check_p_conditions(p, self.t_groups)
        if isinstance(p, (np.ndarray, pd.Series)):
            treatment_name = self.t_groups[0]
            p = {treatment_name: convert_pd_to_np(p)}
        elif isinstance(p, dict):
            p = {
                treatment_name: convert_pd_to_np(_p) for treatment_name, _p in p.items()
            }

        p_control, p_treat = _joint_propensity(p, self.t_groups)
        w_control = (treatment == self.control_name).astype(int)
        X_c = np.hstack((X, np.zeros((len(y), 1))))
        X_t = np.hstack((X, np.ones((len(y), 1))))

        ate = []
        ate_lb = []
        ate_ub = []

        for _, group in enumerate(self.t_groups):
            logger.info("Estimating ATE for group {}.".format(group))
            # Compare the group with the control group only; the outcomes of the
            # other treatment groups belong to neither side of this contrast.
            w = (treatment == group).astype(int)
            mask = (w + w_control) > 0
            rows, other = np.flatnonzero(mask), np.flatnonzero(~mask)
            X_group = np.hstack((X[mask], w[mask].reshape(-1, 1)))
            y_group = y[mask]

            yhat_c = np.zeros(len(y))
            yhat_t = np.zeros(len(y))
            if self.cv:
                validation_counts = np.zeros(len(y_group), dtype=np.intp)
                for i_fold, (i_trn, i_val) in enumerate(
                    self.cv.split(X[mask], y_group), 1
                ):
                    np.add.at(validation_counts, i_val, 1)
                    logger.info("Training an outcome model for CV #{}".format(i_fold))
                    self.model_tau.fit(X_group[i_trn], y_group[i_trn])

                    yhat_c[rows[i_val]] = self.model_tau.predict(X_c[rows[i_val]])
                    yhat_t[rows[i_val]] = self.model_tau.predict(X_t[rows[i_val]])
                    if len(other) > 0:
                        # No fold trains on the other groups, so they get the mean
                        # prediction of all folds.
                        pred_c = self.model_tau.predict(X_c[other])
                        pred_t = self.model_tau.predict(X_t[other])
                        yhat_c[other] += (pred_c - yhat_c[other]) / i_fold
                        yhat_t[other] += (pred_t - yhat_t[other]) / i_fold

                if not np.all(validation_counts == 1):
                    raise ValueError(
                        "TMLE cross-validation must assign every row to exactly one "
                        "validation fold."
                    )
            else:
                self.model_tau.fit(X_group, y_group)

                yhat_c = self.model_tau.predict(X_c)
                yhat_t = self.model_tau.predict(X_t)

            if segment is None:
                logger.info("Training the TMLE learner.")
                _ate, se = simple_tmle(
                    y, w, yhat_c, yhat_t, p_treat[group], w0=w_control, p0=p_control
                )
                _ate_lb = _ate - se * norm.ppf(1 - self.ate_alpha / 2)
                _ate_ub = _ate + se * norm.ppf(1 - self.ate_alpha / 2)
            else:
                assert (
                    segment.shape[0] == X.shape[0] and segment.ndim == 1
                ), "Segment must be the 1-d np.array of int."
                segments = np.unique(segment)

                _ate = []
                _ate_lb = []
                _ate_ub = []
                for s in sorted(segments):
                    logger.info("Training the TMLE learner for segment {}.".format(s))
                    filt = segment == s
                    _ate_s, se = simple_tmle(
                        y[filt],
                        w[filt],
                        yhat_c[filt],
                        yhat_t[filt],
                        p_treat[group][filt],
                        w0=w_control[filt],
                        p0=p_control[filt],
                    )
                    _ate_lb_s = _ate_s - se * norm.ppf(1 - self.ate_alpha / 2)
                    _ate_ub_s = _ate_s + se * norm.ppf(1 - self.ate_alpha / 2)

                    _ate.append(_ate_s)
                    _ate_lb.append(_ate_lb_s)
                    _ate_ub.append(_ate_ub_s)

            ate.append(_ate)
            ate_lb.append(_ate_lb)
            ate_ub.append(_ate_ub)

        return np.array(ate), np.array(ate_lb), np.array(ate_ub)
