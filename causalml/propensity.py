from abc import ABCMeta, abstractmethod
import logging
import numpy as np
from packaging.version import parse as Version
from sklearn import __version__ as sklearn_version
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.isotonic import IsotonicRegression

try:
    import xgboost as xgb
except ValueError as exc:
    from causalml.exceptions import handle_xgboost_error

    handle_xgboost_error(exc)

logger = logging.getLogger("causalml")

# scikit-learn 1.10 removed the `penalty` argument of LogisticRegressionCV: the
# penalty now follows from `l1_ratios` alone. Before 1.10, `l1_ratios` is only
# used with `penalty="elasticnet"`, so it must still be passed there. `.release`
# also covers 1.10 pre-releases.
_SKLEARN_GE_110 = Version(sklearn_version).release[:2] >= (1, 10)


def _validate_clip_bounds(clip_bounds):
    try:
        lower, upper = clip_bounds
        lower, upper = float(lower), float(upper)
    except (TypeError, ValueError):
        raise ValueError(
            f"clip_bounds must be a (lower, upper) pair with 0 < lower < upper < 1, but was {clip_bounds!r}"
        ) from None
    if not (np.isfinite(lower) and np.isfinite(upper) and 0 < lower < upper < 1):
        raise ValueError(
            f"clip_bounds must satisfy 0 < lower < upper < 1, but was {clip_bounds!r}"
        )
    return lower, upper


def _fit_calibrator(scores, y, clip_bounds):
    """Fit an isotonic regression from propensity scores to the share of treated rows.

    Isotonic regression gives each block of scores the treated share of its rows, so
    a block with few rows is easily 0 or 1. To avoid this, each block counts one more
    row, with the treated share of all rows.
    """
    # With float32 scores, the shares within a block can differ in the last digit.
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=float)
    # fit() merges scores that are almost equal, so the lowest or highest score can be
    # just outside the fitted range. Without "clip", its share would be NaN.
    share = IsotonicRegression(out_of_bounds="clip").fit(scores, y).predict(scores)
    _, block, n_rows = np.unique(share, return_inverse=True, return_counts=True)
    n_rows = n_rows[block]
    share = (n_rows * share + y.mean()) / (n_rows + 1)
    return IsotonicRegression(
        out_of_bounds="clip", y_min=clip_bounds[0], y_max=clip_bounds[1]
    ).fit(scores, share)


class PropensityModel(BaseEstimator, metaclass=ABCMeta):
    def __init__(self, clip_bounds=(1e-3, 1 - 1e-3), calibrate=True, **model_kwargs):
        """
        Args:
            clip_bounds (tuple): lower and upper bounds for clipping propensity scores. Bounds should be implemented
                    such that: 0 < lower < upper < 1, to avoid division by zero in BaseRLearner.fit_predict() step.
            calibrate (bool): whether to calibrate the propensity scores with isotonic regression. A block of scores
                    with few rows is moved towards the treated share of all rows, so that it does not reach 0 or 1.
                    Calibration cannot repair a model that misses how the treatment was assigned. Estimates that use
                    its scores stay biased, and their confidence intervals can be too narrow.
            model_kwargs: Keyword arguments to be passed to the underlying classification model.
        """
        self.clip_bounds = clip_bounds
        self.calibrate = calibrate
        self.model_kwargs = model_kwargs
        self.model = self._model
        self.calibrator = None

    @property
    @abstractmethod
    def _model(self):
        pass

    def get_params(self, deep=True):
        return {**super().get_params(deep=False), **self.model_kwargs}

    def set_params(self, **params):
        for k, v in params.items():
            if k in self._get_param_names():
                setattr(self, k, v)
            else:
                self.model_kwargs[k] = v
        self.model = self._model
        return self

    def __repr__(self):
        return self.model.__repr__()

    def fit(self, X, y):
        """
        Fit a propensity model.

        Args:
            X (numpy.ndarray, pd.DataFrame, or pl.DataFrame): a feature matrix.
                scikit-learn >= 1.6 accepts pandas and Polars DataFrames
                natively, so no conversion is performed here.
            y (numpy.ndarray, pd.Series, or pl.Series): the binary treatment
                indicator, not the outcome. A propensity score is P(W = 1 | X),
                so this vector must be the treatment assignment.

        Returns:
            (PropensityModel): the fitted model itself.
        """
        _validate_clip_bounds(self.clip_bounds)
        self.model.fit(X, y)
        if self.calibrate:
            # Fit a calibrator to the propensity scores with IsotonicRegression.
            # Ref: https://scikit-learn.org/stable/modules/isotonic.html
            self.calibrator = _fit_calibrator(
                self.model.predict_proba(X)[:, 1], y, self.clip_bounds
            )
        return self

    def predict(self, X):
        """
        Predict propensity scores.

        Args:
            X (numpy.ndarray, pd.DataFrame, or pl.DataFrame): a feature matrix

        Returns:
            (numpy.ndarray): Propensity scores between 0 and 1.
        """
        _validate_clip_bounds(self.clip_bounds)
        p = self.model.predict_proba(X)[:, 1]
        if self.calibrate:
            p = self.calibrator.transform(p)

        return np.clip(np.asarray(p, dtype=float), *self.clip_bounds)

    def fit_predict(self, X, y):
        """
        Fit a propensity model and predict propensity scores.

        Args:
            X (numpy.ndarray, pd.DataFrame, or pl.DataFrame): a feature matrix
            y (numpy.ndarray, pd.Series, or pl.Series): the binary treatment
                indicator, not the outcome. A propensity score is P(W = 1 | X),
                so this vector must be the treatment assignment.

        Returns:
            (numpy.ndarray): Propensity scores between 0 and 1.
        """
        self.fit(X, y)
        propensity_scores = self.predict(X)
        return propensity_scores


class LogisticRegressionPropensityModel(PropensityModel):
    """
    Propensity regression model based on the LogisticRegression algorithm.
    """

    @property
    def _model(self):
        kwargs = {
            "solver": "saga",
            "Cs": 4,
            "scoring": "neg_log_loss",
            "l1_ratios": np.linspace(1e-3, 1 - 1e-3, 4),
            "cv": StratifiedKFold(
                n_splits=self.model_kwargs.get("n_fold", 4),
                shuffle=True,
                random_state=self.model_kwargs.get("random_state", 42),
            ),
            "random_state": 42,
        }
        if not _SKLEARN_GE_110:
            kwargs["penalty"] = "elasticnet"
        kwargs.update({k: v for k, v in self.model_kwargs.items() if k != "n_fold"})

        return LogisticRegressionCV(**kwargs)


class ElasticNetPropensityModel(LogisticRegressionPropensityModel):
    pass


class GradientBoostedPropensityModel(PropensityModel):
    """
    Gradient boosted propensity score model with optional early stopping.

    Notes
    -----
    Please see the xgboost documentation for more information on gradient boosting tuning parameters:
    https://xgboost.readthedocs.io/en/latest/python/python_api.html
    """

    def __init__(
        self,
        early_stop=False,
        clip_bounds=(1e-3, 1 - 1e-3),
        calibrate=True,
        **model_kwargs,
    ):
        self.early_stop = early_stop
        super().__init__(clip_bounds, calibrate, **model_kwargs)

    @property
    def _model(self):
        kwargs = {
            "max_depth": 3,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "objective": "binary:logistic",
            "nthread": -1,
            "colsample_bytree": 0.8,
            "random_state": 42,
        }
        kwargs.update(self.model_kwargs)

        if self.early_stop:
            kwargs.setdefault("early_stopping_rounds", 10)

        return xgb.XGBClassifier(**kwargs)

    def fit(self, X, y, stop_val_size=0.2):
        """
        Fit a propensity model.

        Args:
            X (numpy.ndarray, pd.DataFrame, or pl.DataFrame): a feature matrix
            y (numpy.ndarray, pd.Series, or pl.Series): the binary treatment
                indicator, not the outcome. A propensity score is P(W = 1 | X),
                so this vector must be the treatment assignment.

        Returns:
            (PropensityModel): the fitted model itself.
        """
        _validate_clip_bounds(self.clip_bounds)
        if self.early_stop:
            # Same seed as the classifier (see _model), and stratified on
            # treatment so the validation set keeps both arms. stratify needs
            # at least two members per class, so fall back to a plain split
            # for degenerate treatment vectors.
            _, class_counts = np.unique(y, return_counts=True)
            stratify = y if class_counts.min() >= 2 else None
            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=stop_val_size,
                random_state=self.model_kwargs.get("random_state", 42),
                stratify=stratify,
            )

            self.model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
            )
            if self.calibrate:
                self.calibrator = _fit_calibrator(
                    self.model.predict_proba(X)[:, 1], y, self.clip_bounds
                )
        else:
            super().fit(X, y)
        return self


def _predict_propensity_score(p_model, X, clip_bounds=(1e-3, 1 - 1e-3)):
    """Return the propensity scores of a fitted propensity model.

    Probabilities from ``predict_proba`` are clipped to ``clip_bounds``. A model
    without it, such as a PropensityModel, returns its scores with ``predict``,
    which already applies the model's own bounds.
    """
    try:
        p = p_model.predict_proba(X)[:, 1]
    except AttributeError:
        logger.info("predict_proba not available, using predict instead")
        return p_model.predict(X)
    return np.clip(np.asarray(p, dtype=float), *clip_bounds)


def compute_propensity_score(
    X,
    treatment,
    p_model=None,
    X_pred=None,
    treatment_pred=None,
    calibrate_p=True,
    clip_bounds=(1e-3, 1 - 1e-3),
):
    """Generate propensity score if user didn't provide and optionally calibrate.

    Args:
        X (np.matrix, pd.DataFrame, or pl.DataFrame): features for training
        treatment (np.array, pd.Series, or pl.Series): a treatment vector for training
        p_model (model object, optional): a binary classifier with either a predict_proba or predict method
        X_pred (np.matrix, pd.DataFrame, or pl.DataFrame, optional): features for prediction
        treatment_pred (np.array, pd.Series, or pl.Series, optional): a treatment vector for prediction
        calibrate_p (bool, optional): whether calibrate the propensity score
        clip_bounds (tuple, optional): lower and upper bounds for clipping propensity scores. Bounds should be implemented
                    such that: 0 < lower < upper < 1, to avoid division by zero in BaseRLearner.fit_predict() step.

    Returns:
        (tuple)
            - p (numpy.ndarray): propensity score
            - p_model (PropensityModel): either the original p_model or a trained ElasticNetPropensityModel
    """
    clip_bounds = _validate_clip_bounds(clip_bounds)
    if treatment_pred is None:
        treatment_pred = treatment.copy() if hasattr(treatment, "copy") else treatment

    if p_model is None:
        p_model = ElasticNetPropensityModel(
            clip_bounds=clip_bounds, calibrate=calibrate_p
        )

    p_model.fit(X, treatment)

    X_pred = X if X_pred is None else X_pred

    p = _predict_propensity_score(p_model, X_pred, clip_bounds)

    # PropensityModel.predict already clips, but a user-supplied classifier
    # does not, and a score of exactly 0 or 1 divides by zero in the DR-learner
    # and TMLE, and trips check_p_conditions. Clip whatever the model returned
    # so clip_bounds holds for every model.
    return np.clip(np.asarray(p, dtype=float), *clip_bounds), p_model


def compute_r_residuals(
    X,
    treatment,
    y,
    outcome_learner,
    propensity_learner=None,
    p=None,
    method="predict",
    n_folds=5,
    random_state=None,
    n_jobs=-1,
    compute_w_residual=True,
    *,
    splits=None,
):
    """Cross-fitted outcome/treatment residuals for the R-loss (Nie & Wager, 2021).

    Computes out-of-fold m_hat(X) = E[Y|X] and e_hat(X) = E[W|X] via
    cross-fitting with treatment-stratified folds by default, and returns:

        y_residual = y - m_hat(X)
        w_residual = w - e_hat(X)

    A candidate CATE model tau_hat is scored against these via the R-loss:

        R-loss(tau_hat) = mean[(y_residual - w_residual * tau_hat(X)) ** 2]

    This is also the quantity BaseRLearner.fit() implicitly minimizes: fitting
    the per-arm effect model against target (y_residual / w_residual) with
    sample_weight = w_residual ** 2 is the weighted-least-squares solution to
    the same R-loss objective.

    Args:
        X (numpy.ndarray or pandas.DataFrame): a feature matrix
        treatment (numpy.ndarray or pandas.Series): a binary treatment indicator (0 or 1),
            of shape (n,) or (n, 1)
        y (numpy.ndarray or pandas.Series): an outcome vector, of shape (n,) or (n, 1)
        outcome_learner (model): a model to estimate E[Y|X]. Must implement
            fit/predict (or predict_proba if method="predict_proba")
        propensity_learner (PropensityModel, optional): passed through to
            compute_propensity_score(). Ignored if `p` is given.
            Defaults to ElasticNetPropensityModel
        p (numpy.ndarray or pandas.Series, optional): pre-computed propensity
            scores of shape (n,), with one score per row of X. If given,
            propensity is not re-estimated in-fold. Ignored when
            compute_w_residual=False.
        method (str, optional): "predict" or "predict_proba" (for classifier
            outcome learners, e.g. BaseRClassifier). Only the positive-class
            column is used for "predict_proba". Default "predict"
        n_folds (int, optional): number of cross-fitting folds. Default 5
        random_state (int or None, optional): random seed for the fold splitter
        n_jobs (int, optional): parallel jobs forwarded to cross_val_predict
            for the outcome model. Default -1
        compute_w_residual (bool, optional): whether to compute and return
            w_residual. If False, skips propensity estimation entirely (no
            in-fold propensity model is fit) and returns w_residual=None.
            Set False when only the outcome residual is needed -- e.g.
            BaseRLearner.fit(), which already has propensity scores from
            elsewhere and would otherwise pay for a redundant per-fold
            propensity fit whose output is discarded. Default True.
        splits (list of tuple, optional): (train, test) position arrays in X.
            Test positions must partition the rows of X. If supplied, these
            folds are used instead of drawing splits with n_folds and random_state.

    Returns:
        (tuple):
            - y_residual (numpy.ndarray): y - m_hat(X), out-of-fold
            - w_residual (numpy.ndarray or None): w - e_hat(X), out-of-fold
              (or w - p directly if `p` was supplied), or None if
              compute_w_residual=False

    Raises:
        ValueError: if compute_w_residual=True and `p` is given with a
            shape other than (n,).
    """
    treatment = np.asarray(treatment)
    y = np.asarray(y, dtype=float)
    # Preserve the target shape for regressors that require a 2-D y.
    regression_target = y
    # Use one value per row for binary classification and residual arithmetic.
    if treatment.ndim == 2 and treatment.shape[1] == 1:
        treatment = treatment.ravel()
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()

    if splits is None:
        splits = list(
            StratifiedKFold(
                n_splits=n_folds, shuffle=True, random_state=random_state
            ).split(X, treatment)
        )

    if compute_w_residual and p is not None:
        p = np.asarray(p, dtype=float)
        n = len(treatment)
        if p.shape != (n,):
            message = f"p must have shape ({n},), but had shape {p.shape}."
            if p.shape == (n, 1):
                message += " Pass p.ravel() instead."
            raise ValueError(message)

    if method == "predict_proba":
        yhat = cross_val_predict(
            outcome_learner, X, y, cv=splits, method="predict_proba", n_jobs=n_jobs
        )[:, 1]
    else:
        yhat = cross_val_predict(
            outcome_learner, X, regression_target, cv=splits, n_jobs=n_jobs
        )

    # Some learners return a column even for a vector y.
    y_residual = y - yhat.reshape(y.shape)

    if not compute_w_residual:
        return y_residual, None

    if p is not None:
        w_residual = treatment - p
    else:
        X_rows = getattr(X, "iloc", X)
        w_residual = np.empty(len(treatment), dtype=float)
        for train_idx, test_idx in splits:
            p_test, _ = compute_propensity_score(
                X=X_rows[train_idx],
                treatment=treatment[train_idx],
                p_model=(
                    clone(propensity_learner)
                    if propensity_learner is not None
                    else None
                ),
                X_pred=X_rows[test_idx],
                treatment_pred=treatment[test_idx],
            )
            w_residual[test_idx] = treatment[test_idx] - p_test

    return y_residual, w_residual
