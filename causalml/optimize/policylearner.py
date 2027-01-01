import logging

import numpy as np
import pandas as pd
from causalml.propensity import _validate_clip_bounds, compute_propensity_score
from causalml.inference._arg_order import shim_arg_order
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_consistent_length, column_or_1d

logger = logging.getLogger("causalml")


def _as_feature_matrix(X):
    """Keep a DataFrame, with its column names and dtypes, and convert the rest.

    Models may reject a DataFrame whose column names are repeated or not all
    strings, so that one is converted too.
    """
    if (
        isinstance(X, pd.DataFrame)
        and X.columns.is_unique
        and all(type(name) is str for name in X.columns)
    ):
        return X
    return np.asarray(X)


def _select_rows(X, index):
    """Select rows of a DataFrame or an array by position."""
    return X.iloc[index] if isinstance(X, pd.DataFrame) else X[index]


def _append_treatment(X, treatment):
    """Append the treatment to X by row position as the last column."""
    if isinstance(X, pd.DataFrame):
        name = "_w"
        while name in X.columns:
            name = "_" + name
        X_w = X.copy()
        # The same dtype in fit() and predict(), whatever the dtype of the treatment.
        X_w.insert(X.shape[1], name, np.asarray(treatment, dtype=float))
        return X_w
    return np.concatenate([X, treatment.reshape(-1, 1)], axis=1)


@shim_arg_order
class PolicyLearner:
    """
    A Learner that learns a treatment assignment policy with observational data using doubly robust estimator of causal
    effect for binary treatment.

    Details of the policy learner are available at `Athey and Wager (2018) <https://arxiv.org/abs/1702.02896>`_.

    """

    def __init__(
        self,
        outcome_learner=None,
        treatment_learner=None,
        policy_learner=None,
        clip_bounds=(1e-3, 1 - 1e-3),
        n_fold=5,
        random_state=None,
        calibration=False,
    ):
        """Initialize a treatment assignment policy learner.

        Args:
            outcome_learner (optional): a regression model to estimate outcomes. Defaults to
                GradientBoostingRegressor
            treatment_learner (optional): a classification model to estimate propensity scores. Defaults to
                ElasticNetPropensityModel
            policy_learner (optional): a classification model to estimate treatment assignment. It needs to take
                `sample_weight` as an input argument for `fit()`. Defaults to DecisionTreeClassifier
            clip_bounds (tuple, optional): lower and upper bounds for clipping propensity scores to avoid division by
                zero in PolicyLearner.fit(). Must satisfy 0 < lower < upper < 1
            n_fold (int, optional): the number of cross validation folds for outcome_learner
            random_state (int or RandomState, optional): a seed (int) or random number generator (RandomState)
                for the cross validation folds and the default outcome and policy learners. Learners passed by
                the caller keep their own random state
            calibration (bool, optional): whether to calibrate the default propensity model. Ignored when
                treatment_learner is given
        """
        self.model_mu = (
            outcome_learner
            if outcome_learner is not None
            else GradientBoostingRegressor(random_state=random_state)
        )
        self.model_w = treatment_learner
        self.model_pi = (
            policy_learner
            if policy_learner is not None
            else DecisionTreeClassifier(random_state=random_state)
        )
        self._policy_template = self.model_pi
        self.clip_bounds = clip_bounds
        self.cv = KFold(n_splits=n_fold, shuffle=True, random_state=random_state)
        self.calibration = calibration

        self._y_pred, self._tau_pred, self._w_pred, self._dr_score = (
            None,
            None,
            None,
            None,
        )

    def __repr__(self):
        return (
            "{}(model_mu={},\n"
            "\tmodel_w={},\n"
            "\tmodel_pi={})".format(
                self.__class__.__name__,
                self.model_mu.__repr__(),
                self.model_w.__repr__(),
                self.model_pi.__repr__(),
            )
        )

    def _outcome_estimate(self, X, w, y, folds=None):
        self._y_pred = np.zeros(len(y))
        self._tau_pred = np.zeros(len(y))

        splits = self.cv.split(y) if folds is None else folds
        for train_index, test_index in splits:
            X_train = _select_rows(X, train_index)
            X_test = _select_rows(X, test_index)
            w_train, w_test = w[train_index], w[test_index]
            y_train, _ = y[train_index], y[test_index]

            # safe=False also supports custom learners without get_params.
            model_mu = clone(self.model_mu, safe=False)
            model_mu.fit(_append_treatment(X_train, w_train), y_train)
            self._y_pred[test_index] = model_mu.predict(
                _append_treatment(X_test, w_test)
            )
            self._tau_pred[test_index] = model_mu.predict(
                _append_treatment(X_test, np.ones(len(w_test)))
            ) - model_mu.predict(_append_treatment(X_test, np.zeros(len(w_test))))

    def _treatment_estimate(self, X, w, folds=None):
        self._w_pred = np.zeros(len(w))

        splits = self.cv.split(w) if folds is None else folds
        for train_index, test_index in splits:
            X_train = _select_rows(X, train_index)
            X_test = _select_rows(X, test_index)
            w_train, w_test = w[train_index], w[test_index]

            self._w_pred[test_index], _ = compute_propensity_score(
                X=X_train,
                treatment=w_train,
                X_pred=X_test,
                treatment_pred=w_test,
                p_model=clone(self.model_w, safe=False),
                calibrate_p=self.calibration,
                clip_bounds=self.clip_bounds,
            )

    def fit(self, X, treatment, y, p=None, dhat=None):
        """Fit the treatment assignment policy learner.

        treatment, y, and dhat can have shape (n,) or (n, 1). Propensity scores
        p must have shape (n,). Each input must have one value per row of X.

        Args:
            X (np.array or pd.DataFrame): a feature matrix. A DataFrame with unique ``str`` column names
                is passed to the models as a DataFrame, otherwise as an array. The outcome model gets
                the treatment as an extra last column.
            treatment (np.array or pd.Series): a treatment vector (1 if treated, otherwise 0)
            y (np.array or pd.Series): an outcome vector
            p (optional, np.array or pd.Series): user provided propensity score vector between 0 and 1
            dhat (optional, np.array or pd.Series): user provided predicted treatment effect vector

        Returns:
            self: returns an instance of self.

        Raises:
            ValueError: If input shapes or clip_bounds are invalid, treatment values
                are missing or nonbinary, or all doubly robust scores are zero.
        """
        clip_bounds = _validate_clip_bounds(self.clip_bounds)

        # The folds are selected by row position, not by index label.
        X = _as_feature_matrix(X)
        # A column and a vector would broadcast to an (n, n) DR score matrix.
        treatment = column_or_1d(treatment)
        if pd.isna(treatment).any() or not np.isin(treatment, [0, 1]).all():
            raise ValueError("treatment must contain only 0 or 1.")
        y = column_or_1d(y)
        if p is not None:
            p = np.asarray(p, dtype=float)
            if p.ndim != 1:
                raise ValueError(
                    f"p must be a 1d array, got shape {p.shape}. Pass p.ravel() instead."
                )
        if dhat is not None:
            dhat = column_or_1d(dhat)
        check_consistent_length(X, treatment, y, p, dhat)

        # Use the same cross-fitting folds for outcome and propensity models.
        folds = list(self.cv.split(X, treatment))

        logger.info(
            "generating out-of-fold CV outcome estimates with {}".format(self.model_mu)
        )
        self._outcome_estimate(X, treatment, y, folds=folds)

        if dhat is not None:
            self._tau_pred = dhat

        if p is None:
            self._treatment_estimate(X, treatment, folds=folds)
        else:
            self._w_pred = np.clip(p, *clip_bounds)

        # Doubly Robust Modification
        self._dr_score = self._tau_pred + (treatment - self._w_pred) / self._w_pred / (
            1 - self._w_pred
        ) * (y - self._y_pred)

        # A zero-weight row has no preferred action and would add a third class.
        scores = self._dr_score
        nonzero = scores != 0
        if not nonzero.any():
            raise ValueError("Cannot fit a policy when all DR scores are zero.")
        if not nonzero.all():
            X = _select_rows(X, nonzero)
            scores = scores[nonzero]

        self.model_pi = clone(self._policy_template, safe=False)
        logger.info("training the treatment assignment model, {}".format(self.model_pi))
        self.model_pi.fit(X, np.sign(scores), sample_weight=np.abs(scores))

        return self

    def predict(self, X):
        """Predict treatment assignment that optimizes the outcome.

        Args:
            X (np.array or pd.DataFrame): a feature matrix

        Returns:
            (numpy.ndarray): predictions of treatment assignment.
        """

        return self.model_pi.predict(_as_feature_matrix(X))

    def predict_proba(self, X):
        """Predict treatment assignment score that optimizes the outcome.

        Args:
            X (np.array or pd.DataFrame): a feature matrix

        Returns:
            (numpy.ndarray): probabilities of the positive (treat) class, or zero
                for every row when the policy model never saw the treat class (class 1).
        """

        proba = self.model_pi.predict_proba(_as_feature_matrix(X))
        classes = getattr(self.model_pi, "classes_", None)
        if classes is None:
            return proba[:, 1]

        treat_class = np.flatnonzero(np.asarray(classes) == 1)
        return (
            proba[:, treat_class[0]] if treat_class.size else np.zeros(proba.shape[0])
        )
