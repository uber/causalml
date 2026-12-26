import logging

import numpy as np
from causalml.propensity import compute_propensity_score
from causalml.inference._arg_order import shim_arg_order
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger("causalml")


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
                zero in PolicyLearner.fit()
            n_fold (int, optional): the number of cross validation folds for outcome_learner
            random_state (int or RandomState, optional): a seed (int) or random number generator (RandomState)
            calibration (bool, optional): whether to calibrate the default propensity model. Ignored when
                treatment_learner is given
        """
        self.model_mu = (
            outcome_learner
            if outcome_learner is not None
            else GradientBoostingRegressor()
        )
        self.model_w = treatment_learner
        self.model_pi = (
            policy_learner if policy_learner is not None else DecisionTreeClassifier()
        )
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

    def _outcome_estimate(self, X, w, y):
        self._y_pred = np.zeros(len(y))
        self._tau_pred = np.zeros(len(y))

        for train_index, test_index in self.cv.split(y):
            X_train, X_test = X[train_index], X[test_index]
            w_train, w_test = w[train_index], w[test_index]
            y_train, _ = y[train_index], y[test_index]

            self.model_mu.fit(
                np.concatenate([X_train, w_train.reshape(-1, 1)], axis=1), y_train
            )
            self._y_pred[test_index] = self.model_mu.predict(
                np.concatenate([X_test, w_test.reshape(-1, 1)], axis=1)
            )
            self._tau_pred[test_index] = self.model_mu.predict(
                np.concatenate([X_test, np.ones((len(w_test), 1))], axis=1)
            ) - self.model_mu.predict(
                np.concatenate([X_test, np.zeros((len(w_test), 1))], axis=1)
            )

    def _treatment_estimate(self, X, w):
        self._w_pred = np.zeros(len(w))

        for train_index, test_index in self.cv.split(w):
            X_train, X_test = X[train_index], X[test_index]
            w_train, w_test = w[train_index], w[test_index]

            self._w_pred[test_index], _ = compute_propensity_score(
                X=X_train,
                treatment=w_train,
                X_pred=X_test,
                treatment_pred=w_test,
                p_model=self.model_w,
                calibrate_p=self.calibration,
                clip_bounds=self.clip_bounds,
            )

    def fit(self, X, treatment, y, p=None, dhat=None):
        """Fit the treatment assignment policy learner.

        Args:
            X (np.array or pd.DataFrame): a feature matrix
            treatment (np.array or pd.Series): a treatment vector (1 if treated, otherwise 0)
            y (np.array or pd.Series): an outcome vector
            p (optional, np.array or pd.Series): user provided propensity score vector between 0 and 1
            dhat (optional, np.array or pd.Series): user provided predicted treatment effect vector

        Returns:
            self: returns an instance of self.
        """
        # The folds are selected by row position, not by index label.
        X, treatment, y = np.asarray(X), np.asarray(treatment), np.asarray(y)

        logger.info(
            "generating out-of-fold CV outcome estimates with {}".format(self.model_mu)
        )
        self._outcome_estimate(X, treatment, y)

        if dhat is not None:
            self._tau_pred = np.asarray(dhat)

        if p is None:
            self._treatment_estimate(X, treatment)
        else:
            self._w_pred = np.clip(np.asarray(p), *self.clip_bounds)

        # Doubly Robust Modification
        self._dr_score = self._tau_pred + (treatment - self._w_pred) / self._w_pred / (
            1 - self._w_pred
        ) * (y - self._y_pred)

        target = self._dr_score.copy()
        target = np.sign(target)

        logger.info("training the treatment assignment model, {}".format(self.model_pi))
        self.model_pi.fit(X, target, sample_weight=abs(self._dr_score))

        return self

    def predict(self, X):
        """Predict treatment assignment that optimizes the outcome.

        Args:
            X (np.array or pd.DataFrame): a feature matrix

        Returns:
            (numpy.ndarray): predictions of treatment assignment.
        """

        return self.model_pi.predict(np.asarray(X))

    def predict_proba(self, X):
        """Predict treatment assignment score that optimizes the outcome.

        Args:
            X (np.array or pd.DataFrame): a feature matrix

        Returns:
            (numpy.ndarray): probabilities of the positive (treat) class, or zero
                for every row when the policy model never saw the treat class (class 1).
        """

        proba = self.model_pi.predict_proba(np.asarray(X))
        classes = getattr(self.model_pi, "classes_", None)
        if classes is None:
            return proba[:, 1]

        treat_class = np.flatnonzero(np.asarray(classes) == 1)
        return (
            proba[:, treat_class[0]] if treat_class.size else np.zeros(proba.shape[0])
        )
