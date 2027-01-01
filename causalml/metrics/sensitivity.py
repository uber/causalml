import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib import import_module
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from causalml.inference._arg_order import shim_arg_order

logger = logging.getLogger("sensitivity")

SUMMARY_COLS = ["Method", "ATE", "New ATE", "New ATE LB", "New ATE UB"]


def _padded_limits(lower, upper):
    """Return lower and upper plot limits with ten-percent padding."""
    return lower - abs(lower) * 0.1, upper + abs(upper) * 0.1


def _default_alpha_range(y):
    """Return evenly spaced values around 0 spanning the interquartile range of y."""
    if pd.api.types.is_bool_dtype(y):
        # pandas cannot interpolate the quantiles of booleans.
        y = y.dropna().astype(float)
    iqr = y.quantile(0.75) - y.quantile(0.25)
    alpha_range = np.linspace(-iqr / 2, iqr / 2, 11)
    if 0 not in alpha_range:
        alpha_range = np.append(alpha_range, 0)
    return alpha_range


def one_sided(alpha, p, treatment):
    """One sided confounding function.
    Reference:  Blackwell, Matthew. "A selection bias approach to sensitivity analysis
    for causal effects." Political Analysis 22.2 (2014): 169-182.
    https://www.mattblackwell.org/files/papers/causalsens.pdf

    Args:
        alpha (np.array): a confounding values vector
        p (np.array): a propensity score vector between 0 and 1
        treatment (np.array): a treatment vector (1 if treated, otherwise 0)
    """
    assert p.shape[0] == treatment.shape[0]
    adj = alpha * (1 - p) * treatment - alpha * p * (1 - treatment)
    return adj


def alignment(alpha, p, treatment):
    """Alignment confounding function.
    Reference:  Blackwell, Matthew. "A selection bias approach to sensitivity analysis
    for causal effects." Political Analysis 22.2 (2014): 169-182.
    https://www.mattblackwell.org/files/papers/causalsens.pdf

    Args:
        alpha (np.array): a confounding values vector
        p (np.array): a propensity score vector between 0 and 1
        treatment (np.array): a treatment vector (1 if treated, otherwise 0)
    """

    assert p.shape[0] == treatment.shape[0]
    adj = alpha * (1 - p) * treatment + alpha * p * (1 - treatment)
    return adj


def one_sided_att(alpha, p, treatment):
    """One sided confounding function for the average effect of the treatment among the treated units (ATT)

    Reference:  Blackwell, Matthew. "A selection bias approach to sensitivity analysis
    for causal effects." Political Analysis 22.2 (2014): 169-182.
    https://www.mattblackwell.org/files/papers/causalsens.pdf

    Args:
        alpha (np.array): a confounding values vector
        p (np.array): a propensity score vector between 0 and 1
        treatment (np.array): a treatment vector (1 if treated, otherwise 0)
    """
    assert p.shape[0] == treatment.shape[0]
    adj = -alpha * (1 - treatment)
    return adj


def alignment_att(alpha, p, treatment):
    """Alignment confounding function for the average effect of the treatment among the treated units (ATT)

    Reference:  Blackwell, Matthew. "A selection bias approach to sensitivity analysis
    for causal effects." Political Analysis 22.2 (2014): 169-182.
    https://www.mattblackwell.org/files/papers/causalsens.pdf

    Args:
        alpha (np.array): a confounding values vector
        p (np.array): a propensity score vector between 0 and 1
        treatment (np.array): a treatment vector (1 if treated, otherwise 0)
    """
    assert p.shape[0] == treatment.shape[0]
    adj = alpha * (1 - treatment)
    return adj


def _validate_gamma(gamma):
    values = np.asarray(gamma)
    invalid = values[~np.isfinite(values) | (values < 1.0)]
    if invalid.size:
        raise ValueError(f"gamma must be finite and >= 1.0, got {invalid[0]}")


def msm_propensity_bounds(p, gamma):
    """Clipped propensity bounds under the Marginal Sensitivity Model.

    Reference: Tan, Z. (2006); Dorn, J. & Guo, K. (2023); closed-form
    expressions in Dorn, J., Guo, K. & Kallus, N. (2024),
    "Doubly-Valid/Doubly-Sharp Sensitivity Analysis..." arXiv:2112.11449.

    Args:
        p (np.array): estimated propensity score vector, in (0, 1)
        gamma (float or array-like): finite values >= 1, broadcastable to p

    Returns:
        (tuple of np.array): (p_lower, p_upper) bounds on the true propensity
    """
    _validate_gamma(gamma)
    # 16- and 32-bit floats can round p_upper to 1 even though p is below 1.
    if getattr(p, "dtype", None) in (np.float16, np.float32, pd.Float32Dtype()):
        p = p.astype(float)

    p_lower = p / (p + gamma * (1 - p))
    p_upper = gamma * p / (gamma * p + (1 - p))
    return p_lower, p_upper


@shim_arg_order
class Sensitivity:
    """A Sensitivity Check class to support Placebo Treatment, Irrelevant Additional Confounder
    and Subset validation refutation methods to verify causal inference.

    Reference: https://github.com/microsoft/dowhy/blob/master/dowhy/causal_refuters/
    """

    def __init__(
        self,
        df,
        inference_features,
        p_col,
        treatment_col,
        outcome_col,
        learner,
        *args,
        **kwargs,
    ):
        """Initialize.

        Args:
            df (pd.DataFrame): input data frame
            inference_features (list of str): a list of columns that used in learner for inference
            p_col (str): column name of propensity score
            treatment_col (str): column name of whether in treatment of control
            outcome_col (str): column name of outcome
            learner (model): a model to estimate outcomes and treatment effects
        """

        self.df = df
        self.inference_features = inference_features
        self.p_col = p_col
        self.treatment_col = treatment_col
        self.outcome_col = outcome_col
        self.learner = learner

    def get_prediction(self, X, p, treatment, y):
        """Return the treatment effects prediction.

        Args:
            X (np.matrix): a feature matrix
            p (np.array): a propensity score vector between 0 and 1
            treatment (np.array): a treatment vector (1 if treated, otherwise 0)
            y (np.array): an outcome vector
        Returns:
            (numpy.ndarray): Predictions of treatment effects
        """

        learner = self.learner
        try:
            preds = learner.fit_predict(X=X, p=p, treatment=treatment, y=y).flatten()
        except TypeError:
            preds = learner.fit_predict(X=X, treatment=treatment, y=y).flatten()
        return preds

    def get_ate_ci(self, X, p, treatment, y):
        """Return the confidence intervals for treatment effects prediction.

        Args:
            X (np.matrix): a feature matrix
            p (np.array): a propensity score vector between 0 and 1
            treatment (np.array): a treatment vector (1 if treated, otherwise 0)
            y (np.array): an outcome vector
        Returns:
            (numpy.ndarray): Mean and confidence interval (LB, UB) of the ATE estimate.
        """

        try:
            ate, ate_lower, ate_upper = self.learner.estimate_ate(
                X=X, p=p, treatment=treatment, y=y, return_ci=True
            )
        except TypeError:
            ate, ate_lower, ate_upper = self.learner.estimate_ate(
                X=X, p=p, treatment=treatment, y=y
            )
        return ate[0], ate_lower[0], ate_upper[0]

    @staticmethod
    def get_class_object(method_name, *args, **kwargs):
        """Return class object based on input method
        Args:
            method_name (list of str): a list of sensitivity analysis method
        Returns:
            (class): Sensitivy Class
        """

        method_list = [
            "Placebo Treatment",
            "Random Cause",
            "Subset Data",
            "Random Replace",
            "Selection Bias",
            "MSM",
        ]
        class_name = "Sensitivity" + method_name.replace(" ", "")

        try:
            getattr(import_module("causalml.metrics.sensitivity"), class_name)
            return getattr(import_module("causalml.metrics.sensitivity"), class_name)
        except AttributeError:
            raise AttributeError(
                "{} is not an existing method for sensitiviy analysis.".format(
                    method_name
                )
                + " Select one of {}".format(method_list)
            )

    def sensitivity_analysis(
        self, methods, sample_size=None, confound="one_sided", alpha_range=None
    ):
        """Return the sensitivity data by different method

        Args:
            methods (list of str): a list of sensitivity analysis method
            sample_size (float, optional): ratio for subset the original data
            confound (string, optional): the name of confouding function
            alpha_range (np.array, optional): a parameter to pass the confounding function

        Returns:
            (pd.DataFrame): a summary dataframe with one row per sensitivity analysis method
        """
        if alpha_range is None:
            alpha_range = _default_alpha_range(self.df[self.outcome_col])
        else:
            alpha_range = alpha_range

        alpha_range = np.sort(alpha_range)

        summary = []
        for method in methods:
            sens = self.get_class_object(method)
            sens = sens(
                self.df,
                self.inference_features,
                self.p_col,
                self.treatment_col,
                self.outcome_col,
                self.learner,
                sample_size=sample_size,
                confound=confound,
                alpha_range=alpha_range,
            )

            if method == "Subset Data":
                method = method + "(sample size @{})".format(sample_size)

            sens_df = sens.summary(method=method)
            summary.append(sens_df.values.tolist()[0])

        summary_df = pd.DataFrame(summary, columns=SUMMARY_COLS)

        return summary_df

    # Learner families whose fit_predict(return_components=True)
    # exposes potential-outcome regressions (mu0_hat, mu1_hat).
    # Unknown learner types are rejected rather than assumed compatible.

    def get_potential_outcome_predictions(self, X, p, treatment, y):
        """Return out-of-fold potential outcomes (mu1_hat, mu0_hat).

        DR-learners reuse their fitted folds. S- and T-learners are fitted
        on up to three folds stratified by treatment, requiring at least
        two rows per group.

        Args:
            X, p, treatment, y: same as get_prediction()
        Returns:
            (tuple of np.array): treated and control predictions in input order.
        Raises:
            NotImplementedError: if the learner does not expose potential outcomes.
            ValueError: if the S- or T-learner cannot form two stratified folds.
        """
        # Meta-learners import metrics, so defer these imports.
        from causalml.inference.meta import BaseDRLearner, BaseSLearner, BaseTLearner
        from causalml.inference.meta.utils import filter_index

        learner = self.learner
        if isinstance(learner, BaseDRLearner):
            learner.fit(X=X, p=p, treatment=treatment, y=y)
            mu0, mu1_by_group = learner._out_of_fold_outcomes(X)
            return mu1_by_group[learner.t_groups[0]], mu0

        if not isinstance(learner, (BaseSLearner, BaseTLearner)):
            raise NotImplementedError(
                "SensitivityMSM does not support {} yet: it needs potential-"
                "outcome regressions (mu0_hat, mu1_hat), which this learner's "
                "return_components does not expose. Use an S-learner, "
                "T-learner, or DR-learner instead.".format(type(learner).__name__)
            )

        treatment, y = np.asarray(treatment), np.asarray(y)
        _, counts = np.unique(treatment, return_counts=True)
        if len(counts) != 2 or counts.min() < 2:
            raise ValueError(
                "Cross-fitting requires at least two rows each for treatment and control."
            )
        cv = StratifiedKFold(
            n_splits=min(3, counts.min()), shuffle=True, random_state=42
        )
        mu0, mu1 = np.empty(len(y)), np.empty(len(y))
        for train, test in cv.split(X, treatment):
            model = clone(learner)
            model.fit(X=filter_index(X, train), treatment=treatment[train], y=y[train])
            _, controls, treated = model.predict(
                X=filter_index(X, test), return_components=True
            )
            group = model.t_groups[0]
            mu0[test] = controls[group]
            mu1[test] = treated[group]
        return mu1, mu0

    def summary(self, method):
        """Summary report
        Args:
            method (str): sensitivity analysis method

        Returns:
            (pd.DataFrame): a summary dataframe
        """
        method_name = method

        X = self.df[self.inference_features].values
        p = self.df[self.p_col].values
        treatment = self.df[self.treatment_col].values
        y = self.df[self.outcome_col].values

        preds = self.get_prediction(X=X, p=p, treatment=treatment, y=y)
        ate = preds.mean()
        ate_new, ate_new_lower, ate_new_upper = self.sensitivity_estimate()

        sensitivity_summary = pd.DataFrame(
            [method_name, ate, ate_new, ate_new_lower, ate_new_upper]
        ).T
        sensitivity_summary.columns = SUMMARY_COLS
        return sensitivity_summary

    def sensitivity_estimate(self):
        raise NotImplementedError


class SensitivityPlaceboTreatment(Sensitivity):
    """Replaces the treatment variable with a new variable randomly generated."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def sensitivity_estimate(self):
        """Estimate the ATE and its confidence interval with a permuted treatment vector.

        For binary treatment, the randomized assignment has a constant
        propensity equal to the fraction assigned to the non-control group.

        Returns:
            (tuple): the ATE, its lower bound and its upper bound
        """
        X = self.df[self.inference_features].values
        p = self.df[self.p_col].values
        treatment = self.df[self.treatment_col].values
        treatment_new = np.random.permutation(treatment)
        y = self.df[self.outcome_col].values

        control_name = getattr(self.learner, "control_name", 0)
        if len(np.unique(treatment_new)) == 2 and control_name in treatment_new:
            # Permutation preserves group sizes but breaks the original
            # association between treatment and covariates.
            p = np.full(len(treatment_new), np.mean(treatment_new != control_name))

        ate_new, ate_new_lower, ate_new_upper = self.get_ate_ci(
            X=X, p=p, treatment=treatment_new, y=y
        )
        return ate_new, ate_new_lower, ate_new_upper


class SensitivityRandomCause(Sensitivity):
    """Adds an irrelevant random covariate to the dataframe."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def sensitivity_estimate(self):
        num_rows = self.df.shape[0]
        new_data = np.random.randn(num_rows)

        X = self.df[self.inference_features].values
        p = self.df[self.p_col].values
        treatment = self.df[self.treatment_col].values
        y = self.df[self.outcome_col].values
        X_new = np.hstack((X, new_data.reshape((-1, 1))))

        ate_new, ate_new_lower, ate_new_upper = self.get_ate_ci(
            X=X_new, p=p, treatment=treatment, y=y
        )
        return ate_new, ate_new_lower, ate_new_upper


class SensitivityRandomReplace(Sensitivity):
    """Replaces a random covariate with an irrelevant variable."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if "replaced_feature" not in kwargs:
            replaced_feature_index = np.random.randint(len(self.inference_features))
            self.replaced_feature = self.inference_features[replaced_feature_index]
        else:
            self.replaced_feature = kwargs["replaced_feature"]

        if self.replaced_feature not in self.inference_features:
            raise ValueError(
                f"replaced_feature must be one of inference_features. "
                f"Got {self.replaced_feature!r}."
            )

    def sensitivity_estimate(self):
        """Replaces a random covariate with an irrelevant variable."""

        logger.info(
            "Replace feature {} with an random irrelevant variable".format(
                self.replaced_feature
            )
        )
        df_new = self.df.copy()
        num_rows = self.df.shape[0]
        df_new[self.replaced_feature] = np.random.randn(num_rows)

        X_new = df_new[self.inference_features].values
        p_new = df_new[self.p_col].values
        treatment_new = df_new[self.treatment_col].values
        y_new = df_new[self.outcome_col].values

        ate_new, ate_new_lower, ate_new_upper = self.get_ate_ci(
            X=X_new, p=p_new, treatment=treatment_new, y=y_new
        )
        return ate_new, ate_new_lower, ate_new_upper


class SensitivitySubsetData(Sensitivity):
    """Takes a random subset of size sample_size of the data."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_size = kwargs["sample_size"]
        assert self.sample_size is not None

    def sensitivity_estimate(self):
        df_new = self.df.sample(frac=self.sample_size).copy()

        X_new = df_new[self.inference_features].values
        p_new = df_new[self.p_col].values
        treatment_new = df_new[self.treatment_col].values
        y_new = df_new[self.outcome_col].values

        ate_new, ate_new_lower, ate_new_upper = self.get_ate_ci(
            X=X_new, p=p_new, treatment=treatment_new, y=y_new
        )
        return ate_new, ate_new_lower, ate_new_upper


class SensitivitySelectionBias(Sensitivity):
    """Reference:

    [1] Blackwell, Matthew. "A selection bias approach to sensitivity analysis
    for causal effects." Political Analysis 22.2 (2014): 169-182.
    https://www.mattblackwell.org/files/papers/causalsens.pdf

    [2] Confouding parameter alpha_range using the same range as in:
    https://github.com/mattblackwell/causalsens/blob/master/R/causalsens.R

    """

    def __init__(
        self,
        *args,
        confound="one_sided",
        alpha_range=None,
        sensitivity_features=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        """Initialize.

        Args:
            confound (string): the name of confouding function
            alpha_range (np.array): a parameter to pass the confounding function
            sensitivity_features (list of str): ): a list of columns that to check each individual partial r-square
        """

        logger.info("Only works for linear outcome models right now. Check back soon.")
        confounding_functions = {
            "one_sided": one_sided,
            "alignment": alignment,
            "one_sided_att": one_sided_att,
            "alignment_att": alignment_att,
        }

        try:
            confound_func = confounding_functions[confound]
        except KeyError:
            raise NotImplementedError(
                f"Confounding function, {confound} is not implemented. \
                                        Use one of {confounding_functions.keys()}"
            )

        self.confound = confound_func

        if sensitivity_features is None:
            self.sensitivity_features = self.inference_features
        else:
            self.sensitivity_features = sensitivity_features

        if alpha_range is None:
            self.alpha_range = _default_alpha_range(self.df[self.outcome_col])
        else:
            self.alpha_range = alpha_range

        self.alpha_range = np.sort(self.alpha_range)

    @staticmethod
    def _outcome_residual(X, treatment, y):
        """Residual of a linear outcome model of y on the treatment and X.

        Both R-squared measures of causalsens() are relative to the variance of
        the outcome left unexplained by the treatment and the covariates, so they
        need an outcome model. The learner predicts treatment effects instead.
        """
        X_full = np.column_stack((treatment, X))
        # Impute because the learner may accept missing values.
        model = make_pipeline(SimpleImputer(), LinearRegression())
        return y - model.fit(X_full, y).predict(X_full)

    def causalsens(self):
        alpha_range = self.alpha_range
        confound = self.confound
        df = self.df
        X = df[self.inference_features].values
        p = df[self.p_col].values
        treatment = df[self.treatment_col].values
        y = df[self.outcome_col].values

        sens_df = pd.DataFrame()

        sens = []
        for a in alpha_range:
            adj = confound(a, p, treatment)
            preds_adj = y - adj
            ate, ate_lb, ate_ub = self.get_ate_ci(
                X=X, p=p, treatment=treatment, y=preds_adj
            )

            residual = self._outcome_residual(X, treatment, preds_adj)
            rsqs = a**2 * np.var(treatment) / np.var(residual)

            sens.append([a, rsqs, ate, ate_lb, ate_ub])

        sens_df = pd.DataFrame(
            sens, columns=["alpha", "rsqs", "New ATE", "New ATE LB", "New ATE UB"]
        )

        rss = np.sum(np.square(self._outcome_residual(X, treatment, y)))
        partial_rsqs = []
        for feature in self.sensitivity_features:
            df_new = df.copy()
            X_new = df_new[self.inference_features].drop(feature, axis=1).copy()
            rss_new = np.sum(np.square(self._outcome_residual(X_new, treatment, y)))
            partial_rsqs.append(((rss_new - rss) / rss))

        partial_rsqs_df = pd.DataFrame([self.sensitivity_features, partial_rsqs]).T
        partial_rsqs_df.columns = ["feature", "partial_rsqs"]

        return sens_df, partial_rsqs_df

    def summary(self, method="Selection Bias"):
        """Summary report for Selection Bias Method
        Args:
            method (str): sensitivity analysis method
        Returns:
            (pd.DataFrame): a summary dataframe
        """

        method_name = method
        sensitivity_summary = self.causalsens()[0]
        sensitivity_summary["Method"] = [
            method_name + " (alpha@" + str(round(i, 5)) + ", with r-sqaure:"
            for i in sensitivity_summary.alpha
        ]
        sensitivity_summary["Method"] = sensitivity_summary[
            "Method"
        ] + sensitivity_summary["rsqs"].round(5).astype(str)
        baseline = sensitivity_summary.loc[sensitivity_summary.alpha == 0, "New ATE"]
        if baseline.empty:
            # A user-supplied alpha_range does not have to include 0, so
            # estimate the ATE without confounding adjustment directly.
            ate, _, _ = self.get_ate_ci(
                X=self.df[self.inference_features].values,
                p=self.df[self.p_col].values,
                treatment=self.df[self.treatment_col].values,
                y=self.df[self.outcome_col].values,
            )
        else:
            ate = baseline.values[0]
        sensitivity_summary["ATE"] = ate
        return sensitivity_summary[SUMMARY_COLS]

    @staticmethod
    def plot(sens_df, partial_rsqs_df=None, type="raw", ci=False, partial_rsqs=False):
        """Plot the results of a sensitivity analysis against unmeasured
        Args:
            sens_df (pandas.DataFrame): a data frame output from causalsens
            partial_rsqs_df (pandas.DataFrame) : a data frame output from causalsens including partial rsqure
            type (str, optional): the type of plot to draw, 'raw' or 'r.squared' are supported
            ci (bool, optional): whether plot confidence intervals
            partial_rsqs (bool, optional): whether to plot partial R-squared markers (skipped with a warning if no alpha is 0)

        Raises:
            ValueError: if type is not 'raw' or 'r.squared'
        """

        if not isinstance(type, str) or type not in ("raw", "r.squared"):
            raise ValueError(f"type must be either 'raw' or 'r.squared'; got {type!r}")

        if type == "raw" and not ci:
            fig, ax = plt.subplots()
            plt.ylim(
                *_padded_limits(
                    sens_df["New ATE LB"].min(), sens_df["New ATE UB"].max()
                )
            )
            plt.xlim(*_padded_limits(sens_df.alpha.min(), sens_df.alpha.max()))
            ax.plot(sens_df.alpha, sens_df["New ATE"])
        elif type == "raw" and ci:
            fig, ax = plt.subplots()
            plt.ylim(
                *_padded_limits(
                    sens_df["New ATE LB"].min(), sens_df["New ATE UB"].max()
                )
            )
            plt.xlim(*_padded_limits(sens_df.alpha.min(), sens_df.alpha.max()))
            ax.fill_between(
                sens_df.alpha,
                sens_df["New ATE LB"],
                sens_df["New ATE UB"],
                color="gray",
                alpha=0.5,
            )
            ax.plot(sens_df.alpha, sens_df["New ATE"])
        else:
            fig, ax = plt.subplots()
            plt.ylim(
                *_padded_limits(
                    sens_df["New ATE LB"].min(), sens_df["New ATE UB"].max()
                )
            )
            if ci:
                ax.fill_between(
                    sens_df.rsqs,
                    sens_df["New ATE LB"],
                    sens_df["New ATE UB"],
                    color="gray",
                    alpha=0.5,
                )
            ax.plot(sens_df.rsqs, sens_df["New ATE"])
            if partial_rsqs:
                baseline = sens_df.loc[sens_df.alpha == 0, "New ATE"]
                if baseline.empty:
                    logger.warning(
                        "Skipping partial R-squared markers without alpha == 0"
                    )
                    return
                ax.scatter(
                    partial_rsqs_df.partial_rsqs,
                    [baseline.iloc[0]] * len(partial_rsqs_df),
                    marker="x",
                    color="red",
                    linewidth=10,
                )

    @staticmethod
    def partial_rsqs_confounding(sens_df, feature_name, partial_rsqs_value, range=0.01):
        """Check partial rsqs values of feature corresponding confounding amonunt of ATE
        Args:
            sens_df (pandas.DataFrame): a data frame output from causalsens
            feature_name (str): feature name to check
            partial_rsqs_value (float) : partial rsquare value of feature
            range (float) : range to search from sens_df

        Return: min and max value of confounding amount
        """

        rsqs_dict = []
        for i in sens_df.rsqs:
            if (
                partial_rsqs_value - partial_rsqs_value * range
                < i
                < partial_rsqs_value + partial_rsqs_value * range
            ):
                rsqs_dict.append(i)

        if rsqs_dict:
            confounding_min = sens_df[sens_df.rsqs.isin(rsqs_dict)].alpha.min()
            confounding_max = sens_df[sens_df.rsqs.isin(rsqs_dict)].alpha.max()
            logger.info(
                "Only works for linear outcome models right now. Check back soon."
            )
            logger.info(
                "For feature {} with partial rsquare {} confounding amount with possible values: {}, {}".format(
                    feature_name, partial_rsqs_value, confounding_min, confounding_max
                )
            )
            return [confounding_min, confounding_max]
        else:
            logger.info(
                "Cannot find corresponding rsquare value within the range for input, "
                "please edit confounding values vector or use a larger range and try again"
            )


class SensitivityMSM(Sensitivity):
    """Sensitivity bounds for the ATE under the Marginal Sensitivity Model (MSM).

    Reference:
        Tan, Z. (2006). "A distributional approach for causal inference
        using propensity scores."
        Dorn, J. & Guo, K. (2023). "Sharp sensitivity analysis for inverse
        propensity weighting via quantile balancing." JASA.
        Dorn, J., Guo, K. & Kallus, N. (2024). "Doubly-valid/doubly-sharp
        sensitivity analysis for causal inference with unmeasured
        confounding." arXiv:2112.11449.

    Note:
        This reports a Gamma (propensity odds-ratio) bound, which is a
        different quantity from the partial-R^2 robustness value used by
        EconML/DoWhy — the two are not directly comparable.

        As with the rest of this module, this is fragility-diagnostic
        tooling, not a license for observational causal inference; see
        causalml's HTE-for-experiments framing (issue #725).

        The bounds are valid but conservative. They take the worst propensity for
        each unit on its own, by the sign of its residual, and leave out the quantile
        balancing constraint that makes the bounds of Dorn & Guo (2023) sharp. Sharp
        bounds can be clearly narrower for a large gamma, so an interval that contains
        0 here does not show that the sharp interval does.

        Supported learners: S-learner, T-learner, DR-learner. Bounds use
        out-of-fold outcome predictions. X-learner and R-learner are not yet
        supported and will raise NotImplementedError.
    """

    def __init__(self, *args, gamma=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.gamma = gamma if gamma is not None else [1.0, 1.5, 2.0, 3.0]

    @staticmethod
    def _treatment_indicator(treatment, control_name):
        """Coerce a (possibly string-labeled) treatment vector to a 0/1 float array."""
        return (treatment != control_name).astype(float)

    def _bounds_for_gamma(self, mu1_hat, mu0_hat, p, t, y, gamma):
        """Conservative elementwise MSM bound for a single Gamma, given
        precomputed potential-outcome predictions.

        Each unit's propensity is clipped toward whichever extreme
        (p_lower or p_upper) makes that unit's residual push the bound in
        the requested direction. This is at least as wide as the sharp bound of
        Dorn & Guo (2023), which also requires the weights to balance a quantile of
        the outcome given X.

        Args:
            mu1_hat, mu0_hat (np.array): fitted potential-outcome predictions
            p (np.array): propensity score vector
            t (np.array): 0/1 treatment indicator
            y (np.array): outcome vector
            gamma (float): sensitivity parameter, >= 1.0
        Returns:
            (tuple of float): (ate_lower, ate_upper)
        """
        p_lower, p_upper = msm_propensity_bounds(p, gamma)

        eps = np.finfo(float).eps
        p_lower = np.clip(p_lower, eps, 1.0 - eps)
        p_upper = np.clip(p_upper, eps, 1.0 - eps)

        resid_t = y - mu1_hat
        resid_c = y - mu0_hat

        # Upper bound: every unit's propensity is clipped toward whichever
        # extreme maximizes that unit's own contribution to the AIPW sum
        # (treated and control arms use the same directional rule, since
        # the sign convention already differs via the (1 - pi) denominator).
        w_t_ub = np.where(resid_t >= 0, p_lower, p_upper)
        w_c_ub = np.where(resid_c >= 0, p_lower, p_upper)
        ub = np.mean(
            (mu1_hat - mu0_hat)
            + t * resid_t / w_t_ub
            - (1 - t) * resid_c / (1 - w_c_ub)
        )

        # Lower bound: the mirrored (minimizing) choice for every unit.
        w_t_lb = np.where(resid_t >= 0, p_upper, p_lower)
        w_c_lb = np.where(resid_c >= 0, p_upper, p_lower)
        lb = np.mean(
            (mu1_hat - mu0_hat)
            + t * resid_t / w_t_lb
            - (1 - t) * resid_c / (1 - w_c_lb)
        )

        return lb, ub

    def get_msm_bounds(self, gamma=None):
        """Return ATE bounds for a range of Gamma values.

        Args:
            gamma (list of float, optional): sensitivity parameters, each finite and >= 1

        Returns:
            (pd.DataFrame): columns ["gamma", "ate_lower", "ate_upper"]
        """
        gamma_list = gamma if gamma is not None else self.gamma
        for g in gamma_list:
            _validate_gamma(g)

        X = self.df[self.inference_features].values
        p = self.df[self.p_col].values
        treatment_raw = self.df[self.treatment_col].values
        y = self.df[self.outcome_col].values

        control_name = getattr(self.learner, "control_name", 0)
        t = self._treatment_indicator(treatment_raw, control_name)

        # Cross-fit once — mu1_hat/mu0_hat don't depend on gamma.
        mu1_hat, mu0_hat = self.get_potential_outcome_predictions(
            X=X, p=p, treatment=treatment_raw, y=y
        )

        rows = []
        for g in sorted(set(gamma_list)):
            lb, ub = self._bounds_for_gamma(mu1_hat, mu0_hat, p, t, y, g)
            rows.append([g, lb, ub])
        return pd.DataFrame(rows, columns=["gamma", "ate_lower", "ate_upper"])

    def sensitivity_estimate(self):
        """Satisfies the base class interface: returns the point estimate
        (Gamma=1) and bounds at the largest requested Gamma."""
        gamma_list = sorted(set([1.0] + list(self.gamma)))
        bounds_df = self.get_msm_bounds(gamma=gamma_list)
        ate = bounds_df.loc[bounds_df.gamma == 1.0, "ate_lower"].values[0]
        ate_lower = bounds_df["ate_lower"].min()
        ate_upper = bounds_df["ate_upper"].max()
        return ate, ate_lower, ate_upper
