from typing import Optional
from matplotlib import pyplot as plt
import logging
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from ..inference.meta.tmle import TMLELearner
from .rate import _average_over_ties, _bootstrap_score_ci, _validate_bootstrap_args

plt.style.use("fivethirtyeight")
sns.set_palette("Paired")
RANDOM_COL = "Random"

logger = logging.getLogger("causalml")


def plot(
    df,
    kind="gain",
    tmle=False,
    n=100,
    figsize=(8, 8),
    ci=False,
    plot_chance_level=True,
    chance_level_kw=None,
    ax: Optional[plt.Axes] = None,
    *args,
    **kwarg,
) -> plt.Axes:
    """Plot one of the lift/gain/Qini charts of model estimates.

    A factory method for `plot_lift()`, `plot_gain()`, `plot_qini()`, `plot_tmlegain()` and `plot_tmleqini()`.
    For details, pleas see docstrings of each function.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns.
        kind (str, optional): the kind of plot to draw. 'lift', 'gain', and 'qini' are supported.
        n (int, optional): the number of samples to be used for plotting.
        figsize (set of float, optional): the size of the figure to plot.
        ci (bool, optional): whether to plot confidence intervals or not. Only available for `tmle=True`.
            Default is False.
        plot_chance_level (bool, optional): whether to plot the chance level (i.e., random) line or not.
            Default is True.
        chance_level_line_kw (dict, optional): the keyword arguments for the chance level line. Default is None.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """

    if tmle:
        catalog = {"gain": get_tmlegain, "qini": get_tmleqini}
    else:
        catalog = {"lift": get_cumlift, "gain": get_cumgain, "qini": get_qini}

    assert (
        kind in catalog.keys()
    ), "{} plot is not implemented. Select one of {}".format(kind, catalog.keys())

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if tmle:
        df = catalog[kind](df, ci=ci, *args, **kwarg)

        if ci:
            # Columns are the model estimates, then their LBs, then their UBs.
            model_names = df.columns[: df.shape[1] // 3]

            cmap = plt.get_cmap("tab10")
            cindex = 0

            for col in model_names:
                lb_col = col + " LB"
                up_col = col + " UB"

                ax.plot(df.index, df[col], color=cmap(cindex), label=col)
                ax.fill_between(
                    df.index,
                    df[lb_col],
                    df[up_col],
                    color=cmap(cindex),
                    alpha=0.25,
                )
                cindex += 1

            ax.legend()
        else:
            ax = df.plot(ax=ax)

    else:
        df = catalog[kind](df, *args, **kwarg)

        if (n is not None) and (n < df.shape[0]):
            df = df.iloc[np.linspace(0, df.index[-1], n, endpoint=True).astype(int)]

        ax = df.plot(ax=ax)

    if plot_chance_level:
        chance_level_line_kw = {
            "label": RANDOM_COL,
            "color": "k",
            "linestyle": "--",
        }

        if chance_level_kw is not None:
            chance_level_line_kw.update(**chance_level_kw)

        # Gain and Qini add up over the population, so random targeting climbs from
        # zero. Lift is an average, so random targeting stays at the overall lift.
        end = df.iloc[-1, 0]
        start = end if kind == "lift" else 0
        ax.plot([0, df.index[-1]], [start, end], **chance_level_line_kw)
        ax.legend()

    ax.set_xlabel("Population")
    ax.set_ylabel("{}".format(kind.title()))
    return ax


def get_cumlift(
    df, outcome_col="y", treatment_col="w", treatment_effect_col="tau", random_seed=42
):
    """Get average uplifts of model estimates in cumulative population.

    If the true treatment effect is provided (e.g. in synthetic data), it's calculated
    as the mean of the true treatment effect in each of cumulative population.
    Otherwise, it's calculated as the difference between the mean outcomes of the
    treatment and control groups in each of cumulative population.

    For details, see Section 4.1 of Gutierrez and G{\'e}rardy (2016), `Causal Inference
    and Uplift Modeling: A review of the literature`.

    If `treatment_effect_col` is missing or contains nulls, the curve is
    computed from `outcome_col` and `treatment_col` instead.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        random_seed (int, optional): deprecated

    Returns:
        (pandas.DataFrame): average uplifts of model estimates in cumulative population
    """
    use_oracle = (
        treatment_effect_col in df.columns and df[treatment_effect_col].notnull().all()
    )
    assert (
        (outcome_col in df.columns and df[outcome_col].notnull().all())
        and (treatment_col in df.columns and df[treatment_col].notnull().all())
        or use_oracle
    ), "{outcome_col} and {treatment_col}, or {treatment_effect_col} should be present without null.".format(
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        treatment_effect_col=treatment_effect_col,
    )

    model_names = [
        x
        for x in df.columns
        if x not in [outcome_col, treatment_col, treatment_effect_col]
    ]

    lift = []
    value_cols = [treatment_effect_col] if use_oracle else [treatment_col, outcome_col]
    for col in model_names:
        sorted_df = (
            df[[col, *value_cols]]
            .sort_values(col, ascending=False)
            .reset_index(drop=True)
        )
        sorted_df.index = sorted_df.index + 1
        scores = sorted_df[col].values

        if use_oracle:
            tau = _average_over_ties(sorted_df[treatment_effect_col].values, scores)
            lift.append(
                pd.Series(tau, index=sorted_df.index).cumsum() / sorted_df.index
            )
        else:
            # When treatment_effect_col is not given, use outcome_col and treatment_col
            # to calculate the average treatment_effects of cumulative population.
            w = sorted_df[treatment_col].values
            y = sorted_df[outcome_col].values
            sorted_df["cumsum_tr"] = _average_over_ties(w, scores).cumsum()
            sorted_df["cumsum_ct"] = sorted_df.index.values - sorted_df["cumsum_tr"]
            sorted_df["cumsum_y_tr"] = _average_over_ties(y * w, scores).cumsum()
            sorted_df["cumsum_y_ct"] = _average_over_ties(y * (1 - w), scores).cumsum()

            lift.append(
                sorted_df["cumsum_y_tr"] / sorted_df["cumsum_tr"]
                - sorted_df["cumsum_y_ct"] / sorted_df["cumsum_ct"]
            )

    lift = pd.concat(lift, join="inner", axis=1)
    lift.loc[0] = np.zeros((lift.shape[1],))
    lift = lift.sort_index().interpolate()

    lift.columns = model_names

    return lift


def _validate_normalization_scale(scale, metric_name, values, weight):
    """Raise an error when a metric cannot be normalized.

    ``scale`` is ``weight`` times an average effect computed from ``values``. Where the
    two arms cancel out, rounding can leave a tiny number instead of 0, so ``scale`` is
    compared with the rounding error of sums of this many values of this size.
    """
    magnitude = weight * np.abs(values).mean()
    scale = np.asarray(scale, dtype=float)
    if not (np.isfinite(magnitude) and np.isfinite(scale).all()):
        raise ValueError(
            f"Cannot normalize {metric_name} because the normalization scale is not "
            "finite."
        )
    if np.any(scale <= 10 * len(values) * np.finfo(float).eps * magnitude):
        raise ValueError(
            f"Cannot normalize {metric_name} because the normalization scale is zero."
        )


def _effect_values(df, outcome_col, treatment_effect_col):
    """The column that get_cumlift() and get_qini() compute the average effect from."""
    if treatment_effect_col in df.columns and df[treatment_effect_col].notnull().all():
        return df[treatment_effect_col]
    return df[outcome_col]


def get_cumgain(
    df,
    outcome_col="y",
    treatment_col="w",
    treatment_effect_col="tau",
    normalize=False,
    random_seed=42,
):
    """Get cumulative gains of model estimates in population.

    If the true treatment effect is provided (e.g. in synthetic data), it's calculated
    as the cumulative gain of the true treatment effect in each population.
    Otherwise, it's calculated as the cumulative difference between the mean outcomes
    of the treatment and control groups in each population.

    For details, see Section 4.1 of Gutierrez and G{\'e}rardy (2016), `Causal Inference
    and Uplift Modeling: A review of the literature`.

    If `treatment_effect_col` is missing or contains nulls, the curve is
    computed from `outcome_col` and `treatment_col` instead.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
        random_seed (int, optional): deprecated

    Returns:
        (pandas.DataFrame): cumulative gains of model estimates in population
    """

    lift = get_cumlift(df, outcome_col, treatment_col, treatment_effect_col)

    # cumulative gain = cumulative lift x (# of population)
    gain = lift.mul(lift.index.values, axis=0)

    if normalize:
        scale = np.abs(gain.iloc[-1, :])
        values = _effect_values(df, outcome_col, treatment_effect_col)
        _validate_normalization_scale(scale, "cumulative gain", values, len(df))
        gain = gain.div(scale, axis=1)

    return gain


def get_qini(
    df,
    outcome_col="y",
    treatment_col="w",
    treatment_effect_col="tau",
    normalize=False,
    random_seed=42,
):
    """Get Qini of model estimates in population.

    If the true treatment effect is provided (e.g. in synthetic data), it's calculated
    as the cumulative gain of the true treatment effect in each population.
    Otherwise, it's calculated as the cumulative difference between the mean outcomes
    of the treatment and control groups in each population.

    For details, see Radcliffe (2007), `Using Control Group to Target on Predicted Lift:
    Building and Assessing Uplift Models`

    If `treatment_effect_col` is missing or contains nulls, the curve is
    computed from `outcome_col` and `treatment_col` instead.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
        random_seed (int, optional): deprecated

    Returns:
        (pandas.DataFrame): cumulative gains of model estimates in population
    """
    use_oracle = (
        treatment_effect_col in df.columns and df[treatment_effect_col].notnull().all()
    )
    assert (
        (outcome_col in df.columns and df[outcome_col].notnull().all())
        and (treatment_col in df.columns and df[treatment_col].notnull().all())
        or use_oracle
    ), "{outcome_col} and {treatment_col}, or {treatment_effect_col} should be present without null.".format(
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        treatment_effect_col=treatment_effect_col,
    )

    model_names = [
        x
        for x in df.columns
        if x not in [outcome_col, treatment_col, treatment_effect_col]
    ]

    qini = []
    value_cols = [treatment_col, treatment_effect_col if use_oracle else outcome_col]
    for col in model_names:
        sorted_df = (
            df[[col, *value_cols]]
            .sort_values(col, ascending=False)
            .reset_index(drop=True)
        )
        sorted_df.index = sorted_df.index + 1
        scores = sorted_df[col].values
        w = sorted_df[treatment_col].values
        cumsum_tr = pd.Series(
            _average_over_ties(w, scores).cumsum(), index=sorted_df.index
        )

        if use_oracle:
            tau = _average_over_ties(sorted_df[treatment_effect_col].values, scores)
            l = tau.cumsum() / sorted_df.index * cumsum_tr
        else:
            # When treatment_effect_col is not given, use outcome_col and treatment_col
            # to calculate the average treatment_effects of cumulative population.
            y = sorted_df[outcome_col].values
            sorted_df["cumsum_ct"] = sorted_df.index.values - cumsum_tr
            sorted_df["cumsum_y_tr"] = _average_over_ties(y * w, scores).cumsum()
            sorted_df["cumsum_y_ct"] = _average_over_ties(y * (1 - w), scores).cumsum()

            l = (
                sorted_df["cumsum_y_tr"]
                - sorted_df["cumsum_y_ct"] * cumsum_tr / sorted_df["cumsum_ct"]
            )

        qini.append(l)

    qini = pd.concat(qini, join="inner", axis=1)
    qini.loc[0] = np.zeros((qini.shape[1],))
    qini = qini.sort_index().interpolate()

    qini.columns = model_names

    if normalize:
        scale = np.abs(qini.iloc[-1, :])
        values = _effect_values(df, outcome_col, treatment_effect_col)
        n_treated = df[treatment_col].sum()
        _validate_normalization_scale(scale, "Qini", values, n_treated)
        qini = qini.div(scale, axis=1)

    return qini


def _tmle_score_segments(scores, n_segment):
    """Keep tied scores together when they cross a quantile boundary.

    The ordinary equal-count bins are unchanged if none of their boundaries
    cuts a tie. Otherwise, replace each such boundary with both ends of the
    tied block, so it gets a single TMLE estimate and can be interpolated
    within that block rather than ranked by the input row order.
    Missing scores form a single tied block below all present scores.

    Returns the segment labels in ascending score order and, when a tie
    crosses a boundary, the actual segment sizes in the same order.
    """
    missing = scores.isna().to_numpy()
    if missing.any():
        ranks = np.zeros(len(scores))
        ranks[~missing] = scores[~missing].rank(method="dense")
        scores = pd.Series(ranks, index=scores.index)
    segments = pd.qcut(scores.rank(method="first"), n_segment, labels=False)
    if not scores.duplicated().any():
        return segments, None

    # The first-rank bins determine only the requested cut *positions* here,
    # not which tied observations are assigned to those positions.
    cuts = segments.value_counts().sort_index().cumsum().to_numpy()[:-1]
    ranks = scores.rank(method="min").to_numpy()
    _, tie_counts = np.unique(ranks, return_counts=True)
    tie_boundaries = np.r_[0, tie_counts.cumsum()]
    right = np.searchsorted(tie_boundaries, cuts)
    crossing = tie_boundaries[right] != cuts
    if not crossing.any():
        return segments, None

    boundaries = np.unique(
        np.r_[
            0, len(scores), tie_boundaries[right], tie_boundaries[right[crossing] - 1]
        ]
    )
    labels = np.searchsorted(boundaries[1:], ranks, side="left")
    return pd.Series(labels, index=scores.index), np.diff(boundaries)


def _tmle_segment_curve(estimates, endpoint, weights, sizes, n_segment):
    """Accumulate the segment estimates from highest to lowest score.

    For tie-aware segments, the x-axis uses their actual population sizes.
    Interpolate the contributions across a tied block at the original
    quantile grid; all units with that score have equal priority.
    """
    # As for the original curve, the full-population endpoint is the
    # overall TMLE estimate, not the sum of separately targeted segments.
    cumulative = np.r_[0.0, np.cumsum(estimates[:0:-1] * weights[:0:-1]), endpoint]
    if sizes is None:
        return cumulative
    population = np.r_[0.0, np.cumsum(sizes[::-1]) / sizes.sum()]
    return np.interp(np.linspace(0, 1, n_segment + 1), population, cumulative)


def _tmle_segment_margin(margins, endpoint, weights, sizes, n_segment):
    """Margin of error of each point of ``_tmle_segment_curve``.

    The segments have no rows in common, so the variances of their estimates add
    up, not their margins of error.
    """
    sizes = np.ones(n_segment) if sizes is None else sizes
    ends = np.cumsum(sizes[::-1]) / sizes.sum()
    starts = np.r_[0.0, ends[:-1]]
    # The share of each segment that is in the top part of the population, for each
    # point of the curve (rows) and each segment from highest to lowest score (columns).
    top = np.linspace(0, 1, n_segment + 1).reshape(-1, 1)
    share = np.clip((top - starts) / (ends - starts), 0, 1)
    margin = np.sqrt(np.square(share * (margins * weights)[::-1]).sum(axis=1))
    margin[-1] = endpoint
    return margin


def get_tmlegain(
    df,
    inference_col,
    learner=LGBMRegressor(num_leaves=64, learning_rate=0.05, n_estimators=300),
    outcome_col="y",
    treatment_col="w",
    p_col="p",
    n_segment=5,
    cv=None,
    ci=False,
    normalize=False,
):
    """Get TMLE based average uplifts of model estimates of segments.

    Equal model scores are kept together across quantile cuts; contributions
    within a tied block are interpolated without using input row order.
    Missing model scores form a single tied block below all present scores.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        inference_col (list of str): a list of columns that used in learner for inference
        learner (optional): a model used by TMLE to estimate the outcome
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        p_col (str, optional): the column name for propensity score
        n_segment (int, optional): number of segment that TMLE will estimated for each
        cv (sklearn.model_selection._BaseKFold, optional): sklearn CV object
        ci (bool, optional): whether return confidence intervals for ATE or not
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
    Returns:
        (pandas.DataFrame): cumulative gains of model estimates based of TMLE
    """
    assert (
        (outcome_col in df.columns and df[outcome_col].notnull().all())
        and (treatment_col in df.columns and df[treatment_col].notnull().all())
        or (p_col in df.columns and df[p_col].notnull().all())
    ), "{outcome_col} and {treatment_col}, or {p_col} should be present without null.".format(
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        p_col=p_col,
    )

    inference_col = [x for x in inference_col if x in df.columns]

    # Initialize TMLE
    tmle = TMLELearner(learner, cv=cv)
    ate_all, ate_all_lb, ate_all_ub = tmle.estimate_ate(
        X=df[inference_col], p=df[p_col], treatment=df[treatment_col], y=df[outcome_col]
    )

    df = df.copy()
    model_names = [
        x
        for x in df.columns
        if x not in [outcome_col, treatment_col, p_col] + inference_col
    ]

    lift = []
    lift_lb = []
    lift_ub = []

    for col in model_names:
        segments, sizes = _tmle_score_segments(df[col], n_segment)

        ate_model, ate_model_lb, ate_model_ub = tmle.estimate_ate(
            X=df[inference_col],
            p=df[p_col],
            treatment=df[treatment_col],
            y=df[outcome_col],
            segment=segments,
        )
        weights = (
            np.full(n_segment, 1 / n_segment) if sizes is None else sizes / sizes.sum()
        )
        lift.append(
            _tmle_segment_curve(ate_model[0], ate_all[0], weights, sizes, n_segment)
        )

        if ci:
            margin = _tmle_segment_margin(
                (ate_model_ub[0] - ate_model_lb[0]) / 2,
                (ate_all_ub[0] - ate_all_lb[0]) / 2,
                weights,
                sizes,
                n_segment,
            )
            lift_lb.append(lift[-1] - margin)
            lift_ub.append(lift[-1] + margin)

    lift = pd.DataFrame(lift).T
    lift.columns = model_names

    if ci:
        lift_lb = pd.DataFrame(lift_lb).T
        lift_lb.columns = [x + " LB" for x in model_names]

        lift_ub = pd.DataFrame(lift_ub).T
        lift_ub.columns = [x + " UB" for x in model_names]
        lift = pd.concat([lift, lift_lb, lift_ub], axis=1)

    lift.index = lift.index / n_segment

    if normalize:
        # One scale for every column, so the LB/UB bands stay around their curve.
        scale = np.abs(ate_all[0])
        _validate_normalization_scale(scale, "TMLE gain", df[outcome_col], 1)
        lift = lift / scale

    return lift


def get_tmleqini(
    df,
    inference_col,
    learner=LGBMRegressor(num_leaves=64, learning_rate=0.05, n_estimators=300),
    outcome_col="y",
    treatment_col="w",
    p_col="p",
    n_segment=5,
    cv=None,
    ci=False,
    normalize=False,
):
    """Get TMLE based Qini of model estimates by segments.

    Equal model scores are kept together across quantile cuts; contributions
    within a tied block are interpolated without using input row order.
    Missing model scores form a single tied block below all present scores.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        inference_col (list of str): a list of columns that used in learner for inference
        learner(optional): a model used by TMLE to estimate the outcome
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        p_col (str, optional): the column name for propensity score
        n_segment (int, optional): number of segment that TMLE will estimated for each
        cv (sklearn.model_selection._BaseKFold, optional): sklearn CV object
        ci (bool, optional): whether return confidence intervals for ATE or not
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
    Returns:
        (pandas.DataFrame): cumulative gains of model estimates based of TMLE
    """
    assert (
        (outcome_col in df.columns and df[outcome_col].notnull().all())
        and (treatment_col in df.columns and df[treatment_col].notnull().all())
        or (p_col in df.columns and df[p_col].notnull().all())
    ), "{outcome_col} and {treatment_col}, or {p_col} should be present without null.".format(
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        p_col=p_col,
    )

    inference_col = [x for x in inference_col if x in df.columns]

    # Initialize TMLE
    tmle = TMLELearner(learner, cv=cv)
    ate_all, ate_all_lb, ate_all_ub = tmle.estimate_ate(
        X=df[inference_col], p=df[p_col], treatment=df[treatment_col], y=df[outcome_col]
    )

    df = df.copy()
    model_names = [
        x
        for x in df.columns
        if x not in [outcome_col, treatment_col, p_col] + inference_col
    ]

    qini = []
    qini_lb = []
    qini_ub = []
    n_treated = df[treatment_col].sum()

    for col in model_names:
        segments, sizes = _tmle_score_segments(df[col], n_segment)

        ate_model, ate_model_lb, ate_model_ub = tmle.estimate_ate(
            X=df[inference_col],
            p=df[p_col],
            treatment=df[treatment_col],
            y=df[outcome_col],
            segment=segments,
        )

        n_bins = n_segment if sizes is None else len(sizes)
        weights = np.array(
            [df.loc[segments == i, treatment_col].sum() for i in range(n_bins)]
        )
        qini.append(
            _tmle_segment_curve(
                ate_model[0], ate_all[0] * n_treated, weights, sizes, n_segment
            )
        )

        if ci:
            margin = _tmle_segment_margin(
                (ate_model_ub[0] - ate_model_lb[0]) / 2,
                (ate_all_ub[0] - ate_all_lb[0]) / 2 * n_treated,
                weights,
                sizes,
                n_segment,
            )
            qini_lb.append(qini[-1] - margin)
            qini_ub.append(qini[-1] + margin)

    qini = pd.DataFrame(qini).T
    qini.columns = model_names

    if ci:
        qini_lb = pd.DataFrame(qini_lb).T
        qini_lb.columns = [x + " LB" for x in model_names]

        qini_ub = pd.DataFrame(qini_ub).T
        qini_ub.columns = [x + " UB" for x in model_names]
        qini = pd.concat([qini, qini_lb, qini_ub], axis=1)

    qini.index = np.linspace(0, 1, n_segment + 1) * df.shape[0]

    if normalize:
        # One scale for every column, so the LB/UB bands stay around their curve.
        scale = np.abs(ate_all[0] * n_treated)
        _validate_normalization_scale(scale, "TMLE Qini", df[outcome_col], n_treated)
        qini = qini / scale

    return qini


def plot_gain(
    df,
    outcome_col="y",
    treatment_col="w",
    treatment_effect_col="tau",
    normalize=False,
    random_seed=42,
    n=100,
    figsize=(8, 8),
    ax: Optional[plt.Axes] = None,
):
    """Plot the cumulative gain chart (or uplift curve) of model estimates.

    If the true treatment effect is provided (e.g. in synthetic data), it's calculated
    as the cumulative gain of the true treatment effect in each population.
    Otherwise, it's calculated as the cumulative difference between the mean outcomes
    of the treatment and control groups in each population.

    For details, see Section 4.1 of Gutierrez and G{\'e}rardy (2016), `Causal Inference
    and Uplift Modeling: A review of the literature`.

    For the former, `treatment_effect_col` should be provided. For the latter, both
    `outcome_col` and `treatment_col` should be provided.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
        random_seed (int, optional): random seed for numpy.random.rand()
        n (int, optional): the number of samples to be used for plotting
    """

    plot(
        df,
        kind="gain",
        n=n,
        figsize=figsize,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        treatment_effect_col=treatment_effect_col,
        normalize=normalize,
        ax=ax,
    )


def plot_lift(
    df,
    outcome_col="y",
    treatment_col="w",
    treatment_effect_col="tau",
    random_seed=42,
    n=100,
    figsize=(8, 8),
):
    """Plot the lift chart of model estimates in cumulative population.

    If the true treatment effect is provided (e.g. in synthetic data), it's calculated
    as the mean of the true treatment effect in each of cumulative population.
    Otherwise, it's calculated as the difference between the mean outcomes of the
    treatment and control groups in each of cumulative population.

    For details, see Section 4.1 of Gutierrez and G{\'e}rardy (2016), `Causal Inference
    and Uplift Modeling: A review of the literature`.

    For the former, `treatment_effect_col` should be provided. For the latter, both
    `outcome_col` and `treatment_col` should be provided.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        random_seed (int, optional): deprecated
        n (int, optional): the number of samples to be used for plotting
    """

    plot(
        df,
        kind="lift",
        n=n,
        figsize=figsize,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        treatment_effect_col=treatment_effect_col,
    )


def plot_qini(
    df,
    outcome_col="y",
    treatment_col="w",
    treatment_effect_col="tau",
    normalize=False,
    random_seed=42,
    n=100,
    figsize=(8, 8),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot the Qini chart (or uplift curve) of model estimates.

    If the true treatment effect is provided (e.g. in synthetic data), it's calculated
    as the cumulative gain of the true treatment effect in each population.
    Otherwise, it's calculated as the cumulative difference between the mean outcomes
    of the treatment and control groups in each population.

    For details, see Radcliffe (2007), `Using Control Group to Target on Predicted Lift:
    Building and Assessing Uplift Models`

    For the former, `treatment_effect_col` should be provided. For the latter, both
    `outcome_col` and `treatment_col` should be provided.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
        random_seed (int, optional): deprecated
        n (int, optional): the number of samples to be used for plotting
    """

    ax = plot(
        df,
        kind="qini",
        n=n,
        figsize=figsize,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        treatment_effect_col=treatment_effect_col,
        normalize=normalize,
        ax=ax,
    )
    return ax


def plot_tmlegain(
    df,
    inference_col,
    learner=LGBMRegressor(
        num_leaves=64, learning_rate=0.05, n_estimators=300, verbose=-1
    ),
    outcome_col="y",
    treatment_col="w",
    p_col="p",
    n_segment=5,
    cv=None,
    ci=False,
    figsize=(8, 8),
):
    """Plot the lift chart based of TMLE estimation

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        inference_col (list of str): a list of columns that used in learner for inference
        learner (optional): a model used by TMLE to estimate the outcome
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        p_col (str, optional): the column name for propensity score
        n_segment (int, optional): number of segment that TMLE will estimated for each
        cv (sklearn.model_selection._BaseKFold, optional): sklearn CV object
        ci (bool, optional): whether return confidence intervals for ATE or not
    """

    plot(
        df,
        kind="gain",
        tmle=True,
        figsize=figsize,
        ci=ci,
        learner=learner,
        inference_col=inference_col,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        p_col=p_col,
        n_segment=n_segment,
        cv=cv,
    )


def plot_tmleqini(
    df,
    inference_col,
    learner=LGBMRegressor(num_leaves=64, learning_rate=0.05, n_estimators=300),
    outcome_col="y",
    treatment_col="w",
    p_col="p",
    n_segment=5,
    cv=None,
    ci=False,
    figsize=(8, 8),
):
    """Plot the qini chart based of TMLE estimation

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        inference_col (list of str): a list of columns that used in learner for inference
        learner (optional): a model used by TMLE to estimate the outcome
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        p_col (str, optional): the column name for propensity score
        n_segment (int, optional): number of segment that TMLE will estimated for each
        cv (sklearn.model_selection._BaseKFold, optional): sklearn CV object
        ci (bool, optional): whether return confidence intervals for ATE or not
    """

    plot(
        df,
        kind="qini",
        tmle=True,
        figsize=figsize,
        ci=ci,
        learner=learner,
        inference_col=inference_col,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        p_col=p_col,
        n_segment=n_segment,
        cv=cv,
    )


def auuc_score(
    df,
    outcome_col="y",
    treatment_col="w",
    treatment_effect_col="tau",
    normalize=True,
    tmle=False,
    *args,
    return_ci=False,
    n_bootstrap=200,
    alpha=0.05,
    random_state=None,
    **kwarg,
):
    """Calculate the AUUC (Area Under the Uplift Curve) score.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns.
            Columns not matching outcome_col, treatment_col, or treatment_effect_col are
            treated as model prediction columns whose AUUC will be computed.
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
        return_ci (bool, optional): whether to return standard errors and bootstrap
            confidence intervals. Default False, so existing callers are unaffected.
        n_bootstrap (int, optional): number of half-sample bootstrap iterations.
            Only used when return_ci=True. Default 200.
        alpha (float, optional): significance level for confidence intervals.
            Only used when return_ci=True. Default 0.05.
        random_state (int or None, optional): random seed for the bootstrap sampler.
            Pass an integer for reproducible results. Default None.

    Returns:
        If return_ci=False: (pandas.Series): the AUUC score for each model estimate column
        If return_ci=True: (pandas.DataFrame): AUUC score, standard error and confidence interval bounds for each model estimate column.

    Note:
        No p-value is reported for AUUC. A ranking drawn at random scores about 0.5
        here rather than 0, so testing H0: AUUC = 0 would reject for essentially
        every model and say nothing about whether the model beats random. Use
        ``qini_score()``, which is already measured against the random curve, when
        a test against random is what is wanted.
    """
    if return_ci:
        _validate_bootstrap_args(n_bootstrap, alpha)

    required_cols = {outcome_col, treatment_col, treatment_effect_col}
    model_names = [x for x in df.columns if x not in required_cols]
    if len(model_names) == 0:
        raise ValueError(
            "No model prediction columns found in the DataFrame. "
            "The DataFrame should contain at least one column besides "
            f"'{outcome_col}', '{treatment_col}', and '{treatment_effect_col}' "
            "representing model uplift predictions to score."
        )

    if not tmle:
        cumgain = get_cumgain(
            df, outcome_col, treatment_col, treatment_effect_col, normalize
        )
    else:
        if return_ci:
            raise ValueError(
                "return_ci=True is not supported with tmle=True: each bootstrap "
                "draw would refit the TMLE learner. Score without tmle for an "
                "interval, or use plot_tmlegain(ci=True) for the TMLE path."
            )
        cumgain = get_tmlegain(
            df,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            normalize=normalize,
            *args,
            **kwarg,
        )
    point = cumgain.sum() / cumgain.shape[0]

    if not return_ci:
        return point

    # Without normalization the gain curve is a cumulative sum over rows, so the
    # score grows in proportion to the number of rows. A half-sample draw then
    # scores about half of what the full data would, and the spread of the draws
    # is about half the standard error of the full-sample score. Scale each draw
    # back to the full sample size. A normalized score does not depend on the
    # number of rows and is left as is.
    n = len(df)
    return _bootstrap_score_ci(
        df,
        lambda resampled: auuc_score(
            resampled,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            treatment_effect_col=treatment_effect_col,
            normalize=normalize,
        )
        * (1 if normalize else n / len(resampled)),
        point,
        "auuc",
        n_bootstrap,
        alpha,
        random_state,
        p_value=False,
    )


def qini_score(
    df,
    outcome_col="y",
    treatment_col="w",
    treatment_effect_col="tau",
    normalize=True,
    tmle=False,
    *args,
    return_ci=False,
    n_bootstrap=200,
    alpha=0.05,
    random_state=None,
    **kwarg,
):
    """Calculate the Qini score: the area between the Qini curves of a model and random.

    For details, see Radcliffe (2007), `Using Control Group to Target on Predicted Lift:
    Building and Assessing Uplift Models`

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        normalize (bool, optional): whether to normalize the y-axis to 1 or not
        return_ci (bool, optional): whether to return standard errors, bootstrap
            confidence intervals and p-values. Default False, so existing callers
            are unaffected.
        n_bootstrap (int, optional): number of half-sample bootstrap iterations.
            Only used when return_ci=True. Default 200.
        alpha (float, optional): significance level for confidence intervals.
            Only used when return_ci=True. Default 0.05.
        random_state (int or None, optional): random seed for the bootstrap sampler.
            Pass an integer for reproducible results. Default None.

    Returns:
        If return_ci=False: (pandas.Series): the Qini score for each model estimate column
        If return_ci=True: (pandas.DataFrame): Qini score, standard error, confidence interval bounds and p-value for each model estimate column.

    Note:
        The p-value tests H0: Qini = 0, which here means the model's ranking is no
        better than random at finding units that benefit. That null is meaningful
        because the score is already the area *between* the model curve and the
        random curve — unlike AUUC, whose random baseline is about 0.5.
    """
    if return_ci:
        _validate_bootstrap_args(n_bootstrap, alpha)

    if not tmle:
        qini = get_qini(df, outcome_col, treatment_col, treatment_effect_col, normalize)
    else:
        if return_ci:
            raise ValueError(
                "return_ci=True is not supported with tmle=True: each bootstrap "
                "draw would refit the TMLE learner. Score without tmle for an "
                "interval, or use plot_tmleqini(ci=True) for the TMLE path."
            )
        qini = get_tmleqini(
            df,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            normalize=normalize,
            *args,
            **kwarg,
        )

    random_area = np.linspace(qini.iloc[0, 0], qini.iloc[-1, 0], qini.shape[0]).sum()
    point = (qini.sum(axis=0) - random_area) / qini.shape[0]

    if not return_ci:
        return point

    # As in auuc_score(): an unnormalized Qini curve grows with the number of
    # rows, so each half-sample draw is scaled back to the full sample size.
    n = len(df)
    return _bootstrap_score_ci(
        df,
        lambda resampled: qini_score(
            resampled,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            treatment_effect_col=treatment_effect_col,
            normalize=normalize,
        )
        * (1 if normalize else n / len(resampled)),
        point,
        "qini",
        n_bootstrap,
        alpha,
        random_state,
        p_value=True,
    )


def plot_ps_diagnostics(df, covariate_col, treatment_col="w", p_col="p", bal_tol=0.1):
    """Plot covariate balances (standardized differences between the treatment and the control)
    before and after weighting the sample using the inverse probability of treatment weights.

    Args:
        df (pandas.DataFrame): a data frame containing the covariates and treatment indicator
        covariate_col (list of str): a list of columns that are used a covariates
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        p_col (str, optional): the column name for propensity score
    """
    X = df[covariate_col]
    W = df[treatment_col]
    PS = df[p_col]

    IPTW = get_simple_iptw(W, PS)

    diffs_pre = get_std_diffs(X, W, weighted=False)
    num_unbal_pre = (np.abs(diffs_pre) > bal_tol).sum()[0]

    diffs_post = get_std_diffs(X, W, IPTW, weighted=True)
    num_unbal_post = (np.abs(diffs_post) > bal_tol).sum()[0]

    diff_plot = _plot_std_diffs(
        diffs_pre, num_unbal_pre, diffs_post, num_unbal_post, bal_tol=bal_tol
    )

    return diff_plot


def _plot_std_diffs(diffs_pre, num_unbal_pre, diffs_post, num_unbal_post, bal_tol=0.1):
    fig, ax1 = plt.subplots()

    color = "#EA2566"

    sds_pre = pd.DataFrame(
        {"std_diff": diffs_pre[0], "covariate": diffs_pre.index, "prepost": "pre"}
    )
    sds_post = pd.DataFrame(
        {"std_diff": diffs_post[0], "covariate": diffs_post.index, "prepost": "post"}
    )

    sds = pd.concat([sds_pre, sds_post], ignore_index=True)

    sns.stripplot(data=sds, x="std_diff", y="covariate", hue="prepost", ax=ax1)

    ax1.set_xlabel(
        "Pre/Post Number of unbalanced covariates: {num_unbal_pre}/{num_unbal_post}".format(
            num_unbal_pre=num_unbal_pre, num_unbal_post=num_unbal_post
        ),
        fontsize=14,
    )
    ax1.axvline(x=-bal_tol, ymin=0, ymax=1, color=color, linestyle="--", lw=2)
    ax1.axvline(x=bal_tol, ymin=0, ymax=1, color=color, linestyle="--", lw=2)

    fig.suptitle("Standardized differences in means", fontsize=16)

    return fig


def get_simple_iptw(W, propensity_score):
    IPTW = (W / propensity_score) + (1 - W) / (1 - propensity_score)

    return IPTW


def get_std_diffs(X, W, weight=None, weighted=False, numeric_threshold=5):
    """Calculate the inverse probability of treatment weighted standardized
    differences in covariate means between the treatment and the control.
    If weighting is set to 'False', calculate unweighted standardized
    differences. Accepts only continuous and binary numerical variables.
    If W and weight are Series, and weight has the index labels of X in another order,
    the weights are matched to the rows by label. This needs integer or string indexes
    of the same dtype (not categorical) without repeated or missing labels.
    """
    cont_cols, prop_cols = _get_numeric_vars(X, threshold=numeric_threshold)
    cols = cont_cols + prop_cols

    if len(cols) == 0:
        raise ValueError(
            "No variable passed the test for continuous or binary variables."
        )

    treat = W == 1
    contr = W == 0

    X_1 = X.loc[treat, cols].copy()
    X_0 = X.loc[contr, cols].copy()

    for col in prop_cols:
        values = X[col]
        higher_level = values.dropna().to_numpy().max()
        # The p(1-p) formula below assumes 0/1 coding.
        X_1[col] = X_1[col].eq(higher_level).astype(float).where(X_1[col].notna())
        X_0[col] = X_0[col].eq(higher_level).astype(float).where(X_0[col].notna())

    # np.apply_along_axis would build an object array from nullable and other
    # columns, and the pd.NA left in it cannot be cast to float.
    X_1 = X_1.to_numpy(dtype=float, na_value=np.nan)
    X_0 = X_0.to_numpy(dtype=float, na_value=np.nan)

    cont_index = np.array([col in cont_cols for col in cols])
    prop_index = np.array([col in prop_cols for col in cols])

    std_diffs_cont = np.empty(sum(cont_index))
    std_diffs_prop = np.empty(sum(prop_index))

    if weighted:
        assert (
            weight is not None
        ), 'weight should be provided when weighting is set to "True"'

        if (
            isinstance(W, pd.Series)
            and isinstance(weight, pd.Series)
            and not weight.index.equals(X.index)
            and X.index.inferred_type in ("integer", "string")
            and weight.index.dtype == X.index.dtype
            and weight.index.inferred_type == X.index.inferred_type
            and X.index.is_unique
            and weight.index.is_unique
            and not X.index.hasnans
            and set(X.index) == set(weight.index)
        ):
            # The mask selects by label but keeps the order of weight.
            weight = weight.loc[X.index]

        weight_1 = weight[treat]
        weight_0 = weight[contr]

        X_1_mean, X_1_var = np.apply_along_axis(
            lambda x: _get_wmean_wvar(x, weight_1), 0, X_1
        )
        X_0_mean, X_0_var = np.apply_along_axis(
            lambda x: _get_wmean_wvar(x, weight_0), 0, X_0
        )

    elif not weighted:
        X_1_mean, X_1_var = np.apply_along_axis(lambda x: _get_mean_var(x), 0, X_1)
        X_0_mean, X_0_var = np.apply_along_axis(lambda x: _get_mean_var(x), 0, X_0)

    X_1_mean_cont, X_1_var_cont = X_1_mean[cont_index], X_1_var[cont_index]
    X_0_mean_cont, X_0_var_cont = X_0_mean[cont_index], X_0_var[cont_index]

    std_diffs_cont = (X_1_mean_cont - X_0_mean_cont) / np.sqrt(
        (X_1_var_cont + X_0_var_cont) / 2
    )

    X_1_mean_prop = X_1_mean[prop_index]
    X_0_mean_prop = X_0_mean[prop_index]

    std_diffs_prop = (X_1_mean_prop - X_0_mean_prop) / np.sqrt(
        ((X_1_mean_prop * (1 - X_1_mean_prop)) + (X_0_mean_prop * (1 - X_0_mean_prop)))
        / 2
    )

    std_diffs = np.concatenate([std_diffs_cont, std_diffs_prop], axis=0)
    std_diffs_df = pd.DataFrame(std_diffs, index=cols)

    return std_diffs_df


def _get_numeric_vars(X, threshold=5):
    """Attempt to determine which variables are numeric and which
    are categorical. The threshold for a 'continuous' variable
    is set to 5 by default.
    """

    # Only numeric columns can be averaged. A categorical column averages fine
    # when its categories are numbers, and its own dtype is "category" either
    # way, so test the categories instead.
    numeric = [
        pd.api.types.is_numeric_dtype(
            X.iloc[:, i].cat.categories
            if hasattr(X.iloc[:, i], "cat")
            else X.iloc[:, i]
        )
        for i in range(X.shape[1])
    ]

    prop = [numeric[i] and X.iloc[:, i].nunique() == 2 for i in range(X.shape[1])]
    cont = [
        numeric[i]
        and not prop[i]
        and (not hasattr(X.iloc[:, i], "cat"))
        and (X.iloc[:, i].nunique() >= threshold)
        for i in range(X.shape[1])
    ]

    cont_cols = list(X.loc[:, cont].columns)
    prop_cols = list(X.loc[:, prop].columns)

    dropped = set(X.columns) - set(cont_cols + prop_cols)

    if dropped:
        logger.info(
            'Some variables were dropped because they were not numeric, had fewer than {} unique values, or were of the \
                     dtype "cat". The dropped variables are: {}'.format(
                threshold, dropped
            )
        )

    return cont_cols, prop_cols


def _get_mean_var(X):
    """Calculate the mean and variance of a variable."""
    X = np.asarray(X, dtype=float)
    X = X[~np.isnan(X)]
    if X.size == 0:
        return [np.nan, np.nan]
    return [X.mean(), X.var()]


def _get_wmean_wvar(X, weight):
    """
    Calculate the weighted mean of a variable given an arbitrary
    sample weight. Formulas from:

    Austin, Peter C., and Elizabeth A. Stuart. 2015. Moving towards Best
    Practice When Using Inverse Probability of Treatment Weighting (IPTW)
    Using the Propensity Score to Estimate Causal Treatment Effects in
    Observational Studies.
    Statistics in Medicine 34 (28): 3661 79. https://doi.org/10.1002/sim.6607.
    """
    X = np.asarray(X, dtype=float)
    weight = np.asarray(weight, dtype=float)
    valid = ~np.isnan(X) & ~np.isnan(weight)
    X = X[valid]
    weight = weight[valid]
    w_sum = np.sum(weight)
    if X.size == 0 or w_sum == 0:
        return [np.nan, np.nan]

    weighted_mean = np.sum(weight * X) / w_sum
    denom = np.power(w_sum, 2) - np.sum(np.power(weight, 2))
    weighted_var = (
        (w_sum / denom) * np.sum(weight * np.power(X - weighted_mean, 2))
        if denom != 0
        else np.nan
    )

    return [weighted_mean, weighted_var]
