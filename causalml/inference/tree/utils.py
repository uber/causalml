"""
Utility functions for uplift and causal trees.
"""

import functools
import time
from typing import Callable

import numpy as np
import pandas as pd


def _check_fraction(name: str, value, allow_none: bool = False) -> None:
    """Reject a held-out fraction that is not strictly inside (0, 1).

    Shared by the uplift and causal trees, whose ``estimation_sample_size`` and
    ``prune_fraction`` reach ``train_test_split`` as ``test_size``. That call
    rejects out-of-range values but reports them against its own parameter name
    rather than the one the caller passed, and ``0.0`` never reaches it: it is a
    plausible way to write "hold nothing out", and each caller reads it as off.

    Called from ``fit`` rather than ``__init__`` so constructors keep storing
    their arguments verbatim, which sklearn's ``get_params`` / ``clone``
    round-trip on.

    Args:
        name (str): parameter name, for the message
        value: the value to check
        allow_none (bool): whether ``None`` is a valid value (off)

    Raises:
        ValueError: if the value is not a float strictly between 0 and 1
    """
    if allow_none and value is None:
        return
    try:
        fraction = float(value)
    except (TypeError, ValueError):
        fraction = float("nan")
    if not 0.0 < fraction < 1.0:
        allowed = "a float strictly between 0 and 1"
        if allow_none:
            allowed += " or None"
        raise ValueError(f"{name} must be {allowed}, got {value!r}")


def cat_group(dfx, kpix, n_group=10):
    """
    Category Reduction for Categorical Variables

    Args
    ----

    dfx : dataframe
        The inputs data dataframe.

    kpix : string
        The column of the feature.

    n_group : int, optional (default = 10)
        The number of top category values to be remained, other category values will be put into "Other".

    Returns
    -------
    The transformed categorical feature value list. The input dataframe is not modified.
    """
    values = dfx[kpix]
    if values.nunique() > n_group:
        # get the top categories
        top = values.isin(values.value_counts().index[:n_group])
        # a pandas category column cannot take "Other" unless it is a category
        values = values.astype(object).where(top, "Other")
    return values.values


def cat_transform(dfx, kpix, kpi1):
    """
    Encoding string features.

    Args
    ----

    dfx : dataframe
        The inputs data dataframe.

    kpix : string
        The column of the feature.

    kpi1 : list
        The list of feature names.

    Returns
    -------
    dfx : DataFrame
        The updated dataframe containing the encoded data.

    kpi1 : list
        The updated feature names containing the new dummy feature names.
    """
    # Encode the column itself, not its values: the dummies then keep the index
    # of dfx, so the concat below lines them up with their own rows.
    df_dummy = pd.get_dummies(dfx[kpix])
    new_col_names = ["%s_%s" % (kpix, x) for x in df_dummy.columns]
    df_dummy.columns = new_col_names
    dfx = pd.concat([dfx, df_dummy], axis=1)
    for new_col in new_col_names:
        if new_col not in kpi1:
            kpi1.append(new_col)
    if kpix in kpi1:
        kpi1.remove(kpix)
    return dfx, kpi1


def cv_fold_index(n, i, k, random_seed=2018):
    """
    Get the indices of the samples assigned to the i-th fold of a k-fold split.

    Each sample is assigned to one of the k folds at random. The assignment is
    drawn from a generator seeded with random_seed, so the global NumPy random
    state is left untouched.

    Args
    ----

    n : int
        The number of samples.

    i : int
        The fold index, from 0 to k - 1.

    k : int
        The number of folds.

    random_seed : int, optional (default = 2018)
        The random seed used to assign samples to folds.

    Returns
    -------
    fold_i_index : numpy.ndarray
        The indices of the samples in the i-th fold.
    """
    rng = np.random.RandomState(random_seed)
    rlist = rng.choice(a=range(k), size=n, replace=True)
    fold_i_index = np.where(rlist == i)[0]
    return fold_i_index


def cat_continuous(x, granularity="Medium"):
    """
    Categorize (bin) continuous variable based on percentile.

    Args
    ----

    x : list
        Feature values. Missing values are excluded from percentile calculations.

    granularity : string, optional, (default = 'Medium')
        Control the granularity of the bins, optional values are: 'High', 'Medium', 'Low'.

    Returns
    -------
    res : list
        List of percentile bins, with np.nan for missing feature values.
    """
    missing = np.asarray(pd.isna(x))
    if missing.all():
        return [np.nan] * len(x)
    if missing.any():
        if hasattr(x, "dtype"):
            present = x[~missing]
        else:
            present = [value for value, is_missing in zip(x, missing) if not is_missing]
        labels = iter(cat_continuous(present, granularity))
        return [np.nan if is_missing else next(labels) for is_missing in missing]

    if granularity == "High":
        percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
        percentiles += [55, 60, 65, 70, 75, 80, 85, 90, 95, 99]
        cutoffs = [np.percentile(x, q) for q in percentiles]
        res = []
        for z in x:
            # label each value with the first percentile cut-off it falls under
            for q, cutoff in zip(percentiles, cutoffs):
                if z <= cutoff:
                    res.append("<= p%s (%s)" % (q, cutoff))
                    break
            else:
                res.append("> p%s (%s)" % (percentiles[-1], cutoffs[-1]))
    elif granularity == "Medium":
        lspercentile = [
            np.percentile(x, 10),
            np.percentile(x, 20),
            np.percentile(x, 30),
            np.percentile(x, 40),
            np.percentile(x, 50),
            np.percentile(x, 60),
            np.percentile(x, 70),
            np.percentile(x, 80),
            np.percentile(x, 90),
        ]
        res = [
            (
                "<= p10 (%s)" % (lspercentile[0])
                if z <= lspercentile[0]
                else (
                    "<= p20 (%s)" % (lspercentile[1])
                    if z <= lspercentile[1]
                    else (
                        "<= p30 (%s)" % (lspercentile[2])
                        if z <= lspercentile[2]
                        else (
                            "<= p40 (%s)" % (lspercentile[3])
                            if z <= lspercentile[3]
                            else (
                                "<= p50 (%s)" % (lspercentile[4])
                                if z <= lspercentile[4]
                                else (
                                    "<= p60 (%s)" % (lspercentile[5])
                                    if z <= lspercentile[5]
                                    else (
                                        "<= p70 (%s)" % (lspercentile[6])
                                        if z <= lspercentile[6]
                                        else (
                                            "<= p80 (%s)" % (lspercentile[7])
                                            if z <= lspercentile[7]
                                            else (
                                                "<= p90 (%s)" % (lspercentile[8])
                                                if z <= lspercentile[8]
                                                else "> p90 (%s)" % (lspercentile[8])
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
            for z in x
        ]
    else:
        lspercentile = [
            np.percentile(x, 15),
            np.percentile(x, 50),
            np.percentile(x, 85),
        ]
        res = [
            (
                "1-Very Low"
                if z < lspercentile[0]
                else (
                    "2-Low"
                    if z < lspercentile[1]
                    else "3-High" if z < lspercentile[2] else "4-Very High"
                )
            )
            for z in x
        ]
    return res


def kpi_transform(dfx, kpi_combo, kpi_combo_new):
    """
    Feature transformation from continuous feature to binned features for a list of features

    Args
    ----

    dfx : DataFrame
        DataFrame containing the features.

    kpi_combo : list of string
        List of feature names to be transformed

    kpi_combo_new : list of string
        List of new feature names to be assigned to the transformed features.

    Returns
    -------
    dfx : DataFrame
        Updated DataFrame containing the new features. Missing continuous values
        remain missing in the binned features.
    """
    for j in range(len(kpi_combo)):
        if type(dfx[kpi_combo[j]].values[0]) is str:
            dfx[kpi_combo_new[j]] = dfx[kpi_combo[j]].values
            dfx[kpi_combo_new[j]] = cat_group(dfx=dfx, kpix=kpi_combo_new[j])
        else:
            if len(kpi_combo) > 1:
                dfx[kpi_combo_new[j]] = cat_continuous(
                    dfx[kpi_combo[j]].values, granularity="Low"
                )
            else:
                dfx[kpi_combo_new[j]] = cat_continuous(
                    dfx[kpi_combo[j]].values, granularity="High"
                )
    return dfx


def get_tree_leaves_mask(tree) -> np.ndarray:
    """Get mask array for tree leaves.

    Args:
        tree (CausalTreeRegressor): a fitted tree object

    Returns:
        (numpy.ndarray): boolean mask, True at each leaf node
    """
    n_nodes = tree.tree_.node_count
    children_left = tree.tree_.children_left
    children_right = tree.tree_.children_right

    node_depth = np.zeros(shape=n_nodes, dtype=np.int64)
    is_leaves = np.zeros(shape=n_nodes, dtype=bool)
    stack = [(0, 0)]
    while len(stack) > 0:
        node_id, depth = stack.pop()
        node_depth[node_id] = depth

        is_split_node = children_left[node_id] != children_right[node_id]

        if is_split_node:
            stack.append((children_left[node_id], depth + 1))
            stack.append((children_right[node_id], depth + 1))
        else:
            is_leaves[node_id] = True
    return is_leaves


def timeit(exclude_kwargs: tuple = ()) -> Callable:
    """
    timeit decorator
    Args:
        exclude_kwargs: (tuple), keyword arguments that should be excluded from display
    Returns: Callable

    """

    def wrapper(f: Callable):
        @functools.wraps(f)
        def wrapped(*args, **kw):
            ts = time.time()
            result = f(*args, **kw)
            te = time.time()
            display_kw = {k: v for k, v in kw.items() if k not in exclude_kwargs}
            print(
                "Function: {} Kwargs: {} Elapsed time: {:2.4f}".format(
                    f.__name__, display_kw, te - ts
                )
            )
            return result

        return wrapped

    return wrapper
