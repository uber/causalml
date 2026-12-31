import numpy as np
import pandas as pd


def get_treatment_costs(treatment, control_name, cc_dict, ic_dict):
    """
    Set the conversion and impression costs based on a dict of parameters.

    Calculate the actual cost of targeting a user with the actual treatment
    group using the above parameters.

    Params
    ------
    treatment : array, shape = (num_samples, )
        Treatment array.

    control_name, str
        Control group name as string.

    cc_dict : dict
        Dict containing the conversion cost for each treatment.

    ic_dict
        Dict containing the impression cost for each treatment.

    Returns
    -------
    conversion_cost : ndarray, shape = (num_samples, num_treatments)
        An array of conversion costs for each treatment.

    impression_cost : ndarray, shape = (num_samples, num_treatments)
        An array of impression costs for each treatment.

    conditions : list, len = len(set(treatment))
        A list of experimental conditions.
    """

    # Get a sorted list of conditions
    conditions = list(set(treatment))
    conditions.remove(control_name)
    conditions_sorted = sorted(conditions)
    conditions_sorted.insert(0, control_name)

    # One column per condition, in the same order as conditions_sorted, because
    # callers read column j as the cost of conditions[j].
    conversion_cost = np.zeros((len(treatment), len(conditions_sorted)))
    impression_cost = np.zeros((len(treatment), len(conditions_sorted)))
    for idx, condition in enumerate(conditions_sorted):
        conversion_cost[:, idx] = cc_dict[condition]
        impression_cost[:, idx] = ic_dict[condition]

    return conversion_cost, impression_cost, conditions_sorted


def _get_condition_filter(treatment, conditions):
    """
    Flag each unit's own condition in a flattened (num_samples, num_conditions)
    array. A unit without exactly one match would shift or broadcast the values
    selected for the other units.
    """
    condition_filter = np.array(
        [
            actual_group is not pd.NA
            and possible_group is not pd.NA
            and actual_group == possible_group
            for actual_group in treatment
            for possible_group in conditions
        ],
        dtype=bool,
    )
    num_matches = condition_filter.reshape(len(treatment), len(conditions)).sum(axis=1)
    if (num_matches != 1).any():
        row = np.argmax(num_matches != 1)
        raise ValueError(
            "Each treatment must match exactly one condition, but "
            f"{np.asarray(treatment, dtype=object)[row]!r} in row {row} matches "
            f"{num_matches[row]} of {conditions}"
        )

    return condition_filter


def _check_one_dimensional(**arrays):
    """
    Reject two-dimensional inputs. A (num_samples, 1) column would broadcast
    each unit's value to the other units.
    """
    for name, array in arrays.items():
        if np.ndim(array) > 1:
            raise ValueError(
                f"{name} must be one-dimensional, but had shape {np.shape(array)}"
            )


def get_actual_value(
    treatment,
    observed_outcome,
    conversion_value,
    conditions,
    conversion_cost,
    impression_cost,
):
    """
    Set the conversion and impression costs based on a dict of parameters.

    Calculate the actual value of targeting a user with the actual treatment group
    using the above parameters.

    Params
    ------
    treatment : array, shape = (num_samples, )
        Treatment array.

    observed_outcome : array, shape = (num_samples, )
        Observed outcome array, aka y.

    conversion_value : array, shape = (num_samples, )
        The value of converting a given user.

    conditions : list, len = len(set(treatment))
        List of treatment conditions. Each treatment must appear in it exactly once.

    conversion_cost : array, shape = (num_samples, num_treatment)
        Array of conversion costs for each unit in each treatment.

    impression_cost : array, shape = (num_samples, num_treatment)
        Array of impression costs for each unit in each treatment.

    Returns
    -------
    actual_value : array, shape = (num_samples, )
        Array of actual values of havng a user in their actual treatment group.

    conversion_value : array, shape = (num_samples, )
        Array of payoffs from converting a user.
    """

    _check_one_dimensional(
        observed_outcome=observed_outcome, conversion_value=conversion_value
    )
    cost_filter = _get_condition_filter(treatment, conditions)

    conversion_cost_flat = conversion_cost.flatten()
    actual_cc = conversion_cost_flat[cost_filter]
    impression_cost_flat = impression_cost.flatten()
    actual_ic = impression_cost_flat[cost_filter]

    # Calculate the actual value of having a user in their actual treatment
    margin = np.subtract(conversion_value, actual_cc, dtype=float)
    actual_value = margin * observed_outcome - actual_ic

    return actual_value


def get_uplift_best(cate, conditions):
    """
    Takes the CATE prediction from a learner, adds the control
    outcome array and finds the name of the argmax conditon.

    Params
    ------
    cate : array, shape = (num_samples,) or (num_samples, num_treatments)
        Finite treatment effects, one column per non-control condition.

    conditions : list
        Control label followed by one treatment label per CATE column, in order.

    Returns
    -------
    uplift_recomm_name : array, shape = (num_samples, )
        The experimental group recommended by the learner.
    """
    if cate.ndim not in (1, 2):
        raise ValueError("cate must be a vector or a two-dimensional array")
    n_treatments = 1 if cate.ndim == 1 else cate.shape[1]
    if len(conditions) != n_treatments + 1:
        raise ValueError(
            "conditions must include the control followed by one label per CATE column"
        )
    # argmax can select a missing estimate over any observed uplift.
    if not np.isfinite(cate).all():
        raise ValueError("CATE predictions must be finite")
    cate_with_control = np.c_[np.zeros(cate.shape[0]), cate]
    uplift_best_idx = np.argmax(cate_with_control, axis=1)
    uplift_best_name = [conditions[idx] for idx in uplift_best_idx]

    return uplift_best_name
