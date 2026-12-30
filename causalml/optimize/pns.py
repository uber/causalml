def get_pns_bounds(data_exp, data_obs, T, Y, type="PNS"):
    """
    Args
    ----
    data_exp : DataFrame
        Data from an experiment.
    data_obs : DataFrame
        Data from an observational study
    T : str
        Name of the binary treatment indicator
    Y : str
        Name of the binary outcome indicator
    type : str
        Type of probability of causation desired. Acceptable args are:
            - ``PNS``: Probability of necessary and sufficient causation
            - ``PS``: Probability of sufficient causation
            - ``PN``: Probability of necessary causation

    Raises
    ------
    ValueError
        If ``type`` is not one of ``PNS``, ``PN``, or ``PS``; if the
        observational data are empty; if an experimental treatment arm
        required for the requested probability type is empty; or if the
        observational conditioning cell required for ``PN`` or ``PS`` is
        empty, or if a required treatment or outcome is missing or nonbinary.

    Notes
    -----
    Based on Equation (24) in `Tian and Pearl (2000) <https://ftp.cs.ucla.edu/pub/stat_ser/r271-A.pdf>`_.

    To capture the counterfactual notation, we use ``1`` and ``0`` to indicate the actual and
    counterfactual values of a variable, respectively, and we use ``do`` to indicate the effect
    of an intervention.

    The experimental and observational data are either assumed to come to the same population,
    or from random samples of the population. If the data are from a sample, the bounds may
    be incorrectly calculated because the relevant quantities in the Tian-Pearl equations are
    defined e.g. as :math:`P(Y|do(T))`, not :math:`P(Y|do(T), S)` where :math:`S` corresponds to sample selection.
    `Bareinboim and Pearl (2016) <https://www.pnas.org/doi/10.1073/pnas.1510507113>`_ discuss conditions
    under which :math:`P(Y|do(T))` can be recovered from :math:`P(Y|do(T), S)`.
    """

    if type not in ("PNS", "PN", "PS"):
        raise ValueError(f'type must be one of "PNS", "PN", or "PS"; got {type!r}')

    if data_obs.empty:
        raise ValueError(f"data_obs must be non-empty for type {type!r}")

    if data_obs[[T, Y]].isna().any().any() or data_exp[T].isna().any():
        raise ValueError("Treatment and observational outcome must not be missing")
    if not data_obs[[T, Y]].isin([0, 1]).all().all():
        raise ValueError("The observational treatment and outcome must be 0 or 1")
    if not data_exp[T].isin([0, 1]).all():
        raise ValueError("The experimental treatment must be 0 or 1")

    required_treatment_values = {"PNS": (1, 0), "PN": (0,), "PS": (1,)}[type]
    for treatment_value in required_treatment_values:
        if not (data_exp[T] == treatment_value).any():
            raise ValueError(
                f"experimental treatment arm {T}={treatment_value} is empty "
                f"for type {type!r}"
            )

        outcomes = data_exp.loc[data_exp[T] == treatment_value, Y]
        if outcomes.isna().any():
            raise ValueError(
                f"Experimental arm {T}={treatment_value} has missing outcomes"
            )
        if not outcomes.isin([0, 1]).all():
            raise ValueError(
                f"Outcomes in experimental arm {T}={treatment_value} must be 0 or 1"
            )

    # Probabilities calculated from observational data
    Y1 = data_obs[Y].mean()
    T1Y0 = (
        data_obs.loc[(data_obs[T] == 1) & (data_obs[Y] == 0)].shape[0]
        / data_obs.shape[0]
    )
    T1Y1 = (
        data_obs.loc[(data_obs[T] == 1) & (data_obs[Y] == 1)].shape[0]
        / data_obs.shape[0]
    )
    T0Y0 = (
        data_obs.loc[(data_obs[T] == 0) & (data_obs[Y] == 0)].shape[0]
        / data_obs.shape[0]
    )
    T0Y1 = (
        data_obs.loc[(data_obs[T] == 0) & (data_obs[Y] == 1)].shape[0]
        / data_obs.shape[0]
    )

    # Probabilities calculated from experimental data
    Y1doT1 = data_exp.loc[data_exp[T] == 1, Y].mean()
    Y1doT0 = data_exp.loc[data_exp[T] == 0, Y].mean()
    Y0doT0 = 1 - Y1doT0

    if type == "PNS":
        lb_args = [0, Y1doT1 - Y1doT0, Y1 - Y1doT0, Y1doT1 - Y1]

        ub_args = [Y1doT1, Y0doT0, T1Y1 + T0Y0, Y1doT1 - Y1doT0 + T1Y0 + T0Y1]

    elif type == "PN":
        if T1Y1 == 0:
            raise ValueError(
                f"observational cell {T}=1, {Y}=1 is empty for type {type!r}"
            )
        lb_args = [0, (Y1 - Y1doT0) / T1Y1]
        ub_args = [1, (Y0doT0 - T0Y0) / T1Y1]

    elif type == "PS":
        if T0Y0 == 0:
            raise ValueError(
                f"observational cell {T}=0, {Y}=0 is empty for type {type!r}"
            )
        lb_args = [0, (Y1doT1 - Y1) / T0Y0]
        ub_args = [1, (Y1doT1 - T1Y1) / T0Y0]

    lower_bound = max(lb_args)
    upper_bound = min(ub_args)

    return lower_bound, upper_bound
