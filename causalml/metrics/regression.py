import logging
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import mean_absolute_error as mae  # noqa
from sklearn.metrics import r2_score  # noqa
from sklearn.utils.validation import check_consistent_length, column_or_1d

from .const import EPS

logger = logging.getLogger("causalml")


def ape(y, p):
    """Absolute Percentage Error (APE).
    Args:
        y (float): target
        p (float): prediction

    Returns:
        e (float): APE
    """

    # Taking abs in a signed integer dtype overflows at its minimum.
    assert np.abs(y, dtype=float) > EPS
    return np.abs(1 - p / y)


def _percentage_error_inputs(y, p):
    """Pair a single treatment column with a vector without broadcasting to (n, n)."""
    # Promote before taking absolute values or subtracting to avoid integer overflow.
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if p.ndim == 2 and p.shape[1] == 1:
        p = p[:, 0]
    if y.shape != p.shape:
        raise ValueError(
            f"Incompatible target and prediction shapes: {y.shape} and {p.shape}"
        )
    return y, p


def mape(y, p):
    """Mean Absolute Percentage Error (MAPE).

    Inputs must have matching shapes, treating (n,) and (n, 1) as equivalent.

    Args:
        y (numpy.array): target
        p (numpy.array): prediction

    Returns:
        e (numpy.float64): MAPE
    """

    y, p = _percentage_error_inputs(y, p)
    # A missing target has no known error, so keep it and let the NaN carry through.
    filt = (np.abs(y) > EPS) | np.isnan(y)
    if not filt.any():
        raise ValueError(
            "MAPE is undefined when every target is zero or smaller than EPS "
            f"({EPS}); no element survives the filter."
        )
    return np.mean(np.abs(1 - p[filt] / y[filt]))


def smape(y, p):
    """Symmetric Mean Absolute Percentage Error (sMAPE).

    Inputs must have matching shapes, treating (n,) and (n, 1) as equivalent.

    Args:
        y (numpy.array): target
        p (numpy.array): prediction

    Returns:
        e (numpy.float64): sMAPE
    """
    y, p = _percentage_error_inputs(y, p)
    denominator = np.abs(y) + np.abs(p)
    # Where the target and the prediction are both zero the prediction is exact,
    # and the 0 / 0 term is defined as 0 rather than propagating a NaN.
    ratio = np.divide(
        np.abs(y - p),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=(denominator > EPS) | np.isnan(denominator),
    )
    return 2.0 * np.mean(ratio)


def rmse(y, p):
    """Root Mean Squared Error (RMSE).

    Inputs must have matching shapes, treating (n,) and (n, 1) as equivalent.

    Args:
        y (numpy.array): target
        p (numpy.array): prediction

    Returns:
        e (numpy.float64): RMSE
    """

    # mse validates the shapes and pairs (n,) with (n, 1) without broadcasting.
    return np.sqrt(mse(y, p))


def gini(y, p):
    """Normalized Gini Coefficient.

    Uses average ranks for ties. The normalized score is invariant to adding
    a constant to the target and is defined for nonconstant zero-sum targets.

    Args:
        y (numpy.array): target of shape (n,) or (n, 1)
        p (numpy.array): prediction of shape (n,) or (n, 1)

    Returns:
        e (numpy.float64): normalized Gini coefficient, or NaN if either input
            contains missing values
    """

    y = column_or_1d(y, dtype=float)
    p = column_or_1d(p)
    check_consistent_length(y, p)
    # Sorting would rank missing predictions last, potentially giving a perfect score.
    if pd.isna(y).any() or pd.isna(p).any():
        return np.nan
    if y.size and np.all(y == y.flat[0]):
        # A constant target has no variation to rank: every ordering
        # gives the same Lorenz curve, so the normalized coefficient
        # would read 1.0 (a perfect score) for any prediction, and
        # NaN when the constant is zero. Like a constant prediction,
        # it carries no ranking signal.
        return 0.0
    # In the ratio of Lorenz areas the shared target sum cancels. The
    # remaining rank weights sum to zero, so remove the common offset
    # before accumulating and keep the products bounded.
    centered = y - (y.min() / 2 + y.max() / 2)
    scaled = centered / np.max(np.abs(centered))

    def _gini_sorted_by(key):
        # Each row contributes once for each smaller key and subtracts
        # once for each larger key. Tied keys get identical weights.
        _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
        ends = np.cumsum(counts)
        weights = (ends - counts) - (len(y) - ends)
        return np.sum(scaled * weights[inverse])

    # normalize to true Gini coefficient
    return _gini_sorted_by(p) / _gini_sorted_by(y)


def regression_metrics(
    y, p, w=None, metrics={"RMSE": rmse, "sMAPE": smape, "Gini": gini}
):
    """Log metrics for regressors.

    Args:
        y (numpy.array): target
        p (numpy.array): prediction
        w (numpy.array, optional): a treatment vector (1 or True: treatment, 0 or False: control). If given, log
            metrics for the treatment and control group separately, and skip a group without rows
        metrics (dict, optional): a dictionary of the metric names and functions
    """
    assert metrics
    assert y.shape[0] == p.shape[0]

    for name, func in metrics.items():
        if w is not None:
            assert y.shape[0] == w.shape[0]
            if w.dtype != bool:
                w = w == 1
            for group, rows in (("  (Control)", ~w), ("(Treatment)", w)):
                # New data can lack a group, and no rows have no metrics.
                if rows.any():
                    logger.info(
                        "{:>8s} {}: {:10.4f}".format(
                            name, group, func(y[rows], p[rows])
                        )
                    )
        else:
            logger.info("{:>8s}: {:10.4f}".format(name, func(y, p)))
