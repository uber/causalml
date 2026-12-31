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
    n_samples = y.shape[0]
    l_ones = np.linspace(1 / n_samples, 1, n_samples)

    def _gini_sorted_by(key):
        # Bitwise inversion reverses integer order without overflowing
        # at the minimum value or losing precision on large uint64 scores.
        # NumPy cannot negate booleans, so they are inverted as well.
        descending = ~key if key.dtype.kind in "biu" else -key
        order = np.argsort(descending, kind="stable")
        y_sorted = y[order]
        # rows with tied keys have no order between them, so give each
        # row in a tie the group's mean y; otherwise the result depends
        # on the input row order (e.g. a constant prediction scores 1.0)
        _, inverse, counts = np.unique(
            key[order], return_inverse=True, return_counts=True
        )
        y_sorted = np.bincount(inverse, weights=y_sorted)[inverse] / counts[inverse]

        # get Lorenz curve and Gini coefficient (area between curves)
        lorenz = np.cumsum(y_sorted) / np.sum(y_sorted)
        return np.sum(l_ones - lorenz)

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
