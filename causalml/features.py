import logging
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import base

logger = logging.getLogger("causalml")


NAN_INT = -98765  # A random integer to impute missing values with


def _fillna_nan_int(x):
    """Replace missing values in a column with NAN_INT.

    Categories may not include NAN_INT. String, boolean, and some nullable
    integer columns cannot represent it, so cast to object before filling.
    """
    if isinstance(x.dtype, pd.CategoricalDtype) or (
        x.hasnans
        and (
            pd.api.types.is_string_dtype(x.dtype)
            or pd.api.types.is_bool_dtype(x.dtype)
            or pd.api.types.is_integer_dtype(x.dtype)
        )
    ):
        return x.astype(object).where(x.notna(), NAN_INT)
    return x.fillna(NAN_INT)


class LabelEncoder(base.BaseEstimator):
    """Label Encoder that groups infrequent values into one label.

    Code from https://github.com/jeongyoonlee/Kaggler/blob/master/kaggler/preprocessing/data.py

    Attributes:
        min_obs (int): minimum number of observation to assign a label.
        label_encoders (list of dict): label encoders for columns
        label_maxes (list of int): maximum of labels for columns
        feature_names_in_ (pandas.Index): column labels in fitted order.
    """

    def __init__(self, min_obs=10):
        """Initialize the LabelEncoder class object.

        Args:
            min_obs (int): minimum number of observation to assign a label.
        """

        self.min_obs = min_obs

    def __repr__(self):
        return ("LabelEncoder(min_obs={})").format(self.min_obs)

    def _get_label_encoder_and_max(self, x):
        """Return a mapping from values and its maximum of a column to integer labels.

        Args:
            x (pandas.Series): a categorical column to encode.

        Returns:
            label_encoder (dict): mapping from values of features to integers
            max_label (int): maximum label
        """

        # NaN cannot be used as a key for dict. So replace it with a random integer.
        label_count = _fillna_nan_int(x).value_counts()
        n_uniq = label_count.shape[0]

        label_count = label_count[label_count >= self.min_obs]
        n_uniq_new = label_count.shape[0]

        # If every label appears more than min_obs, new label starts from 0.
        # Otherwise, new label starts from 1 and 0 is used for all old labels
        # that appear less than min_obs.
        offset = 0 if n_uniq == n_uniq_new else 1

        label_encoder = pd.Series(
            np.arange(n_uniq_new) + offset, index=label_count.index
        )
        max_label = label_encoder.max()
        label_encoder = label_encoder.to_dict()

        return label_encoder, max_label

    def _transform_col(self, x, i):
        """Encode one categorical column into labels.

        Args:
            x (pandas.Series): a categorical column to encode
            i (int): column index

        Returns:
            x (pandas.Series): a column with labels.
        """
        return _fillna_nan_int(x).map(self.label_encoders[i]).fillna(0)

    def _validate_columns(self, X):
        if not hasattr(self, "feature_names_in_"):
            raise ValueError(
                "Fitted columns are unavailable. Please refit the encoder."
            )
        if not self.feature_names_in_.equals(X.columns):
            raise ValueError(
                "Input columns must match the fitted columns in the same order. "
                f"Expected {self.feature_names_in_.tolist()}, got {X.columns.tolist()}."
            )

    def fit(self, X, y=None):
        self.label_encoders = [None] * X.shape[1]
        self.label_maxes = [None] * X.shape[1]

        for i, col in enumerate(X.columns):
            (
                self.label_encoders[i],
                self.label_maxes[i],
            ) = self._get_label_encoder_and_max(X[col])

        self.feature_names_in_ = X.columns.copy(deep=True)
        return self

    def transform(self, X):
        """Encode categorical columns into label encoded columns

        Args:
            X (pandas.DataFrame): categorical columns to encode

        Returns:
            X (pandas.DataFrame): label encoded columns

        Raises:
            ValueError: If column names or order differ from fit. Encoders saved
                without fitted column names must be refitted.
        """
        self._validate_columns(X)
        X = X.copy()
        for i, col in enumerate(X.columns):
            X[col] = self._transform_col(X[col], i).astype(float)

        return X

    def fit_transform(self, X, y=None):
        """Encode categorical columns into label encoded columns

        Args:
            X (pandas.DataFrame): categorical columns to encode

        Returns:
            X (pandas.DataFrame): label encoded columns
        """
        X = X.copy()
        self.label_encoders = [None] * X.shape[1]
        self.label_maxes = [None] * X.shape[1]

        for i, col in enumerate(X.columns):
            (
                self.label_encoders[i],
                self.label_maxes[i],
            ) = self._get_label_encoder_and_max(X[col])

            X[col] = (
                _fillna_nan_int(X[col])
                .map(self.label_encoders[i])
                .fillna(0)
                .astype(float)
            )

        self.feature_names_in_ = X.columns.copy(deep=True)
        return X


class OneHotEncoder(base.BaseEstimator):
    """One-Hot-Encoder that groups infrequent values into one dummy variable.

    Code from https://github.com/jeongyoonlee/Kaggler/blob/master/kaggler/preprocessing/data.py

    Attributes:
        min_obs (int): minimum number of observation to create a dummy variable
        label_encoders (list of (dict, int)): label encoders and their maximums
                                              for columns
        feature_names_in_ (pandas.Index): column labels in fitted order.
    """

    def __init__(self, min_obs=10):
        """Initialize the OneHotEncoder class object.

        Args:
            min_obs (int): minimum number of observation to create a dummy variable
        """

        self.min_obs = min_obs
        self.label_encoder = LabelEncoder(min_obs)

    def __repr__(self):
        return ("OneHotEncoder(min_obs={})").format(self.min_obs)

    def _transform_col(self, x, i):
        """Encode one categorical column into sparse matrix with one-hot-encoding.

        Args:
            x (pandas.Series): a categorical column to encode
            i (int): column index

        Returns:
            X (scipy.sparse.coo_matrix): sparse matrix encoding a categorical
                                         variable into dummy variables
        """

        labels = self.label_encoder._transform_col(x, i)
        label_max = self.label_encoder.label_maxes[i]

        # build row and column index for non-zero values of a sparse matrix
        index = np.array(range(len(labels)))
        i = index[labels > 0]
        j = labels[labels > 0] - 1  # column index starts from 0

        # label_max is 0 when the column has a single frequent value, and NaN
        # when no value reaches min_obs; either way the column has no dummy.
        if not label_max > 0:
            return None

        # Keep the fitted width even when x has no non-zero label (e.g. new
        # data holding only the base or infrequent values), so every column
        # contributes the same dummies to transform's output as at fit time.
        return sparse.coo_matrix(
            (np.ones_like(i), (i, j)), shape=(x.shape[0], label_max)
        )

    def fit(self, X, y=None):
        # min_obs may have changed since __init__, e.g. through set_params
        self.label_encoder.min_obs = self.min_obs
        self.label_encoder.fit(X)
        self.feature_names_in_ = self.label_encoder.feature_names_in_

        return self

    def transform(self, X):
        """Encode categorical columns into sparse matrix with one-hot-encoding.

        Args:
            X (pandas.DataFrame): categorical columns to encode

        Returns:
            X_new (scipy.sparse.coo_matrix): sparse matrix encoding categorical
                                             variables into dummy variables

        Raises:
            ValueError: If column names or order differ from fit. Encoders saved
                without fitted column names must be refitted.
        """
        self.label_encoder._validate_columns(X)
        X_new = None
        for i, col in enumerate(X.columns):
            X_col = self._transform_col(X[col], i)
            if X_col is not None:
                if X_new is None:
                    X_new = X_col
                else:
                    X_new = sparse.hstack((X_new, X_col))

            logger.debug(
                "{} --> {} features".format(col, self.label_encoder.label_maxes[i])
            )

        assert (
            X_new is not None
        ), "no column was transformed, please check your dataframe input"
        return X_new

    def fit_transform(self, X, y=None):
        """Encode categorical columns into sparse matrix with one-hot-encoding.

        Args:
            X (pandas.DataFrame): categorical columns to encode

        Returns:
            sparse matrix encoding categorical variables into dummy variables
        """

        self.fit(X)

        return self.transform(X)


def load_data(data, features, transformations={}):
    """Load data and set the feature matrix and label vector.

    Args:
        data (pandas.DataFrame): total input data
        features (list of str): column names to be used in the inference model
        transformations (dict of (str, func)): transformations to be applied to features

    Returns:
        X (numpy.ndarray): a feature matrix
    """

    df = data[features].copy()

    bool_cols = [col for col in df.columns if df[col].dtype == bool]
    df[bool_cols] = df[bool_cols].astype(int)

    for col, transformation in transformations.items():
        # Callables such as functools.partial objects have no __name__.
        name = getattr(transformation, "__name__", type(transformation).__name__)
        logger.info("Applying {} to {}".format(name, col))
        df[col] = df[col].apply(transformation)

    cat_cols = [col for col in features if not pd.api.types.is_numeric_dtype(df[col])]
    num_cols = [col for col in features if col not in cat_cols]

    X_cat = None
    if cat_cols:
        logger.info("Applying one-hot-encoding to {}".format(cat_cols))
        ohe = OneHotEncoder(min_obs=df.shape[0] * 0.001)
        try:
            X_cat = ohe.fit_transform(df[cat_cols])
        except AssertionError:
            # OneHotEncoder asserts when no column produced a non-empty
            # encoding: every categorical column holds a single value, or all
            # of their levels fall below min_obs. Under python -O that
            # assertion is stripped and transform returns None instead of
            # raising, so both outcomes end up here.
            X_cat = None

        if X_cat is None:
            logger.info("No categorical column produced an encoding")
        else:
            X_cat = X_cat.toarray()

    numeric = df[num_cols]
    X = numeric.values
    # Nullable numeric columns can produce an object array containing pd.NA.
    if X.dtype == object:
        X = numeric.to_numpy(dtype=float, na_value=np.nan)
    if X_cat is not None:
        X = np.hstack([X, X_cat])

    return X
