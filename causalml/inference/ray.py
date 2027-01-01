"""Optional Ray Data integration for batch prediction."""

from numbers import Integral

import numpy as np
import pandas as pd


class _CausalMLPredictor:
    """Stateful Ray worker that predicts treatment effects in batches."""

    def __init__(self, learner, feature_columns):
        self.learner = learner
        self.feature_columns = tuple(feature_columns)

        groups = getattr(learner, "t_groups", None)
        if groups is None or len(groups) == 0:
            raise ValueError("learner must be fitted before batch prediction.")

        self.treatment_groups = np.asarray(groups).tolist()
        self.prediction_columns = tuple(
            f"cate_{group}" for group in self.treatment_groups
        )

        if len(set(self.prediction_columns)) != len(self.prediction_columns):
            raise ValueError("Treatment groups produce duplicate prediction columns.")

    def _validate_columns(self, columns):
        missing = [column for column in self.feature_columns if column not in columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        conflicts = [column for column in self.prediction_columns if column in columns]
        if conflicts:
            raise ValueError(f"Input already contains prediction columns: {conflicts}")

    def _predict(self, X, n_rows):
        predictions = np.asarray(self.learner.predict(X))

        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        expected_shape = (n_rows, len(self.treatment_groups))
        if predictions.shape != expected_shape:
            raise ValueError(
                f"Expected predictions with shape {expected_shape}, "
                f"but received {predictions.shape}."
            )

        return predictions

    def __call__(self, batch):
        import pyarrow as pa

        if isinstance(batch, pd.DataFrame):
            self._validate_columns(batch.columns)

            X = batch.loc[:, self.feature_columns]
            predictions = self._predict(X, len(batch))

            result = batch.copy()
            for i, column in enumerate(self.prediction_columns):
                result[column] = predictions[:, i]

            return result

        if isinstance(batch, dict):
            self._validate_columns(batch.keys())

            X = pd.DataFrame({column: batch[column] for column in self.feature_columns})
            predictions = self._predict(X, len(X))

            result = dict(batch)
            for i, column in enumerate(self.prediction_columns):
                result[column] = predictions[:, i]

            return result

        if isinstance(batch, pa.Table):
            self._validate_columns(batch.column_names)

            X = batch.select(list(self.feature_columns)).to_pandas()
            predictions = self._predict(X, batch.num_rows)

            result = batch
            for i, column in enumerate(self.prediction_columns):
                result = result.append_column(column, pa.array(predictions[:, i]))

            return result

        raise TypeError(
            "Unsupported batch type. Expected pandas DataFrame, "
            "NumPy dictionary batch, or PyArrow Table."
        )


def predict_with_ray(
    learner,
    dataset,
    feature_columns,
    batch_size=1024,
    num_workers=None,
    batch_format="pandas",
):
    """Generate treatment-effect predictions using Ray Data.

    Args:
        learner: A fitted CausalML meta-learner.
        dataset: A Ray Data Dataset containing the input records.
        feature_columns: Names of columns used for prediction.
        batch_size: Number of rows to process per batch.
        num_workers: Number of actor workers. None enables autoscaling.
        batch_format: One of "pandas", "numpy", or "pyarrow".

    Returns:
        A Ray Data Dataset containing the original records and CATE columns.
    """
    try:
        import ray
    except ImportError as exc:
        raise ImportError(
            "Ray is required for this feature. "
            "Install it with `pip install 'causalml[ray]'`."
        ) from exc

    if not hasattr(dataset, "map_batches"):
        raise TypeError("dataset must be a Ray Data Dataset.")

    if (
        not isinstance(feature_columns, (list, tuple))
        or not feature_columns
        or any(not isinstance(column, str) for column in feature_columns)
    ):
        raise ValueError("feature_columns must be a non-empty list of column names.")

    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns must not contain duplicates.")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, Integral)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")

    if num_workers is not None and (
        isinstance(num_workers, bool)
        or not isinstance(num_workers, Integral)
        or num_workers <= 0
    ):
        raise ValueError("num_workers must be a positive integer or None.")

    if batch_format not in ("pandas", "numpy", "pyarrow"):
        raise ValueError("batch_format must be 'pandas', 'numpy', or 'pyarrow'.")

    compute = (
        ray.data.ActorPoolStrategy(size=int(num_workers))
        if num_workers is not None
        else ray.data.ActorPoolStrategy()
    )

    return dataset.map_batches(
        _CausalMLPredictor,
        fn_constructor_kwargs={
            "learner": learner,
            "feature_columns": list(feature_columns),
        },
        batch_size=int(batch_size),
        batch_format=batch_format,
        compute=compute,
        udf_modifying_row_count=False,
    )
