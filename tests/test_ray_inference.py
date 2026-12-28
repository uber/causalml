"""Tests for optional Ray Data inference integration."""

import numpy as np
import pandas as pd
import pytest

ray = pytest.importorskip("ray", reason="Ray is not installed")
pytest.importorskip("pyarrow", reason="PyArrow is not installed")

from sklearn.linear_model import LinearRegression

from causalml.inference.meta.slearner import BaseSRegressor
from causalml.inference.ray import predict_with_ray

N = 90
FEATURE_COLUMNS = ["feature_1", "feature_2"]


@pytest.fixture(scope="module", autouse=True)
def ray_runtime():
    """Start a local Ray runtime for the test module."""
    started_here = not ray.is_initialized()

    if started_here:
        ray.init(
            num_cpus=2,
            include_dashboard=False,
            log_to_driver=False,
        )

    yield

    if started_here:
        ray.shutdown()


@pytest.fixture(scope="module")
def fitted_learner_and_data():
    """Create a fitted learner with two treatment groups."""
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(N, 2)),
        columns=FEATURE_COLUMNS,
    )

    treatment = np.tile([0, 1, 2], N // 3)

    y = (
        1.5 * X["feature_1"]
        - 0.7 * X["feature_2"]
        + np.where(treatment == 1, 2.0, 0.0)
        + np.where(treatment == 2, -1.0, 0.0)
        + rng.normal(scale=0.1, size=N)
    )

    learner = BaseSRegressor(learner=LinearRegression())
    learner.fit(X=X, treatment=treatment, y=y)

    records = X.copy()
    records["record_id"] = np.arange(N)
    records["segment"] = np.where(np.arange(N) % 2 == 0, "A", "B")

    expected_predictions = learner.predict(X)

    return learner, records, expected_predictions


@pytest.mark.parametrize(
    "batch_format",
    ["pandas", "numpy", "pyarrow"],
)
def test_predict_with_ray_preserves_records_and_predictions(
    fitted_learner_and_data,
    batch_format,
):
    learner, records, expected = fitted_learner_and_data

    dataset = ray.data.from_pandas(records)

    scored = predict_with_ray(
        learner=learner,
        dataset=dataset,
        feature_columns=FEATURE_COLUMNS,
        batch_size=16,
        num_workers=1,
        batch_format=batch_format,
    )

    result = scored.to_pandas().sort_values("record_id").reset_index(drop=True)

    # All original records should be preserved.
    assert len(result) == N
    np.testing.assert_array_equal(result["record_id"], np.arange(N))
    assert result["segment"].tolist() == records["segment"].tolist()

    # Original input columns should remain unchanged.
    pd.testing.assert_frame_equal(
        result[records.columns],
        records.reset_index(drop=True),
        check_dtype=False,
    )

    # Predictions should be returned for both treatment groups.
    assert "cate_1" in result.columns
    assert "cate_2" in result.columns

    np.testing.assert_allclose(
        result[["cate_1", "cate_2"]].to_numpy(dtype=float),
        expected,
        rtol=1e-5,
        atol=1e-5,
    )


def test_predict_with_ray_requires_valid_dataset():
    with pytest.raises(TypeError, match="Ray Data Dataset"):
        predict_with_ray(
            learner=object(),
            dataset=object(),
            feature_columns=["feature_1"],
        )


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_predict_with_ray_rejects_invalid_batch_size(
    fitted_learner_and_data,
    batch_size,
):
    learner, records, _ = fitted_learner_and_data

    dataset = ray.data.from_pandas(records)

    with pytest.raises(ValueError, match="batch_size"):
        predict_with_ray(
            learner=learner,
            dataset=dataset,
            feature_columns=FEATURE_COLUMNS,
            batch_size=batch_size,
        )


def test_predict_with_ray_rejects_empty_feature_columns(
    fitted_learner_and_data,
):
    learner, records, _ = fitted_learner_and_data

    dataset = ray.data.from_pandas(records)

    with pytest.raises(ValueError, match="non-empty list"):
        predict_with_ray(
            learner=learner,
            dataset=dataset,
            feature_columns=[],
        )


def test_predict_with_ray_rejects_missing_feature_columns(
    fitted_learner_and_data,
):
    learner, records, _ = fitted_learner_and_data

    dataset = ray.data.from_pandas(records)

    scored = predict_with_ray(
        learner=learner,
        dataset=dataset,
        feature_columns=["missing_feature"],
        batch_size=16,
        num_workers=1,
    )

    # Ray executes the prediction lazily, so trigger execution.
    with pytest.raises(ray.exceptions.RayTaskError, match="Missing feature columns"):
        scored.to_pandas()
