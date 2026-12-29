import numpy as np
import pandas as pd
import pytest

from causalml.match import NearestNeighborMatch, _abs_difference


INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
@pytest.mark.parametrize("treatment_to_control", [True, False])
@pytest.mark.parametrize(
    "scores",
    [(INT64_MIN, 0), (INT64_MAX, INT64_MIN), (INT64_MAX - 1, INT64_MAX)],
)
def test_signed_int64_zero_caliper_rejects_unequal_scores(
    dtype, treatment_to_control, scores
):
    data = pd.DataFrame({"w": [1, 0], "score": pd.Series(scores, dtype=dtype)})
    matcher = NearestNeighborMatch(
        caliper=0, shuffle=False, treatment_to_control=treatment_to_control
    )
    result = matcher.match(data, "w", ["score"])
    assert result.empty
    assert matcher.matched_indexes_.empty


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
@pytest.mark.parametrize("treatment_to_control", [True, False])
@pytest.mark.parametrize("endpoint", [INT64_MIN, INT64_MAX])
def test_signed_int64_zero_caliper_accepts_equal_endpoints(
    dtype, treatment_to_control, endpoint
):
    data = pd.DataFrame(
        {"w": [1, 0], "score": pd.Series([endpoint, endpoint], dtype=dtype)}
    )
    matcher = NearestNeighborMatch(
        caliper=0, shuffle=False, treatment_to_control=treatment_to_control
    )
    result = matcher.match(data, "w", ["score"])
    expected = [0, 1] if treatment_to_control else [1, 0]
    assert result.index.tolist() == expected
    assert matcher.matched_indexes_.values.tolist() == [expected]


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
@pytest.mark.parametrize("treatment_to_control", [True, False])
def test_signed_int64_nearest_candidate_order(dtype, treatment_to_control):
    groups = [1, 0, 0] if treatment_to_control else [0, 1, 1]
    data = pd.DataFrame(
        {"w": groups, "score": pd.Series([0, INT64_MIN, 1], dtype=dtype)}
    )
    matcher = NearestNeighborMatch(
        caliper=1, shuffle=False, treatment_to_control=treatment_to_control
    )
    result = matcher.match(data, "w", ["score"])
    assert result.index.tolist() == [0, 2]
    assert matcher.matched_indexes_.values.tolist() == [[0, 2]]


@pytest.mark.parametrize("value", [INT64_MIN, 0, INT64_MAX])
def test_signed_int64_distance_matches_python_integer(value):
    scores = [INT64_MIN, INT64_MIN + 1, -1, 0, 1, INT64_MAX - 1, INT64_MAX]
    expected = [abs(score - value) for score in scores]
    dist = _abs_difference(np.array(scores, dtype=np.int64), np.int64(value))
    assert dist.dtype == np.dtype("uint64")
    assert dist.tolist() == expected


def test_nullable_int64_distance_preserves_missing_values():
    values = pd.Series([INT64_MIN, pd.NA, INT64_MAX], dtype="Int64")
    result = _abs_difference(values, np.int64(INT64_MIN))
    expected = pd.Series([0, pd.NA, 2**64 - 1], dtype="UInt64")
    pd.testing.assert_series_equal(result, expected)
