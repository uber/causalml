import pandas as pd
import pytest

from causalml.match import NearestNeighborMatch


@pytest.mark.parametrize(
    "caliper,expected_from,expected_to",
    [
        (2.0, [0, 1, 2, 0, 1, 2], [3, 4, 6, 4, 5, 5]),
        (0.0, [], []),
    ],
)
def test_replacement_pairs_keep_neighbor_rank_order(
    caliper, expected_from, expected_to
):
    data = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 0, 0, 0, 0, 0],
            "x": [0.0, 10.0, 20.0, 1.0, 8.0, 13.0, 22.0, 30.0],
            "y": [0.0, 1.0, 2.0, 0.1, 0.8, 1.3, 2.2, 3.0],
        },
        index=pd.Index(["a", "a", "b", "c", "d", "d", "e", "f"], name="id"),
    )
    matcher = NearestNeighborMatch(replace=True, ratio=2, caliper=caliper, n_jobs=1)
    result = matcher.match(data, "treatment", ["x", "y"])
    pd.testing.assert_frame_equal(
        matcher.matched_indexes_,
        pd.DataFrame(
            {"from": data.index[expected_from], "to": data.index[expected_to]}
        ),
    )
    pd.testing.assert_frame_equal(
        result, data.iloc[sorted(set(expected_from)) + expected_to]
    )
