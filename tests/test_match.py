import numpy as np
import pandas as pd
import pytest

from causalml.match import NearestNeighborMatch, MatchOptimizer, create_table_one
from causalml.propensity import ElasticNetPropensityModel
from .const import RANDOM_SEED, TREATMENT_COL, SCORE_COL, GROUP_COL


def test_create_table_one_counts_rows_with_missing_first_feature():
    df = pd.DataFrame(
        {
            "w": [1, 1, 1, 0, 0, 0, 0],
            "x": [np.nan, 1, 2, np.nan, np.nan, 3, 4],
            "z": range(1, 8),
        }
    )

    n_rows = [
        create_table_one(df, "w", features).loc["n"].tolist()
        for features in (["x", "z"], ["z", "x"])
    ]

    assert n_rows == [[4, 3, ""], [4, 3, ""]]


@pytest.fixture
def generate_unmatched_data(generate_regression_data):
    generated = False

    def _generate_data():
        if not generated:
            y, X, treatment, tau, b, e = generate_regression_data()

            features = ["x{}".format(i) for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=features)
            df[TREATMENT_COL] = treatment

            df_c = df.loc[treatment == 0]
            df_t = df.loc[treatment == 1]

            df = pd.concat([df_t, df_c, df_c], axis=0, ignore_index=True)

            pm = ElasticNetPropensityModel(random_state=RANDOM_SEED)
            ps = pm.fit_predict(df[features], df[TREATMENT_COL])
            df[SCORE_COL] = ps
            df[GROUP_COL] = np.random.randint(0, 2, size=df.shape[0])

        return df, features

    yield _generate_data


def test_nearest_neighbor_match_ratio_2(generate_unmatched_data):
    df, features = generate_unmatched_data()

    psm = NearestNeighborMatch(replace=False, ratio=2, random_state=RANDOM_SEED)
    matched = psm.match(data=df, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL])
    assert sum(matched[TREATMENT_COL] == 0) == 2 * sum(matched[TREATMENT_COL] != 0)


def test_nearest_neighbor_match_by_group(generate_unmatched_data):
    df, features = generate_unmatched_data()

    psm = NearestNeighborMatch(replace=False, ratio=1, random_state=RANDOM_SEED)

    matched = psm.match_by_group(
        data=df,
        treatment_col=TREATMENT_COL,
        score_cols=[SCORE_COL],
        groupby_col=GROUP_COL,
    )

    assert sum(matched[TREATMENT_COL] == 0) == sum(matched[TREATMENT_COL] != 0)


def test_nearest_neighbor_match_by_group_keeps_all_columns(generate_unmatched_data):
    df, features = generate_unmatched_data()

    psm = NearestNeighborMatch(replace=False, ratio=1, random_state=RANDOM_SEED)
    matched = psm.match_by_group(
        data=df,
        treatment_col=TREATMENT_COL,
        score_cols=[SCORE_COL],
        groupby_col=GROUP_COL,
    )

    assert set(matched.columns) == set(df.columns)
    assert matched.index.isin(df.index).all()
    pd.testing.assert_frame_equal(matched, df.loc[matched.index])
    # Matching within a group keeps the rows inside that group.
    for group, group_df in df.groupby(GROUP_COL):
        in_group = matched.loc[matched[GROUP_COL] == group]
        assert in_group.index.isin(group_df.index).all()
        assert sum(in_group[TREATMENT_COL] == 0) == sum(in_group[TREATMENT_COL] != 0)


def test_nearest_neighbor_match_control_to_treatment(generate_unmatched_data):
    """
    Tests whether control to treatment matching is working. Does so
    by using:

        replace=True
        treatment_to_control=False
        ratio=2


    And testing if we get 2x the number of control matches than treatment
    """
    df, features = generate_unmatched_data()

    psm = NearestNeighborMatch(
        replace=True, ratio=2, treatment_to_control=False, random_state=RANDOM_SEED
    )
    matched = psm.match(data=df, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL])
    assert 2 * sum(matched[TREATMENT_COL] == 0) == sum(matched[TREATMENT_COL] != 0)


def test_nearest_neighbor_match_exposes_matched_indexes(generate_unmatched_data):
    """Regression test for uber/causalml#621.

    ``match()`` computes the (from, to) index pairs internally but previously
    discarded them; only the joined dataframe was returned. This asserts the
    pairs are now exposed as the fitted attribute ``matched_indexes_`` for both
    the replacement and no-replacement paths, that the exposed indices are
    consistent with the returned matched dataframe, and that with
    ``replace=True, ratio=2`` the attribute captures the *pair* mapping (a
    single ``from`` index paired against multiple ``to`` indices) rather than
    the deduplicated from-set.
    """
    df, features = generate_unmatched_data()

    # Replacement path with ratio=2 -- exercises the NearestNeighbors branch.
    psm = NearestNeighborMatch(replace=True, ratio=2, random_state=RANDOM_SEED)
    matched = psm.match(data=df, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL])

    assert hasattr(psm, "matched_indexes_")
    assert isinstance(psm.matched_indexes_, pd.DataFrame)
    assert set(psm.matched_indexes_.columns) == {"from", "to"}
    assert len(psm.matched_indexes_) > 0

    # Every from/to in the pair table must appear in the matched dataframe.
    matched_idx = set(matched.index)
    assert set(psm.matched_indexes_["from"].unique()).issubset(matched_idx)
    assert set(psm.matched_indexes_["to"].unique()).issubset(matched_idx)

    # ratio=2, replace=True: at least one `from` should pair with two `to`s.
    counts_per_from = psm.matched_indexes_["from"].value_counts()
    assert (counts_per_from >= 2).any()

    # No-replacement path (caliper loop) is also populated with the schema.
    psm2 = NearestNeighborMatch(replace=False, ratio=1, random_state=RANDOM_SEED)
    psm2.match(data=df, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL])
    assert hasattr(psm2, "matched_indexes_")
    assert set(psm2.matched_indexes_.columns) == {"from", "to"}
    assert len(psm2.matched_indexes_) > 0


def test_nearest_neighbor_match_exhausts_control_pool():
    """Matching without replacement should not crash when the pool of
    unmatched controls shrinks below `ratio` during the loop.

    With a balanced 1:1 dataset the last treatment unit sees a single
    remaining control, which previously made np.argpartition raise
    "kth out of bounds". See match.py::NearestNeighborMatch.match.
    """
    df = pd.DataFrame(
        {
            SCORE_COL: [0.10, 0.40, 0.80, 0.12, 0.42, 0.83],
            TREATMENT_COL: [1, 1, 1, 0, 0, 0],
        }
    )

    psm = NearestNeighborMatch(
        replace=False, ratio=1, shuffle=False, random_state=RANDOM_SEED
    )
    matched = psm.match(data=df, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL])

    # All three balanced pairs are recovered.
    assert sum(matched[TREATMENT_COL] == 1) == 3
    assert sum(matched[TREATMENT_COL] == 0) == 3

    # More treatment than control: matching stops once controls run out
    # instead of raising.
    df_scarce = pd.DataFrame(
        {
            SCORE_COL: [0.10, 0.40, 0.80, 0.90, 0.12, 0.42],
            TREATMENT_COL: [1, 1, 1, 1, 0, 0],
        }
    )
    matched_scarce = psm.match(
        data=df_scarce, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL]
    )
    assert sum(matched_scarce[TREATMENT_COL] == 0) == 2


def test_nearest_neighbor_match_keeps_from_unit_when_later_candidate_matches(
    monkeypatch,
):
    df = pd.DataFrame(
        {
            SCORE_COL: [0.500, 0.501, 0.502, 0.600],
            TREATMENT_COL: [1, 0, 0, 0],
        }
    )
    caliper = 0.1
    ratio = 3
    sdcal = caliper * np.std(df[[SCORE_COL]].values)
    assert abs(0.502 - 0.500) <= sdcal < abs(0.600 - 0.500)

    real_argpartition = np.argpartition

    def adverse_argpartition(*args, **kwargs):
        partition = real_argpartition(*args, **kwargs)
        # argpartition leaves the selected entries unordered; use the worst order.
        selected = min(len(partition), ratio)
        partition[:selected] = partition[:selected][::-1]
        return partition

    monkeypatch.setattr(np, "argpartition", adverse_argpartition)

    psm = NearestNeighborMatch(
        caliper=caliper,
        replace=False,
        ratio=ratio,
        shuffle=False,
        random_state=RANDOM_SEED,
    )
    matched = psm.match(data=df, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL])

    assert not matched.empty
    returned_treated = set(matched.index[matched[TREATMENT_COL] == 1])
    assert returned_treated == set(psm.matched_indexes_["from"])
    assert 0 in matched.index
    assert set(matched.index[matched[TREATMENT_COL] == 0]) == {1, 2}
    for control_idx in matched.index[matched[TREATMENT_COL] == 0]:
        paired_treated = set(
            psm.matched_indexes_.loc[psm.matched_indexes_["to"] == control_idx, "from"]
        )
        assert paired_treated
        assert paired_treated.issubset(returned_treated)


@pytest.mark.parametrize("ratio", [1, 3])
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("treatment_to_control", [True, False])
@pytest.mark.parametrize("caliper", [0.0, 0.2])
@pytest.mark.parametrize(
    "dtype, nullable_dtype, levels",
    [("float64", "Float64", 100), ("int16", "Int16", 4)],
)
def test_nearest_neighbor_match_numpy_and_nullable_scores_agree(
    ratio, shuffle, treatment_to_control, caliper, dtype, nullable_dtype, levels
):
    """A NumPy score column and a nullable one hold the same values, so
    matching without replacement must pick the same pairs in the same order,
    including among tied scores."""
    rng = np.random.RandomState(RANDOM_SEED)
    n = 300
    df = pd.DataFrame(
        {
            SCORE_COL: rng.randint(levels, size=n).astype(dtype),
            TREATMENT_COL: (rng.uniform(size=n) < 0.4).astype(int),
        },
        index=rng.permutation(n) * 2 + 1,
    )
    df_nullable = df.astype({SCORE_COL: nullable_dtype})

    results = []
    for data in (df, df_nullable):
        psm = NearestNeighborMatch(
            caliper=caliper,
            replace=False,
            ratio=ratio,
            shuffle=shuffle,
            treatment_to_control=treatment_to_control,
            random_state=RANDOM_SEED,
        )
        matched = psm.match(
            data=data, treatment_col=TREATMENT_COL, score_cols=[SCORE_COL]
        )
        results.append((matched.index.tolist(), psm.matched_indexes_))

    assert len(results[0][0]) > 0
    assert results[0][0] == results[1][0]
    pd.testing.assert_frame_equal(results[0][1], results[1][1])


@pytest.mark.parametrize("dtype", ["Float64", "object"])
@pytest.mark.parametrize("caliper", [0, 0.2])
def test_nearest_neighbor_match_score_column_named_unmatched(dtype, caliper):
    """The name of the score column must not change which rows are matched."""
    df = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 1, 0, 0, 0],
            "unmatched": pd.Series([0.2, 0.5, 0.5, 0.5, 0.2, 0.9], dtype=dtype),
        }
    )

    psm = NearestNeighborMatch(caliper=caliper, replace=False, shuffle=False)
    matched = psm.match(data=df, treatment_col=TREATMENT_COL, score_cols=["unmatched"])

    # Row 2 stays unmatched because row 1 already uses the only control at 0.5.
    assert psm.matched_indexes_.values.tolist() == [[0, 4], [1, 3]]
    pd.testing.assert_frame_equal(matched, df.loc[[0, 1, 4, 3]])


def test_match_optimizer(generate_unmatched_data):
    df, features = generate_unmatched_data()

    optimizer = MatchOptimizer(
        treatment_col=TREATMENT_COL,
        ps_col=SCORE_COL,
        matching_covariates=[SCORE_COL],
        min_users_per_group=100,
        smd_cols=[SCORE_COL],
        dev_cols_transformations={SCORE_COL: np.mean},
    )

    matched = optimizer.search_best_match(df)

    assert sum(matched[TREATMENT_COL] == 0) == sum(matched[TREATMENT_COL] != 0)


def test_match_optimizer_resets_best_match_between_searches():
    def make_data(dataset, index_start):
        return pd.DataFrame(
            {
                TREATMENT_COL: [1, 1, 1, 0, 0, 0],
                SCORE_COL: [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
                "dataset": [dataset] * 6,
            },
            index=range(index_start, index_start + 6),
        )

    optimizer = MatchOptimizer(
        treatment_col=TREATMENT_COL,
        ps_col=SCORE_COL,
        matching_covariates=[SCORE_COL],
        min_users_per_group=1,
        smd_cols=[SCORE_COL],
        dev_cols_transformations={SCORE_COL: np.mean},
        max_iter_per_param=2,
        verbose=False,
    )

    optimizer.search_best_match(make_data("first", 0))
    second_matched = optimizer.search_best_match(make_data("second", 10))

    assert second_matched["dataset"].unique().tolist() == ["second"]
    assert second_matched.index.min() >= 10


def test_match_optimizer_raises_clear_error_when_no_candidate_qualifies():
    df = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 1, 0, 0, 0],
            SCORE_COL: [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
        }
    )
    optimizer = MatchOptimizer(
        treatment_col=TREATMENT_COL,
        ps_col=SCORE_COL,
        matching_covariates=[SCORE_COL],
        min_users_per_group=4,
        smd_cols=[SCORE_COL],
        dev_cols_transformations={SCORE_COL: np.mean},
        max_iter_per_param=2,
        verbose=False,
    )

    with pytest.raises(ValueError, match="min_users_per_group=4"):
        optimizer.search_best_match(df)


def test_match_optimizer_counts_distinct_users_with_replacement():
    df = pd.DataFrame(
        {
            "is_treatment": [1] * 24 + [0, 0],
            "pihat": [0.2, 0.4] * 13,
            "user_id": range(26),
        }
    )
    optimizer = MatchOptimizer(
        user_col="user_id",
        min_users_per_group=20,
        max_iter_per_param=1,
        verbose=False,
    )

    with pytest.raises(ValueError, match="No matching result met"):
        optimizer.search_best_match(df)

    optimizer.min_users_per_group = 1
    matched = optimizer.search_best_match(df)

    controls = matched.loc[matched["is_treatment"] == 0, "user_id"]
    assert len(controls) == 24
    assert controls.nunique() == 2


def test_match_optimizer_skips_empty_pihat_trial():
    df = pd.DataFrame(
        {
            "is_treatment": [1, 1, 0, 0, 1, 1, 0, 0],
            "pihat": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.6, 0.7],
        }
    )
    optimizer = MatchOptimizer(
        max_pihat_range=(0.5, 0.9),
        caliper_range=(0.1, 0.1),
        max_iter_per_param=2,
        min_users_per_group=1,
        verbose=False,
    )

    matched = optimizer.search_best_match(df)

    assert matched["is_treatment"].value_counts().to_dict() == {0: 2, 1: 2}
    assert optimizer.best_params["pihat"] == 0.9


def test_match_optimizer_skips_empty_caliper_trial():
    df = pd.DataFrame(
        {
            "is_treatment": [1, 1, 0, 0],
            "pihat": [0.2, 0.4, 0.21, 0.41],
        }
    )
    optimizer = MatchOptimizer(
        max_pihat_range=(0.9, 0.9),
        caliper_range=(0.01, 0.5),
        max_iter_per_param=2,
        min_users_per_group=1,
        verbose=False,
    )

    matched = optimizer.search_best_match(df)

    assert matched["is_treatment"].value_counts().to_dict() == {0: 2, 1: 2}
    assert optimizer.best_params["caliper"] == 0.5


def test_match_optimizer_raises_clear_error_when_all_trials_are_empty():
    df = pd.DataFrame(
        {
            "is_treatment": [1, 1, 0, 0],
            "pihat": [0.1, 0.2, 0.3, 0.4],
        }
    )
    optimizer = MatchOptimizer(
        max_pihat_range=(0.5, 0.9),
        caliper_range=(0.1, 0.1),
        max_iter_per_param=2,
        min_users_per_group=1,
        verbose=False,
    )

    with pytest.raises(
        ValueError,
        match=r"^No matching result met min_users_per_group=1 users per group\.$",
    ):
        optimizer.search_best_match(df)


@pytest.mark.parametrize("ps_col", ["pihat", "ps"])
@pytest.mark.parametrize(
    "covariates, smd_cols", [(None, 1), (["x"], 0), (["x", "ps_col"], 1)]
)
def test_match_optimizer_defaults_follow_ps_col(ps_col, covariates, smd_cols):
    rng = np.random.RandomState(RANDOM_SEED)
    x = rng.normal(size=400)
    pihat = 1 / (1 + np.exp(-x))
    df = pd.DataFrame({"is_treatment": rng.binomial(1, pihat), ps_col: pihat, "x": x})
    if covariates is not None:
        covariates = [ps_col if col == "ps_col" else col for col in covariates]
    kwargs = {
        "ps_col": ps_col,
        "max_iter_per_param": 2,
        "min_users_per_group": 10,
        "verbose": False,
    }

    matched = MatchOptimizer(
        matching_covariates=covariates, **kwargs
    ).search_best_match(df)

    expected = MatchOptimizer(
        matching_covariates=covariates or [ps_col],
        smd_cols=[ps_col] * smd_cols,
        dev_cols_transformations={ps_col: np.mean},
        **kwargs,
    ).search_best_match(df)
    pd.testing.assert_frame_equal(matched, expected)


def test_match_optimizer_searches_score_cols_after_empty_last_pihat_trial(monkeypatch):
    # The additional treated rows reduce pihat's standard deviation enough
    # that the original pairs fall outside the standardized caliper.
    df = pd.DataFrame(
        {
            "is_treatment": [1, 1, 0, 0] + [1] * 8,
            "pihat": [0.10, 0.40, 0.11, 0.41] + [0.43] * 8,
            "x": [0, 1, 10, 11] + [2] * 8,
        }
    )
    optimizer = MatchOptimizer(
        matching_covariates=["pihat", "x"],
        max_pihat_range=(0.42, 0.5),
        caliper_range=(0.075, 0.075),
        max_iter_per_param=2,
        min_users_per_group=1,
        verbose=False,
    )
    single_match = optimizer.single_match
    trials = []

    def record_trial(score_cols, pihat_threshold, caliper):
        matched = single_match(score_cols, pihat_threshold, caliper)
        trials.append((score_cols.copy(), pihat_threshold, len(matched)))
        return matched

    monkeypatch.setattr(optimizer, "single_match", record_trial)
    matched = optimizer.search_best_match(df)

    assert trials == [
        (["pihat"], 0.42, 4),
        (["pihat"], 0.5, 0),
        (["pihat", "x"], 0.42, 0),
        (["pihat"], 0.42, 4),
        (["pihat"], 0.42, 4),
    ]
    assert matched["is_treatment"].value_counts().to_dict() == {0: 2, 1: 2}


def test_match_optimizer_stops_score_col_search_after_empty_trial(monkeypatch):
    df = pd.DataFrame(
        {2: [1, 1, 0, 0], 0.0: [0.2, 0.4, 0.2, 0.4], np.nan: [0, 1, 10, 11]}
    )
    optimizer = MatchOptimizer(
        treatment_col=2,
        ps_col=0.0,
        matching_covariates=[0.0, np.nan],
        smd_cols=[0.0],
        dev_cols_transformations={0.0: np.mean},
        max_pihat_range=(0.9, 0.9),
        caliper_range=(0.05, 0.1),
        max_iter_per_param=2,
        min_users_per_group=1,
        verbose=False,
    )
    single_match = optimizer.single_match
    trials = []

    def record_trial(score_cols, pihat_threshold, caliper):
        if len(trials) >= 5:
            raise AssertionError("Expected at most five matching trials")
        matched = single_match(score_cols, pihat_threshold, caliper)
        trials.append((score_cols.copy(), caliper, len(matched)))
        return matched

    monkeypatch.setattr(optimizer, "single_match", record_trial)
    matched = optimizer.search_best_match(df)

    assert trials[:2] == [([0.0], 0.1, 4)] * 2
    score_cols, caliper, size = trials[2]
    assert len(score_cols) == 2
    assert score_cols[0] == 0.0
    assert np.isnan(score_cols[1])
    assert (caliper, size) == (0.1, 0)
    assert trials[3:] == [([0.0], 0.05, 4), ([0.0], 0.1, 4)]
    assert matched[2].value_counts().to_dict() == {0: 2, 1: 2}


@pytest.mark.parametrize("arm", [0, 1], ids=["control-only", "treated-only"])
def test_match_optimizer_preserves_state_after_single_arm_trial(monkeypatch, arm):
    df = pd.DataFrame(
        {
            "is_treatment": [1, 1, 0, 0],
            "pihat": [0.2, 0.4, 0.2, 0.4],
            "x": [0, 1, 10, 11],
        }
    )
    optimizer = MatchOptimizer(
        matching_covariates=["pihat", "x"],
        min_users_per_group=1,
        verbose=False,
    )
    optimizer.df = df
    optimizer.original_stats = {
        "pihat": df.loc[df["is_treatment"] == 1, "pihat"].mean()
    }
    scored = optimizer.match_and_check(["pihat"], 0.9, 0.1)
    pass_all = optimizer.pass_all
    cols_to_fix = optimizer.cols_to_fix.copy()
    best_score = optimizer.best_score
    best_params = optimizer.best_params.copy()
    best_params["score_cols"] = best_params["score_cols"].copy()
    best_matched = optimizer.best_matched.copy()
    one_arm = df[df["is_treatment"] == arm]
    monkeypatch.setattr(optimizer, "single_match", lambda **kwargs: one_arm)

    skipped = optimizer.match_and_check(["pihat", "x"], 0.9, 0.1)

    assert scored is True
    assert skipped is False
    assert optimizer.pass_all is pass_all
    np.testing.assert_array_equal(optimizer.cols_to_fix, cols_to_fix)
    assert optimizer.best_score == best_score
    assert optimizer.best_params == best_params
    pd.testing.assert_frame_equal(optimizer.best_matched, best_matched)


@pytest.mark.parametrize("ratio", [0, -1, 1.5])
def test_match_rejects_invalid_ratio(ratio):
    df = pd.DataFrame({"w": [1, 1, 0, 0], "score": [0.1, 0.2, 0.11, 0.21]})
    with pytest.raises(ValueError, match="ratio must be a positive integer"):
        NearestNeighborMatch(ratio=ratio).match(
            data=df, treatment_col="w", score_cols=["score"]
        )


@pytest.mark.parametrize("caliper", [-0.1, np.nan, np.inf])
def test_match_rejects_invalid_caliper(caliper):
    df = pd.DataFrame({"w": [1, 1, 0, 0], "score": [0.1, 0.2, 0.11, 0.21]})
    with pytest.raises(ValueError, match="caliper must be a non-negative finite float"):
        NearestNeighborMatch(caliper=caliper).match(
            data=df, treatment_col="w", score_cols=["score"]
        )


def test_match_optimizer_uses_deviation_transformation_for_matched_data():
    optimizer = MatchOptimizer(
        treatment_col=TREATMENT_COL,
        min_users_per_group=2,
        max_deviation=0.1,
        smd_cols=[],
        dev_cols_transformations={"spend": np.median},
        verbose=False,
    )
    optimizer.original_stats = {"spend": 2.0}
    matched = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 1, 0, 0, 0],
            "spend": [1.0, 2.0, 100.0, 1.0, 2.0, 3.0],
        }
    )
    tableone = pd.DataFrame({"SMD": [0.05]}, index=["spend"])

    optimizer.check_table_one(tableone, matched, [SCORE_COL], 0.95, 0.1)

    assert optimizer.best_score == 0.0
    assert optimizer.pass_all


def test_match_optimizer_equal_zero_deviation_statistics_pass():
    optimizer = MatchOptimizer(
        treatment_col=TREATMENT_COL,
        min_users_per_group=2,
        max_deviation=0.1,
        smd_cols=[],
        dev_cols_transformations={"spend": np.median},
        verbose=False,
    )
    original = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 1],
            "spend": [0.0, 0.0, 10.0],
        }
    )
    optimizer.original_stats = {
        "spend": np.median(original.loc[original[TREATMENT_COL] == 1, "spend"])
    }
    matched = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 1, 0, 0, 0],
            "spend": [0.0, 0.0, 5.0, 0.0, 0.0, 3.0],
        }
    )
    tableone = pd.DataFrame({"SMD": [0.05]}, index=["spend"])

    optimizer.check_table_one(tableone, matched, [SCORE_COL], 0.95, 0.1)

    assert optimizer.best_score == 0.0
    assert optimizer.pass_all


def test_match_optimizer_equal_infinite_deviation_statistics_fail():
    def infinite_stat(values):
        return np.inf

    optimizer = MatchOptimizer(
        treatment_col=TREATMENT_COL,
        min_users_per_group=2,
        max_deviation=0.1,
        smd_cols=[],
        dev_cols_transformations={"spend": infinite_stat},
        verbose=False,
    )
    original = pd.DataFrame({TREATMENT_COL: [1, 1, 1], "spend": [1.0, 2.0, 3.0]})
    optimizer.original_stats = {
        "spend": infinite_stat(original.loc[original[TREATMENT_COL] == 1, "spend"])
    }
    matched = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 1, 0, 0, 0],
            "spend": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        }
    )
    tableone = pd.DataFrame({"SMD": [0.05]}, index=["spend"])

    with np.errstate(invalid="ignore"):
        optimizer.check_table_one(tableone, matched, [SCORE_COL], 0.95, 0.1)

    assert not optimizer.pass_all


def test_match_optimizer_named_index_matches_unnamed_index():
    df = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 1, 0, 0, 0],
            SCORE_COL: [0.1, 0.2, 0.3, 0.1, 0.2, 0.3],
        }
    )
    named_df = df.copy()
    named_df.index.name = "user_id"

    optimizer_kwargs = {
        "treatment_col": TREATMENT_COL,
        "ps_col": SCORE_COL,
        "matching_covariates": [SCORE_COL],
        "min_users_per_group": 1,
        "smd_cols": [SCORE_COL],
        "dev_cols_transformations": {SCORE_COL: np.mean},
        "max_iter_per_param": 2,
        "verbose": False,
    }
    unnamed_matched = MatchOptimizer(**optimizer_kwargs).search_best_match(df)
    named_matched = MatchOptimizer(**optimizer_kwargs).search_best_match(named_df)

    pd.testing.assert_frame_equal(named_matched, unnamed_matched, check_names=False)


@pytest.mark.parametrize("replace", [False, True])
def test_zero_caliper_keeps_only_exact_matches(replace):
    df = pd.DataFrame({"w": [1, 1, 0, 0], "score": [0.5, 0.8, 0.5, 0.9]})
    matcher = NearestNeighborMatch(replace=replace, caliper=0)

    matched = matcher.match(df, "w", ["score"])

    assert matched.index.tolist() == [0, 2]
    assert matcher.matched_indexes_.values.tolist() == [[0, 2]]


def test_zero_caliper_rejects_near_match_with_replacement():
    df = pd.DataFrame({"w": [1, 0, 0], "score": [0.5, 0.5 + 1e-9, 0.9]})
    matcher = NearestNeighborMatch(replace=True, caliper=0)

    assert matcher.match(df, "w", ["score"]).empty
    assert matcher.matched_indexes_.empty


@pytest.mark.parametrize("treatment_to_control", [True, False])
@pytest.mark.parametrize(
    "scores",
    [
        np.array([0, 1e-9, 0, 1], dtype=np.float32),
        np.array([2**60 + 1, 2**60, 2**60 + 1, 0], dtype=np.uint64),
    ],
)
def test_zero_caliper_compares_unscaled_scores(scores, treatment_to_control):
    # Scaling rounds the first two scores to the same float.
    w = np.array([1, 0, 0, 0]) if treatment_to_control else np.array([0, 1, 1, 1])
    df = pd.DataFrame({"w": w, "score": scores})
    matcher = NearestNeighborMatch(
        replace=True, caliper=0, ratio=2, treatment_to_control=treatment_to_control
    )

    assert matcher.match(df, "w", ["score"]).index.tolist() == [0, 2]
    assert matcher.matched_indexes_.values.tolist() == [[0, 2]]


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_match_skips_rows_with_missing_scores(dtype):
    df = pd.DataFrame(
        {
            "w": [1, 1, 1, 0, 0, 0],
            "score": [0.2, 0.5, np.nan, 0.21, 0.51, np.nan],
        }
    ).astype({"score": dtype})
    matcher = NearestNeighborMatch(random_state=RANDOM_SEED)

    matched = matcher.match(df, "w", ["score"])

    assert sorted(matched.index) == [0, 1, 3, 4]
    assert sorted(matcher.matched_indexes_.values.tolist()) == [[0, 3], [1, 4]]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize("empty", [False, True])
def test_match_with_no_scores(dtype, empty):
    missing = pd.NA if dtype == "Float64" else np.nan
    df = pd.DataFrame({"w": [1, 0], "score": pd.array([missing, missing], dtype=dtype)})
    if empty:
        df = df.iloc[:0]
    matcher = NearestNeighborMatch(random_state=RANDOM_SEED)

    matched = matcher.match(df, "w", ["score"])

    pd.testing.assert_frame_equal(matched, df.iloc[:0])
    pd.testing.assert_frame_equal(
        matcher.matched_indexes_,
        pd.DataFrame({"from": df.index[:0], "to": df.index[:0]}),
    )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_match_by_group_with_all_missing_scores(dtype):
    df = pd.DataFrame(
        {
            "g": ["a", "a", "b", "b"],
            "w": [1, 0, 1, 0],
            "score": [0.5, 0.5, np.nan, np.nan],
        }
    ).astype({"score": dtype})
    matcher = NearestNeighborMatch(random_state=RANDOM_SEED)

    matched = matcher.match_by_group(df, "w", ["score"], "g")

    pd.testing.assert_frame_equal(matched, df.iloc[:2])
    assert matcher.matched_indexes_.empty


def test_zero_caliper_rejects_missing_scores_with_replacement():
    # Two missing scores are not an exact match.
    df = pd.DataFrame({"w": [1, 0, 0], "score": [np.nan, np.nan, 0.5]})
    matcher = NearestNeighborMatch(replace=True, caliper=0)

    with pytest.raises(ValueError, match="NaN"):
        matcher.match(df, "w", ["score"])


@pytest.mark.parametrize("replace", [False, True])
def test_match_by_group_skips_groups_with_one_arm(replace):
    df = pd.DataFrame(
        {
            "g": ["a", "a", "b", "b", "c", "c"],
            "w": [1, 0, 1, 1, 0, 0],
            "score": [0.5, 0.5, 0.4, 0.6, 0.4, 0.6],
        }
    )
    matcher = NearestNeighborMatch(replace=replace, random_state=RANDOM_SEED)

    matched = matcher.match_by_group(df, "w", ["score"], "g")

    pd.testing.assert_frame_equal(matched, df.loc[[0, 1]])
    # The last group has no treated row, so its match() found no pair.
    assert matcher.matched_indexes_.empty


@pytest.mark.parametrize("replace", [False, True])
def test_match_uses_all_controls_when_fewer_than_ratio(replace):
    df = pd.DataFrame({"w": [1, 0, 0], "score": [0.5, 0.5, 0.6]})
    matcher = NearestNeighborMatch(replace=replace, ratio=3, caliper=5)

    matched = matcher.match(df, "w", ["score"])

    assert sorted(matched.index) == [0, 1, 2]
    pairs = matcher.matched_indexes_.values.tolist()
    assert sorted(pairs) == [[0, 1], [0, 2]]


@pytest.mark.parametrize("replace", [True, False])
def test_nearest_neighbor_match_with_duplicate_index(replace):
    """match() should return only the matched rows when the index has duplicates.

    See uber/causalml#1154.
    """
    treated = pd.DataFrame({"who": ["T0", "T1", "T2"], "w": 1, "p": [0.90, 0.50, 0.10]})
    control = pd.DataFrame(
        {
            "who": ["C0", "C1", "C2", "C3", "C4", "C5"],
            "w": 0,
            "p": [0.89, 0.30, 0.70, 0.51, 0.11, 0.99],
        }
    )

    matched = {}
    for ignore_index in (True, False):
        df = pd.concat([treated, control], ignore_index=ignore_index)
        psm = NearestNeighborMatch(replace=replace, random_state=RANDOM_SEED)
        matched[ignore_index] = sorted(psm.match(df, "w", ["p"])["who"])

    assert matched[False] == matched[True]
    assert matched[False] == ["C0", "C3", "C4", "T0", "T1", "T2"]


@pytest.mark.parametrize(
    "dtype, scores",
    [
        # 100 - 101 wraps to 255 in uint8, and -100 - 100 wraps to 56 in int8.
        ("uint8", [101, 100, 105]),
        ("uint64", [101, 100, 105]),
        ("UInt8", [101, 100, 105]),
        ("int8", [100, 40, -100]),
        ("Int8", [100, 40, -100]),
        ("int64", [101, 100, 105]),
    ],
)
@pytest.mark.parametrize("treatment_to_control", [True, False])
def test_nearest_neighbor_match_with_integer_scores(
    dtype, scores, treatment_to_control
):
    df = pd.DataFrame({"treatment": [1, 0, 0], "score": scores})
    df["score"] = df["score"].astype(dtype)
    if not treatment_to_control:
        df["treatment"] = 1 - df["treatment"]

    matcher = NearestNeighborMatch(
        caliper=1, shuffle=False, treatment_to_control=treatment_to_control
    )
    matched = matcher.match(df, treatment_col="treatment", score_cols=["score"])

    assert matched.index.tolist() == [0, 1]
    assert matched["score"].dtype == df["score"].dtype


@pytest.mark.parametrize("dtype", ["bool", "boolean", "Sparse[bool]"])
@pytest.mark.parametrize("treatment_to_control", [True, False])
@pytest.mark.parametrize(
    "caliper, pairs", [(0, [[0, 3], [1, 2]]), (3, [[0, 3], [1, 2], [4, 5]])]
)
def test_nearest_neighbor_match_with_boolean_scores(
    dtype, treatment_to_control, caliper, pairs
):
    df = pd.DataFrame(
        {
            "treatment": [1, 1, 0, 0, 1, 0],
            "score": pd.Series([True, False, False, True, True, False], dtype=dtype),
        }
    )
    if not treatment_to_control:
        df["treatment"] = 1 - df["treatment"]

    matcher = NearestNeighborMatch(
        caliper=caliper, shuffle=False, treatment_to_control=treatment_to_control
    )
    matched = matcher.match(df, treatment_col="treatment", score_cols=["score"])

    assert matcher.matched_indexes_.values.tolist() == pairs
    expected = [source for source, _ in pairs] + [target for _, target in pairs]
    pd.testing.assert_frame_equal(matched, df.loc[expected])


def test_nearest_neighbor_match_skips_missing_boolean_scores():
    scores = pd.array([True, None, False, None, True], dtype="boolean")
    df = pd.DataFrame({"treatment": [1, 1, 0, 0, 0], "score": scores})

    matcher = NearestNeighborMatch(caliper=0, shuffle=False)
    matched = matcher.match(df, treatment_col="treatment", score_cols=["score"])

    pd.testing.assert_frame_equal(matched, df.loc[[0, 4]])


def test_nearest_neighbor_match_tells_large_integer_scores_apart():
    # The three scores are equal as floats, but only the last control is a match.
    df = pd.DataFrame({"treatment": [1, 0, 0], "score": [2**60 + 1, 2**60, 2**60 + 1]})
    df["score"] = df["score"].astype("uint64")

    matcher = NearestNeighborMatch(caliper=0, shuffle=False)
    matched = matcher.match(df, treatment_col="treatment", score_cols=["score"])

    assert matched.index.tolist() == [0, 2]


@pytest.mark.parametrize("with_counts", [False, True])
def test_create_table_one_reversed_categories(with_counts):
    df = pd.DataFrame(
        {
            "w": pd.Categorical([1, 1, 0, 0, 0], categories=[1, 0], ordered=True),
            "x": [8, 10, 1, 2, 3],
        }
    )
    table = create_table_one(df, "w", ["x"], with_std=False, with_counts=with_counts)
    assert table.loc["x", "Control"] == "2.00"
    assert table.loc["x", "Treatment"] == "9.00"
    if with_counts:
        assert table.loc["n", ["Control", "Treatment"]].tolist() == [3, 2]


def test_match_optimizer_accepts_exact_min_users_per_group():
    optimizer = MatchOptimizer(
        treatment_col=TREATMENT_COL,
        min_users_per_group=2,
        max_deviation=0.1,
        smd_cols=[],
        dev_cols_transformations={"spend": np.median},
        verbose=False,
    )
    optimizer.original_stats = {"spend": 2.0}

    matched = pd.DataFrame(
        {
            TREATMENT_COL: [1, 1, 0, 0],
            "spend": [1.0, 3.0, 1.0, 2.0],
        }
    )
    tableone = pd.DataFrame({"SMD": [0.05]}, index=["spend"])

    optimizer.check_table_one(tableone, matched, [SCORE_COL], 0.95, 0.1)

    assert optimizer.best_score == 0.0
    assert optimizer.best_matched.equals(matched)
    assert optimizer.pass_all
