from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from numpy import isclose
from causalml.metrics.classification import classification_metrics, logloss
from causalml.metrics.regression import ape, gini, mape, regression_metrics, rmse, smape
from causalml.metrics.visualize import qini_score


def test_qini_score():
    test_df = pd.DataFrame(
        {"y": [0, 0, 0, 0, 1, 0, 0, 1, 1, 1], "w": [0] * 5 + [1] * 5}
    )

    good_uplift = [_ / 10 for _ in range(0, 5)]
    bad_uplift = [1] + [0] * 9
    test_df["learner_1"] = good_uplift * 2
    # learner_2 is a bad model because it gives zero for almost all rows of data
    test_df["learner_2"] = bad_uplift

    # get qini score for 2 models in the single calling of qini_score
    full_result = qini_score(test_df)

    # get qini score for learner_1 separately
    learner_1_result = qini_score(test_df[["y", "w", "learner_1"]])

    # get qini score for learner_2 separately
    learner_2_result = qini_score(test_df[["y", "w", "learner_2"]])

    # for each learner, its qini score should stay same no matter calling with another model or calling separately
    assert isclose(full_result["learner_1"], learner_1_result["learner_1"])
    assert isclose(full_result["learner_2"], learner_2_result["learner_2"])


@pytest.mark.parametrize("label", [0, 1])
def test_logloss_single_binary_class(label):
    p = np.array([0.2, 0.6])
    expected = -np.log(p if label else 1 - p).mean()
    y = np.full(2, label)
    assert logloss(y, p) == pytest.approx(expected)
    assert logloss(y, np.column_stack((1 - p, p))) == pytest.approx(expected)


@pytest.mark.parametrize("label", [0, 1])
def test_logloss_single_binary_class_accepts_single_columns(label):
    y = np.full(2, label)
    p = np.array([0.2, 0.6])
    expected = logloss(y, p)
    assert logloss(y[:, None], p) == pytest.approx(expected)
    assert logloss(y, p[:, None]) == pytest.approx(expected)
    assert logloss(y[:, None], np.column_stack((1 - p, p))) == pytest.approx(expected)


def test_logloss_does_not_force_binary_labels_for_multiclass_predictions():
    y = np.array([0, 1])
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.7, 0.2]])
    with patch("causalml.metrics.classification.log_loss") as loss:
        logloss(y, p)
    assert "labels" not in loss.call_args.kwargs


def test_logloss_does_not_modify_prediction():
    y = np.array([0, 1, 0, 1, 1])
    p = np.array([0.0, 1.0, 0.2, 0.8, 0.9])
    p_before = p.copy()

    logloss(y, p)

    # logloss clips p into (0, 1) and must do so on a copy, not on the caller's array
    assert np.array_equal(p, p_before)


def test_logloss_clips_degenerate_predictions():
    y = np.array([0, 1])
    p = np.array([0.0, 1.0])

    assert np.isfinite(logloss(y, p))


@pytest.mark.parametrize("metric", [mape, smape])
def test_percentage_errors_pair_column_predictions_by_row(metric):
    y = np.array([1.0, 1.0, 4.0])
    perfect = y[:, None]
    constant = np.ones_like(perfect)

    assert metric(y, perfect) == 0.0
    assert metric(y, constant) == metric(y, constant[:, 0]) > 0.0
    assert metric(perfect, y) == 0.0


@pytest.mark.parametrize("metric", [mape, smape])
@pytest.mark.parametrize("shape", [(2,), (1, 3), (3, 2)])
def test_percentage_errors_reject_incompatible_shapes(metric, shape):
    with pytest.raises(ValueError, match="shape"):
        metric(np.ones(3), np.ones(shape))


def test_mape_raises_when_every_target_is_zero():
    y = np.zeros(100)
    p = np.zeros(100)

    with pytest.raises(ValueError):
        mape(y, p)


def test_mape_ignores_zero_targets_but_keeps_the_rest():
    y = np.array([0.0, 2.0, 0.0, 8.0])
    p = np.array([0.0, 1.8, 0.5, 7.0])

    # Only the two non-zero targets contribute: |1 - 1.8/2| and |1 - 7/8|.
    assert isclose(mape(y, p), 0.1125)


@pytest.mark.parametrize("y", [[1.0, np.nan], [0.0, np.nan], [np.nan, np.nan]])
def test_mape_returns_nan_for_missing_targets(y):
    assert np.isnan(mape(np.array(y), np.array([1.0, 5.0])))


def test_mape_keeps_minimum_signed_target():
    y = np.array([-128, 1], dtype=np.int8)
    p = np.array([0, 1], dtype=np.int8)
    assert isclose(mape(y, p), 0.5)


@pytest.mark.parametrize(
    "target, prediction, expected", [(0, 1, 2.0), (200, 56, 1.125)]
)
def test_smape_unsigned_inputs(target, prediction, expected):
    y = np.array([target], dtype=np.uint8)
    p = np.array([prediction], dtype=np.uint8)
    assert isclose(smape(y, p), expected)


def test_smape_is_zero_when_target_and_prediction_are_both_zero():
    y = np.zeros(100)
    p = np.zeros(100)

    # A zero prediction for a zero target is exact, not undefined.
    assert smape(y, p) == 0.0


def test_smape_does_not_nan_on_a_single_zero_pair():
    y = np.array([0.0, 2.0, 0.0, 8.0])
    p = np.array([0.0, 1.8, 0.5, 7.0])

    result = smape(y, p)
    assert not np.isnan(result)
    assert isclose(result, 0.5596491228070176)


@pytest.mark.parametrize("target, prediction", [(np.nan, 2.0), (2.0, np.nan)])
def test_smape_propagates_nan(target, prediction):
    y = np.array([1.0, target])
    p = np.array([1.0, prediction])

    assert np.isnan(smape(y, p))


def test_smape_unchanged_for_non_degenerate_input():
    y = np.array([1.0, 2.0, 4.0, 8.0])
    p = np.array([1.1, 1.8, 4.4, 7.0])

    assert isclose(smape(y, p), 0.1072681704260651)


@pytest.mark.parametrize(
    "y_shape, p_shape", [((4,), (4, 1)), ((4, 1), (4,)), ((2, 2), (2, 2))]
)
def test_rmse_accepts_compatible_shapes(y_shape, p_shape):
    y = np.array([1.0, 2.0, 4.0, 5.0]).reshape(y_shape)
    p = np.array([1.0, 2.0, 4.0, 1.0]).reshape(p_shape)
    assert isclose(rmse(y, p), 2.0)


@pytest.mark.parametrize("shape", [(2,), (1, 3), (3, 2)])
def test_rmse_rejects_incompatible_shapes(shape):
    with pytest.raises(ValueError):
        rmse(np.ones(3), np.ones(shape))


@pytest.mark.parametrize("w", [None, np.array([0, 1, 0, 1])])
def test_regression_metrics_accept_single_columns(w, caplog):
    y = np.array([1.0, 2.0, 4.0, 5.0])
    p = np.array([1.0, 2.0, 4.0, 1.0])

    logs = []
    with caplog.at_level("INFO", logger="causalml"):
        for args in [(y, p), (y, p[:, None]), (y[:, None], p)]:
            caplog.clear()
            regression_metrics(*args, w)
            logs.append(caplog.messages)
    assert logs[0]
    assert logs[1] == logs[2] == logs[0]


@pytest.mark.parametrize("metrics", [regression_metrics, classification_metrics])
@pytest.mark.parametrize("group, name", [(0, "Control"), (1, "Treatment")])
def test_metrics_skip_a_group_without_rows(metrics, group, name, caplog):
    y = np.array([0.0, 1.0, 1.0, 0.0])
    p = np.array([0.2, 0.7, 0.4, 0.1])
    with caplog.at_level("INFO", logger="causalml"):
        metrics(y, p, np.full(4, group))
        grouped = caplog.messages
        caplog.clear()
        metrics(y, p)
        overall = caplog.messages
    assert all(f"({name})" in message for message in grouped)
    assert [message.split()[-1] for message in grouped] == [
        message.split()[-1] for message in overall
    ]


def test_gini_tied_predictions_do_not_depend_on_row_order():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.full(4, 0.5)

    # a constant prediction has no ranking power, whatever the row order
    assert isclose(gini(y, p), 0.0)
    assert isclose(gini(y[::-1], p), 0.0)


def test_gini_perfect_and_untied_predictions_unchanged():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert isclose(gini(y, y), 1.0)

    rng = np.random.default_rng(1)
    y = rng.normal(size=500)
    p = y + rng.normal(size=500)
    assert isclose(gini(y, p), 0.6518378939231072)


@pytest.mark.parametrize("offset", [0, -2, 10**15, 2**52])
def test_gini_is_invariant_to_target_offset(offset):
    y = np.array([1.0, 2.0, 3.0]) + offset
    assert gini(y, [1, 2, 3]) == pytest.approx(1.0)
    assert gini(y, [3, 2, 1]) == pytest.approx(-1.0)
    assert gini(y, [1, 3, 2]) == pytest.approx(0.5)
    assert gini(y, [1, 1, 1]) == pytest.approx(0.0)


def test_gini_with_ties_matches_pairwise_ranking():
    y = 2**52 + np.array([1.0, 2.0, 3.0, 2.0])
    p = np.array([1, 1, 2, 0])
    # Each pair contributes its target difference with the sign of the
    # predicted ordering. A tie in the predictions contributes zero.
    i, j = np.triu_indices(len(y), k=1)
    delta = y[i] - y[j]
    expected = np.sum(delta * np.sign(p[i] - p[j])) / np.sum(np.abs(delta))
    assert gini(y, p) == pytest.approx(expected)
    assert gini(y[::-1], p[::-1]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "y, p",
    [
        ([1, 2, 3], [np.nan, 2, 3]),
        ([1, 2, 3], [None, 2, 3]),
        ([1, 2, 3], [np.nan, np.nan, np.nan]),
        ([1, 1, 1], [1, np.nan, 3]),
        ([1, np.nan, 3], [1, 2, 3]),
    ],
)
def test_gini_returns_nan_for_missing_values(y, p):
    assert np.isnan(gini(np.array(y), np.array(p)))


def test_gini_constant_target_scores_zero():
    # a constant target has nothing to rank; it must not read as a
    # perfect score (or NaN when the constant is zero)
    p = np.array([0.1, 0.9, 0.3, 0.7])
    assert isclose(gini(np.ones(4), p), 0.0)
    assert isclose(gini(np.zeros(4), p), 0.0)
    assert isclose(gini(np.full(4, -2.0), p), 0.0)


@pytest.mark.parametrize(
    "y_shape, p_shape", [((3,), (3, 1)), ((3, 1), (3,)), ((3, 1), (3, 1))]
)
def test_gini_accepts_single_columns(y_shape, p_shape):
    y = np.array([1, 2, 3]).reshape(y_shape)
    p = np.array([1, 3, 2]).reshape(p_shape)
    assert isclose(gini(y, p), 0.5)


def test_gini_rejects_multiple_columns_and_mismatched_lengths():
    with pytest.raises(ValueError):
        gini(np.ones((3, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError):
        gini(np.ones(3), np.ones((2, 1)))


def test_gini_ranks_boolean_predictions():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8]) > 0.5
    assert isclose(gini(y, p), 1.0)
    assert isclose(gini(y, ~p), -1.0)
    # one of the three rows tied at True has a zero target
    assert isclose(gini(y, np.array([True, True, False, True])), 0.5)
    assert isclose(gini(y, np.ones(4, dtype=bool)), 0.0)
    assert isclose(gini(y, np.zeros(4, dtype=bool)), 0.0)


@pytest.mark.parametrize(
    "p",
    [
        np.array([0, 1], dtype=np.uint8),
        np.array([-128, 0], dtype=np.int8),
        np.array([2**63, 2**63 + 1], dtype=np.uint64),
    ],
)
def test_gini_ranks_integer_predictions(p):
    y = np.array([0, 1])
    assert isclose(gini(y, p), 1.0)
    assert isclose(gini(y, p[::-1]), -1.0)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_ape_signed_minimum(dtype):
    target = dtype(np.iinfo(dtype).min)
    assert ape(target, int(target) // 2) == pytest.approx(0.5)
