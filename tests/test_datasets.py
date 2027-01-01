import importlib
import random
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

import causalml.dataset.synthetic as synthetic_module

from causalml.dataset import (
    simulate_nuisance_and_easy_treatment,
    simulate_hidden_confounder,
    simulate_randomized_trial,
)
from causalml.dataset import (
    get_synthetic_preds,
    get_synthetic_summary,
    get_synthetic_auuc,
    make_uplift_classification,
    make_uplift_classification_logistic,
)
from causalml.dataset import get_synthetic_preds_holdout, get_synthetic_summary_holdout
from causalml.dataset import bar_plot_summary_holdout, scatter_plot_summary
from causalml.dataset import distr_plot_single_sim
from causalml.inference.meta import LRSRegressor, XGBTRegressor
from causalml.propensity import ElasticNetPropensityModel

from .const import RANDOM_SEED


def test_import_leaves_warning_filters_alone():
    module = importlib.import_module("causalml.dataset.synthetic")
    with warnings.catch_warnings():
        filters = list(warnings.filters)
        importlib.reload(module)
        assert warnings.filters == filters


@pytest.mark.parametrize(
    "synthetic_data_func",
    [
        simulate_nuisance_and_easy_treatment,
        simulate_hidden_confounder,
        simulate_randomized_trial,
    ],
)
def test_get_synthetic_preds(synthetic_data_func):
    preds_dict = get_synthetic_preds(
        synthetic_data_func=synthetic_data_func,
        n=1000,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    assert (
        preds_dict["S Learner (LR)"].shape[0] == preds_dict["T Learner (XGB)"].shape[0]
    )


@pytest.mark.parametrize("predict", [get_synthetic_preds, get_synthetic_preds_holdout])
@pytest.mark.parametrize("name", ["Actuals", "generated_data"])
def test_synthetic_preds_reject_reserved_estimator_names(predict, name):
    with pytest.raises(ValueError, match=name):
        predict(simulate_randomized_trial, estimators={name: LRSRegressor()})


def test_get_synthetic_summary():
    summary = get_synthetic_summary(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    print(summary)


def test_get_synthetic_preds_holdout():
    preds_train, preds_valid = get_synthetic_preds_holdout(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        n=1000,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    assert (
        preds_train["S Learner (LR)"].shape[0]
        == preds_train["T Learner (XGB)"].shape[0]
    )
    assert (
        preds_valid["S Learner (LR)"].shape[0]
        == preds_valid["T Learner (XGB)"].shape[0]
    )


def test_get_synthetic_summary_holdout():
    summary = get_synthetic_summary_holdout(
        synthetic_data_func=simulate_nuisance_and_easy_treatment
    )

    print(summary)


def test_get_synthetic_auuc():
    preds_dict = get_synthetic_preds(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        n=1000,
        estimators={
            "S Learner (LR)": LRSRegressor(),
            "T Learner (XGB)": XGBTRegressor(),
        },
    )

    auuc_df = get_synthetic_auuc(preds_dict, plot=False)
    print(auuc_df)


def _synthetic_auuc_and_lines(learner, columns):
    outcome_col, treatment_col, treatment_effect_col = columns
    plt.close("all")
    auuc_df = get_synthetic_auuc(
        {
            learner: [0.1, 0.7, 0.3, 0.9],
            "other": [0.4, 0.1, 0.3, 0.2],
            "generated_data": {
                outcome_col: [0, 1, 0, 1],
                treatment_col: [0, 1, 1, 0],
                treatment_effect_col: [0.1, 0.4, 0.2, 0.3],
            },
        },
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        treatment_effect_col=treatment_effect_col,
    )
    lines = {x.get_label(): list(x.get_ydata()) for x in plt.gca().get_lines()}
    plt.close("all")
    return dict(zip(auuc_df["Learner"], auuc_df["cum_gain_auuc"])), lines


@pytest.mark.parametrize(
    "learner, columns",
    [
        ("model", ("outcome", "arm", "effect")),
        ("model", ("y", "w", "effect")),
        # The learner has the same name as a column of the generated data.
        ("effect", ("y", "w", "effect")),
        ("outcome", ("outcome", "arm", "effect")),
        ("arm", ("outcome", "arm", "effect")),
        ("tau", ("y", "w", "tau")),
        ("generated_data['tau']", ("y", "w", "tau")),
    ],
)
def test_get_synthetic_auuc_with_custom_column_names(learner, columns):
    # Custom column names raised an AssertionError or plotted the generated data as
    # learners, and a learner named y, w or tau was left out of the scores.
    expected_auuc, expected_lines = _synthetic_auuc_and_lines(
        "model", ("y", "w", "tau")
    )
    assert set(expected_auuc) == {"model", "other"}
    assert set(expected_lines) == {"model", "other", "Random"}

    auuc, lines = _synthetic_auuc_and_lines(learner, columns)

    expected_auuc[learner] = expected_auuc.pop("model")
    expected_lines[learner] = expected_lines.pop("model")
    assert auuc == expected_auuc
    assert lines == expected_lines


def test_get_synthetic_preds_holdout_uses_given_estimators():
    # The default labels are "<S|T|X|R> Learner (LR|XGB)", so a name outside that
    # set can only appear if the estimators argument is actually used.
    preds_train, preds_valid = get_synthetic_preds_holdout(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        n=500,
        estimators={"My S Learner": LRSRegressor()},
    )

    assert "My S Learner" in preds_train
    assert "My S Learner" in preds_valid
    assert not [k for k in preds_train if "Learner (" in k]
    assert not [k for k in preds_valid if "Learner (" in k]


def test_get_synthetic_preds_holdout_fits_propensity_on_train_only():
    class PropensityRecorder:
        def fit(self, X, treatment, y, p):
            self.X_train, self.w_train = X, treatment
            self.predict_calls = []

        def predict(self, X, p):
            self.predict_calls.append((X, p))
            return np.zeros(len(X))

    recorder = PropensityRecorder()
    get_synthetic_preds_holdout(
        synthetic_data_func=simulate_nuisance_and_easy_treatment,
        n=500,
        estimators={"Recorder": recorder},
    )

    p_model = ElasticNetPropensityModel()
    p_model.fit(recorder.X_train, recorder.w_train)
    assert len(recorder.predict_calls) == 2
    for X, p in recorder.predict_calls:
        np.testing.assert_allclose(p, p_model.predict(X))


def test_make_uplift_classification_logistic_is_reproducible():
    # The uplift feature associations used to be drawn from Python's random module,
    # which random_seed does not seed, so the same seed gave different datasets.
    random.seed(1)
    df1, x_names1 = make_uplift_classification_logistic(n_samples=200, random_seed=42)
    random.seed(2)
    df2, x_names2 = make_uplift_classification_logistic(n_samples=200, random_seed=42)

    assert x_names1 == x_names2
    pd.testing.assert_frame_equal(df1, df2)


def test_make_uplift_classification_logistic_with_fewer_associations_than_features():
    # Informative feature i uses association i, falling back to a random one when the
    # list is shorter. That fallback called np.asscalar, which numpy 1.23 removed.
    df, x_names = make_uplift_classification_logistic(
        n_samples=100, feature_association_list=["linear"]
    )

    assert len(df) == 400
    assert set(x_names) <= set(df.columns)


def test_make_uplift_classification_logistic_mixes_uplift_features_of_the_treatment():
    df, x_names = make_uplift_classification_logistic(
        n_samples=100,
        n_uplift_dict={"treatment1": 1, "treatment2": 1, "treatment3": 1},
        n_mix_informative_uplift_dict={"treatment1": 1, "treatment2": 1},
    )
    informative = df[[x for x in x_names if x.endswith("_informative")]]
    uplift = df[[x for x in x_names if x.endswith("_uplift")]]
    mix = df[[x for x in x_names if x.endswith("_mix")]]
    assert mix.shape[1] == 2

    # The mix is exact, so regressing it on its sources recovers the weights.
    sources = np.column_stack([informative, uplift])
    weights = np.linalg.lstsq(sources, mix, rcond=None)[0][informative.shape[1] :]
    # One row per treatment's uplift feature, one column per mix feature.
    np.testing.assert_array_equal(
        np.abs(weights) > 1e-8, [[True, False], [False, True], [False, False]]
    )


def test_make_uplift_classification_logistic_rejects_mix_without_uplift_features():
    with pytest.raises(ValueError, match="'treatment2'.*n_uplift_dict"):
        make_uplift_classification_logistic(
            n_samples=100,
            n_uplift_dict={"treatment1": 1},
            n_mix_informative_uplift_dict={"treatment2": 1},
            delta_uplift_dict={"treatment1": 0.02},
        )


def test_make_uplift_classification_logistic_true_effects_in_every_group():
    # Each effect was added on top of the effect of the treatment a row had been
    # assigned to, so a row's true effects depended on its own assignment.
    df, _ = make_uplift_classification_logistic(
        n_samples=100,
        n_uplift_dict={"treatment1": 1, "treatment2": 1},
        n_mix_informative_uplift_dict={},
        delta_uplift_dict={"treatment1": 0.1, "treatment2": -0.05},
    )
    control = df["control_conversion_prob_linear"]

    # The effect on the log-odds is linear in the treatment's own uplift feature.
    for treatment, uplift_feature in [
        ("treatment1", "x11_uplift_transformed"),
        ("treatment2", "x12_uplift_transformed"),
    ]:
        effect = df[f"{treatment}_conversion_prob_linear"] - control
        assert np.corrcoef(effect, df[uplift_feature])[0, 1] == pytest.approx(1)

    # treatment3 has no delta, so it has no effect on any row.
    assert (df["treatment3_true_effect"] == 0).all()

    # The outcome is still drawn from the probability under the assigned treatment.
    for group, rows in df.groupby("treatment_group_key"):
        np.testing.assert_allclose(
            rows["conversion_prob"], rows[f"{group}_conversion_prob"]
        )


@pytest.fixture
def synthetic_summary():
    yield pd.DataFrame(
        {
            "Abs % Error of ATE": [0.0, 0.1, 0.2],
            "MSE": [0.0, 0.3, 0.4],
            "KL Divergence": [0.0, 0.5, 0.6],
        },
        index=["Actuals", "S Learner (LR)", "T Learner (LR)"],
    )
    plt.close("all")


def test_scatter_plot_summary_labels_every_learner(synthetic_summary):
    # xs[i] looked up the label i, which raises a KeyError on pandas 3.
    scatter_plot_summary(synthetic_summary, k=1)

    labels = [text.get_text() for text in plt.gca().texts]
    assert labels == list(synthetic_summary.index)


def test_scatter_plot_summary_preserves_numpy_random_state(synthetic_summary):
    # The label offsets came from the global generator, so plotting changed the
    # caller's next draws and the labels moved between calls.
    summary = pd.concat([synthetic_summary] * 6)
    original_state = np.random.get_state()
    positions = []
    try:
        for seed in range(2):
            np.random.seed(seed)
            state = np.random.get_state()
            scatter_plot_summary(summary, k=1)
            np.testing.assert_equal(np.random.get_state(), state)
            positions.append([text.get_position() for text in plt.gca().texts])
    finally:
        np.random.set_state(original_state)
    assert positions[0] == positions[1]


def test_bar_plot_summary_holdout_matches_learners_by_label():
    # Validation values were paired with the training learners by position.
    metrics = ["Abs % Error of ATE", "MSE", "KL Divergence"]
    index = ["Actuals", "B", "A", "C"]
    train = pd.DataFrame({m: [0, 1, 3, 2] for m in metrics}, index=index)
    validation = pd.DataFrame({m: [0, 10, 30, 20] for m in metrics}, index=index)
    validation = validation.loc[["A", "C", "Actuals", "B"]]
    train_before, validation_before = train.copy(), validation.copy()

    plt.close("all")
    bar_plot_summary_holdout(train, validation, k=1, drop_learners=["C"])
    axes = [plt.figure(num).axes[0] for num in plt.get_fignums()]
    plt.close("all")

    assert len(axes) == 3
    for ax in axes:
        assert [text.get_text() for text in ax.get_xticklabels()] == ["B", "A"]
        heights = [[bar.get_height() for bar in bars] for bars in ax.containers]
        assert heights == [[1, 3], [10, 30]]
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(validation, validation_before)


def test_bar_plot_summary_holdout_rejects_different_learners(synthetic_summary):
    validation = synthetic_summary.rename({"T Learner (LR)": "X Learner (LR)"})

    with pytest.raises(ValueError, match="same learners"):
        bar_plot_summary_holdout(synthetic_summary, validation, k=1)


def test_bar_plot_summary_holdout_preserves_aligned_duplicates(synthetic_summary):
    train = synthetic_summary.iloc[[0, 1, 1, 2]].copy()
    train["MSE"] = [0, 1, 2, 3]
    validation = train.copy()
    validation["MSE"] = [0, 10, 20, 30]

    plt.close("all")
    bar_plot_summary_holdout(
        train, validation, k=1, drop_cols=["Abs % Error of ATE", "KL Divergence"]
    )
    heights = [bar.get_height() for bar in plt.gca().containers[1]]
    plt.close("all")
    assert heights == [10, 20, 30]


@pytest.mark.parametrize("order", [[0, 1, 2], [0, 1, 2, 1]])
def test_holdout_rejects_ambiguous_duplicates(synthetic_summary, order):
    train = synthetic_summary.iloc[[0, 1, 1, 2]]
    validation = synthetic_summary.iloc[order]
    with pytest.raises(ValueError, match="unique learner names"):
        bar_plot_summary_holdout(train, validation, k=1)


def test_bar_plot_summary_holdout_skips_dropped_metrics(synthetic_summary):
    # drop_cols was applied to the train and validation columns, so naming a
    # metric raised a KeyError.
    plt.close("all")
    bar_plot_summary_holdout(
        synthetic_summary, synthetic_summary, k=1, drop_cols=["KL Divergence"]
    )

    titles = [plt.figure(num).axes[0].get_title() for num in plt.get_fignums()]
    assert len(titles) == 2
    assert not any("KL Divergence" in title for title in titles)


@pytest.mark.parametrize("n_learners", [9, 10, 30])
@pytest.mark.parametrize(
    "kwargs, getter",
    [
        ({"kind": "kde"}, "get_color"),
        ({"kind": "hist"}, "get_edgecolor"),
        ({"kind": "hist", "histtype": "stepfilled"}, "get_facecolor"),
    ],
)
def test_distr_plot_single_sim_colors_every_entry(kwargs, getter, n_learners):
    # Only the first ten entries had a color, so a later one raised an IndexError,
    # even when drop_learners left just a few to plot.
    x = np.linspace(0, 1, 30)
    learners = [f"M{i}" for i in range(n_learners)]
    preds = {"generated_data": {}, "Actuals": x}
    preds.update({learner: x + 0.01 * i for i, learner in enumerate(learners)})

    def plot(drop_learners):
        distr_plot_single_sim(preds, drop_learners=drop_learners, **kwargs)
        handles, labels = plt.gca().get_legend_handles_labels()
        plt.close("all")
        return {k: to_hex(getattr(h, getter)()) for k, h in zip(labels, handles)}

    colors = plot(drop_learners=[])
    assert list(colors) == ["Actuals"] + learners
    assert len(set(colors.values())) == len(colors)
    first_ten = "black red blue green cyan brown grey pink orange yellow".split()
    assert list(colors.values())[:10] == [to_hex(color) for color in first_ten]

    # Dropping learners does not recolor the others.
    for learner in learners[:5]:
        del colors[learner]
    assert plot(drop_learners=learners[:5]) == colors


@pytest.mark.parametrize("bins", [1, 5, np.int8(127), np.uint8(255)])
def test_distr_plot_single_sim_draws_the_requested_bins(bins):
    # bins was used as the number of bin edges, so one bin too few was drawn.
    preds = {"generated_data": {}, "Actuals": np.arange(30), "M": np.arange(10, 60)}
    distr_plot_single_sim(preds, kind="hist", bins=bins, histtype="bar")
    ax = plt.gca()
    plt.close("all")

    edges = np.linspace(*ax.get_xlim(), int(bins) + 1)
    assert len(ax.containers) == 2
    for bars in ax.containers:
        np.testing.assert_allclose([bar.get_x() for bar in bars], edges[:-1])
        np.testing.assert_allclose([bar.get_width() for bar in bars], np.diff(edges))


@pytest.mark.parametrize(
    "bins, error", [(0, ValueError), (-1, ValueError), (2.5, TypeError)]
)
def test_distr_plot_single_sim_rejects_invalid_bins(bins, error):
    preds = {"generated_data": {}, "Actuals": np.arange(30)}
    with pytest.raises(error):
        distr_plot_single_sim(preds, kind="hist", bins=bins, histtype="bar")
    assert not plt.get_fignums()


def _single_uplift(direction, delta, positive_class_proportion):
    return _uplift({direction: delta}, positive_class_proportion)


def _uplift(deltas, positive_class_proportion):
    counts = {"increase": 0, "decrease": 0, **dict.fromkeys(deltas, 2)}
    deltas = {"increase": 0.0, "decrease": 0.0, **deltas}
    df, _ = make_uplift_classification(
        n_samples=50000,
        treatment_name=["control", "treatment1"],
        n_uplift_increase_dict={"treatment1": counts["increase"]},
        n_uplift_decrease_dict={"treatment1": counts["decrease"]},
        delta_uplift_increase_dict={"treatment1": deltas["increase"]},
        delta_uplift_decrease_dict={"treatment1": deltas["decrease"]},
        n_uplift_increase_mix_informative_dict={"treatment1": 0},
        n_uplift_decrease_mix_informative_dict={"treatment1": 0},
        positive_class_proportion=positive_class_proportion,
        random_seed=RANDOM_SEED,
    )
    return df.loc[df["treatment_group_key"] == "treatment1", "treatment_effect"].mean()


@pytest.mark.parametrize("positive_class_proportion", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("direction, sign", [("increase", 1), ("decrease", -1)])
def test_make_uplift_classification_effect_size(
    direction, sign, positive_class_proportion
):
    effect = _single_uplift(direction, 0.05, positive_class_proportion)
    assert effect == pytest.approx(sign * 0.05, abs=0.01)


def test_make_uplift_classification_accepts_negative_decrease_delta():
    effect = _single_uplift("decrease", -0.05, 0.5)

    assert effect == pytest.approx(-0.05, abs=0.01)


@pytest.mark.parametrize("delta", [0.2, -0.2])
def test_make_uplift_classification_rejects_decrease_above_base_rate(delta):
    with pytest.raises(ValueError, match="positive_class_proportion"):
        _single_uplift("decrease", delta, 0.1)


@pytest.mark.parametrize(
    "positive_class_proportion, increase, decrease",
    [
        (0.1, 0.2, 0.05),
        (0.1, 0.1, 0.1),
        (0.2, 0.3, 0.1),
        (0.5, 0.1, 0.1),
        (0.9, 0.05, 0.3),
    ],
)
def test_make_uplift_classification_increase_and_decrease_in_one_arm(
    positive_class_proportion, increase, decrease
):
    # The decrease was scaled by the control group's positive share, and labels
    # raised twice kept their 1, so the two deltas did not add up.
    effect = _uplift(
        {"increase": increase, "decrease": decrease}, positive_class_proportion
    )

    assert effect == pytest.approx(increase - decrease, abs=0.01)


@pytest.mark.parametrize(
    "direction, positive_class_proportion", [("increase", 1.0), ("decrease", 0.0)]
)
def test_make_uplift_classification_zero_delta_without_labels_to_change(
    direction, positive_class_proportion
):
    # Dividing the zero delta by the empty share raised ZeroDivisionError.
    effect = _single_uplift(direction, 0.0, positive_class_proportion)

    assert effect == pytest.approx(0.0, abs=0.01)


def test_make_uplift_classification_increase_up_to_the_negative_share():
    effect = _single_uplift("increase", 0.1, 0.9)

    assert effect == pytest.approx(0.1, abs=0.01)


@pytest.mark.parametrize(
    "delta, positive_class_proportion", [(0.2, 0.9), (0.6, 0.5), (0.1, 1.0)]
)
def test_make_uplift_classification_rejects_increase_above_negative_share(
    delta, positive_class_proportion
):
    with pytest.raises(ValueError, match="1 - positive_class_proportion"):
        _single_uplift("increase", delta, positive_class_proportion)


@pytest.mark.parametrize(
    "generate", [make_uplift_classification, make_uplift_classification_logistic]
)
def test_uplift_preserves_numpy_random_state(generate):
    state = np.random.get_state()
    try:
        np.random.seed(17)
        expected = np.random.RandomState(17).random_sample(5)
        generate(n_samples=100, random_seed=42)
        np.testing.assert_array_equal(np.random.random_sample(5), expected)
    finally:
        np.random.set_state(state)


def _small_synthetic_data(n):
    rng = np.random.RandomState(42)

    X = rng.normal(size=(n, 3))
    treatment = np.tile([0, 1], n // 2)
    y = X[:, 0] + treatment + rng.normal(size=n)
    tau = np.ones(n)
    b = X[:, 0]
    e = np.full(n, 0.5)

    return y, X, treatment, tau, b, e


class _FixedPropensityModel:
    def fit_predict(self, X, treatment):
        return np.full(len(treatment), 0.5)

    def predict(self, X):
        return np.full(len(X), 0.5)


class _BrokenFitPredictEstimator:
    def fit_predict(self, X, treatment, y, p=None):
        if p is not None:
            raise TypeError("internal TypeError in fit_predict")

        return np.zeros(len(y))


class _BrokenFitEstimator:
    def fit(self, X, treatment, y, p=None):
        if p is not None:
            raise TypeError("internal TypeError in fit")

        return self

    def predict(self, X, p=None):
        return np.zeros((len(X), 1))


class _BrokenPredictEstimator:
    def fit(self, X, treatment, y, p=None):
        return self

    def predict(self, X, p=None):
        if p is not None:
            raise TypeError("internal TypeError in predict")

        return np.zeros((len(X), 1))


class _NoPropensityEstimator:
    def fit(self, X, treatment, y):
        return self

    def predict(self, X):
        return np.zeros((len(X), 1))


class _NoPropensityFitPredictEstimator:
    def fit_predict(self, X, treatment, y):
        return np.zeros(len(y))


def test_get_synthetic_preds_propagates_internal_typeerror(monkeypatch):
    monkeypatch.setattr(
        synthetic_module,
        "ElasticNetPropensityModel",
        _FixedPropensityModel,
    )

    with pytest.raises(
        TypeError,
        match="internal TypeError in fit_predict",
    ):
        synthetic_module.get_synthetic_preds(
            _small_synthetic_data,
            n=40,
            estimators={"Broken": _BrokenFitPredictEstimator()},
        )


def test_get_synthetic_preds_holdout_propagates_fit_typeerror(monkeypatch):
    monkeypatch.setattr(
        synthetic_module,
        "ElasticNetPropensityModel",
        _FixedPropensityModel,
    )

    with pytest.raises(
        TypeError,
        match="internal TypeError in fit",
    ):
        synthetic_module.get_synthetic_preds_holdout(
            _small_synthetic_data,
            n=40,
            estimators={"Broken": _BrokenFitEstimator()},
        )


def test_get_synthetic_preds_holdout_propagates_predict_typeerror(monkeypatch):
    monkeypatch.setattr(
        synthetic_module,
        "ElasticNetPropensityModel",
        _FixedPropensityModel,
    )

    with pytest.raises(
        TypeError,
        match="internal TypeError in predict",
    ):
        synthetic_module.get_synthetic_preds_holdout(
            _small_synthetic_data,
            n=40,
            estimators={"Broken": _BrokenPredictEstimator()},
        )


def test_get_synthetic_preds_supports_estimators_without_p(monkeypatch):
    monkeypatch.setattr(
        synthetic_module,
        "ElasticNetPropensityModel",
        _FixedPropensityModel,
    )

    result = synthetic_module.get_synthetic_preds(
        _small_synthetic_data,
        n=40,
        estimators={"NoPropensity": _NoPropensityFitPredictEstimator()},
    )

    assert "NoPropensity" in result
    assert result["NoPropensity"].shape == (40,)
