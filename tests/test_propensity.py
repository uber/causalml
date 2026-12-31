import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from causalml.propensity import (
    _fit_calibrator,
    compute_propensity_score,
    ElasticNetPropensityModel,
    GradientBoostedPropensityModel,
    LogisticRegressionPropensityModel,
)
from causalml.metrics import roc_auc_score


from .const import RANDOM_SEED


def test_logistic_regression_propensity_model(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    pm = LogisticRegressionPropensityModel(random_state=RANDOM_SEED)
    ps = pm.fit_predict(X, treatment)

    assert roc_auc_score(treatment, ps) > 0.5


def test_logistic_regression_propensity_model_model_kwargs(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    pm = LogisticRegressionPropensityModel(random_state=123)

    assert pm.model.random_state == 123


def test_logistic_regression_propensity_model_cs_grid():
    # The cross-validated C grid should span both strong (C < 1) and weak
    # (C > 1) regularization so that LogisticRegressionCV can actually tune
    # the penalty. A grid confined to C >= 1 can never pick strong
    # regularization.
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(200, 5))
    w = (X[:, 0] + rng.normal(size=200) > 0).astype(int)

    pm = ElasticNetPropensityModel(calibrate=False, random_state=RANDOM_SEED)
    pm.fit(X, w)

    grid = pm.model.Cs_
    assert grid.min() < 1 < grid.max()


def test_elasticnet_propensity_model(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    pm = ElasticNetPropensityModel(random_state=RANDOM_SEED)
    ps = pm.fit_predict(X, treatment)

    assert roc_auc_score(treatment, ps) > 0.5


def test_gradientboosted_propensity_model(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    pm = GradientBoostedPropensityModel(random_state=RANDOM_SEED)
    ps = pm.fit_predict(X, treatment)

    assert roc_auc_score(treatment, ps) > 0.5


def test_gradientboosted_propensity_model_earlystopping(generate_regression_data):
    y, X, treatment, tau, b, e = generate_regression_data()

    pm = GradientBoostedPropensityModel(random_state=RANDOM_SEED, early_stop=True)
    assert pm.model.get_params()["early_stopping_rounds"] == 10
    ps = pm.fit_predict(X, treatment)

    assert roc_auc_score(treatment, ps) > 0.5


def test_gradientboosted_propensity_model_earlystopping_custom_rounds(
    generate_regression_data,
):
    y, X, treatment, tau, b, e = generate_regression_data()

    pm = GradientBoostedPropensityModel(
        random_state=RANDOM_SEED, early_stop=True, early_stopping_rounds=3
    )
    pm.fit(X, treatment)

    assert pm.model.get_params()["early_stopping_rounds"] == 3


def test_gradientboosted_propensity_model_earlystopping_custom_rounds_affect_fit():
    treatment = np.tile([0, 1], 100)
    _, validation_rows = train_test_split(
        np.arange(treatment.size),
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=treatment,
    )
    # Reverse the signal in validation so its loss rises as training proceeds.
    X = treatment.reshape(-1, 1).copy()
    X[validation_rows] = 1 - X[validation_rows]

    kwargs = dict(random_state=RANDOM_SEED, early_stop=True, n_estimators=20)
    pm_default = GradientBoostedPropensityModel(**kwargs)
    pm_custom = GradientBoostedPropensityModel(early_stopping_rounds=1, **kwargs)
    pm_default.fit(X, treatment)
    pm_custom.fit(X, treatment)

    assert (
        pm_custom.model.get_booster().num_boosted_rounds()
        < pm_default.model.get_booster().num_boosted_rounds()
    )


def test_propensity_models_imbalanced_1027():
    # scikit-learn 1.10 made `C_` a float; before, an array of shape (n_classes,).
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(400, 25))
    logit = 0.3 * X[:, 0] + rng.normal(size=400)
    treatment = (logit > np.quantile(logit, 0.90)).astype(int)

    pm_lr = LogisticRegressionPropensityModel(random_state=RANDOM_SEED)
    pm_lr.fit_predict(X, treatment)
    assert np.ravel(pm_lr.model.C_)[0] > 1e-4

    pm_en = ElasticNetPropensityModel(random_state=RANDOM_SEED)
    pm_en.fit_predict(X, treatment)
    assert np.ravel(pm_en.model.C_)[0] > 1e-4


def test_gradientboosted_propensity_model_earlystopping_is_reproducible():
    # The early-stopping validation split used to ignore random_state, so the
    # same seed could return different propensity scores on every fit.
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(1000, 10))
    treatment = (0.8 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=1000) > 0).astype(int)

    runs = []
    for _ in range(3):
        pm = GradientBoostedPropensityModel(random_state=RANDOM_SEED, early_stop=True)
        runs.append(pm.fit_predict(X, treatment))

    for other in runs[1:]:
        np.testing.assert_array_equal(runs[0], other)


def test_gradientboosted_propensity_model_earlystopping_keeps_both_arms():
    # Stratifying on treatment keeps treated units in the validation split even
    # when treatment is rare, so the early-stopping metric stays meaningful.
    from unittest import mock

    from causalml import propensity

    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(200, 5))
    treatment = np.zeros(200, dtype=int)
    treatment[:20] = 1

    real_split = propensity.train_test_split
    with mock.patch.object(propensity, "train_test_split", wraps=real_split) as split:
        pm = GradientBoostedPropensityModel(random_state=RANDOM_SEED, early_stop=True)
        pm.fit(X, treatment)

    kwargs = split.call_args.kwargs
    assert kwargs["random_state"] == RANDOM_SEED
    np.testing.assert_array_equal(kwargs["stratify"], treatment)


def test_compute_propensity_score_clips_a_user_supplied_model():
    """clip_bounds has to hold for any model, not only the built-in ones.

    ``PropensityModel.predict`` clips, but a plain scikit-learn classifier does
    not, and a score of exactly 0 or 1 divides by zero in the DR-learner and in
    TMLE, and fails ``check_p_conditions``.
    """
    from sklearn.linear_model import LogisticRegression

    from causalml.propensity import compute_propensity_score

    rng = np.random.RandomState(RANDOM_SEED)
    n = 400
    X = rng.normal(size=(n, 3))
    # perfectly separable, so an unregularised classifier saturates at 0 and 1
    treatment = (X[:, 0] > 0).astype(int)

    clip_bounds = (1e-3, 1 - 1e-3)
    p, _ = compute_propensity_score(
        X=X,
        treatment=treatment,
        p_model=LogisticRegression(C=1e9, max_iter=1000),
        clip_bounds=clip_bounds,
    )

    assert p.min() >= clip_bounds[0]
    assert p.max() <= clip_bounds[1]


def test_compute_propensity_score_honors_custom_clip_bounds():
    from causalml.propensity import compute_propensity_score

    rng = np.random.RandomState(RANDOM_SEED)
    n = 400
    X = rng.normal(size=(n, 3))
    treatment = (X[:, 0] > 0).astype(int)

    clip_bounds = (0.2, 0.8)
    p, _ = compute_propensity_score(X=X, treatment=treatment, clip_bounds=clip_bounds)

    assert p.min() >= clip_bounds[0]
    assert p.max() <= clip_bounds[1]


def test_propensity_model_clone():
    for m in (
        ElasticNetPropensityModel(n_fold=3, Cs=2),
        GradientBoostedPropensityModel(early_stop=True, max_depth=2),
    ):
        assert clone(m).get_params() == m.get_params()
    assert clone(ElasticNetPropensityModel(n_fold=3)).model.cv.n_splits == 3
    assert ElasticNetPropensityModel().set_params(Cs=3).model.Cs == 3


@pytest.mark.parametrize("calibrate", [True, False])
@pytest.mark.parametrize(
    "model_cls, kwargs",
    [
        (LogisticRegressionPropensityModel, {"n_fold": 2}),
        (GradientBoostedPropensityModel, {"early_stop": False}),
        (GradientBoostedPropensityModel, {"early_stop": True}),
    ],
)
def test_propensity_model_fit_returns_self(model_cls, kwargs, calibrate):
    X = np.random.RandomState(RANDOM_SEED).normal(size=(100, 2))
    w = np.tile([0, 1], 50)

    pm = model_cls(calibrate=calibrate, **kwargs)
    assert pm.fit(X, w) is pm


@pytest.mark.parametrize(
    "clip_bounds",
    [
        (0.9, 0.1),
        (0.5, 0.5),
        (0.0, 0.9),
        (0.1, 1.0),
        (-0.1, 0.9),
        (0.1, np.nan),
        (0.1,),
    ],
)
def test_propensity_model_rejects_invalid_clip_bounds(clip_bounds):
    rng = np.random.RandomState(RANDOM_SEED)
    X = rng.normal(size=(20, 2))
    w = rng.randint(0, 2, size=20)

    with pytest.raises(ValueError, match="clip_bounds must"):
        ElasticNetPropensityModel(clip_bounds=clip_bounds).fit(X, w)
    with pytest.raises(ValueError, match="clip_bounds must"):
        compute_propensity_score(X, w, clip_bounds=clip_bounds)


def test_float32_clip_bounds_keep_scores_below_one():
    class SaturatedClassifier:
        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.eye(2, dtype=np.float32)

    X = np.array([[0], [1]])
    bounds = (1e-8, 1 - 1e-8)
    model = LogisticRegressionPropensityModel(clip_bounds=bounds, calibrate=False)
    model.model = SaturatedClassifier()
    np.testing.assert_array_equal(model.predict(X), bounds)
    scores, _ = compute_propensity_score(
        X, np.array([0, 1]), p_model=model.model, clip_bounds=bounds
    )
    np.testing.assert_array_equal(scores, bounds)


@pytest.mark.parametrize("n_end", [1, 4])
def test_calibrator_keeps_scores_of_few_rows_away_from_0_and_1(n_end):
    # The rows alternate, except for n_end control rows at the start and n_end
    # treated rows at the end. Those are two blocks with a share of 0 and 1.
    y = np.r_[np.zeros(n_end), np.tile([1, 0], 50), np.ones(n_end)]
    scores = np.linspace(0.4, 0.6, len(y))

    p = _fit_calibrator(scores, y, (1e-3, 1 - 1e-3)).predict(scores)

    np.testing.assert_allclose(p[:n_end], 0.5 / (n_end + 1))
    np.testing.assert_allclose(p[n_end:-n_end], 0.5)
    np.testing.assert_allclose(p[-n_end:], (n_end + 0.5) / (n_end + 1))


def test_calibrator_keeps_shares_of_many_rows():
    y = np.repeat([0, 1, 0, 1], [9000, 1000, 1000, 9000])
    scores = np.repeat([0.3, 0.7], 10000)

    p = _fit_calibrator(scores, y, (1e-3, 1 - 1e-3)).predict([0.3, 0.7])

    np.testing.assert_allclose(p, [0.1, 0.9], atol=1e-4)


def test_calibrator_keeps_the_order_of_scores():
    # The last row alone moves from 1 to 0.75, below the 0.9 of the block before it.
    y = np.repeat([0, 1, 0, 1], [801, 900, 100, 1])
    scores = np.repeat([0.1, 0.5, 0.9], [801, 1000, 1])

    p = _fit_calibrator(scores, y, (1e-3, 1 - 1e-3)).predict([0.1, 0.5, 0.9])

    assert p[0] < p[1] <= p[2]
    np.testing.assert_allclose(p[1:], 0.9, atol=1e-3)


def test_calibrator_accepts_scores_that_are_almost_equal():
    # IsotonicRegression merges the last two scores, which differ by about 1e-16.
    y = np.repeat([0, 1], 50)
    scores = np.repeat([0.2, 1 - 2**-52, 1 - 2**-53], [50, 25, 25])

    p = _fit_calibrator(scores, y, (1e-3, 1 - 1e-3)).predict(scores)

    np.testing.assert_allclose(p[:50], 0.5 / 51)
    np.testing.assert_allclose(p[50:], 50.5 / 51)


def test_calibrator_counts_all_rows_of_a_block_with_float32_scores():
    # Three blocks: 6 control rows, 8 rows with 1 treated, 6 treated rows.
    y = np.repeat([0, 1, 0, 1], [6, 1, 7, 6])
    scores = np.linspace(0.1, 0.9, 20, dtype=np.float32)

    p = _fit_calibrator(scores, y, (1e-3, 1 - 1e-3)).predict(scores)

    np.testing.assert_allclose(p[:6], 0.35 / 7)
    np.testing.assert_allclose(p[6:14], 1.35 / 9)
    np.testing.assert_allclose(p[14:], 6.35 / 7)
