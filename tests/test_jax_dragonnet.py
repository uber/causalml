import numpy as np
import pandas as pd
import pytest

try:
    from causalml.inference.jax import DragonNet
except ImportError:
    pass
from causalml.dataset.regression import simulate_nuisance_and_easy_treatment
from causalml.metrics import get_cumgain


@pytest.mark.jax
def test_dragonnet_jax_fit_predict():
    """DragonNet ITE predictions should lift above random targeting."""
    y, X, w, tau, b, e = simulate_nuisance_and_easy_treatment(n=1000)
    dragon = DragonNet(neurons_per_layer=200, targeted_reg=True, verbose=False)
    ite = dragon.fit_predict(X=X, treatment=w, y=y)

    assert ite.shape == (1000, 1)
    ate = float(ite.mean())
    assert np.isfinite(ate)

    auuc_metrics = pd.DataFrame({"ite": ite.flatten(), "w": w, "y": y, "tau": tau})
    cumgain = get_cumgain(
        auuc_metrics,
        outcome_col="y",
        treatment_col="w",
        treatment_effect_col="tau",
    )
    # Cumulative gain of model predictions should be positive for positive ATE data
    assert cumgain["ite"].sum() > 0


@pytest.mark.jax
@pytest.mark.parametrize("values", [(1, 2), (-1, 1), (0, np.nan)])
def test_dragonnet_jax_rejects_other_treatment_values(values):
    """The losses need a treatment that is coded 0 and 1."""
    y, X, w, _, _, _ = simulate_nuisance_and_easy_treatment(n=100)
    dragon = DragonNet(neurons_per_layer=10, verbose=False, adam_epochs=1, epochs=1)

    with pytest.raises(ValueError, match="treatment must contain only 0 or 1"):
        dragon.fit(X=X, treatment=np.where(w == 1, values[1], values[0]), y=y)


@pytest.mark.jax
def test_dragonnet_jax_fit_predict_return_components():
    """return_components=True returns all outputs, as in the TensorFlow DragonNet."""
    y, X, w, _, _, _ = simulate_nuisance_and_easy_treatment(n=100)
    dragon = DragonNet(neurons_per_layer=8, verbose=False, adam_epochs=1, epochs=1)

    # (outcome do(t=0), outcome do(t=1), propensity, epsilon)
    preds = dragon.fit_predict(X=X, treatment=w, y=y, return_components=True)
    assert preds.shape == (100, 4)
    np.testing.assert_array_equal(preds, dragon.predict(X))
    np.testing.assert_array_equal(preds[:, [1]] - preds[:, [0]], dragon.predict_tau(X))
    np.testing.assert_array_equal(preds[:, 2], dragon.predict_propensity(X))

    # The default is still the treatment effect.
    ite = dragon.fit_predict(X=X, treatment=w, y=y)
    assert ite.shape == (100, 1)
    np.testing.assert_array_equal(ite, dragon.predict_tau(X))


@pytest.mark.jax
def test_dragonnet_jax_predict_propensity():
    """Propensity scores should be in (0, 1)."""
    y, X, w, tau, b, e = simulate_nuisance_and_easy_treatment(n=500)
    dragon = DragonNet(
        neurons_per_layer=50,
        targeted_reg=False,
        verbose=False,
        adam_epochs=2,
        epochs=5,
    )
    dragon.fit(X=X, treatment=w, y=y)
    propensity = dragon.predict_propensity(X)

    assert propensity.shape == (500,)
    assert np.all(propensity > 0) and np.all(propensity < 1)


@pytest.mark.jax
@pytest.mark.parametrize("problem", ["large y", "missing y"])
def test_dragonnet_jax_raises_if_training_diverges(problem):
    """fit() should not return a model that predicts NaN."""
    y, X, w, _, _, _ = simulate_nuisance_and_easy_treatment(n=500)
    if problem == "large y":
        y = 1000 * y
    else:
        y[:100] = np.nan
    dragon = DragonNet(neurons_per_layer=50, verbose=False)

    with pytest.raises(FloatingPointError, match="training diverged"):
        dragon.fit(X=X, treatment=w, y=y)


@pytest.mark.jax
def test_dragonnet_jax_save_load(tmp_path):
    """Loaded model should reproduce the same predict_tau output."""
    y, X, w, tau, b, e = simulate_nuisance_and_easy_treatment(n=500)
    dragon = DragonNet(
        neurons_per_layer=50,
        targeted_reg=False,
        verbose=False,
        adam_epochs=2,
        epochs=5,
    )
    dragon.fit(X=X, treatment=w, y=y)
    ate_before = float(dragon.predict_tau(X).mean())

    ckpt_dir = tmp_path / "dragon_ckpt"
    dragon.save(ckpt_dir)

    dragon2 = DragonNet(neurons_per_layer=50, targeted_reg=False)
    dragon2.load(ckpt_dir)

    ate_after = float(dragon2.predict_tau(X).mean())
    assert ate_after == pytest.approx(ate_before, rel=1e-5)


@pytest.mark.jax
def test_dragonnet_jax_save_keeps_other_files(tmp_path):
    """save() may replace an earlier checkpoint, but no other files."""
    y, X, w, _, _, _ = simulate_nuisance_and_easy_treatment(n=100)
    dragon = DragonNet(neurons_per_layer=10, verbose=False, adam_epochs=1, epochs=1)
    dragon.fit(X=X, treatment=w, y=y)

    notes = tmp_path / "notes.txt"
    notes.write_text("keep me")
    with pytest.raises(ValueError, match="would be deleted"):
        dragon.save(tmp_path)
    assert notes.read_text() == "keep me"

    ckpt_dir = tmp_path / "dragon_ckpt"
    ckpt_dir.mkdir()
    dragon.save(ckpt_dir)
    dragon.save(ckpt_dir)
    with pytest.raises(RuntimeError, match="Call fit"):
        DragonNet().save(ckpt_dir)
    dragon2 = DragonNet(neurons_per_layer=10)
    dragon2.load(ckpt_dir)
    np.testing.assert_allclose(dragon2.predict_tau(X), dragon.predict_tau(X), rtol=1e-5)
