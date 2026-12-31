try:
    from tensorflow.keras.utils import set_random_seed
    from causalml.inference.tf import DragonNet
except ImportError:
    pass
from causalml.dataset.regression import simulate_nuisance_and_easy_treatment
import numpy as np
import pytest

from .const import RANDOM_SEED


@pytest.mark.tf
def test_save_load_dragonnet(tmp_path):
    y, X, w, tau, b, e = simulate_nuisance_and_easy_treatment(n=1000)

    dragon = DragonNet(neurons_per_layer=200, targeted_reg=True, verbose=False)
    dragon_ite = dragon.fit_predict(X=X, treatment=w, y=y, return_components=False)
    dragon_ate = dragon_ite.mean()

    model_file = tmp_path / "smaug.h5"
    dragon.save(model_file)

    smaug = DragonNet()
    smaug.load(model_file)

    assert smaug.predict_tau(X).mean() == dragon_ate


@pytest.mark.tf
def test_fit_predict_return_components():
    set_random_seed(RANDOM_SEED)
    y, X, w, tau, b, e = simulate_nuisance_and_easy_treatment(n=100)
    dragon = DragonNet(neurons_per_layer=8, epochs=1, use_adam=False, verbose=False)

    # (outcome do(t=0), outcome do(t=1), propensity, epsilon)
    preds = dragon.fit_predict(X=X, treatment=w, y=y, return_components=True)
    assert preds.shape == (100, 4)
    np.testing.assert_array_equal(preds, dragon.predict(X))
    np.testing.assert_array_equal(preds[:, [1]] - preds[:, [0]], dragon.predict_tau(X))
    np.testing.assert_array_equal(preds[:, 2], dragon.predict_propensity(X))
    assert np.all((preds[:, 2] > 0) & (preds[:, 2] < 1))

    # the default is still the treatment effect
    ite = dragon.fit_predict(X=X, treatment=w, y=y)
    assert ite.shape == (100, 1)
    np.testing.assert_array_equal(ite, dragon.predict_tau(X))
