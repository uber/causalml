import numpy as np
import pandas as pd

from causalml.dataset.semiSynthetic import SemiSynthDataGenerator

from .const import RANDOM_SEED


def test_semi_synth_fit_estimates_the_initial_taus():
    rng = np.random.default_rng(RANDOM_SEED)
    X = pd.DataFrame(rng.uniform(size=(200, 2)), columns=["a", "b"])
    w = pd.Series(rng.integers(0, 2, 200), name="w")
    y = X["a"] + w + rng.normal(size=200)

    generator = SemiSynthDataGenerator(
        Q=2, B=1, M=2, maxdepths=[1], lambdas=[1.0], n_jobs=1
    )
    generator.fit(X, w, y)

    datasets = generator.generate(K=1)
    assert len(datasets) == 2
    for tau, (data,) in zip(generator.taus, datasets):
        np.testing.assert_allclose(data["tau_i"].mean(), tau, atol=0.05)
