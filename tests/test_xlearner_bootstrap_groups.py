import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from causalml.inference.meta import BaseXRegressor


@pytest.mark.parametrize("method", ["fit_predict", "estimate_ate"])
@pytest.mark.parametrize("seed", [0, 1])
def test_xlearner_bootstrap_treatment_groups(method, seed):
    X = np.arange(21.0).reshape(-1, 1)
    w = np.repeat([0, 1, 2], [10, 10, 1])
    y = w.astype(float) ** 2
    p = {group: np.full(len(X), 0.5) for group in (1, 2)}
    learner = BaseXRegressor(LinearRegression(), random_state=seed)

    def interval():
        if method == "fit_predict":
            return learner.fit_predict(
                X, treatment=w, y=y, p=p, return_ci=True, n_bootstraps=1
            )
        return learner.estimate_ate(
            X, treatment=w, y=y, p=p, bootstrap_ci=True, n_bootstraps=1
        )

    if seed == 0:
        # The only observation in group 2 is absent from this draw.
        with pytest.raises(ValueError, match="treatment groups"):
            interval()
    else:
        for result in interval():
            np.testing.assert_allclose(
                result, np.broadcast_to([1.0, 4.0], result.shape)
            )

    np.testing.assert_allclose(
        learner.predict(X, p=p), np.tile([1.0, 4.0], (len(X), 1))
    )
